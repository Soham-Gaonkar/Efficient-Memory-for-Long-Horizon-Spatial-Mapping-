"""
CPU test for research/attn_corr_probe.py. No checkpoint, no dataset, no GPU.
Random-weight small OVGGT (research/test_cache_tracer.py:build_small_model), noise frames, synthetic GT:
a static set of world points W[p] seen at the same patch p by every frame, random GT camera poses. Then the nearest
key in 3D is exact, so the oracle (and same-position) solver must recover the GT pose -> checks the geometry
convention (cam2world, camera-frame query points, RANSAC/Kabsch).
Checks, for an evicting budget (incl. the per-head layer-0 path) and for the full cache:
  1. predictions with the probe attached are bit-identical to a run without it (probe is read-only),
  2. every (probe frame, layer) attention call was probed; ids length = k length every call; key rows identical
     every time the same id is attended (identity check beyond length),
  3. oracle / samepos solver recover the GT pose (< 1 mm, < 0.1 deg); random does not; oracle <= top1 error;
     attention masses sum to 1; n_keys matches the cache,
  4. aggregate() runs on the saved npz (chosen on even, reported on odd seqs),
  5. module state restored after detach.
Run from OVGGT/:   python research/test_attn_corr_probe.py
"""
import os
import shutil
import sys
import tempfile
import warnings

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cache_tracer as tct  # noqa: E402  (also installs the test-only package stubs)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ovggt.layers.attention as attn_mod  # noqa: E402
import attn_corr_probe as acp  # noqa: E402
from cache_tracer import CacheTracer  # noqa: E402

warnings.filterwarnings("ignore")


def rot(rng):
    q = rng.normal(size=4)
    q /= np.linalg.norm(q)
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def synthetic_gt(S, P, seed=0):
    rng = np.random.default_rng(seed)
    W = rng.normal(size=(P, 3)) * 0.8                     # static world points, one per patch index
    W[::7] = np.nan                                       # some patches without GT
    gt = np.repeat(W[None], S, 0).astype(np.float32)
    pose = np.tile(np.eye(4), (S, 1, 1))
    for i in range(S):
        pose[i, :3, :3] = rot(rng)
        pose[i, :3, 3] = rng.normal(size=3)
    return gt, pose.astype(np.float32)


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    S, T = len(frames), tct.T
    Wg = tct.W_IMG // 14
    gt, gt_pose = synthetic_gt(S, T - 5)
    probe_frames = [6, 9, 13, 18, 21]
    kw = dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3, anchor_keep_ratio=0.2)
    ok = True

    def report(name, cond, msg=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"[{'ok' if cond else 'FAIL'}] {name} {msg}")

    tmp = tempfile.mkdtemp(prefix="attn_corr_test_")
    try:
        for name, budget in (("evicting", 24 * 5 * T), ("full_cache", None)):
            model = tct.build_small_model(total_budget=24 * 5 * T)
            model.total_budget = budget
            ref = tct.run(model, frames, kw)
            orig_F = attn_mod.F
            tracer = CacheTracer(model, out_dir=None, check=True, save_ids_every=0)
            probe = acp.AttnCorrProbe(model, tracer, gt, gt_pose, probe_frames, grid_w=Wg, n_queries=24,
                                      old_age=4, seed=0, check_keys=True)
            torch.manual_seed(7)
            preds, enc = [], []
            model.aggregator.last_scores = torch.zeros(model.aggregator.depth)
            model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
            for blk in model.aggregator.global_blocks:
                blk.attn._reset_cache_state()

            def writer(i, f, r):
                preds.append({k: r[k].clone() for k in ("pts3d_in_other_view", "depth", "camera_pose", "conf")})
                enc.append(r["camera_pose"].float().reshape(-1).numpy())
            tracer.attach()
            probe.attach()
            try:
                with torch.no_grad():
                    model.inference(frames, frame_writer=writer, cache_results=False, **kw)
            finally:
                probe.detach()
                tracer.close()
            same = all(torch.equal(a[k], b[k]) for a, b in zip(ref, preds) for k in a)
            report(f"{name}: outputs bit-identical with probe", same)
            report(f"{name}: all (frame, layer) calls probed", probe.n_calls == len(probe_frames) * 24,
                   f"({probe.n_calls})")
            report(f"{name}: key rows identical whenever an id is re-attended", probe.n_key_checks > 1000,
                   f"({probe.n_key_checks} checks)")
            r = probe.res
            with np.errstate(all="ignore"):
                for sub in ("all", "old"):
                    o_pos, o_rot = np.nanmax(r[f"{sub}_oracle_pos"]), np.nanmax(r[f"{sub}_oracle_rot"])
                    s_pos = np.nanmax(r[f"{sub}_samepos_pos"])
                    rnd = np.nanmedian(r[f"{sub}_random_pos"])
                    report(f"{name}/{sub}: oracle solver recovers GT pose", o_pos < 1e-3 and o_rot < 0.1,
                           f"(max pos {o_pos:.1e} m, rot {o_rot:.2e} deg)")
                    report(f"{name}/{sub}: samepos solver recovers GT pose (static synthetic scene)", s_pos < 1e-3,
                           f"({s_pos:.1e})")
                    report(f"{name}/{sub}: random matches do not", rnd > 0.1, f"(median {rnd:.2f} m)")
                    fin = np.isfinite(r[f"{sub}_top1_med"])
                    report(f"{name}/{sub}: oracle error <= top1 error",
                           np.all(r[f"{sub}_oracle_med"][fin] <= r[f"{sub}_top1_med"][fin] + 1e-6))
                msum = r["mass_past_patch"] + r["mass_past_special"] + r["mass_current"]
            report(f"{name}: attention masses sum to 1", np.allclose(msum[np.isfinite(msum)], 1, atol=1e-4))
            nk = r["n_keys"][:, 1, 0]
            if budget is None:
                report(f"{name}: n_keys = (t+1)*T", np.array_equal(nk, (np.array(probe_frames) + 1) * T), str(nk))
            else:
                report(f"{name}: eviction active", nk[-1] < (probe_frames[-1] + 1) * T, str(nk))
            report(f"{name}: state restored", attn_mod.F is orig_F
                   and all("forward" not in b.attn.__dict__ for b in model.aggregator.global_blocks))
            if name == "evicting":
                for s in acp.TEST_SEQS[:2]:   # index 0 -> selection, index 1 -> report
                    d = os.path.join(tmp, s.replace("/", "_"))
                    os.makedirs(d)
                    np.savez_compressed(os.path.join(d, "probe.npz"), probe_frames=np.array(probe_frames),
                                        gt_pose=gt_pose, pred_pose_enc=np.stack(enc), **probe.res, **probe.q_rec)
                agg = acp.aggregate(tmp)
                report("aggregate runs (select even, report odd)", agg["reported_on"] == [acp.TEST_SEQS[1]]
                       and np.isfinite(agg["median_over_reported"]["camera_head_pos"]))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
