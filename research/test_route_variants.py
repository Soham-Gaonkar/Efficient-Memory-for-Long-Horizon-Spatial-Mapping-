"""
CPU test for research/route_variants.py (small random-weight OVGGT, real classes; no checkpoint/GPU).
  1. route<K> with K >= n_frames, no budget, no anchors  == full cache (patches see every past frame, specials too).
  2. route3, no budget: layer 0 patch keys = min(t, 1 + 3) * T past keys (+ current); frame 0 == full cache;
     frames t <= 4 == full cache; later frames differ.
  3. route8 with OVGGT budget (official path, anchors on): runs, finite; frame 0 == official; differs later.
  4. detach: official identical before/after, no wrapper left.
Run from OVGGT/:  python research/test_route_variants.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import torch  # noqa: E402

import test_cache_tracer as tct  # noqa: E402
import anchor_variants as av  # noqa: E402
import route_variants as rv  # noqa: E402

T = tct.T
NO_ANCHOR = {"history_anchor_strategy": "none"}


def run(model, frames, variant=None, budget=None, kw=None):
    tav_reset(model)
    b = model.total_budget
    model.total_budget = budget
    hooks = rv.RouteVariant(model, rv.window_of(variant)).attach() if variant else None
    preds = []

    def writer(i, frame, res):
        preds.append({k: res[k].clone() for k in ("pts3d_in_other_view", "depth", "camera_pose")})
    try:
        torch.manual_seed(7)
        with torch.no_grad():
            model.inference(frames, frame_writer=writer, cache_results=False, **(kw if kw is not None else NO_ANCHOR))
    finally:
        if hooks is not None:
            hooks.detach()
        model.total_budget = b
    return preds, hooks


def tav_reset(model):
    model.aggregator.last_scores = torch.zeros(model.aggregator.depth)
    model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
    for blk in model.aggregator.global_blocks:
        blk.attn._reset_cache_state()


def diff(a, b):
    return max(float((a[k] - b[k]).abs().max()) for k in a)


def test_square_pixel():
    """route_run.square_pixel: points unprojected with a wrong fov_h become those unprojected with fy = fx."""
    import numpy as np
    import route_run as rr
    from ovggt.utils.geometry import unproject_depth_map_to_point_map
    from ovggt.utils.pose_enc import pose_encoding_to_extri_intri
    from pose_drift import pred_cam2world
    rng = np.random.default_rng(0)
    S, H, W = 4, 392, 518
    D = (1 + rng.random((S, H, W, 1))).astype(np.float32)
    fw = np.radians(60.0)
    pe = np.concatenate([rng.normal(size=(S, 3)) * .3, np.tile([0, 0, 0, 1.], (S, 1)),
                         np.radians([[30.], [40.], [47.], [55.]]), np.full((S, 1), fw)], 1)
    pe_sq = pe.copy()
    pe_sq[:, 7] = 2 * np.arctan(np.tan(fw / 2) * H / W)
    Q = lambda p: np.asarray(unproject_depth_map_to_point_map(D, *[x[0] for x in pose_encoding_to_extri_intri(
        torch.from_numpy(p).float()[None], (H, W))]), np.float32)
    out, ry = rr.square_pixel(Q(pe), pe, pred_cam2world(pe))
    err = float(np.abs(out - Q(pe_sq)).max())
    print(f"[5] square_pixel max err {err:.2e}, ry {np.round(ry, 3)}")
    return err < 1e-3


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    n = len(frames)
    model = tct.build_small_model(5 * T)
    ok = True

    full, _ = run(model, frames)
    big, h = run(model, frames, f"route{64}")
    d = max(diff(x, y) for x, y in zip(full, big))
    print(f"[1] route64 vs full cache, max diff {d:.2e}")
    ok &= d < 1e-5

    r3, h3 = run(model, frames, "route3")
    kept = [e["past_kept"] for e in h3.events]
    want = [min(t, 4) * T for t in range(n)]
    d_early = max(diff(full[t], r3[t]) for t in range(5))
    d_late = max(diff(full[t], r3[t]) for t in range(6, n))
    print(f"[2] route3 patch keys {kept[:7]}... want {want[:7]}...; early diff {d_early:.2e}, late diff {d_late:.2e}")
    ok &= kept == want and d_early < 1e-5 and d_late > 1e-4

    off_kw = {"history_anchor_strategy": "coverage", "min_anchor_interval": 5, "coverage_threshold": 1.01}
    off, _ = run(model, frames, None, budget=5 * T, kw=off_kw)
    r8, h8 = run(model, frames, "route8", budget=5 * T, kw=off_kw)
    fin = all(torch.isfinite(p[k]).all() for p in r8 for k in p)
    d0, dl = diff(off[0], r8[0]), max(diff(off[t], r8[t]) for t in range(10, n))
    print(f"[3] route8 + budget: finite {fin}, frame0 diff {d0:.2e}, late diff {dl:.2e}")
    ok &= fin and d0 < 1e-5 and dl > 1e-4

    off2, _ = run(model, frames, None, budget=5 * T, kw=off_kw)
    left = [i for i, b in enumerate(model.aggregator.global_blocks) if "forward" in b.attn.__dict__]
    d = max(diff(x, y) for x, y in zip(off, off2))
    print(f"[4] official before/after diff {d:.2e}, wrappers left {left}")
    ok &= d == 0 and not left

    ok &= test_square_pixel()
    rv.register(av)
    assert "route8" in av.VARIANTS and av.inference_overrides("route8") == {}
    hk = av.install(model, "route8")
    assert isinstance(hk, rv.RouteVariant)
    hk.detach()
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
