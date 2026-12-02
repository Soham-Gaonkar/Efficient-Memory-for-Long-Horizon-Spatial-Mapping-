"""
B12 dual-context inference (training-free, frozen StreamVGGT/OVGGT): long memory for PLACEMENT, short context for SHAPE.

Evidence behind it (docs/results.md, HANDOFF 11-30): at 500-1000 frames OVGGT's per-frame shape degrades late while a
short context (frame 0 + last 8 frames, `ctx_window8`) keeps it (depth shape better late 16/16 7-Scenes-500, 7/7 NRGBD);
OVGGT places frames far better than the short context. Per sequence this script:
  1. runs `official` (OVGGT 200K) and `ctx_window8` through run_ablation's Patches, stops right after launch.py hands
     over its arrays (points.npz, before ICP/eval), raw files to $SCR (CLAUDE.md storage rule);
  2. builds fused outputs, using predictions only (no GT):
       F_head      W point map of frame i -> O point map of frame i, trimmed conf-weighted Sim3   [PRIMARY]
       F_projhead  W depth+camera points  -> O point map of frame i, same fit
       F_cam       W depth in W camera coords, scaled per frame to O's depth (median ratio), placed with O's camera
  3. scores O/W/fused the same way: `lite` = launch.py's procedure (head: ICP from identity, thr 0.1; proj-type:
     Umeyama + ICP as --use_proj; Acc/Comp/NC with eval.mv_recon.utils) on a fixed random pixel subset (LITE_N, same
     pixels for every variant) + horizon_score per-frame/window stats; writes dual_metrics.json (home), deletes raw points.

  python research/dual_context.py --bench ../outputs/benchmarks/B12_dual_nrgbd1000 --list_tasks
  python research/dual_context.py --bench ../outputs/benchmarks/B12_dual_nrgbd1000 --task_id 0 --seeds 0
  python research/dual_context.py --summary ../outputs/benchmarks/B12_dual_nrgbd1000 ../outputs/benchmarks/B12_dual_7s500
Slurm: RUNNER=research/dual_context.py SCORE=none slurm/pack_array.sh (one unit = one sequence, both passes).
"""
import argparse
import csv
import gc
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402  (puts src/ on sys.path)
import horizon_score as hs  # noqa: E402
from gate_score import umeyama, apply  # noqa: E402

for _f in ("research/run_nrgbd.py", "research/dual_context.py", "research/horizon_score.py", "research/gate_score.py"):
    if _f not in ra.CODE_FILES:
        ra.CODE_FILES.append(_f)
SCR = os.environ.get("SCR", "/scratch/users/venky/datasets_venky/soham")
RUN_VARIANTS = ("official", "ctx_window8")
KIND = {"O_head": "head", "W_head": "head", "F_head": "head", "F_projhead": "head",
        "O_proj": "proj", "W_proj": "proj", "F_cam": "proj"}
LITE_N, N_FIT, CONF_Q, K0 = 3_000_000, 20_000, 0.5, 200


class PointsSaved(Exception):
    pass


def _install_stop_after_points():
    """After Patches installs its np.save hook (points.npz), stop launch.main right there: no ICP/eval."""
    if getattr(ra.Patches, "_dual_stop", False):
        return
    orig = ra.Patches.__enter__

    def enter(self):
        r = orig(self)
        inner = np.save

        def save(path, obj, *x, **k):
            inner(path, obj, *x, **k)
            if isinstance(obj, dict) and "pts_all" in obj:
                raise PointsSaved()
        self._set(np, "save", save)
        return r
    ra.Patches.__enter__ = enter
    ra.Patches._dual_stop = True


# ----------------------------------------------------------------------------------------------- fusion (no GT)
def trimmed_sim3(src, dst, iters=3, keep=0.8):
    m = np.ones(len(src), bool)
    for _ in range(iters + 1):
        s, R, t = umeyama(src[m], dst[m])
        r = np.linalg.norm(apply(s, R, t, src) - dst, axis=1)
        m = r <= np.quantile(r, keep)
    return s, R, t


def fuse_align(SRC, DST, conf, rng):
    """Per frame i: Sim3 mapping SRC[i] onto DST[i], fitted on finite pixels with conf >= the frame's CONF_Q
    quantile (conf of the SRC run), N_FIT subsample, trimmed. Returns SRC moved; NaN for frames not fitted."""
    out = np.full(SRC.shape, np.nan, np.float32)
    for i in range(len(SRC)):
        v = np.isfinite(SRC[i]).all(-1) & np.isfinite(DST[i]).all(-1)
        if conf is not None and conf.size and v.sum() >= 100:
            c = conf[i].astype(np.float32)
            v &= c >= np.quantile(c[v], CONF_Q)
        idx = np.argwhere(v)
        if len(idx) < 100:
            continue
        sub = idx[rng.choice(len(idx), min(N_FIT, len(idx)), replace=False)]
        s, R, t = trimmed_sim3(SRC[i][tuple(sub.T)].astype(np.float64), DST[i][tuple(sub.T)].astype(np.float64))
        out[i] = apply(s, R, t, SRC[i].reshape(-1, 3).astype(np.float64)).reshape(SRC[i].shape)
    return out


def fuse_cam(QW, QO, c2wW, c2wO):
    """W depth (W camera coords), per-frame scale = median(O depth / W depth), placed with O's camera."""
    out = np.full(QW.shape, np.nan, np.float32)
    scales = np.full(len(QW), np.nan)
    for i in range(len(QW)):
        w2cW, w2cO = np.linalg.inv(c2wW[i]), np.linalg.inv(c2wO[i])
        XW = QW[i].reshape(-1, 3).astype(np.float64) @ w2cW[:3, :3].T + w2cW[:3, 3]
        XO = QO[i].reshape(-1, 3).astype(np.float64) @ w2cO[:3, :3].T + w2cO[:3, 3]
        v = np.isfinite(XW).all(1) & np.isfinite(XO).all(1) & (XW[:, 2] > 1e-6) & (XO[:, 2] > 1e-6)
        if v.sum() < 100:
            continue
        s = float(np.median(XO[v, 2] / XW[v, 2]))
        scales[i] = s
        out[i] = ((s * XW) @ c2wO[i][:3, :3].T + c2wO[i][:3, 3]).reshape(QW[i].shape)
    return out, scales


# ----------------------------------------------------------------------------------------------- scoring
def lite_eval(P, G, sel, kind, gt_cache):
    """launch.py's eval on the fixed pixel subset `sel` (indices into [S, h, w]): head = ICP from identity (thr 0.1),
    proj = Umeyama then ICP (launch --use_proj); NN Acc/Comp/NC from eval.mv_recon.utils."""
    import open3d as o3d
    from eval.mv_recon.utils import accuracy, completion
    p = P[tuple(sel.T)].astype(np.float64)
    ok = np.isfinite(p).all(1)
    p = p[ok]
    if "pcd" not in gt_cache:
        g = G[tuple(sel.T)].astype(np.float64)
        pcd_gt = o3d.geometry.PointCloud()
        pcd_gt.points = o3d.utility.Vector3dVector(g)
        pcd_gt.estimate_normals()
        gt_cache.update(pcd=pcd_gt, g=g, n=np.asarray(pcd_gt.normals))
    g_all, n_all = gt_cache["g"], gt_cache["n"]
    if kind == "proj":
        s, R, t = umeyama(p, g_all[ok])
        p = apply(s, R, t, p)
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(p)
    reg = o3d.pipelines.registration.registration_icp(
        pcd, gt_cache["pcd"], 0.1, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pcd = pcd.transform(reg.transformation)
    pcd.estimate_normals()
    pn, pp = np.asarray(pcd.normals), np.asarray(pcd.points)
    acc, acc_med, nc1, _ = accuracy(g_all, pp, n_all, pn)
    comp, comp_med, nc2, _ = completion(g_all, pp, n_all, pn)
    return {"acc": float(acc), "acc_med": float(acc_med), "comp": float(comp), "comp_med": float(comp_med),
            "nc": float((nc1 + nc2) / 2), "n_pts": int(len(p)), "icp_fitness": float(reg.fitness)}


def horizon_eval(P, G, M, windows):
    ok = M & np.isfinite(P).all(-1) & np.isfinite(G).all(-1)
    ft = hs.frame_table(P, G, ok, K0)
    ft.pop("radius")
    out = {}
    for a, b in windows:
        w = hs.window_stats(ft, a, b)
        if w is not None:
            out.update({f"{k}_{a}_{b}": w[k] for k in ("res_all", "res_first", "res_own", "off")})
    return out


# ----------------------------------------------------------------------------------------------- runs
def load_proto(bench):
    return json.loads((Path(bench) / "protocol.json").read_text())


def raw_dir(run_dir):
    rel = run_dir.resolve().relative_to((ra.PROJECT / "outputs" / "benchmarks").resolve())
    return Path(SCR) / "benchmarks" / rel


def run_points(a, variant, seed, run_dir, proto):
    """One inference pass -> raw points.npz/poses.npz on scratch; small files (config, summary, poses) in run_dir."""
    import torch
    import eval.mv_recon.launch as launch
    raw = raw_dir(run_dir)
    if (run_dir / "points_done.json").exists() and (raw / "points.npz").exists():
        print(f"[skip] {variant}: points exist {raw}", flush=True)
        return raw
    for d in (run_dir, raw):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
    cfg = {"variant": variant, "scene": a.scene, "seq": a.seq, "seed": seed, "n_frames": a.n_frames, "stride": a.stride,
           "budget": None if variant in ra.FULL_VARIANTS else a.budget, "protocol": proto["id"], "raw": str(raw),
           "code": ra.code_hashes(), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"[run] {variant} {a.scene}/{a.seq} seed{seed} -> {raw}", flush=True)
    info = {}
    largs = launch.get_args_parser().parse_args([
        "--weights", str(a.ckpt), "--output_dir", str(raw), "--model_name", "OVGGT",
        "--data_root", str(a.data_root), "--size", "518"])
    t0 = time.perf_counter()
    try:
        with ra.Patches(a, variant, seed, raw, info, a.overrides):
            launch.main(largs)
        raise RuntimeError("launch.main returned without saving points (eval would have run)")
    except PointsSaved:
        pass
    info["total_wall_s"] = round(time.perf_counter() - t0, 1)
    (run_dir / "run_summary.json").write_text(json.dumps(info, indent=1, default=str))
    shutil.copy(raw / "poses.npz", run_dir / "poses.npz")
    (run_dir / "points_done.json").write_text(json.dumps({"raw": str(raw)}))
    gc.collect()
    torch.cuda.empty_cache()
    return raw


def load_npz(path):
    z = np.load(path)
    return {k: z[k] for k in z.files}


def build_variants(O, W, c2wO, c2wW, rng):
    V = {"O_head": O["pts"], "O_proj": O["pts_proj"], "W_head": W["pts"], "W_proj": W["pts_proj"],
         "F_head": fuse_align(W["pts"], O["pts"], W["conf"], rng),
         "F_projhead": fuse_align(W["pts_proj"], O["pts"], W["conf"], rng)}
    V["F_cam"], scales = fuse_cam(W["pts_proj"], O["pts_proj"], c2wW, c2wO)
    return V, scales


def score_sequence(rawO, rawW, out_dir, windows, keep_points):
    from pose_drift import pred_cam2world
    O, W = load_npz(rawO / "points.npz"), load_npz(rawW / "points.npz")
    if not (np.array_equal(O["mask"], W["mask"]) and np.allclose(O["gt"], W["gt"], equal_nan=True)):
        raise RuntimeError("official and ctx_window8 runs do not share GT frames")
    G, M = O["gt"], O["mask"] > 0
    c2wO = pred_cam2world(np.load(rawO / "poses.npz")["pred_pose_enc"].astype(np.float64))
    c2wW = pred_cam2world(np.load(rawW / "poses.npz")["pred_pose_enc"].astype(np.float64))
    t0 = time.perf_counter()
    V, scales = build_variants(O, W, c2wO, c2wW, np.random.default_rng(0))
    fuse_s = time.perf_counter() - t0
    del O, W
    gc.collect()
    idx = np.argwhere(M & np.isfinite(G).all(-1))
    sel = idx[np.random.default_rng(0).choice(len(idx), min(LITE_N, len(idx)), replace=False)]
    res = {"n_frames": int(len(G)), "lite_n": int(len(sel)), "fuse_s": round(fuse_s, 1),
           "fcam_scale_median": float(np.nanmedian(scales)),
           "fcam_scale_p05_p95": [float(np.nanquantile(scales, .05)), float(np.nanquantile(scales, .95))]}
    cache = {}
    for name, P in V.items():
        t1 = time.perf_counter()
        res[name] = {"lite": lite_eval(P, G, sel, KIND[name], cache), "win": horizon_eval(P, G, M, windows),
                     "nan_frac": float(1 - np.isfinite(P).all(-1)[M].mean())}
        print(f"  {name:11s} acc {res[name]['lite']['acc']:.4f} comp {res[name]['lite']['comp']:.4f} "
              f"({time.perf_counter() - t1:.0f}s)", flush=True)
    (out_dir / "dual_metrics.json").write_text(json.dumps(res, indent=1))
    if not keep_points:
        for r in (rawO, rawW):
            (r / "points.npz").unlink(missing_ok=True)
    return res


def main_run(args):
    proto = load_proto(args.bench)
    seqs = list(proto["sequences"])
    if args.list_tasks:
        for i, s in enumerate(seqs):
            print(i, "dual", s)
        print(f"{len(seqs)} tasks -> sbatch --array=0-{len(seqs) - 1}")
        return
    diff = {k: (v, proto["code"].get(k)) for k, v in ra.code_hashes().items() if proto["code"].get(k) != v}
    if diff and not args.allow_code_change:
        sys.exit(f"code differs from protocol {proto['id']}: {diff}")
    seq = seqs[args.task_id]
    scene, sq = seq.split("/")
    seed = (args.seeds or proto["seeds"])[0]
    nrgbd = proto["dataset"] == "nrgbd"
    if nrgbd:
        import run_nrgbd
        mv_data, cls = run_nrgbd.nrgbd_class()
        mv_data.SevenScenes = cls
    data_root = ra.PROJECT.parent / "datasets" / ("" if nrgbd else "7scenes")
    out = Path(args.bench) / "runs" / "dual" / f"{scene}_{sq}" / f"seed{seed}"
    if (out / "dual_metrics.json").exists():
        print(f"[skip] {out} has dual_metrics.json")
        return
    _install_stop_after_points()
    raws = {}
    for v in RUN_VARIANTS:
        a = argparse.Namespace(variant=v, scene=scene, seq=sq, n_frames=proto["n_frames"], stride=proto["stride"],
                               budget=proto["total_budget"], camera_budget=proto.get("camera_budget"), overrides={},
                               check=False, save_points=True, keep_outputs=False, smoke=False,
                               ckpt=args.ckpt, data_root=str(data_root))
        raws[v] = run_points(a, v, seed, out / v, proto)
    hw = proto["horizon_windows"]
    print(f"[score] {seq}", flush=True)
    score_sequence(raws["official"], raws["ctx_window8"], out, tuple(zip(hw[:-1], hw[1:])), args.keep_points)
    print(f"[done] {seq}", flush=True)


# ----------------------------------------------------------------------------------------------- summary
def boot_ci(x, n=5000, seed=0):
    x = np.asarray(x)
    b = np.median(x[np.random.default_rng(seed).integers(0, len(x), (n, len(x)))], axis=1)
    return float(np.quantile(b, .025)), float(np.quantile(b, .975))


def main_summary(benches, out_csv):
    per = {}
    for b in benches:
        proto = load_proto(b)
        hw = proto["horizon_windows"]
        early, late = f"{hw[0]}_{hw[1]}", f"{hw[-2]}_{hw[-1]}"
        for d, _, files in os.walk(Path(b) / "runs" / "dual"):
            if "dual_metrics.json" in files:
                per[(proto["id"], Path(d).parent.name)] = (json.loads((Path(d) / "dual_metrics.json").read_text()), early, late)
    groups = {}
    for (bid, _), v in per.items():
        groups.setdefault(bid, []).append(v)
        groups.setdefault("ALL", []).append(v)
    metrics = [("lite", "acc"), ("lite", "acc_med"), ("lite", "comp"), ("lite", "nc"),
               ("win", "res_all_LATE"), ("win", "res_own_LATE"), ("win", "res_all_EARLY")]
    rows = []
    for g, items in groups.items():
        for ref in ("O_head", "O_proj"):
            for var in ("F_head", "F_projhead", "F_cam", "W_head", "W_proj", "O_proj", "O_head"):
                if var == ref:
                    continue
                for sec, m in metrics:
                    rat = []
                    for r, early, late in items:
                        key = m.replace("LATE", late).replace("EARLY", early)
                        x, y = r[var][sec].get(key), r[ref][sec].get(key)
                        if x and y:
                            rat.append(x / y if m != "nc" else y / x)     # < 1 = variant better (nc: higher is better)
                    if rat:
                        lo, hi = boot_ci(rat)
                        rows.append({"group": g, "ref": ref, "variant": var, "metric": f"{sec}.{m}", "n": len(rat),
                                     "median_ratio": round(float(np.median(rat)), 4), "ci_lo": round(lo, 4),
                                     "ci_hi": round(hi, 4), "n_better": int(sum(x < 1 for x in rat))})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["ref"] == "O_head" and r["metric"] in ("lite.acc", "win.res_all_LATE") and r["variant"].startswith("F"):
            print(r)
    print(f"wrote {out_csv} ({len(per)} sequences)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path)
    ap.add_argument("--task_id", type=int)
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--list_tasks", action="store_true")
    ap.add_argument("--keep_points", action="store_true")
    ap.add_argument("--allow_code_change", action="store_true")
    ap.add_argument("--code_hashes", action="store_true")
    ap.add_argument("--ckpt", default=str(ra.PROJECT.parent / "ckpt" / "checkpoints.pth"))
    ap.add_argument("--summary", nargs="+", type=Path)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.code_hashes:
        print(json.dumps(ra.code_hashes(), indent=1))
    elif args.summary:
        main_summary(args.summary, args.out or str(Path(args.summary[0]) / "dual_summary.csv"))
    else:
        main_run(args)


if __name__ == "__main__":
    main()
