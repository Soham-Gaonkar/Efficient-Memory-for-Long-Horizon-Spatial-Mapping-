"""
B13 runner: several single-pass variants per sequence (official OVGGT, route8 = routed context, official_wp2 = OVGGT's
own window_protect_frames=2 knob, ctx_window8 = short-context floor), plus the B12 dual-context fusions (2 passes) as an
upper-bound reference. Uses research/dual_context.py pieces unchanged (inference stopped before launch.py's ICP eval,
raw points on $SCR, `lite` launch-procedure eval on a fixed 3M-pixel subset, horizon windows).

  python research/route_run.py --bench ../outputs/benchmarks/B13_route_nrgbd1000 --list_tasks
  python research/route_run.py --bench ../outputs/benchmarks/B13_route_nrgbd1000 --task_id 0 --seeds 0
  python research/route_run.py --summary ../outputs/benchmarks/B13_route_nrgbd1000 ../outputs/benchmarks/B13_route_7s500
Slurm: RUNNER=research/route_run.py SCORE=none slurm/pack_array.sh
"""
import argparse
import csv
import gc
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import dual_context as dc  # noqa: E402  (also imports run_ablation, horizon_score, gate_score)
import anchor_variants as av  # noqa: E402
import route_variants as rv  # noqa: E402

ra = dc.ra
for _f in ("research/route_run.py", "research/route_variants.py"):
    if _f not in ra.CODE_FILES:
        ra.CODE_FILES.append(_f)
rv.register(av)
VDEF = {"official": ("official", {}, "O"), "route8": ("route8", {}, "R"),
        "official_wp2": ("official", {"window_protect_frames": 2}, "P"), "ctx_window8": ("ctx_window8", {}, "W")}


ASPECT = 392 / 518     # model input H / W (size 518, 7-Scenes and NRGBD 640x480 -> 518x392)


def kind(name):
    return "proj" if "_proj" in name or name == "F_cam" else "head"


def square_pixel(Q, pe, c2w):
    """Re-unproject depth+camera points with the square-pixel constraint fy = fx: fov_h from the predicted fov_w
    (OVGGT's predicted fov_h drifts with time, its fov_w does not; B10). In camera coords Y/Z = (v - cy) / fy, so
    Y_new = Y * fy_old / fy_new = Y * tan(fov_h_new / 2) / tan(fov_h_old / 2). Causal, per frame, no GT, zero cost."""
    ry = np.tan(pe[:, 8] / 2) * ASPECT / np.tan(pe[:, 7] / 2)
    out = np.empty_like(Q)
    for i in range(len(Q)):
        w2c = np.linalg.inv(c2w[i])
        X = Q[i].reshape(-1, 3).astype(np.float64) @ w2c[:3, :3].T + w2c[:3, 3]
        X[:, 1] *= ry[i]
        out[i] = (X @ c2w[i][:3, :3].T + c2w[i][:3, 3]).reshape(Q[i].shape)
    return out, ry


def fov_stats(pe, windows):
    out = {}
    for a, b in windows:
        s = slice(a, b)
        out[f"fov_h_{a}_{b}"] = float(np.degrees(np.mean(pe[s, 7])))
        out[f"fov_w_{a}_{b}"] = float(np.degrees(np.mean(pe[s, 8])))
        out[f"aspect_{a}_{b}"] = float(np.mean(np.tan(pe[s, 8] / 2) / np.tan(pe[s, 7] / 2)))
    return out


def score_all(raws, out_dir, windows, keep_points):
    from pose_drift import pred_cam2world
    D = {lab: dc.load_npz(r / "points.npz") for lab, r in raws.items()}
    O = D["O"]
    for lab, X in D.items():
        if not (np.array_equal(O["mask"], X["mask"]) and np.allclose(O["gt"], X["gt"], equal_nan=True)):
            raise RuntimeError(f"{lab} does not share GT frames with official")
    G, M = O["gt"], O["mask"] > 0
    V = {}
    res = {"n_frames": int(len(G)), "fov": {}}
    pe = {lab: np.load(raws[lab] / "poses.npz")["pred_pose_enc"].astype(np.float64) for lab in D}
    cam = {lab: pred_cam2world(pe[lab]) for lab in D}
    for lab, X in D.items():
        V[f"{lab}_head"], V[f"{lab}_proj"] = X["pts"], X["pts_proj"]
        V[f"{lab}_projsq"], ry = square_pixel(X["pts_proj"], pe[lab], cam[lab])
        res["fov"][lab] = {**fov_stats(pe[lab], windows), "ry_median_last": float(np.median(ry[-len(ry) // 5:]))}
    if "W" in D:
        F, scales = dc.build_variants(D["O"], D["W"], cam["O"], cam["W"], np.random.default_rng(0))
        V.update({k: F[k] for k in ("F_head", "F_projhead", "F_cam")})
        res["fcam_scale_median"] = float(np.nanmedian(scales))
    for X in D.values():
        for k in ("img", "conf"):
            X.pop(k, None)
    gc.collect()
    idx = np.argwhere(M & np.isfinite(G).all(-1))
    sel = idx[np.random.default_rng(0).choice(len(idx), min(dc.LITE_N, len(idx)), replace=False)]
    res["lite_n"] = int(len(sel))
    cache = {}
    for name, P in V.items():
        t1 = time.perf_counter()
        res[name] = {"lite": dc.lite_eval(P, G, sel, kind(name), cache), "win": dc.horizon_eval(P, G, M, windows),
                     "nan_frac": float(1 - np.isfinite(P).all(-1)[M].mean())}
        print(f"  {name:12s} acc {res[name]['lite']['acc']:.4f} comp {res[name]['lite']['comp']:.4f} "
              f"nc {res[name]['lite']['nc']:.3f} ({time.perf_counter() - t1:.0f}s)", flush=True)
    res["cost"] = {}
    for lab in D:
        rs = json.loads((out_dir / lab / "run_summary.json").read_text())
        res["cost"][lab] = {k: rs.get(k) for k in ("wall_s", "s_per_frame", "peak_alloc_GB")}
    (out_dir / "route_metrics.json").write_text(json.dumps(res, indent=1))
    if not keep_points:
        for r in raws.values():
            (r / "points.npz").unlink(missing_ok=True)
    return res


def main_run(args):
    proto = dc.load_proto(args.bench)
    seqs = list(proto["sequences"])
    if args.list_tasks:
        for i, s in enumerate(seqs):
            print(i, "multi", s)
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
    out = Path(args.bench) / "runs" / "multi" / f"{scene}_{sq}" / f"seed{seed}"
    if (out / "route_metrics.json").exists():
        print(f"[skip] {out} has route_metrics.json")
        return
    dc._install_stop_after_points()
    raws = {}
    for name in proto["run_variants"]:
        base, overrides, lab = VDEF[name]
        a = argparse.Namespace(variant=base, scene=scene, seq=sq, n_frames=proto["n_frames"], stride=proto["stride"],
                               budget=proto["total_budget"], camera_budget=proto.get("camera_budget"),
                               overrides=dict(overrides), check=False, save_points=True, keep_outputs=False,
                               smoke=False, ckpt=args.ckpt, data_root=str(data_root))
        raws[lab] = dc.run_points(a, base, seed, out / lab, proto)
    hw = proto["horizon_windows"]
    print(f"[score] {seq}", flush=True)
    score_all(raws, out, tuple(zip(hw[:-1], hw[1:])), args.keep_points)
    print(f"[done] {seq}", flush=True)


def main_summary(benches, out_csv):
    per = []
    for b in benches:
        proto = dc.load_proto(b)
        hw = proto["horizon_windows"]
        early, late = f"{hw[0]}_{hw[1]}", f"{hw[-2]}_{hw[-1]}"
        for d, _, files in os.walk(Path(b) / "runs" / "multi"):
            if "route_metrics.json" in files:
                per.append((proto["id"], json.loads((Path(d) / "route_metrics.json").read_text()), early, late))
    groups = {"ALL": per}
    for p in per:
        groups.setdefault(p[0], []).append(p)
    metrics = [("lite", "acc"), ("lite", "acc_med"), ("lite", "comp"), ("lite", "nc"),
               ("win", "res_all_EARLY"), ("win", "res_all_LATE"), ("win", "res_own_EARLY"), ("win", "res_own_LATE")]
    rows = []
    for g, items in groups.items():
        outs = [k for k in items[0][1] if isinstance(items[0][1][k], dict) and "lite" in items[0][1][k]]
        for ref in ("O_head", "O_proj"):
            for var in outs:
                if var == ref:
                    continue
                for sec, m in metrics:
                    rat = []
                    for _, r, early, late in items:
                        key = m.replace("LATE", late).replace("EARLY", early)
                        x, y = r.get(var, {}).get(sec, {}).get(key), r[ref][sec].get(key)
                        if x and y:
                            rat.append(x / y if m != "nc" else y / x)     # < 1 = variant better (nc: higher better)
                    if rat:
                        lo, hi = dc.boot_ci(rat)
                        bb = np.median(np.asarray(rat)[np.random.default_rng(0).integers(0, len(rat), (5000, len(rat)))], 1)
                        rows.append({"group": g, "ref": ref, "variant": var, "metric": f"{sec}.{m}", "n": len(rat),
                                     "median_ratio": round(float(np.median(rat)), 4), "ci_lo": round(lo, 4),
                                     "ci_hi": round(hi, 4), "ci983_hi": round(float(np.quantile(bb, 1 - 0.05 / 3 / 2)), 4),
                                     "n_better": int(sum(x < 1 for x in rat))})
        for lab in ("O", "R", "P", "W"):
            c = [r["cost"][lab] for _, r, _, _ in items if lab in r.get("cost", {})]
            if c:
                rows.append({"group": g, "ref": "cost", "variant": lab, "metric": "peak_GB / s_per_frame (median)",
                             "n": len(c), "median_ratio": round(float(np.median([x["peak_alloc_GB"] for x in c])), 3),
                             "ci_lo": round(float(np.median([x["s_per_frame"] for x in c])), 4), "ci_hi": "", "ci983_hi": "",
                             "n_better": ""})
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["group"] == "ALL" and r["ref"] in ("O_head", "cost") and r["metric"] in (
                "lite.acc", "lite.comp", "win.res_all_EARLY", "win.res_all_LATE", "peak_GB / s_per_frame (median)"):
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
        main_summary(args.summary, args.out or str(Path(args.summary[0]) / "route_summary.csv"))
    else:
        main_run(args)


if __name__ == "__main__":
    main()
