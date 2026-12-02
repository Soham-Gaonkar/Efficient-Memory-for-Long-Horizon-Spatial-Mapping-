"""
Horizon scorer (CPU): does the placement (gauge) error grow with sequence length, and does memory size change it?

Per finished run (seed<k>/ with metrics.json, points.npz + poses.npz from run_ablation.py --save_points; arrays =
what launch.py scores, after its crop), for sources head (point head) and proj (depth + camera):
  fits   all    one trimmed Umeyama Sim3 on all frames (3 refits on the 80% lowest residuals; no ICP)
         first  the same on frames < --k0 only, applied to every frame (causal view; includes early-fit misfit)
         own    one Sim3 per frame (oracle gauge; plain L2 Umeyama, so res_own can exceed res_all)
  per frame: median pixel residual under all / first / own / fixpos (global s, R about the frame centroid, own
         centroid image); excess = res_all - res_own; gauge components vs the all fit: |log s_i/s|, rotation
         offset (deg), off = centroid offset / scene radius (placement only, no shape term).
  per window (frame index [0,200) [200,350) [350,500)): median over frames. Other windows: --windows (e.g. B10 1000 frames).
Camera head: camera-centre RMSE per window after a trajectory Sim3 on all frames / on frames < k0.
Writes <run>/horizon_metrics.json and <run>/horizon_frames.npz (per-frame arrays, a few kB).
Summary: per-seq log ratios vs the reference (seed mean per seq) for early, late and the INTERACTION
(late ratio / early ratio: memory effect that appears only with horizon; removes level effects such as the
point head's known full-cache degradation), median with bootstrap CIs over seqs and over whole scenes; seed CV.
Variant label = run variant + protocol "label_suffix" (e.g. official_1250k).

  python research/horizon_score.py ../outputs/benchmarks/B08_horizon500/runs [--delete_points]
  python research/horizon_score.py --summary ../outputs/benchmarks/B08_horizon500       ../outputs/benchmarks/B08_horizon500_1250k ../outputs/benchmarks/B08_horizon500_cam1m       --causal_ref ../outputs/benchmarks/B07_gate_context
--delete_points removes points.npz after its metrics are written (home quota: ~0.9 GB per 500-frame run).
"""
import argparse
import csv
import json
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from gate_score import FIT, apply, umeyama  # noqa: E402

WINDOWS = ((0, 200), (200, 350), (350, 500))
MIN_PIX = 100
TRIM_ITERS, TRIM_KEEP = 3, 0.8
FRAME_KEYS = ("res_all", "res_first", "res_own", "res_fixpos", "excess", "log_s", "rot_deg", "off")


def rot_deg(A, B):
    return float(np.degrees(np.arccos(np.clip((np.trace(A @ B.T) - 1) / 2, -1, 1))))


def fit(P, G, ok, frames, rng):
    """Trimmed Umeyama Sim3 on a FIT-pixel subsample of `frames`: TRIM_ITERS refits on the TRIM_KEEP lowest
    residuals, so a few misplaced frames do not drag the reference gauge of all others."""
    m = np.zeros_like(ok)
    m[frames] = ok[frames]
    idx = np.argwhere(m)
    sub = idx[rng.choice(len(idx), min(FIT, len(idx)), replace=False)]
    p, g = P[tuple(sub.T)].astype(np.float64), G[tuple(sub.T)].astype(np.float64)
    keep = np.ones(len(p), bool)
    for _ in range(TRIM_ITERS + 1):
        s, R, t = umeyama(p[keep], g[keep])
        r = np.linalg.norm(apply(s, R, t, p) - g, axis=1)
        keep = r <= np.quantile(r, TRIM_KEEP)
    return (s, R, t), g


def frame_table(P, G, ok, k0):
    """P, G float32 [S, h, w, 3], ok bool [S, h, w] -> dict of per-frame arrays (frames with >= MIN_PIX valid)."""
    frames = np.array([i for i in range(len(P)) if ok[i].sum() >= MIN_PIX])
    rng = np.random.default_rng(0)
    (s, R, t), gsub = fit(P, G, ok, frames, rng)
    (s0, R0, t0), _ = fit(P, G, ok, frames[frames < k0], rng)
    radius = float(np.median(np.linalg.norm(gsub - gsub.mean(0), axis=1)))
    out = {k: [] for k in FRAME_KEYS}
    for i in frames:
        p, g = P[i][ok[i]].astype(np.float64), G[i][ok[i]].astype(np.float64)
        si, Ri, ti = umeyama(p, g)
        c = p.mean(0)
        m, mi = apply(s, R, t, c[None])[0], apply(si, Ri, ti, c[None])[0]
        med = lambda q: float(np.median(np.linalg.norm(q - g, axis=1)))  # noqa: E731
        out["res_all"].append(med(apply(s, R, t, p)))
        out["res_first"].append(med(apply(s0, R0, t0, p)))
        out["res_own"].append(med(apply(si, Ri, ti, p)))
        out["res_fixpos"].append(med(s * (p - c) @ R.T + mi))
        out["excess"].append(out["res_all"][-1] - out["res_own"][-1])
        out["log_s"].append(abs(float(np.log(si / s))))
        out["rot_deg"].append(rot_deg(Ri, R))
        out["off"].append(float(np.linalg.norm(mi - m)) / radius)
    out = {k: np.array(v) for k, v in out.items()}
    out["frame"] = frames
    out["radius"] = radius
    return out


def window_stats(ft, a, b):
    sel = (ft["frame"] >= a) & (ft["frame"] < b)
    if sel.sum() < 10:
        return None
    w = {k: float(np.median(ft[k][sel])) for k in FRAME_KEYS}
    w["gap"] = float(np.median(ft["res_all"][sel] / ft["res_own"][sel]))
    den = w["res_all"] - w["res_own"]
    w["rec_pos"] = float((w["res_all"] - w["res_fixpos"]) / den) if den > 0 else None
    w["n_frames"] = int(sel.sum())
    return w


def camera_stats(poses, k0):
    from pose_drift import pred_cam2world, umeyama as um
    z = np.load(poses)
    Cp = pred_cam2world(z["pred_pose_enc"].astype(np.float64))[:, :3, 3]
    Cg = z["gt_cam2world"].astype(np.float64)[:, :3, 3]
    out = {}
    for name, sel in (("all", slice(None)), ("first", slice(0, k0))):
        s, R, t = um(Cp[sel], Cg[sel])
        e = np.linalg.norm(Cp @ (s * R).T + t - Cg, axis=1)
        for a, b in WINDOWS:
            if len(e[a:b]) >= 10:
                out[f"cam_{name}_rmse_{a}_{b}"] = float(np.sqrt(np.mean(e[a:b] ** 2)))
    return out, len(Cp)


def score_run(run, k0):
    z = np.load(os.path.join(run, "points.npz"))
    G, M = z["gt"], z["mask"] > 0
    res, frames = {"k0": k0}, {}
    for src, name in (("pts", "head"), ("pts_proj", "proj")):
        if src not in z.files or z[src].size == 0:
            continue
        P = z[src]
        ok = M & np.isfinite(P).all(-1) & np.isfinite(G).all(-1)
        ft = frame_table(P, G, ok, k0)
        res[f"{name}_radius"] = ft.pop("radius")
        for a, b in WINDOWS:
            w = window_stats(ft, a, b)
            if w is not None:
                res.update({f"{name}_{k}_{a}_{b}": v for k, v in w.items()})
        frames.update({f"{name}_{k}": v for k, v in ft.items()})
    cam, n = camera_stats(os.path.join(run, "poses.npz"), k0)
    res.update(cam)
    res["n_frames"] = n
    np.savez_compressed(os.path.join(run, "horizon_frames.npz"), **frames)
    with open(os.path.join(run, "horizon_metrics.json"), "w") as fh:
        json.dump(res, fh, indent=1)
    return res


SEED_DIR = re.compile(r"seed\d+$")


def run_dirs(root):
    """Finished runs only: directories named seed<k> (not seed<k>.incomplete_*) that hold metrics.json."""
    return sorted(d for d, _, files in os.walk(root) if SEED_DIR.match(os.path.basename(d)) and "metrics.json" in files)


def label(bench):
    p = json.load(open(os.path.join(bench, "protocol.json")))
    return p.get("label_suffix", "")


def load(benches):
    """{variant label: {seq: {metric: seed mean}}}, plus {label: {seq: [per-seed dicts]}} for the seed spread."""
    rows = {}
    for bench in benches:
        suf = label(bench)
        for run in run_dirs(os.path.join(bench, "runs")):
            f = os.path.join(run, "horizon_metrics.json")
            if os.path.exists(f):
                parts = os.path.normpath(run).split(os.sep)
                rows.setdefault(parts[-3] + suf, {}).setdefault(parts[-2], []).append(json.load(open(f)))
    mean = {v: {s: {k: float(np.mean([r[k] for r in rs if r.get(k) is not None]))
                    for k in rs[0] if any(r.get(k) is not None for r in rs)}
                for s, rs in d.items()} for v, d in rows.items()}
    return mean, rows


def boot_ratio(x, scenes, rng, n=5000):
    """Median of per-seq log ratios x -> (ratio, 95% CI over seqs, 95% CI resampling whole scenes)."""
    x, scenes = np.asarray(x), np.asarray(scenes)
    b_seq = [np.median(rng.choice(x, len(x))) for _ in range(n)]
    us = np.unique(scenes)
    b_sc = []
    for _ in range(n):
        pick = rng.choice(us, len(us))
        b_sc.append(np.median(np.concatenate([x[scenes == u] for u in pick])))
    e = lambda q: float(np.exp(q))  # noqa: E731
    return (e(np.median(x)), e(np.percentile(b_seq, 2.5)), e(np.percentile(b_seq, 97.5)),
            e(np.percentile(b_sc, 2.5)), e(np.percentile(b_sc, 97.5)))


def summarize(benches, ref):
    data, raw = load(benches)
    if ref not in data:
        sys.exit(f"reference {ref} has no horizon_metrics.json")
    rng = np.random.default_rng(0)
    early, late = f"{WINDOWS[0][0]}_{WINDOWS[0][1]}", f"{WINDOWS[-1][0]}_{WINDOWS[-1][1]}"
    keys = ("head_off", "proj_off", "head_excess", "proj_excess", "head_res_all", "head_res_first", "cam_all_rmse")
    rows = []

    def emit(tag, per_seq):
        seqs = sorted(s for s, x in per_seq.items() if np.isfinite(x))
        if len(seqs) < 3:
            return
        x = [per_seq[s] for s in seqs]
        r, lo, hi, slo, shi = boot_ratio(x, [s.split("_")[0] for s in seqs], rng)
        n_up = int(sum(v > 0 for v in x))
        rows.append({"comparison": tag, "n": len(seqs), "median_ratio": r, "ci_seq_lo": lo, "ci_seq_hi": hi,
                     "ci_scene_lo": slo, "ci_scene_hi": shi, "n_higher": n_up})
        print(f"  {tag:52s} n={len(seqs):2d} ratio {r:.3f} [{lo:.3f}, {hi:.3f}] scene-boot [{slo:.3f}, {shi:.3f}]"
              f"  higher {n_up}/{len(seqs)}")

    def lr(a, b):
        return float(np.log(a / b)) if a > 0 and b > 0 else np.nan

    print("\n== seed spread (official variants): median over seqs of seed CV, per key in the late window")
    for v in sorted(raw):
        for key in ("head_off", "proj_off", "cam_all_rmse"):
            cv = [np.std([r[f"{key}_{late}"] for r in rs]) / np.mean([r[f"{key}_{late}"] for r in rs])
                  for rs in raw[v].values() if len(rs) > 1 and all(f"{key}_{late}" in r for r in rs)]
            if cv:
                print(f"  {v:20s} {key:14s} seed CV median {np.median(cv):.3f} (n seqs {len(cv)})")
    print(f"\n== Q1 growth within variant: late {late} / early {early} (positive keys only)")
    for v in sorted(data):
        for key in ("head_off", "proj_off", "head_res_first", "cam_all_rmse"):
            emit(f"{v}: {key} late/early", {s: lr(d.get(f"{key}_{late}", np.nan), d.get(f"{key}_{early}", np.nan))
                                            for s, d in data[v].items()})
    print(f"\n== Q2 memory, paired vs {ref}: early, late, and INTERACTION (late ratio / early ratio) = primary")
    for v in sorted(data):
        if v == ref:
            continue
        for key in keys:
            A, B = data[v], data[ref]
            com = [s for s in A if s in B]
            g = lambda s, w: lr(A[s].get(f"{key}_{w}", np.nan), B[s].get(f"{key}_{w}", np.nan))  # noqa: E731
            if "excess" in key:     # can be <= 0: report median difference instead of ratios
                for w in (early, late):
                    d = [A[s][f"{key}_{w}"] - B[s][f"{key}_{w}"] for s in com if f"{key}_{w}" in A[s] and f"{key}_{w}" in B[s]]
                    if d:
                        print(f"  {v}/{ref}: {key}_{w} median diff {np.median(d):+.4f} m, higher {sum(x > 0 for x in d)}/{len(d)}")
                continue
            emit(f"{v}/{ref}: {key} early", {s: g(s, early) for s in com})
            emit(f"{v}/{ref}: {key} late", {s: g(s, late) for s in com})
            emit(f"{v}/{ref}: {key} INTERACTION", {s: g(s, late) - g(s, early) for s in com})
    if rows:
        path = os.path.join(benches[0], "horizon_summary.csv")
        with open(path, "w", newline="") as fh:
            wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
            wr.writeheader()
            wr.writerows(rows)
        print(f"\nwrote {path}")


def causal_check(bench, ref_bench, k=200):
    """Streaming is causal: frames < k of a long run should equal the k-frame run (same variant, seed, seq)."""
    for run in run_dirs(os.path.join(bench, "runs")):
        rel = os.path.relpath(run, os.path.join(bench, "runs"))
        other = os.path.join(ref_bench, "runs", rel, "poses.npz")
        if os.path.exists(other) and os.path.exists(os.path.join(run, "poses.npz")):
            a, b = np.load(os.path.join(run, "poses.npz"))["pred_pose_enc"], np.load(other)["pred_pose_enc"]
            n = min(k, len(a), len(b))
            print(f"  causal check {rel}: max |pose_enc diff| over first {n} frames = {np.abs(a[:n] - b[:n]).max():.2e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("paths", nargs="+", help="run roots to score, or benchmark dirs with --summary")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--ref", default="official")
    ap.add_argument("--causal_ref", default=None, help="with --summary: 200-frame benchmark to compare frames < 200")
    ap.add_argument("--k0", type=int, default=200)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--delete_points", action="store_true")
    ap.add_argument("--windows", default=None, help="window boundaries, e.g. 0,200,500,800,1000 for 1000-frame runs "
                    "(default 0,200,350,500 = B08); first window = early, last = late in --summary")
    a = ap.parse_args()
    if a.windows:
        global WINDOWS
        b = [int(x) for x in a.windows.split(",")]
        WINDOWS = tuple(zip(b[:-1], b[1:]))
    if a.summary:
        if a.causal_ref:
            causal_check(a.paths[0], a.causal_ref, a.k0)
        return summarize(a.paths, a.ref)
    runs = [r for p in a.paths for r in run_dirs(p) if os.path.exists(os.path.join(r, "points.npz"))]
    for run in runs:
        if os.path.exists(os.path.join(run, "horizon_metrics.json")) and not a.force:
            print(f"skip (scored) {run}")
        else:
            r = score_run(run, a.k0)
            print(run, json.dumps({k: round(v, 4) for k, v in r.items()
                                   if isinstance(v, float) and ("off" in k or "res_all" in k or "cam_all" in k)}),
                  flush=True)
        if a.delete_points:
            os.remove(os.path.join(run, "points.npz"))
            print(f"deleted {run}/points.npz")


if __name__ == "__main__":
    main()
