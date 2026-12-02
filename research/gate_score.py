"""
Gate (d) scorer: does memory improve per-frame SHAPE, or only the gauge (pose / scale)? CPU only.

Per run (points.npz from run_ablation.py --save_points; arrays = what launch.py scores, after its 224 crop):
  sources  head = pts      (point head, as the official eval)
           proj = pts_proj (depth + camera unprojection, as launch.py --use_proj)
  align    global   one Umeyama Sim3 for all frames (as launch.py, but WITHOUT its ICP step)
           perframe one Umeyama Sim3 per frame (oracle gauge: removes each frame's pose and scale)
  metrics  acc / acc_med   NN distance aligned pred -> GT cloud  (= eval/mv_recon/utils.accuracy)
           comp / comp_med NN distance GT -> aligned pred cloud  (= utils.completion)
           pix_med         median per-pixel residual |aligned pred - GT| (pixel correspondence)
  NN queries use a fixed random subsample (QUERY points, seed 0); trees use all valid points.
Writes <run>/gate_metrics.json (skipped if present unless --force), then a paired table per metric vs a
reference variant (seed mean per seq; median diff and median ratio with bootstrap 95% CI, Wilcoxon on log
ratios, n worse) and <bench>/gate_summary.csv.

  python research/gate_score.py ../outputs/benchmarks/B07_gate_context            # score + summarize
  python research/gate_score.py ../outputs/benchmarks/B07_gate_context --summary   # summarize only
"""
import argparse
import csv
import glob
import json
import os
import sys

import numpy as np
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

FIT, QUERY = 400_000, 1_000_000


def umeyama(src, dst):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    s = np.trace(np.diag(D) @ S) / (xs ** 2).sum(1).mean()
    return s, R, mu_d - s * R @ mu_s


def apply(s, R, t, p):
    return s * p @ R.T + t


def nn_metrics(pred, gt, gt_tree, rng):
    q = pred if len(pred) <= QUERY else pred[rng.choice(len(pred), QUERY, replace=False)]
    da = gt_tree.query(q, workers=-1)[0]
    g = gt if len(gt) <= QUERY else gt[rng.choice(len(gt), QUERY, replace=False)]
    dc = cKDTree(pred).query(g, workers=-1)[0]
    return {"acc": float(da.mean()), "acc_med": float(np.median(da)),
            "comp": float(dc.mean()), "comp_med": float(np.median(dc))}


def score_run(npz):
    z = np.load(npz)
    G, M = z["gt"].astype(np.float64), z["mask"] > 0
    out = {}
    gt_all = G[M & np.isfinite(G).all(-1)]
    gt_tree = cKDTree(gt_all)
    for src in ("pts", "pts_proj"):
        if src not in z.files or z[src].size == 0:
            continue
        P = z[src].astype(np.float64)
        ok = M & np.isfinite(P).all(-1) & np.isfinite(G).all(-1)
        frames = [i for i in range(len(P)) if ok[i].sum() >= 100]
        rng = np.random.default_rng(0)
        idx = np.argwhere(ok)
        sub = idx[rng.choice(len(idx), min(FIT, len(idx)), replace=False)]
        s, R, t = umeyama(P[tuple(sub.T)], G[tuple(sub.T)])
        glob_p, loc_p, glob_r, loc_r, scales = [], [], [], [], []
        for i in frames:
            p, g = P[i][ok[i]], G[i][ok[i]]
            pg = apply(s, R, t, p)
            si, Ri, ti = umeyama(p, g)
            pl = apply(si, Ri, ti, p)
            glob_p.append(pg)
            loc_p.append(pl)
            glob_r.append(np.linalg.norm(pg - g, axis=1))
            loc_r.append(np.linalg.norm(pl - g, axis=1))
            scales.append(si / s)
        name = "head" if src == "pts" else "proj"
        for mode, pts, res in (("global", glob_p, glob_r), ("perframe", loc_p, loc_r)):
            m = nn_metrics(np.concatenate(pts), gt_all, gt_tree, np.random.default_rng(0))
            m["pix_med"] = float(np.median(np.concatenate(res)))
            out[f"{name}_{mode}"] = m
        sc = np.array(scales)
        out[f"{name}_gauge"] = {"n_frames": len(frames), "rel_scale_std": float(sc.std()),
                                "rel_scale_min": float(sc.min()), "rel_scale_max": float(sc.max())}
    return out


def flat(gm):
    return {f"{k}.{m}": v for k, d in gm.items() for m, v in d.items() if isinstance(v, (int, float))}


def runs_root(bench):
    """<bench>/runs for a benchmark; the directory itself for a smoke dir (<variant>/<seq>/seed<k>)."""
    r = os.path.join(bench, "runs")
    return r if os.path.isdir(r) else bench


def load(bench):
    rows = {}
    for f in glob.glob(os.path.join(runs_root(bench), "*", "*", "seed*", "gate_metrics.json")):
        parts = os.path.normpath(f).split(os.sep)
        var, seq = parts[-4], parts[-3]
        rows.setdefault(var, {}).setdefault(seq, []).append(flat(json.load(open(f))))
    return {v: {s: {k: float(np.mean([r[k] for r in rs])) for k in rs[0]} for s, rs in d.items()}
            for v, d in rows.items()}


def paired(A, B, key, rng):
    seqs = sorted(s for s in A if s in B and key in A[s] and key in B[s])
    if len(seqs) < 2:
        return None
    a, b = np.array([A[s][key] for s in seqs]), np.array([B[s][key] for s in seqs])
    d, lr = a - b, np.log(a / b)
    bs = [np.median(rng.choice(d, len(d))) for _ in range(5000)]
    br = [np.exp(np.median(rng.choice(lr, len(lr)))) for _ in range(5000)]
    p = float(wilcoxon(lr).pvalue) if np.any(lr != 0) else 1.0
    return {"n": len(seqs), "mean_a": float(a.mean()), "mean_b": float(b.mean()), "median_diff": float(np.median(d)),
            "ci_lo": float(np.percentile(bs, 2.5)), "ci_hi": float(np.percentile(bs, 97.5)),
            "median_ratio": float(np.exp(np.median(lr))), "ratio_ci_lo": float(np.percentile(br, 2.5)),
            "ratio_ci_hi": float(np.percentile(br, 97.5)), "n_worse": int((d > 0).sum()), "p": p}


def summarize(bench, ref, keys):
    data = load(bench)
    if ref not in data:
        sys.exit(f"reference {ref} has no gate_metrics.json in {bench}")
    rng = np.random.default_rng(0)
    rows = []
    for key in keys:
        print(f"\n== {key}  (lower is better; paired vs {ref}, seed mean per seq)")
        for v in sorted(data):
            if v == ref:
                continue
            r = paired(data[v], data[ref], key, rng)
            if r is None:
                continue
            rows.append({"metric": key, "variant": v, "ref": ref, **r})
            print(f"  {v:14s} n={r['n']:2d} mean {r['mean_a']:.4f} vs {r['mean_b']:.4f}  ratio {r['median_ratio']:.3f} "
                  f"[{r['ratio_ci_lo']:.3f}, {r['ratio_ci_hi']:.3f}]  diff {r['median_diff']:+.4f} "
                  f"[{r['ci_lo']:+.4f}, {r['ci_hi']:+.4f}]  worse {r['n_worse']}/{r['n']}  p={r['p']:.2g}")
    if rows:
        path = os.path.join(bench, "gate_summary.csv")
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bench")
    ap.add_argument("--summary", action="store_true", help="only aggregate existing gate_metrics.json")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--ref", default="official")
    ap.add_argument("--keys", nargs="+", default=["head_perframe.acc", "proj_perframe.acc", "head_global.acc",
                                                  "proj_global.acc", "head_perframe.pix_med", "proj_perframe.pix_med"])
    a = ap.parse_args()
    if not a.summary:
        for npz in sorted(glob.glob(os.path.join(runs_root(a.bench), "*", "*", "seed*", "points.npz"))):
            out = os.path.join(os.path.dirname(npz), "gate_metrics.json")
            if os.path.exists(out) and not a.force:
                continue
            gm = score_run(npz)
            with open(out, "w") as fh:
                json.dump(gm, fh, indent=1)
            print(npz, {k: round(v["acc"], 4) for k, v in gm.items() if "acc" in v}, flush=True)
    summarize(a.bench, a.ref, a.keys)


if __name__ == "__main__":
    main()
