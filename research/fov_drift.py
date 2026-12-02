"""
FoV-drift tests T1-T3 (docs/long_horizon_analysis.md s4.5). CPU only, reads existing outputs, no model.
fov from poses.npz pred_pose_enc[:, 7:9] = (fov_h, fov_w) in radians (VGGT pose encoding); reported in degrees.

T1  Is the drift caused by camera-head cache eviction?  B08 7-Scenes 500 fr: official (camera_budget 384) vs
    official_cam1m (camera cache unbounded) vs official_1250k, same 16 seqs, same windows.
T3  Budget effect on identical scenes and windows: B10 NRGBD 1000 fr official 200K vs 1.25M, only scenes present in
    both, windows [0,100) / [900,1000) and [0,200) / [800,1000).
T2  Does the vertical spread of kept tokens shrink with time, and does it track fov_h?  chess-03 cache trace
    (outputs/experiments/trace_chess_seq-03_s2_n200_74002: ids/frame_*.npz + preds_summary.jsonl of the same run).

Per seq: seed mean of the window means; summary = median over seqs + bootstrap 95% CI of the median + n with drop.
Run from OVGGT/:  python research/fov_drift.py [--out ../outputs/experiments/fov_drift]
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np

N_SPECIAL = 5  # camera + register tokens per frame (covis_cache.py)


def fov_series(run_dir):
    e = np.load(os.path.join(run_dir, "poses.npz"))["pred_pose_enc"]
    return np.degrees(e[:, 7]), np.degrees(e[:, 8])


def seq_runs(bench, variant):
    """{seq: [seed_dir, ...]} with finished runs only (poses.npz present; *.incomplete_* skipped)."""
    out = {}
    for p in sorted(glob.glob(os.path.join(bench, "runs", variant, "*", "seed*", "poses.npz"))):
        d = os.path.dirname(p)
        if "incomplete" in os.path.basename(d):
            continue
        out.setdefault(Path(d).parent.name, []).append(d)
    return out


def window_stats(runs, w_early, w_late):
    """Per seq: seed mean of mean fov_h / fov_w in the early and late windows."""
    res = {}
    for seq, dirs in runs.items():
        v = []
        for d in dirs:
            h, w = fov_series(d)
            if len(h) < w_late[1]:
                continue
            v.append([h[slice(*w_early)].mean(), h[slice(*w_late)].mean(),
                      w[slice(*w_early)].mean(), w[slice(*w_late)].mean()])
        if v:
            v = np.mean(v, 0)
            res[seq] = {"n_seeds": len(dirs), "fov_h_early": v[0], "fov_h_late": v[1],
                        "fov_w_early": v[2], "fov_w_late": v[3],
                        "fov_h_change_pct": 100 * (v[1] / v[0] - 1), "fov_w_change_pct": 100 * (v[3] / v[2] - 1)}
    return res


def boot_ci(x, n=10000, seed=0):
    x = np.asarray(x, float)
    m = np.median(np.random.default_rng(seed).choice(x, (n, len(x))), axis=1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def summarize(res, key="fov_h_change_pct"):
    x = [r[key] for r in res.values()]
    if not x:
        return {}
    return {"n": len(x), "median": float(np.median(x)), "ci95": boot_ci(x), "n_drop_gt_5pct": int(sum(v < -5 for v in x))}


def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def t1(bench_root):
    w = ((0, 100), (400, 500))
    out = {"windows": w}
    for label, bench in [("official_200k_cam384", "B08_horizon500"), ("official_cam1m", "B08_horizon500_cam1m"),
                         ("official_1250k", "B08_horizon500_1250k")]:
        r = window_stats(seq_runs(os.path.join(bench_root, bench), "official"), *w)
        out[label] = {"per_seq": r, "fov_h": summarize(r), "fov_w": summarize(r, "fov_w_change_pct")}
    a, b = out["official_200k_cam384"]["per_seq"], out["official_cam1m"]["per_seq"]
    com = sorted(set(a) & set(b))
    d = [b[s]["fov_h_change_pct"] - a[s]["fov_h_change_pct"] for s in com]
    out["paired_cam1m_minus_official"] = {"n": len(d), "median_pp": float(np.median(d)) if d else None,
                                          "ci95": boot_ci(d) if d else None}
    return out


def t3(bench_root):
    a = seq_runs(os.path.join(bench_root, "B10_nrgbd1000"), "official")
    b = seq_runs(os.path.join(bench_root, "B10_nrgbd1000_1250k"), "official")
    com = sorted(set(a) & set(b))
    out = {"scenes": com}
    for w in [((0, 100), (900, 1000)), ((0, 200), (800, 1000))]:
        ra = window_stats({s: a[s] for s in com}, *w)
        rb = window_stats({s: b[s] for s in com}, *w)
        key = f"{w[0][0]}-{w[0][1]}_vs_{w[1][0]}-{w[1][1]}"
        out[key] = {"200k": {"per_seq": ra, "fov_h": summarize(ra)},
                    "1250k": {"per_seq": rb, "fov_h": summarize(rb)},
                    "per_scene_pct_200k_vs_1250k": {s: [round(ra[s]["fov_h_change_pct"], 1),
                                                        round(rb[s]["fov_h_change_pct"], 1)] for s in com
                                                    if s in ra and s in rb}}
    return out


def t2(trace):
    tr = Path(trace)
    fov = {}
    for line in open(tr / "preds_summary.jsonl"):
        r = json.loads(line)
        fov[r["frame"]] = (np.degrees(r["camera_pose"][7]), np.degrees(r["camera_pose"][8]))
    files = sorted(glob.glob(str(tr / "ids" / "frame_*.npz")))
    z0 = np.load(files[0])
    T, (Hp, Wp) = int(z0["T"]), tuple(int(x) for x in z0["grid"])
    full_row_sd, full_col_sd = np.sqrt((Hp ** 2 - 1) / 12), np.sqrt((Wp ** 2 - 1) / 12)
    rows = []
    for f in files:
        t = int(Path(f).stem.split("_")[1])
        if t < 2:
            continue
        z = np.load(f)
        per_layer = []
        for k in sorted(x for x in z.files if x.startswith("L")):
            g = z[k].ravel()
            fr, tok = g // T, g % T
            m = (fr < t) & (fr > 0) & (tok >= N_SPECIAL)   # past patch tokens, frame 0 excluded (always kept)
            if m.sum() < 10:
                continue
            p = tok[m] - N_SPECIAL
            r, c = p // Wp, p % Wp
            per_layer.append([r.std() / full_row_sd, c.std() / full_col_sd,
                              np.mean((r < 4) | (r >= Hp - 4)), np.mean((c < 4) | (c >= Wp - 4)), m.sum()])
        if not per_layer:
            continue
        v = np.mean(per_layer, 0)
        rows.append({"t": t, "row_sd_rel": v[0], "col_sd_rel": v[1], "frac_top_bottom4": v[2],
                     "frac_left_right4": v[3], "past_patches_per_layer": v[4],
                     "fov_h": fov[t][0], "fov_w": fov[t][1]})
    a = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    half = len(rows) // 2
    border_rows, border_cols = 8 / Hp, 8 / Wp   # uniform expectation of the 4-row / 4-col border fractions
    return {"trace": str(tr), "n_frames": len(rows), "grid": [Hp, Wp],
            "uniform_expectation": {"row_sd_rel": 1.0, "col_sd_rel": 1.0, "frac_top_bottom4": border_rows,
                                    "frac_left_right4": border_cols},
            "early_half_mean": {k: float(a[k][:half].mean()) for k in a if k != "t"},
            "late_half_mean": {k: float(a[k][half:].mean()) for k in a if k != "t"},
            "spearman_vs_t": {k: spearman(a["t"], a[k]) for k in ["row_sd_rel", "col_sd_rel", "frac_top_bottom4", "fov_h"]},
            "spearman_vs_fov_h": {k: spearman(a["fov_h"], a[k]) for k in ["row_sd_rel", "col_sd_rel", "frac_top_bottom4"]},
            "per_frame": [{k: (round(float(v), 4) if k != "t" else int(v)) for k, v in r.items()} for r in rows]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench_root", default="../outputs/benchmarks")
    ap.add_argument("--trace", default="../outputs/experiments/trace_chess_seq-03_s2_n200_74002")
    ap.add_argument("--out", default="../outputs/experiments/fov_drift")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    res = {"T1_camera_cache": t1(a.bench_root), "T3_budget_same_scenes": t3(a.bench_root), "T2_row_coverage": t2(a.trace)}
    with open(os.path.join(a.out, "fov_drift.json"), "w") as f:
        json.dump(res, f, indent=1, default=float)
    r1, r3, r2 = res["T1_camera_cache"], res["T3_budget_same_scenes"], res["T2_row_coverage"]
    print("T1 (7-Scenes 500 fr, fov_h change % fr 0-100 -> 400-500, median [CI], n drop>5%):")
    for k in ["official_200k_cam384", "official_cam1m", "official_1250k"]:
        print(f"  {k:22s} fov_h {r1[k]['fov_h']}  fov_w {r1[k]['fov_w']}")
    print("  paired cam1m - official (pp):", r1["paired_cam1m_minus_official"])
    print("T3 (NRGBD 1000 fr, same scenes):", r3["scenes"])
    for k, v in r3.items():
        if k != "scenes":
            print(f"  {k}: per scene [200K %, 1.25M %] {v['per_scene_pct_200k_vs_1250k']}")
    print("T2 (chess-03 trace):", {k: round(v, 3) for k, v in r2["early_half_mean"].items()}, "->",
          {k: round(v, 3) for k, v in r2["late_half_mean"].items()})
    print("  spearman vs t:", {k: round(v, 2) for k, v in r2["spearman_vs_t"].items()},
          " vs fov_h:", {k: round(v, 2) for k, v in r2["spearman_vs_fov_h"].items()})
    print("wrote", os.path.join(a.out, "fov_drift.json"))


if __name__ == "__main__":
    main()
