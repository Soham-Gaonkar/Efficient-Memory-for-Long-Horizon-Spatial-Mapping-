"""
Gauge-error decomposition (CPU): which part of each frame's placement is wrong - scale, rotation or translation?

Input: points.npz saved by run_ablation.py --save_points (B07 keeps official seed0 only). Same arrays and Umeyama as
research/gate_score.py. Per run and source (head = point head, proj = depth + camera):
  global      one Sim3 (s, R, t) for all frames                                  (= gate_score "global")
  perframe    one Sim3 per frame (s_i, R_i, t_i)                                  (= gate_score "perframe")
  Both written about the frame's predicted centroid c:  x -> s R (x - c) + m,  m = image of c.
  fix_scale / fix_rot / fix_trans: global (s, R, m) with ONE component replaced by the per-frame one (s_i / R_i /
  m_i), so the three components are separable (no re-fit of the others).
Metric: median per-pixel residual |aligned pred - GT| (= gate_score pix_med), pooled over frames.
Recovered fraction of the gauge gap per component: (global - fix_X) / (global - perframe).
Also per-frame magnitudes: |log(s_i / s)|, angle(R_i R^T) in degrees, centroid offset |T_i(c) - T(c)| / scene radius.

  python research/gauge_decomp.py ../outputs/benchmarks/B07_gate_context/runs/official/*/seed0/points.npz \
      --out ../outputs/experiments/gauge_decomp_<tag>
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gate_score import FIT, apply, umeyama  # noqa: E402

MODES = ("global", "fix_scale", "fix_rot", "fix_trans", "perframe")


def rot_deg(A, B):
    c = (np.trace(A @ B.T) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1, 1))))


def decompose(P, G, ok):
    frames = [i for i in range(len(P)) if ok[i].sum() >= 100]
    rng = np.random.default_rng(0)
    idx = np.argwhere(ok)
    sub = idx[rng.choice(len(idx), min(FIT, len(idx)), replace=False)]
    s, R, t = umeyama(P[tuple(sub.T)], G[tuple(sub.T)])
    gt_all = G[ok]
    radius = float(np.median(np.linalg.norm(gt_all - gt_all.mean(0), axis=1)))
    res = {m: [] for m in MODES}
    mag = {"log_scale": [], "rot_deg": [], "centroid_off": []}
    for i in frames:
        p, g = P[i][ok[i]], G[i][ok[i]]
        si, Ri, ti = umeyama(p, g)
        c = p.mean(0)
        mg, mi = apply(s, R, t, c[None])[0], apply(si, Ri, ti, c[None])[0]
        tf = {"global": (s, R, mg), "fix_scale": (si, R, mg), "fix_rot": (s, Ri, mg), "fix_trans": (s, R, mi),
              "perframe": (si, Ri, mi)}
        for m, (a, b, mm) in tf.items():
            res[m].append(np.linalg.norm(a * (p - c) @ b.T + mm - g, axis=1))
        mag["log_scale"].append(abs(np.log(si / s)))
        mag["rot_deg"].append(rot_deg(Ri, R))
        mag["centroid_off"].append(float(np.linalg.norm(apply(si, Ri, ti, c[None]) - apply(s, R, t, c[None]))) / radius)
    out = {f"pix_med_{m}": float(np.median(np.concatenate(v))) for m, v in res.items()}
    gap = out["pix_med_global"] - out["pix_med_perframe"]
    for m in ("fix_scale", "fix_rot", "fix_trans"):
        out[f"recovered_{m}"] = float((out["pix_med_global"] - out[f"pix_med_{m}"]) / gap) if gap > 0 else None
    out["gap_ratio"] = out["pix_med_global"] / out["pix_med_perframe"]
    for k, v in mag.items():
        out[f"{k}_median"] = float(np.median(v))
        out[f"{k}_p90"] = float(np.percentile(v, 90))
    out["n_frames"] = len(frames)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("npz", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=False)
    rows = []
    for f in a.npz:
        z = np.load(f)
        G, M = z["gt"].astype(np.float64), z["mask"] > 0
        seq = os.path.normpath(f).split(os.sep)[-3]
        for src, name in (("pts", "head"), ("pts_proj", "proj")):
            if src not in z.files or z[src].size == 0:
                continue
            P = z[src].astype(np.float64)
            ok = M & np.isfinite(P).all(-1) & np.isfinite(G).all(-1)
            r = {"seq": seq, "source": name, **decompose(P, G, ok)}
            rows.append(r)
            fm = lambda x: "  n/a" if x is None else f"{x:5.2f}"  # n/a: global <= perframe (no gauge gap)
            print(f"{seq:20s} {name}: gap x{r['gap_ratio']:.2f} | recovered scale {fm(r['recovered_fix_scale'])} "
                  f"rot {fm(r['recovered_fix_rot'])} trans {fm(r['recovered_fix_trans'])} | "
                  f"|log s| {r['log_scale_median']:.3f} rot {r['rot_deg_median']:.2f} deg", flush=True)
    with open(os.path.join(a.out, "gauge_decomp.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    summ = {}
    for name in ("head", "proj"):
        rr = [r for r in rows if r["source"] == name]
        if rr:
            summ[name] = {k: float(np.median([r[k] for r in rr if r[k] is not None]))
                          for k in rr[0] if k not in ("seq", "source")}
            summ[name]["n_seqs"] = len(rr)
    with open(os.path.join(a.out, "summary.json"), "w") as fh:
        json.dump({"inputs": a.npz, "median_over_seqs": summ}, fh, indent=1)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
