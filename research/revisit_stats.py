"""Trajectory / revisit statistics of our long test sequences from GT poses + OVGGT scores (light CPU, local).
Revisit: frame t (index in the evaluated stream) is a revisit if some earlier frame s <= t - GAP has camera centre
within R_POS m and viewing axis within R_ANG deg of frame t, AND the camera left in between (some frame in (s, t) is
> L_POS m or > L_ANG deg away from frame t)."""
import glob
import json
import os
import sys

import numpy as np

D = "Z:/sohamg/datasets"
B = "Z:/sohamg/3d_project/outputs/benchmarks"
R_POS, R_ANG, L_POS, L_ANG = 0.3, 30.0, 0.5, 45.0


def poses_7s(seq, n=500, stride=2):
    fs = sorted(glob.glob(f"{D}/7scenes/{seq}/frame-*.pose.txt"))[: n * stride: stride]
    return np.stack([np.loadtxt(f) for f in fs])


def poses_nrgbd(scene, n=1000):
    P = np.loadtxt(f"{D}/nrgbd/{scene}/poses.txt").reshape(-1, 4, 4)[:n]
    return P


def stats(P, gap):
    ok = np.isfinite(P).all((1, 2))
    c, z = P[:, :3, 3], P[:, :3, 2]
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    n = len(P)
    rev = np.zeros(n, bool)
    for t in range(gap, n):
        if not ok[t]:
            continue
        d = np.linalg.norm(c[:t] - c[t], axis=1)
        a = np.degrees(np.arccos(np.clip(z[:t] @ z[t], -1, 1)))
        away = (d > L_POS) | (a > L_ANG)
        cand = np.where((d[: t - gap + 1] < R_POS) & (a[: t - gap + 1] < R_ANG) & ok[: t - gap + 1])[0]
        for s in cand[::-1]:
            if away[s + 1: t].any():
                rev[t] = True
                break
    path = float(np.nansum(np.linalg.norm(np.diff(c[ok], axis=0), axis=1)))
    ext = np.ptp(c[ok], axis=0)
    first = int(np.argmax(rev)) if rev.any() else None
    return {"n": n, "path_m": round(path, 1), "extent_m": [round(float(e), 1) for e in ext],
            "revisit_frac": round(float(rev[gap:].mean()), 3), "first_revisit": first,
            "late_revisit_frac": round(float(rev[int(0.7 * n):].mean()), 3)}


def mean_metrics(bench, variant="official"):
    out = {}
    for d in glob.glob(f"{B}/{bench}/runs/{variant}/*/seed*/metrics.json"):
        seq = d.replace("\\", "/").split("/")[-3]
        m = json.load(open(d))
        out.setdefault(seq, []).append([m.get("acc"), m.get("comp"), m.get("nc")])
    return {s: np.mean(np.array(v, float), 0) for s, v in out.items()}


res = {}
proto = json.load(open(f"{B}/B08_horizon500/protocol.json"))
m8 = mean_metrics("B08_horizon500")
for seq in proto["sequences"]:
    r = stats(poses_7s(seq), gap=50)                       # 50 sampled frames = 100 raw = ~3.3 s at 30 fps
    k = seq.replace("/", "_")
    r["ovggt_acc_comp_nc"] = [round(float(x), 4) for x in m8.get(k, [np.nan] * 3)]
    res["7s/" + seq] = r
m10 = mean_metrics("B10_nrgbd1000")
for sc in ["breakfast_room", "complete_kitchen", "green_room", "grey_white_room", "kitchen", "staircase", "whiteroom"]:
    r = stats(poses_nrgbd(sc), gap=100)
    k = [s for s in m10 if s == "nrgbd_" + sc]
    r["ovggt_acc_comp_nc"] = [round(float(x), 4) for x in m10[k[0]]] if k else None
    res["nrgbd/" + sc] = r
for k, v in res.items():
    print(f"{k:28s} n {v['n']:4d} path {v['path_m']:5.1f} m extent {v['extent_m']} revisit {v['revisit_frac']:.2f}"
          f" late {v['late_revisit_frac']:.2f} first {v['first_revisit']}  OVGGT acc/comp/nc {v['ovggt_acc_comp_nc']}")
json.dump(res, open(sys.argv[1], "w"), indent=1)


# ---- per-frame error on revisit vs non-revisit frames (frames >= T0 only, to control for time)
def rev_mask(P, gap):
    ok = np.isfinite(P).all((1, 2))
    c, z = P[:, :3, 3], P[:, :3, 2] / np.linalg.norm(P[:, :3, 2], axis=1, keepdims=True)
    rev = np.zeros(len(P), bool)
    for t in range(gap, len(P)):
        d = np.linalg.norm(c[:t] - c[t], axis=1)
        a = np.degrees(np.arccos(np.clip(z[:t] @ z[t], -1, 1)))
        away = (d > L_POS) | (a > L_ANG)
        for s in np.where((d[: t - gap + 1] < R_POS) & (a[: t - gap + 1] < R_ANG) & ok[: t - gap + 1])[0][::-1]:
            if away[s + 1: t].any():
                rev[t] = True
                break
    return rev


def frame_err(bench, seq_key, var="official", key="head_res_all"):
    fs = sorted(glob.glob(f"{B}/{bench}/runs/{var}/{seq_key}/seed*/horizon_frames.npz"))
    return np.mean([np.load(f)[key] for f in fs], 0) if fs else None


print("\nper-frame head_res_all, frames >= T0: revisit / non-revisit (200K), and 1.25M/200K on each class")
rows = []
for seq in proto["sequences"]:
    k = seq.replace("/", "_")
    rv = rev_mask(poses_7s(seq), 50)
    e2, e12 = frame_err("B08_horizon500", k), frame_err("B08_horizon500_1250k", k)
    m = np.arange(500) >= 200
    if e2 is None or (rv & m).sum() < 20 or (~rv & m).sum() < 20:
        continue
    r = e2[rv & m].mean() / e2[~rv & m].mean()
    c = None if e12 is None else ((e12[rv & m].mean() / e2[rv & m].mean()), (e12[~rv & m].mean() / e2[~rv & m].mean()))
    rows.append((seq, int((rv & m).sum()), r, c))
    print(f"{seq:20s} n_rev {int((rv & m).sum()):3d}  rev/nonrev {r:.2f}  1.25M/200K rev {c[0]:.2f} nonrev {c[1]:.2f}" if c else seq)
r = np.array([x[2] for x in rows])
cr = np.array([x[3] for x in rows if x[3]])
print(f"n seqs {len(rows)}: median rev/nonrev {np.median(r):.2f} (rev worse in {int((r > 1).sum())}); "
      f"1.25M/200K median rev {np.median(cr[:, 0]):.2f} nonrev {np.median(cr[:, 1]):.2f}; "
      f"1.25M helps rev more in {int((cr[:, 0] < cr[:, 1]).sum())}/{len(cr)}")
