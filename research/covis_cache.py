"""
Co-visibility of the memory (CPU, GT-based diagnostic).

Question: does a memory policy keep the past tokens that observe the same surfaces as the current frame?
For each past patch token (frame f, patch p) we compute from GT depth + GT pose whether its surface point is
visible in query frame t (inside the image, in front, passes a depth/occlusion test). Then, per (frame t, layer,
head), for the past tokens a policy keeps:
  precision P = kept co-visible patch tokens / kept patch tokens          (how much of memory is relevant)
  recall    R = kept co-visible patch tokens / all co-visible past patches  (how much relevant memory survives)
Policies: official = exact kept ids from a cache trace (research/run_trace.py -> ids/frame_*.npz, end-of-frame
cache = the set frame t attended to, since eviction runs before global attention); simulated at the SAME count per
(t, layer, head): full (all past), recent (newest tokens), uniform (whole frames on the dyadic time grid),
random (tokens, seeded), oracle (co-visible first). Frame 0 (kept whole by every policy), the current frame and
the 5 special tokens per frame are excluded from P/R.

Geometry: eval convention fx=fy=525, cx=320, cy=240 (eval/mv_recon/data.py SevenScenes); model image 518x392
from 640x480 (load_and_preprocess_images crop mode); patch 14 px, grid 28x37 (+5 special tokens = T 1041).

Usage (from OVGGT/): python research/covis_cache.py --trace ../outputs/experiments/trace_chess_seq-03_s2_n200_74002
"""
import argparse
import glob
import json
import os
from pathlib import Path

import numpy as np
from PIL import Image

FX = FY = 525.0
CX, CY = 320.0, 240.0
W0, H0 = 640, 480
N_SPECIAL = 5


def load_gt(seq_dir, frame_ids):
    D, P = [], []
    for i in frame_ids:
        d = np.asarray(Image.open(os.path.join(seq_dir, f"frame-{i:06d}.depth.png")), dtype=np.float32) / 1000.0
        d[(d <= 0) | (d > 60)] = np.nan          # 0 and 65535 = invalid
        D.append(d)
        P.append(np.loadtxt(os.path.join(seq_dir, f"frame-{i:06d}.pose.txt")))
    return np.stack(D), np.stack(P)              # [S,480,640] metres, [S,4,4] cam2world


def patch_points(D, P, grid):
    """World point per patch (median GT depth over the patch footprint). [S, Hp*Wp, 3], nan where no depth."""
    Hp, Wp = grid
    S = D.shape[0]
    sx, sy = W0 / (Wp * 14), H0 / (Hp * 14)
    out = np.full((S, Hp * Wp, 3), np.nan)
    for r in range(Hp):
        v0, v1 = int(r * 14 * sy), int((r + 1) * 14 * sy)
        for c in range(Wp):
            u0, u1 = int(c * 14 * sx), int((c + 1) * 14 * sx)
            z = np.nanmedian(D[:, v0:v1, u0:u1].reshape(S, -1), axis=1)
            u, v = (u0 + u1) / 2, (v0 + v1) / 2
            Xc = np.stack([(u - CX) / FX * z, (v - CY) / FY * z, z], 1)
            out[:, r * Wp + c] = np.einsum("sij,sj->si", P[:, :3, :3], Xc) + P[:, :3, 3]
    return out


def visible_in(Xw, Pt, Dt, rel_tol=0.1):
    """World points [M,3] -> bool [M]: visible in the frame with cam2world Pt and GT depth Dt."""
    R, t = Pt[:3, :3], Pt[:3, 3]
    Xc = (Xw - t) @ R
    z = Xc[:, 2]
    with np.errstate(invalid="ignore", divide="ignore"):
        u = np.nan_to_num(np.round(Xc[:, 0] / z * FX + CX), nan=-1).astype(np.int64)
        v = np.nan_to_num(np.round(Xc[:, 1] / z * FY + CY), nan=-1).astype(np.int64)
        ok = np.isfinite(z) & (z > 0.1) & (u >= 0) & (u < W0) & (v >= 0) & (v < H0)
    vis = np.zeros(len(Xw), bool)
    idx = np.nonzero(ok)[0]
    dt = Dt[v[idx], u[idx]]
    vis[idx] = np.isfinite(dt) & (np.abs(z[idx] - dt) < rel_tol * dt)
    return vis


def dyadic_order(frames):
    lv = {f: (64 if f == 0 else (f & -f).bit_length() - 1) for f in frames}
    return sorted(frames, key=lambda f: (-lv[f], -f))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trace", required=True)
    ap.add_argument("--data_root", default=None, help="sequence dir; default: run_config seq_path")
    ap.add_argument("--t_min", type=int, default=20, help="analyse frames t >= t_min (eviction active)")
    ap.add_argument("--layers", type=int, nargs="+", default=list(range(24)))
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    tr = Path(a.trace)
    cfg = json.loads((tr / "run_config.json").read_text())
    seq_dir = a.data_root or os.path.normpath(os.path.join(Path(__file__).resolve().parent.parent, cfg["args"]["seq_path"]))
    stride, S = cfg["args"]["stride"], cfg["n_frames"]
    d0 = np.load(sorted(glob.glob(str(tr / "ids" / "frame_*.npz")))[0])
    T, grid = int(d0["T"]), tuple(int(x) for x in d0["grid"])
    Np = grid[0] * grid[1]
    assert T == N_SPECIAL + Np, (T, grid)
    D, P = load_gt(seq_dir, [i * stride for i in range(S)])
    X = patch_points(D, P, grid)
    rng = np.random.default_rng(a.seed)
    pol = ["official", "full", "recent", "uniform", "random", "oracle"]
    acc = {p: {"P": [], "R": [], "n": []} for p in pol}
    per_t = []
    for t in range(a.t_min, S):
        f = tr / "ids" / f"frame_{t:06d}.npz"
        if not f.exists():
            continue
        z = np.load(f)
        vis = visible_in(X[:t].reshape(-1, 3), P[t], D[t]).reshape(t, Np)   # [t, Np] past patch co-visible with t
        n_cov = int(vis[1:].sum())
        if n_cov == 0:
            continue
        cand = (np.arange(1, t)[:, None] * T + N_SPECIAL + np.arange(Np)[None]).ravel()   # past patch gids, frames 1..t-1
        cvis = vis[1:].ravel()
        row = {"t": t, "n_cov_past": n_cov, "frac_past_cov": round(float(cvis.mean()), 4)}
        stats = {p: ([], [], []) for p in pol}
        for l in a.layers:
            ids = z[f"L{l:02d}"]
            for h in range(ids.shape[0]):
                g = ids[h]
                g = g[(g // T < t) & (g // T > 0)]
                n = len(g)                                       # past tokens kept (incl. specials) = budget used
                for p in pol:
                    if p == "official":
                        kept = g[(g % T) >= N_SPECIAL]
                    elif p == "full":
                        kept = cand
                    elif p == "recent":
                        kept = cand[len(cand) - n:] if n else cand[:0]
                    elif p == "random":
                        kept = rng.choice(cand, size=min(n, len(cand)), replace=False)
                    elif p == "uniform":
                        parts, left = [], n
                        for fr in dyadic_order(list(range(1, t))):
                            if left <= 0:
                                break
                            seg = cand[(cand // T) == fr][:left]
                            parts.append(seg)
                            left -= len(seg)
                        kept = np.concatenate(parts) if parts else cand[:0]
                    else:  # oracle
                        kept = np.concatenate([cand[cvis], cand[~cvis]])[:n]
                    kv = vis[kept // T, kept % T - N_SPECIAL]
                    stats[p][0].append(kv.mean() if len(kv) else np.nan)
                    stats[p][1].append(kv.sum() / n_cov)
                    stats[p][2].append(len(kept))
        for p in pol:
            Pm, Rm, nm = np.nanmean(stats[p][0]), np.mean(stats[p][1]), np.mean(stats[p][2])
            acc[p]["P"].append(Pm); acc[p]["R"].append(Rm); acc[p]["n"].append(nm)
            row[p] = [round(float(Pm), 4), round(float(Rm), 4), int(nm)]
        per_t.append(row)
    summ = {p: {"precision": round(float(np.nanmean(v["P"])), 4), "recall": round(float(np.mean(v["R"])), 4),
                "mean_kept_past_patches": int(np.mean(v["n"]))} for p, v in acc.items()}
    summ["frac_past_patches_covisible"] = round(float(np.mean([r["frac_past_cov"] for r in per_t])), 4)
    summ["n_frames"] = len(per_t)
    summ["layers"] = a.layers
    (tr / "covis.json").write_text(json.dumps({"summary": summ, "per_t": per_t}, indent=1))
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
