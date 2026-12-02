"""
Camera-pose drift from saved benchmark runs (poses.npz written by run_ablation.py). CPU only.

Pred: pose_enc [S, 9] -> camera-from-world (OpenCV) via ovggt.utils.pose_enc, inverted to cam2world.
GT:   cam2world [S, 4, 4] from the dataset. Frames are the evaluated (strided) frames; gaps are in those units.

Per run (positions in metres, rotations in degrees):
  ate_rmse         RMSE of camera centres after one global Sim(3) (Umeyama) fit on all frames (standard ATE).
                   Global alignment spreads drift over the whole trajectory, so it understates it.
  causal_err_bins  Sim(3) fitted on the first --k_align frames only; mean centre error of the later frames in
                   --n_bins equal time bins. Growth across bins = drift.
  rpe_t / rpe_r    relative pose error at frame gaps --gaps (pred rescaled by the global Sim(3) scale).
  revisit_t / _r   the same error on GT revisit pairs: |i - j| >= --gap_min, GT centres closer than --r_m and
                   optical axes within --a_deg. Measures loop consistency; null if the sequence has no such pair.

Usage (from OVGGT/):
  python research/pose_drift.py ../outputs/benchmarks/<B>/runs            # writes drift.json per run + table
  python research/pose_drift.py ../outputs/benchmarks/<B>/runs --dry      # table only, writes nothing
Table: per variant, mean over seeds per sequence, then mean +- std over sequences (n = sequences).
"""
import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def pred_cam2world(pose_enc: np.ndarray) -> np.ndarray:
    import torch
    from ovggt.utils.pose_enc import pose_encoding_to_extri_intri
    extr, _ = pose_encoding_to_extri_intri(torch.from_numpy(pose_enc).float()[None], build_intrinsics=False)
    w2c = np.tile(np.eye(4), (pose_enc.shape[0], 1, 1))
    w2c[:, :3, :4] = extr[0].double().numpy()
    return np.linalg.inv(w2c)


def umeyama(src: np.ndarray, dst: np.ndarray):
    """Sim(3) s, R, t minimising |dst - (s R src + t)|^2. src, dst: [n, 3]."""
    mu_s, mu_d = src.mean(0), dst.mean(0)
    xs, xd = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(xd.T @ xs / len(src))
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1
    R = U @ S @ Vt
    var = (xs ** 2).sum() / len(src)
    s = float(np.trace(np.diag(D) @ S) / var) if var > 0 else 1.0
    return s, R, mu_d - s * R @ mu_s


def apply_sim3(T: np.ndarray, s, R, t) -> np.ndarray:
    out = T.copy()
    out[:, :3, :3] = R @ T[:, :3, :3]
    out[:, :3, 3] = (s * (R @ T[:, :3, 3].T)).T + t
    return out


def rel_err(Pa: np.ndarray, G: np.ndarray, i: np.ndarray, j: np.ndarray):
    """Translation (m) and rotation (deg) error of relative poses i->j, pred (aligned) vs GT."""
    def rel(T):
        return np.linalg.inv(T[i]) @ T[j]
    E = np.linalg.inv(rel(G)) @ rel(Pa)
    t = np.linalg.norm(E[:, :3, 3], axis=1)
    c = np.clip((np.trace(E[:, :3, :3], axis1=1, axis2=2) - 1) / 2, -1, 1)
    return t, np.degrees(np.arccos(c))


def drift_metrics(pose_enc, gt, k_align=50, n_bins=4, gaps=(1, 10, 50, 100), gap_min=50, r_m=0.3, a_deg=30.0,
                  max_pairs=5000):
    P = pred_cam2world(pose_enc)
    S = len(P)
    pc, gc = P[:, :3, 3], gt[:, :3, 3]
    s, R, t = umeyama(pc, gc)
    Pa = apply_sim3(P, s, R, t)
    m = {"n_frames": S, "sim3_scale": s,
         "ate_rmse": float(np.sqrt(((Pa[:, :3, 3] - gc) ** 2).sum(1).mean()))}

    k = min(k_align, S // 2)
    sc, Rc, tc = umeyama(pc[:k], gc[:k])
    err = np.linalg.norm(apply_sim3(P, sc, Rc, tc)[:, :3, 3] - gc, axis=1)
    m["causal_k_align"] = k
    m["causal_err_bins"] = [float(b.mean()) for b in np.array_split(err[k:], n_bins)] if S - k >= n_bins else None

    m["rpe_t"], m["rpe_r"] = {}, {}
    for d in gaps:
        if d < S:
            i = np.arange(S - d)
            et, er = rel_err(Pa, gt, i, i + d)
            m["rpe_t"][str(d)], m["rpe_r"][str(d)] = float(et.mean()), float(er.mean())

    ii, jj = np.triu_indices(S, k=gap_min)
    close = np.linalg.norm(gc[ii] - gc[jj], axis=1) < r_m
    z = gt[:, :3, 2]
    ang = np.degrees(np.arccos(np.clip((z[ii] * z[jj]).sum(1), -1, 1)))
    sel = np.nonzero(close & (ang < a_deg))[0]
    m["n_revisit_pairs"] = int(sel.size)
    if sel.size:
        if sel.size > max_pairs:
            sel = sel[np.linspace(0, sel.size - 1, max_pairs).astype(int)]
        et, er = rel_err(Pa, gt, ii[sel], jj[sel])
        m["revisit_t"], m["revisit_r"] = float(et.mean()), float(er.mean())
    else:
        m["revisit_t"] = m["revisit_r"] = None
    m["settings"] = {"k_align": k_align, "n_bins": n_bins, "gaps": list(gaps), "gap_min": gap_min, "r_m": r_m,
                     "a_deg": a_deg}
    return m


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", help="<bench>/runs directory (runs/<variant>/<scene>_<seq>/seed<k>/poses.npz)")
    ap.add_argument("--k_align", type=int, default=50)
    ap.add_argument("--n_bins", type=int, default=4)
    ap.add_argument("--gaps", type=int, nargs="+", default=[1, 10, 50, 100])
    ap.add_argument("--gap_min", type=int, default=50, help="min frame gap of a revisit pair (evaluated frames)")
    ap.add_argument("--r_m", type=float, default=0.3)
    ap.add_argument("--a_deg", type=float, default=30.0)
    ap.add_argument("--dry", action="store_true", help="print the table only, write no drift.json")
    a = ap.parse_args()

    files = sorted(Path(a.runs).glob("*/*/seed*/poses.npz"))
    if not files:
        sys.exit(f"no poses.npz under {a.runs}/<variant>/<seq>/seed*/")
    per = defaultdict(lambda: defaultdict(list))   # variant -> seq -> [metrics per seed]
    for f in files:
        if not (f.parent / "metrics.json").exists():
            print(f"[skip] {f.parent} (incomplete run, no metrics.json)")
            continue
        d = np.load(f)
        m = drift_metrics(d["pred_pose_enc"], d["gt_cam2world"].astype(np.float64), a.k_align, a.n_bins,
                          tuple(a.gaps), a.gap_min, a.r_m, a.a_deg)
        if not a.dry:
            (f.parent / "drift.json").write_text(json.dumps(m, indent=1))
        variant, seq = f.parent.parent.parent.name, f.parent.parent.name
        per[variant][seq].append(m)

    def col(ms, get):
        seq_means = []
        for runs in ms.values():
            vals = [get(r) for r in runs if get(r) is not None]
            if vals:
                seq_means.append(np.mean(vals))
        return (np.mean(seq_means), np.std(seq_means), len(seq_means)) if seq_means else (np.nan, np.nan, 0)

    cols = [("ATE", lambda r: r["ate_rmse"]),
            ("causal_last", lambda r: r["causal_err_bins"][-1] if r["causal_err_bins"] else None)]
    cols += [(f"RPEt@{g}", lambda r, g=g: r["rpe_t"].get(str(g))) for g in a.gaps]
    cols += [("revisit_t", lambda r: r["revisit_t"]), ("revisit_r", lambda r: r["revisit_r"])]
    print("variant".ljust(16) + "".join(n.rjust(20) for n, _ in cols) + "   (metres/deg; mean+-std over seqs, n)")
    for variant in sorted(per):
        row = variant.ljust(16)
        for _, get in cols:
            mu, sd, n = col(per[variant], get)
            row += f"{mu:.4f}+-{sd:.4f} n={n}".rjust(20)
        print(row)
    pairs = {seq: runs[0]["n_revisit_pairs"] for v in per for seq, runs in per[v].items()}
    print("revisit pairs per sequence:", dict(sorted(pairs.items())))


if __name__ == "__main__":
    main()
