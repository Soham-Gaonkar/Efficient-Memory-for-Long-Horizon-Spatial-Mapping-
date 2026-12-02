"""
Offline metric replay + training-free fusion baselines on saved points (B05 gate, CPU only).

Input: run dirs written by run_ablation.py --save_points (points.npz = exactly the cropped arrays launch.py
scores: pts [S,224,224,3] (already scale/shift-aligned to GT by the criterion), gt, mask, conf [S,224,224]).
For each run, writes fusion.json with Acc/Comp/NC (mean, median) for:
  raw            launch.py's pipeline replayed (ICP thr 0.1 from identity, open3d normals). Must equal metrics.json.
  vox_mean_<v>   voxel grid of size v (m) on the predicted points, one point per voxel = plain mean (density control)
  vox_conf_<v>   same voxels, point = confidence-weighted mean (training-free fusion)
GT points are never changed. Fusion happens before ICP, in the prediction frame, as an online system would.

Usage (from OVGGT/):
  python research/fuse_eval.py ../outputs/benchmarks/B05_gate/runs/*/*/seed0 [--voxels 0.01 0.02]
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))


def metric(pred, gt, thr=0.1):
    import open3d as o3d
    from eval.mv_recon.utils import accuracy, completion
    pcd, pcd_gt = o3d.geometry.PointCloud(), o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pred.astype(np.float64))
    pcd_gt.points = o3d.utility.Vector3dVector(gt.astype(np.float64))
    reg = o3d.pipelines.registration.registration_icp(
        pcd, pcd_gt, thr, np.eye(4), o3d.pipelines.registration.TransformationEstimationPointToPoint())
    pcd = pcd.transform(reg.transformation)
    pcd.estimate_normals()
    pcd_gt.estimate_normals()
    gn, pn = np.asarray(pcd_gt.normals), np.asarray(pcd.normals)
    acc, acc_med, nc1, nc1_med = accuracy(pcd_gt.points, pcd.points, gn, pn)
    comp, comp_med, nc2, nc2_med = completion(pcd_gt.points, pcd.points, gn, pn)
    return {"acc": float(acc), "acc_med": float(acc_med), "comp": float(comp), "comp_med": float(comp_med),
            "nc": float((nc1 + nc2) / 2), "nc_med": float((nc1_med + nc2_med) / 2), "n_pred": int(len(pred))}


def voxel_fuse(p, w, v):
    """p [M,3], w [M] >= 0 weights; returns per-voxel weighted mean [K,3]."""
    key = np.floor(p / v).astype(np.int64)
    _, inv = np.unique(key, axis=0, return_inverse=True)
    inv = inv.ravel()
    K = inv.max() + 1
    ws = np.bincount(inv, weights=w, minlength=K)
    out = np.stack([np.bincount(inv, weights=w * p[:, i], minlength=K) for i in range(3)], 1)
    return out / np.maximum(ws, 1e-12)[:, None]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--voxels", type=float, nargs="+", default=[0.01, 0.02])
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    for r in map(Path, a.runs):
        f = r / "points.npz"
        if not f.exists() or ((r / "fusion.json").exists() and not a.force):
            print(f"[skip] {r}")
            continue
        d = np.load(f)
        m = d["mask"] > 0
        pts, gt = d["pts"][m], d["gt"][m]
        ok = np.isfinite(pts).all(1)
        pts, gt = pts[ok], gt[ok]                  # launch.py: same when all finite (it masks per coordinate)
        conf = d["conf"].astype(np.float32)[m][ok] if d["conf"].size else None
        res = {"raw": metric(pts, gt)}
        ref = json.loads((r / "metrics.json").read_text()) if (r / "metrics.json").exists() else {}
        res["raw_matches_metrics_json"] = {k: (round(res["raw"][k], 5), ref.get(k)) for k in ("acc", "comp", "nc")}
        for v in a.voxels:
            res[f"vox_mean_{v}"] = metric(voxel_fuse(pts, np.ones(len(pts)), v), gt)
            if conf is not None:
                res[f"vox_conf_{v}"] = metric(voxel_fuse(pts, conf, v), gt)
        (r / "fusion.json").write_text(json.dumps(res, indent=1))
        print(r, {k: round(x["acc"], 4) for k, x in res.items() if isinstance(x, dict) and "acc" in x})


if __name__ == "__main__":
    main()
