"""Visualise a 7-Scenes scene (raw MS format). CPU only, writes static files; optional viser viewer.

Outputs in --out:
  <seq>_frames.png   RGB + depth contact sheet (n_show frames, evenly spaced)
  trajectories.png   camera centres of all sequences, top view (x-z) and side view (x-y)
  <seq>_fused.ply    depth back-projected with GT poses, every --stride frames, voxel-downsampled

Usage (from OVGGT/):
  python research/viz_dataset.py --scene ../../datasets/7scenes/redkitchen --seqs seq-01 --out ../outputs/demo/viz_redkitchen
  add --serve [--port 8080] to browse in viser (binds 127.0.0.1; reach it via an SSH tunnel).

Intrinsics: fx=fy=525, cx=320, cy=240, same as src/eval/mv_recon/data.py (SimpleRecon convention).
Raw 7-Scenes depth is not registered to RGB, so point colours are approximate. Invalid depth: 0 or 65535.
"""
import argparse
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

K = np.array([[525.0, 0, 320.0], [0, 525.0, 240.0], [0, 0, 1]])


def load(seq_dir, i):
    p = seq_dir / f"frame-{i:06d}"
    rgb = cv2.imread(str(p) + ".color.png")[:, :, ::-1]
    d = cv2.imread(str(p) + ".depth.png", cv2.IMREAD_UNCHANGED).astype(np.float32)
    d[(d == 0) | (d == 65535)] = np.nan
    return rgb, d / 1000.0, np.loadtxt(str(p) + ".pose.txt")  # depth in m; pose = camera-to-world


def n_frames(seq_dir):
    return len(list(seq_dir.glob("frame-*.pose.txt")))


def contact_sheet(seq_dir, n_show, out):
    n = n_frames(seq_dir)
    idx = np.linspace(0, n - 1, n_show).astype(int)
    fig, ax = plt.subplots(2, n_show, figsize=(2.4 * n_show, 4))
    for c, i in enumerate(idx):
        rgb, d, _ = load(seq_dir, i)
        ax[0, c].imshow(rgb); ax[0, c].set_title(f"#{i}", fontsize=8)
        ax[1, c].imshow(d, cmap="turbo", vmin=0.3, vmax=4.0)
        for a in ax[:, c]:
            a.axis("off")
    fig.suptitle(f"{seq_dir.parent.name}/{seq_dir.name}: RGB (top), depth 0.3-4 m (bottom)")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def trajectories(scene, seqs, out):
    fig, ax = plt.subplots(1, 2, figsize=(11, 5))
    for s in seqs:
        sd = scene / s
        C = np.stack([np.loadtxt(sd / f"frame-{i:06d}.pose.txt")[:3, 3] for i in range(n_frames(sd))])
        L = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
        for a, (u, v) in zip(ax, [(0, 2), (0, 1)]):
            a.plot(C[:, u], C[:, v], lw=0.8, label=f"{s} ({L:.1f} m)")
            a.plot(C[0, u], C[0, v], "k.", ms=4)
    for a, t in zip(ax, ["top (x-z)", "side (x-y)"]):
        a.set_title(t); a.axis("equal"); a.set_xlabel("m")
    ax[0].legend(fontsize=7)
    fig.suptitle(f"{scene.name}: GT camera centres, path length in legend")
    fig.tight_layout(); fig.savefig(out, dpi=110); plt.close(fig)


def fuse(seq_dir, stride, voxel, pix_step=4):
    v, u = np.mgrid[0:480:pix_step, 0:640:pix_step]
    ray = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones_like(u, float)], -1)
    P, Cl, cams = [], [], []
    for i in range(0, n_frames(seq_dir), stride):
        rgb, d, T = load(seq_dir, i)
        z = d[v, u]; m = np.isfinite(z)
        pc = ray[m] * z[m, None]
        P.append(pc @ T[:3, :3].T + T[:3, 3]); Cl.append(rgb[v, u][m]); cams.append(T)
    P, Cl = np.concatenate(P), np.concatenate(Cl)
    _, keep = np.unique(np.floor(P / voxel).astype(np.int64), axis=0, return_index=True)
    return P[keep].astype(np.float32), Cl[keep].astype(np.uint8), np.stack(cams)


def write_ply(path, P, C):
    rec = np.empty(len(P), dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    rec["x"], rec["y"], rec["z"] = P.T
    rec["r"], rec["g"], rec["b"] = C.T
    hdr = (f"ply\nformat binary_little_endian 1.0\nelement vertex {len(P)}\n"
           "property float x\nproperty float y\nproperty float z\n"
           "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    with open(path, "wb") as f:
        f.write(hdr.encode()); f.write(rec.tobytes())


def serve(clouds, port):
    import time
    import viser
    srv = viser.ViserServer(host="127.0.0.1", port=port)
    for s, (P, C, cams) in clouds.items():
        srv.scene.add_point_cloud(f"/{s}/points", points=P, colors=C, point_size=0.01)
        srv.scene.add_spline_catmull_rom(f"/{s}/traj", positions=cams[:, :3, 3], line_width=2.0)
    print(f"viser on http://127.0.0.1:{port}  (Ctrl+C to stop)")
    while True:
        time.sleep(1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--seqs", nargs="*", help="default: all seq-* in scene")
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n_show", type=int, default=8)
    ap.add_argument("--stride", type=int, default=20, help="fuse every k-th frame")
    ap.add_argument("--voxel", type=float, default=0.01, help="m")
    ap.add_argument("--no_ply", action="store_true")
    ap.add_argument("--serve", action="store_true")
    ap.add_argument("--port", type=int, default=8080)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    seqs = a.seqs or sorted(p.name for p in a.scene.glob("seq-*") if p.is_dir())
    trajectories(a.scene, seqs, a.out / "trajectories.png")
    clouds = {}
    for s in seqs:
        contact_sheet(a.scene / s, a.n_show, a.out / f"{s}_frames.png")
        if not a.no_ply or a.serve:
            clouds[s] = fuse(a.scene / s, a.stride, a.voxel)
            if not a.no_ply:
                write_ply(a.out / f"{s}_fused.ply", *clouds[s][:2])
        print(s, "done", f"{len(clouds[s][0])} pts" if s in clouds else "")
    print("->", a.out)
    if a.serve:
        serve(clouds, a.port)
