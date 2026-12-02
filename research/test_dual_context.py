"""
CPU test for research/dual_context.py fusion (no GPU, no checkpoint, no open3d):
  1. fuse_align recovers W's SHAPE at O's PLACEMENT: synthetic GT frames; O = GT with small per-frame Sim3 placement
     error + strong shape noise; W = GT with big per-frame placement error + weak shape noise.
     Fused per-frame shape error ~ W's, fused placement ~ O's.
  2. fuse_cam identity: W == O (same depth, same camera) -> output == O's proj points (scale 1).
  3. fuse_cam with real OVGGT pose conventions: points unprojected with ovggt's unproject_depth_map_to_point_map from
     depth D and pose_enc; W = same depth * 0.7 under a different pose -> F_cam == O's points exactly.
  4. stop-after-points hook: Patches.__enter__ wrapper raises PointsSaved only for the points dict.
  python research/test_dual_context.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import dual_context as dc  # noqa: E402
from gate_score import umeyama, apply  # noqa: E402


def rand_rot(rng, deg):
    a = rng.normal(size=3)
    a = a / np.linalg.norm(a) * np.radians(deg)
    K = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    th = np.linalg.norm(a)
    return np.eye(3) + np.sin(th) / th * K + (1 - np.cos(th)) / th ** 2 * K @ K


def test_fuse_align():
    rng = np.random.default_rng(0)
    S, h, w = 12, 24, 24
    G = np.zeros((S, h, w, 3))
    for i in range(S):
        yy, xx = np.meshgrid(np.linspace(-1, 1, h), np.linspace(-1, 1, w), indexing="ij")
        G[i] = np.stack([xx + 0.1 * i, yy, 2 + 0.3 * np.sin(3 * xx) * np.cos(2 * yy)], -1)

    def corrupt(place_deg, place_t, shape_sigma):
        P = np.zeros_like(G)
        for i in range(S):
            R, t, s = rand_rot(rng, place_deg), rng.normal(size=3) * place_t, np.exp(rng.normal() * place_t)
            c = G[i].reshape(-1, 3).mean(0)
            P[i] = (s * (G[i] - c) @ R.T + c + t) + rng.normal(size=G[i].shape) * shape_sigma
        return P.astype(np.float32)
    O = corrupt(1.0, 0.01, 0.03)     # good placement, bad shape
    W = corrupt(15.0, 0.3, 0.003)    # bad placement, good shape
    F = dc.fuse_align(W, O, np.ones((S, h, w), np.float16), np.random.default_rng(1))

    def own(P):   # per-frame shape error (oracle per-frame Sim3)
        return np.median([np.median(np.linalg.norm(apply(*umeyama(P[i].reshape(-1, 3).astype(float),
                          G[i].reshape(-1, 3)), P[i].reshape(-1, 3).astype(float)) - G[i].reshape(-1, 3), axis=1))
                          for i in range(S)])

    def place(P):  # centroid error, no per-frame alignment
        return np.median(np.linalg.norm(P.reshape(S, -1, 3).mean(1) - G.reshape(S, -1, 3).mean(1), axis=1))
    print(f"shape  O {own(O):.4f}  W {own(W):.4f}  F {own(F):.4f}")
    print(f"place  O {place(O):.4f}  W {place(W):.4f}  F {place(F):.4f}")
    assert own(F) < 1.5 * own(W) and own(F) < 0.3 * own(O), "fused shape should be W's"
    assert place(F) < 0.2 * place(W) and place(F) < 3 * place(O) + 0.01, "fused placement should be O's"
    print("test_fuse_align OK")


def test_fuse_cam():
    import torch
    from ovggt.utils.geometry import unproject_depth_map_to_point_map
    from ovggt.utils.pose_enc import pose_encoding_to_extri_intri
    from pose_drift import pred_cam2world
    rng = np.random.default_rng(0)
    S, H, W_ = 5, 28, 37
    D = (1.5 + rng.random((S, H, W_, 1))).astype(np.float32)

    def make(pe):
        extr, intr = pose_encoding_to_extri_intri(torch.from_numpy(pe)[None].float(), (H, W_))
        Q = unproject_depth_map_to_point_map(D if pe is peO else D * 0.7, extr[0], intr[0])
        return np.asarray(Q, np.float32)
    peO = np.concatenate([rng.normal(size=(S, 3)) * 0.5, np.tile([1, 0, 0, 0], (S, 1)) + rng.normal(size=(S, 4)) * 0.1,
                          np.full((S, 2), 1.1)], 1).astype(np.float32)
    peO[:, 3:7] /= np.linalg.norm(peO[:, 3:7], axis=1, keepdims=True)
    peW = peO.copy()
    peW[:, :3] += rng.normal(size=(S, 3))
    peW[:, 3:7] += rng.normal(size=(S, 4)) * 0.2
    peW[:, 3:7] /= np.linalg.norm(peW[:, 3:7], axis=1, keepdims=True)
    QO, QW = make(peO), make(peW)
    c2wO, c2wW = pred_cam2world(peO.astype(np.float64)), pred_cam2world(peW.astype(np.float64))
    F, s = dc.fuse_cam(QO, QO, c2wO, c2wO)
    assert np.allclose(F, QO, atol=1e-4) and np.allclose(s, 1, atol=1e-5), "identity"
    F, s = dc.fuse_cam(QW, QO, c2wW, c2wO)
    err = np.abs(F - QO).max()
    print(f"fuse_cam: scale {np.round(s, 4)}  max |F - QO| {err:.2e}")
    assert np.allclose(s, 1 / 0.7, rtol=1e-4) and err < 1e-3, "W depth (x0.7) re-scaled and placed with O's camera"
    print("test_fuse_cam OK")


def test_stop_hook():
    class FakePatches:
        def __init__(self):
            self._undo = []

        def _set(self, obj, name, value):
            self._undo.append((obj, name, getattr(obj, name)))
            setattr(obj, name, value)

        def __enter__(self):
            self._set(np, "save", lambda *x, **k: None)
            return self

        def __exit__(self, *e):
            for obj, name, prev in reversed(self._undo):
                setattr(obj, name, prev)
    real_patches, real_save = dc.ra.Patches, np.save
    dc.ra.Patches = FakePatches
    try:
        dc._install_stop_after_points()
        hit = False
        try:
            with dc.ra.Patches():
                np.save("x.npy", {"other": 1})        # not the points dict: no stop
                np.save("x.npy", {"pts_all": 1})
        except dc.PointsSaved:
            hit = True
        assert hit and np.save is real_save, "stop raised and np.save restored"
    finally:
        dc.ra.Patches = real_patches
    print("test_stop_hook OK")


if __name__ == "__main__":
    test_fuse_align()
    test_fuse_cam()
    test_stop_hook()
    print("ALL OK")
