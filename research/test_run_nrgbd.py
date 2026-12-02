"""CPU test for research/run_nrgbd.py: NRGBDSeq selects exactly the protocol frames and yields launch-compatible views
whose GT matches NRGBD's own loader (same images, poses, depth).  python research/test_run_nrgbd.py [scene]"""
import importlib
import sys
import types
from pathlib import Path

for mod in ("einops", "tifffile", "imageio", "imageio.v3"):     # imported by data.py, unused on the NRGBD path
    try:
        importlib.import_module(mod)
    except ImportError:
        m = types.ModuleType(mod)
        m.rearrange = m.tifffile = None
        sys.modules[mod] = m
        if "." in mod:
            setattr(sys.modules[mod.split(".")[0]], mod.split(".")[1], m)

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402
import run_nrgbd as rn  # noqa: E402

scene = sys.argv[1] if len(sys.argv) > 1 else "kitchen"
mv_data, cls = rn.nrgbd_class()
kw = dict(split="test", ROOT=str(rn.DATA_ROOT), resolution=(518, 392), num_seq=1, full_video=True, kf_every=2)
kw.update(test_id="nrgbd", seq_id=scene, kf_every=3, max_frames=4)              # what run_ablation injects
ds = cls(**kw)
assert len(ds) == 1 and ds.scene_list == [f"nrgbd/{scene}"], (len(ds), ds.scene_list)
assert ds.frame_idx == [0, 3, 6, 9], ds.frame_idx
views = ds[0]
for v in views:                                    # osp.join: "\\" on Windows, "/" on the cluster
    v["label"] = v["label"].replace("\\", "/")
assert [v["label"] for v in views] == [f"nrgbd/{scene}/{i}" for i in (0, 3, 6, 9)], [v["label"] for v in views]
assert views[0]["label"].rsplit("/", 1)[0] == f"nrgbd/{scene}"            # launch.py's scene_id
for v in views:
    assert v["img"].shape[-2:] == (392, 518), v["img"].shape
    assert v["pts3d"].shape == (392, 518, 3) and v["valid_mask"].mean() > 0.5, v["valid_mask"].mean()
# reference: NRGBD's own full-video loader on the same frames
ref = mv_data.NRGBD(split="test", ROOT=str(rn.DATA_ROOT), resolution=(518, 392), num_seq=1, full_video=True,
                    test_id=f"nrgbd/{scene}", tuple_list=[f"nrgbd/{scene} 0 3 6 9"])[0]
for a, b in zip(views, ref):
    assert np.allclose(a["camera_pose"], b["camera_pose"]) and np.allclose(a["pts3d"], b["pts3d"], equal_nan=True)
# 1000-frame protocol selection (no image loading)
for s in ("breakfast_room", "complete_kitchen", "green_room", "grey_white_room", "kitchen", "staircase", "whiteroom"):
    d = cls(**{**kw, "seq_id": s, "kf_every": 1, "max_frames": 1000})
    assert d.frame_idx == list(range(1000)) and len(d.tuple_list[0].split()) == 1001
try:
    cls(**{**kw, "seq_id": "thin_geometry", "kf_every": 1, "max_frames": 1000})
    raise AssertionError("short scene accepted")
except RuntimeError:
    pass
print("test_run_nrgbd: all checks ok")
