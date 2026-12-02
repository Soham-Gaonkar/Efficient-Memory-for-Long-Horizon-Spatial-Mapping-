"""
run_ablation.py on Neural RGB-D (NRGBD, synthetic indoor, per-frame GT depth + poses) instead of 7-Scenes.

No hashed file is changed (run_ablation.py, launch.py, data.py stay byte-identical): launch.main builds its dataset
as `SevenScenes(...)`; this wrapper swaps that name for NRGBDSeq, a thin NRGBD subclass that accepts run_ablation's
injected (test_id, seq_id, kf_every, max_frames) and selects exactly the first max_frames frames at stride kf_every
via NRGBD's own `tuple_list` path. Everything else (variants, budget, seeds, protocol checks, metrics) is
run_ablation.py. This file is added to the protocol's code hashes.

Protocol sequences are "nrgbd/<scene>" with data root = datasets/ (scenes in datasets/nrgbd/<scene>/{images,depth,poses.txt}).
launch.py's dict key stays "7scenes", so logs land in <run>/7scenes/logs_0.txt (name only).

Usage (from OVGGT/, same CLI as run_ablation.py):
  python research/run_nrgbd.py --bench ../outputs/benchmarks/B10_nrgbd1000 --list_tasks
  python research/run_nrgbd.py --bench ../outputs/benchmarks/B10_nrgbd1000 --task_id 0 [--seeds 0]
"""
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402  (puts src/ on sys.path)

DATA_ROOT = ra.PROJECT.parent / "datasets"


def nrgbd_class():
    from eval.mv_recon import data as mv_data

    class NRGBDSeq(mv_data.NRGBD):
        def __init__(self, *args, test_id=None, seq_id=None, kf_every=1, max_frames=None, ROOT, **kw):
            scene = f"{test_id}/{seq_id}"
            n_avail = len([f for f in os.listdir(os.path.join(ROOT, scene, "images")) if f.endswith(".png")])
            idx = list(range(0, n_avail, kf_every))
            if max_frames is not None:
                if len(idx) < max_frames:
                    raise RuntimeError(f"{scene}: {len(idx)} frames at stride {kf_every} < {max_frames}")
                idx = idx[:max_frames]
            kw.pop("full_video", None)
            super().__init__(*args, test_id=scene, kf_every=kf_every, full_video=True, ROOT=ROOT,
                             tuple_list=[" ".join([scene] + [str(i) for i in idx])], **kw)
            self.frame_idx = idx

    return mv_data, NRGBDSeq


def main():
    if not {"--list_tasks", "--code_hashes"} & set(sys.argv):    # listing needs no dataset (or its imports)
        mv_data, cls = nrgbd_class()
        mv_data.SevenScenes = cls                  # launch.main: `from eval.mv_recon.data import SevenScenes`
    ra.CODE_FILES.append("research/run_nrgbd.py")
    if not any(x == "--data_root" or x.startswith("--data_root=") for x in sys.argv):
        sys.argv += ["--data_root", str(DATA_ROOT)]
    ra.main()


if __name__ == "__main__":
    main()
