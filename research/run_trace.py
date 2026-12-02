"""
Run OVGGT on one image sequence with the cache tracer attached (research/cache_tracer.py).

Writes to 3d_project/outputs/experiments/<run_id>/:
  run_config.json        git commit + dirty flag, args, torch/CUDA/GPU, host, SLURM job
  trace_frames.jsonl     one line per frame (budgets, paths, survivors, anchor zone checks, ...)
  anchor_events.jsonl    one line per (anchor event, layer): does sync_anchor_change promote frame-t tokens?
  ids/frame_XXXXXX.npz   cache token identities per layer (gid = frame * T + tok)
  preds_summary.jsonl    per frame: camera pose + depth/points checksums (compare runs with/without tracer)
  run_summary.json       wall time, peak CUDA memory, anchors

Frames are loaded one at a time (no full sequence on the GPU) and predictions are not accumulated
(cache_results=False). Only *.color.png / *.jpg are used; 7-Scenes *.depth.png files are skipped.

Example (from OVGGT/):
  python research/run_trace.py --seq_path ../../datasets/7scenes/chess/seq-03 --max_frames 200
  python research/run_trace.py --seq_path ../../datasets/7scenes/chess/seq-03 --max_frames 200 --no_tracer
"""
import argparse
import glob
import hashlib
import json
import os
import socket
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)                 # OVGGT/
PROJECT_ROOT = os.path.dirname(REPO_ROOT)          # 3d_project/
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

import torch  # noqa: E402

from ovggt.models.ovggt import OVGGT  # noqa: E402
from ovggt.utils.load_fn import load_and_preprocess_images  # noqa: E402
from cache_tracer import CacheTracer  # noqa: E402


def image_paths(seq_path, stride, max_frames):
    paths = sorted(glob.glob(os.path.join(seq_path, "*.color.png")))
    if not paths:  # generic folders: any png/jpg that is not a depth map
        paths = sorted(p for e in ("*.png", "*.jpg", "*.jpeg") for p in glob.glob(os.path.join(seq_path, e))
                       if ".depth." not in os.path.basename(p).lower())
    paths = paths[::stride]
    return paths[:max_frames] if max_frames else paths


class LazyFrames:
    """Sequence of {"img": [1, 3, H, W]} loaded on access, so the sequence never sits on the GPU."""

    def __init__(self, paths, device):
        self.paths, self.device = paths, device

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        if i >= len(self.paths):
            raise IndexError(i)
        img = load_and_preprocess_images([self.paths[i]])[0]
        return {"img": img.unsqueeze(0).to(self.device)}

    def __iter__(self):
        for i in range(len(self)):
            yield self[i]


def git_info():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO_ROOT, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    status = run("git", "status", "--porcelain")
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "dirty": None if status is None else bool(status), "dirty_files": None if not status else status.splitlines()}


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seq_path", required=True)
    ap.add_argument("--ckpt", default=os.environ.get("OVGGT_CKPT", os.path.join(REPO_ROOT, "..", "..", "ckpt", "checkpoints.pth")))
    ap.add_argument("--out_root", default=os.path.join(PROJECT_ROOT, "outputs", "experiments"))
    ap.add_argument("--run_id", default=None, help="default: trace_<scene>_<seq>_s<stride>_n<frames>_<jobid|time>")
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0, help="seeds the coverage randperm")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--no_tracer", action="store_true", help="reference run: same settings, no hooks")
    ap.add_argument("--no_check", action="store_true", help="skip the per-eviction gather self-check")
    ap.add_argument("--save_ids_every", type=int, default=1, help="0 = no id snapshots")
    ap.add_argument("--ckpt_sha256", action="store_true", help="hash the checkpoint (~5 GB) into run_config.json")
    # OVGGT settings (defaults = official)
    ap.add_argument("--total_budget", type=int, default=200000)
    ap.add_argument("--history_anchor_strategy", default="coverage", choices=["coverage", "fixed_interval", "none"])
    ap.add_argument("--coverage_threshold", type=float, default=0.2)
    ap.add_argument("--min_anchor_interval", type=int, default=100)
    ap.add_argument("--anchor_interval", type=int, default=250)
    ap.add_argument("--max_anchors", type=int, default=3)
    ap.add_argument("--anchor_keep_ratio", type=float, default=0.05)
    ap.add_argument("--window_protect_frames", type=int, default=0)
    args = ap.parse_args()

    paths = image_paths(args.seq_path, args.stride, args.max_frames)
    if not paths:
        sys.exit(f"no images found in {args.seq_path}")
    seq = os.path.normpath(args.seq_path).replace("\\", "/").split("/")
    tag = os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d_%H%M%S")
    run_id = args.run_id or f"{'ref' if args.no_tracer else 'trace'}_{seq[-2]}_{seq[-1]}_s{args.stride}_n{len(paths)}_{tag}"
    out_dir = os.path.join(args.out_root, run_id)
    os.makedirs(out_dir, exist_ok=False)  # never overwrite a previous run

    cuda = torch.cuda.is_available() and args.device.startswith("cuda")
    cfg = {
        "run_id": run_id, "argv": sys.argv, "args": vars(args), "n_frames": len(paths),
        "first_frame": os.path.basename(paths[0]), "last_frame": os.path.basename(paths[-1]),
        "git": git_info(), "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "python": sys.version.split()[0], "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(0) if cuda else None,
        "ckpt": os.path.abspath(args.ckpt), "ckpt_bytes": os.path.getsize(args.ckpt),
        "ckpt_sha256": sha256(args.ckpt) if args.ckpt_sha256 else None,
    }
    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump(cfg, f, indent=2)
    print(f"[run_trace] {run_id}: {len(paths)} frames -> {out_dir}")

    torch.manual_seed(args.seed)
    model = OVGGT(total_budget=args.total_budget)
    ckpt = torch.load(args.ckpt, map_location="cpu", weights_only=True)  # plain state dict; no pickled code
    model.load_state_dict(ckpt, strict=True)
    del ckpt
    model = model.to(args.device).eval()

    f_pred = open(os.path.join(out_dir, "preds_summary.jsonl"), "w")

    def frame_writer(i, frame, res):
        pts, dep = res["pts3d_in_other_view"].double(), res["depth"].double()
        f_pred.write(json.dumps({
            "frame": i, "camera_pose": [float(x) for x in res["camera_pose"].reshape(-1).tolist()],
            "depth_sum": float(dep.sum()), "pts_sum": float(pts.sum()), "pts_abs_sum": float(pts.abs().sum()),
            "conf_mean": float(res["conf"].double().mean()),
        }) + "\n")

    inf_kwargs = dict(
        history_anchor_strategy=args.history_anchor_strategy, anchor_interval=args.anchor_interval,
        min_anchor_interval=args.min_anchor_interval, window_protect_frames=args.window_protect_frames,
        max_anchors=args.max_anchors, coverage_threshold=args.coverage_threshold, anchor_keep_ratio=args.anchor_keep_ratio,
    )
    frames = LazyFrames(paths, args.device)
    tracer = None if args.no_tracer else CacheTracer(model, out_dir=out_dir, check=not args.no_check,
                                                      save_ids_every=args.save_ids_every)
    dtype = torch.bfloat16 if cuda and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    if cuda:
        torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.cuda.amp.autocast(enabled=cuda, dtype=dtype):  # same autocast as eval/mv_recon/launch.py
        if tracer is not None:
            tracer.attach()
        try:
            model.inference(frames, frame_writer=frame_writer, cache_results=False, **inf_kwargs)
        finally:
            if tracer is not None:
                tracer.close()
            f_pred.close()
    wall = time.perf_counter() - t0
    summary = {
        "wall_s": round(wall, 2), "s_per_frame": round(wall / len(paths), 4), "dtype": str(dtype) if cuda else "float32",
        "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3) if cuda else None,
        "peak_reserved_GB": round(torch.cuda.max_memory_reserved() / 2**30, 3) if cuda else None,
        "anchors": None if tracer is None else tracer.anchors,
    }
    with open(os.path.join(out_dir, "run_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[run_trace] done: {summary}")


if __name__ == "__main__":
    main()
