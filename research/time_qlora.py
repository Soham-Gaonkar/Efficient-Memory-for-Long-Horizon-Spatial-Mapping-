"""
Streaming latency of official OVGGT vs official + q-LoRA adapter(s), same process, same GPU, one run at a time
(the B14 eval timings are NOT valid: pack_array.sh runs 3 units per GPU).

Per frame: wall time between consecutive frame_writer calls (frame_writer receives CPU tensors, so each call
follows a device sync; we also call torch.cuda.synchronize()). First --warmup frames dropped. Variants are
interleaved per repeat (official, qlora, [qlora_clip], official, ...) to spread GPU clock / thermal drift.
Settings as launch.py: no_grad, bf16 autocast (A6000), official inference kwargs, 200K budget.
Output: small JSON (default outputs/experiments/B14_timing/timing.json, home; no large files).
Usage (from OVGGT/, GPU job; never on the login node):
  python research/time_qlora.py
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402
import qlora as ql  # noqa: E402
import train_qlora as tq  # noqa: E402

CLIP_ADAPTER = HERE.parent / "research/weights/qlora_B14c.pt"


def time_run(model, imgs, budget, dev, warmup):
    tq.reset_state(model, budget)
    torch.manual_seed(0)
    frames = [{"img": (imgs[t].to(dev).float() / 255.0)[None]} for t in range(len(imgs))]
    stamps = []

    def writer(i, frame, res):
        torch.cuda.synchronize()
        stamps.append(time.perf_counter())
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        model.inference(frames, frame_writer=writer, cache_results=False)
    dt = np.diff(np.array([t0] + stamps))[warmup:]
    return {"ms_median": float(np.median(dt) * 1e3), "ms_p90": float(np.percentile(dt, 90) * 1e3),
            "ms_mean": float(dt.mean() * 1e3), "fps_median": float(1.0 / np.median(dt)),
            "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "n_frames_timed": int(len(dt))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="nrgbd/kitchen")
    ap.add_argument("--n_frames", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=10)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--budget", type=int, default=200000)
    ap.add_argument("--ckpt", default=str(ra.PROJECT.parent / "ckpt" / "checkpoints.pth"))
    ap.add_argument("--data_root", default=str(ra.PROJECT.parent / "datasets"))
    ap.add_argument("--out", default=str(ra.PROJECT / "outputs" / "experiments" / "B14_timing" / "timing.json"))
    a = ap.parse_args()
    dev = torch.device("cuda")
    from ovggt.models.ovggt import OVGGT
    model = OVGGT(total_budget=a.budget)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    imgs = tq.load_scene(a.scene, a.n_frames, a.data_root)[0]
    variants = {"official": None, "qlora": ql.ADAPTER}
    if CLIP_ADAPTER.exists():
        variants["qlora_clip"] = CLIP_ADAPTER
    time_run(model, imgs[:20], a.budget, dev, 0)                         # CUDA / cudnn warm-up, discarded
    res = {v: [] for v in variants}
    for r in range(a.repeats):
        for v, path in variants.items():
            h = ql.install(model, path=path) if path is not None else None
            try:
                res[v].append(time_run(model, imgs, a.budget, dev, a.warmup))
            finally:
                if h is not None:
                    h.detach()
            print(f"[rep {r}] {v}: {res[v][-1]}", flush=True)
    summ = {v: {k: (float(np.mean([x[k] for x in rs])), float(np.std([x[k] for x in rs])))
                for k in ("ms_median", "ms_p90", "fps_median", "peak_GB")} for v, rs in res.items()}
    for v, s in summ.items():
        print(f"{v:12s} " + "  ".join(f"{k} {m:.2f}+-{sd:.2f}" for k, (m, sd) in s.items()))
    out = {"args": vars(a), "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "runs": res, "summary_mean_std_over_repeats": summ}
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=1))
    print("wrote", a.out)


if __name__ == "__main__":
    main()
