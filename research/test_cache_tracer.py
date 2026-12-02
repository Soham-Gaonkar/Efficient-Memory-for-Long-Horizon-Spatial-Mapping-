"""
CPU smoke test for research/cache_tracer.py. No checkpoint, no dataset, no GPU needed.

Random-weight OVGGT, 140x112 noise frames (T = 5 + 8*10 = 85 tokens/frame), a tiny budget and
forced anchors (fixed-interval and coverage, both reaching FIFO). Checks:
  1. the tracer's own invariants (shadow ids == cache every frame; it raises TraceError otherwise),
  2. predictions with and without the tracer are bit-identical (the tracer changes nothing),
  3. every cache slot holds a unique identity, frame 0 is fully present in every layer.

Run from OVGGT/:   python research/test_cache_tracer.py
"""
import os
import sys
import shutil
import tempfile
import types
from dataclasses import dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(REPO, "src"))
sys.path.insert(0, HERE)

# Test-only stubs, used only if the real packages are missing (e.g. a laptop without the OVGGT env).
try:
    import huggingface_hub  # noqa: F401
except ImportError:
    m = types.ModuleType("huggingface_hub")
    m.PyTorchModelHubMixin = type("PyTorchModelHubMixin", (), {})
    sys.modules["huggingface_hub"] = m
try:
    import einops  # noqa: F401  (only the track head imports it; the test never runs that head)
except ImportError:
    e = types.ModuleType("einops")

    def _missing(*a, **k):
        raise RuntimeError("einops stub: install einops to use the track head")

    e.rearrange = e.repeat = e.reduce = _missing
    sys.modules["einops"] = e
try:
    from transformers.file_utils import ModelOutput  # noqa: F401
except Exception:
    t = types.ModuleType("transformers")
    fu = types.ModuleType("transformers.file_utils")

    @dataclass
    class ModelOutput:
        pass

    fu.ModelOutput = ModelOutput
    t.file_utils = fu
    sys.modules["transformers"] = t
    sys.modules["transformers.file_utils"] = fu

import json
import warnings

import torch

warnings.filterwarnings("ignore")
from ovggt.models.ovggt import OVGGT  # noqa: E402
from cache_tracer import CacheTracer  # noqa: E402

H_IMG, W_IMG, N_FRAMES = 112, 140, 22
T = 5 + (H_IMG // 14) * (W_IMG // 14)


def make_frames(seed=123):
    g = torch.Generator().manual_seed(seed)
    base = torch.rand(1, 3, H_IMG, W_IMG, generator=g)
    frames = []
    for i in range(N_FRAMES):
        img = (base.roll(shifts=3 * i, dims=3) + 0.1 * torch.rand(1, 3, H_IMG, W_IMG, generator=g)).clamp(0, 1)
        frames.append({"img": img})
    return frames


def run(model, frames, kwargs, tracer=None, seed=7):
    torch.manual_seed(seed)
    preds = []

    def writer(i, frame, res):
        preds.append({k: res[k].clone() for k in ("pts3d_in_other_view", "depth", "camera_pose", "conf")})

    model.aggregator.last_scores = torch.zeros(model.aggregator.depth)  # reset hidden state between runs
    model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
    for blk in model.aggregator.global_blocks:
        blk.attn._reset_cache_state()
    with torch.no_grad():
        if tracer is None:
            model.inference(frames, frame_writer=writer, cache_results=False, **kwargs)
        else:
            with tracer:
                model.inference(frames, frame_writer=writer, cache_results=False, **kwargs)
    return preds


def build_small_model(total_budget):
    """OVGGT with its real classes at a small width (embed 128, 16 heads, 24 layers, conv patch embed).
    Same cache/eviction/anchor code paths as the full model; fits in ~0.5 GB of CPU RAM.
    Mirrors OVGGT.__init__ (models/ovggt.py:22-52) with smaller module sizes."""
    import torch.nn as nn
    from ovggt.models.aggregator import Aggregator
    from ovggt.heads.camera_head import CameraHead
    from ovggt.heads.dpt_head import DPTHead

    E = 128
    m = OVGGT.__new__(OVGGT)
    nn.Module.__init__(m)
    m.intra_frame_keep_ratio = 1.0
    m.spatial_alpha = 0.5
    m.aggregator = Aggregator(embed_dim=E, num_heads=16, depth=24, patch_embed="conv",
                              eviction_strategy="repr_shift_spatial", intra_frame_keep_ratio=1.0, spatial_alpha=0.5)
    m.camera_head = CameraHead(dim_in=2 * E, total_budget=384)
    small = dict(features=32, out_channels=[32, 64, 128, 128])
    m.point_head = DPTHead(dim_in=2 * E, output_dim=4, activation="inv_log", conf_activation="expp1", **small)
    m.depth_head = DPTHead(dim_in=2 * E, output_dim=2, activation="exp", conf_activation="expp1", **small)
    m.track_head = None
    m.total_budget = total_budget
    m.eviction_strategy = "repr_shift_spatial"
    m.importance_weight = 0.5
    return m.eval()


def main():
    torch.manual_seed(0)
    model = build_small_model(total_budget=24 * 5 * T)  # ~5 frames per layer
    frames = make_frames()
    configs = {
        "fixed_interval": dict(history_anchor_strategy="fixed_interval", anchor_interval=4, anchor_keep_ratio=0.2),
        "coverage": dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3,
                         anchor_keep_ratio=0.2),
        "coverage_window1": dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3,
                                 anchor_keep_ratio=0.2, window_protect_frames=1),
    }
    ok = True
    for name, kw in configs.items():
        ref = run(model, frames, kw)
        out_dir = tempfile.mkdtemp(prefix=f"trace_{name}_")
        tracer = CacheTracer(model, out_dir=out_dir, check=True, keep_in_memory=True)
        got = run(model, frames, kw, tracer=tracer)

        same = all(torch.equal(a[k], b[k]) for a, b in zip(ref, got) for k in a)
        n_rec = len(tracer.records)
        paths = sorted({p for r in tracer.records for p in r["path"]})
        events = sorted({r["frame"] for r in tracer.anchor_records})
        fifo = any(r["is_fifo"] for r in tracer.anchor_records)
        unique = all(len(set(ids[h].tolist())) == ids.shape[1] for ids in tracer.ids for h in range(ids.shape[0]))
        frame0 = all(bool(torch.isin(torch.arange(T), ids[h]).all()) for ids in tracer.ids for h in range(ids.shape[0]))
        zone_bad = max(z[2] for r in tracer.records for z in r["zone_bad"])
        promo = [r["promoted_exact"][0] for r in tracer.anchor_records if not r["skipped"]]
        ids_files = os.listdir(os.path.join(out_dir, "ids"))
        files_ok = (os.path.exists(os.path.join(out_dir, "trace_frames.jsonl"))
                    and sum(f.startswith("frame_") for f in ids_files) == N_FRAMES
                    and sum(f.startswith("anchor_pre_") for f in ids_files) == len(events))
        # detach must restore the originals
        restored = "forward" not in model.aggregator.__dict__ and "eviction" not in model.aggregator.global_blocks[0].attn.__dict__

        print(f"[{name}] outputs identical={same} frames={n_rec}/{N_FRAMES} paths={paths} anchor_frames={events} "
              f"fifo={fifo} unique_ids={unique} frame0_kept={frame0} files_ok={files_ok} restored={restored}")
        print(f"    max zone_bad={zone_bad}; intended tokens protected per synced layer (chunk={tracer.anchor_chunk}): "
              f"min={min(promo) if promo else None} max={max(promo) if promo else None} n={len(promo)}")
        last = tracer.records[-1]
        print(f"    last frame: budget[0:3]={last['budget'][:3]} n_after[0:3]={last['n_after'][:3]} "
              f"cur_kept[0]={last['cur_kept'][0]} heads_differ[0]={last['heads_differ'][0]}")
        shutil.rmtree(out_dir, ignore_errors=True)  # leave nothing behind
        ok &= same and n_rec == N_FRAMES and unique and frame0 and files_ok and restored and bool(events) and fifo
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
