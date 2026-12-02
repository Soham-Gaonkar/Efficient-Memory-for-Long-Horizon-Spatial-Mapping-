"""
CPU test for research/qlora.py + research/train_qlora.py (small random-weight OVGGT, real classes; no GPU/checkpoint).
  1. qlora attached at init (B = 0) == official, budget + coverage anchors on.
  2. q-only: with B != 0, k and v outputs of the wrapped qkv equal the base Linear; q differs.
  3. Trainer: official-kwargs streaming passes with eviction in the loop; no autograd errors across frames
     (cache detached), steps > 0, adapter changes, losses finite. (The random small model is almost insensitive to q:
     a teacher adapter with B ~ N(0, .3) moves points by 1.6e-5, so learning is checked on the GPU smoke instead:
     train_qlora.py --smoke compares the 'before' and 'after' loss on its training scene.)
  4. install()/register(): load a saved adapter, outputs differ from official; detach restores nn.Linear, then official
     outputs identical to step 1.
Run from OVGGT/:  python research/test_qlora.py
"""
import os
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402

import test_cache_tracer as tct  # noqa: E402
import anchor_variants as av  # noqa: E402
import qlora as ql  # noqa: E402
import train_qlora as tq  # noqa: E402

T = tct.T
KW = {"history_anchor_strategy": "coverage", "min_anchor_interval": 5, "coverage_threshold": 1.01}


def run(model, frames, budget):
    tq.reset_state(model, budget)
    torch.manual_seed(7)
    preds = []

    def writer(i, frame, res):
        preds.append(res["pts3d_in_other_view"].clone())
    with torch.no_grad():
        model.inference(frames, frame_writer=writer, cache_results=False, **KW)
    return preds


def maxdiff(a, b):
    return max(float((x - y).abs().max()) for x, y in zip(a, b))


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    model = tct.build_small_model(5 * T)
    for p in model.parameters():
        p.requires_grad_(False)
    budget = 5 * T
    ok = True

    off = run(model, frames, budget)
    lo = ql.QLoRA(model, rank=4, alpha=4).attach()
    d = maxdiff(off, run(model, frames, budget))
    print(f"[1] qlora(B=0) vs official max diff {d:.2e}")
    ok &= d < 1e-6

    m = lo.mods[0]
    with torch.no_grad():
        m.B.normal_(0, 0.1)
        x = torch.randn(2, 7, m.base.in_features)
        o, b = m(x), m.base(x)
        C = m.dim
        dq, dkv = float((o[..., :C] - b[..., :C]).abs().max()), float((o[..., C:] - b[..., C:]).abs().max())
        m.B.zero_()
    print(f"[2] q delta {dq:.2e}, k/v delta {dkv:.2e}")
    ok &= dq > 1e-4 and dkv == 0.0

    # learnable target: official points with a frame-dependent shift (placement drift the adapter could undo)
    imgs = torch.stack([(f["img"][0] * 255).round().to(torch.uint8) for f in frames])
    gts = torch.stack([p[0] + 0.02 * i for i, p in enumerate(off)]).half()
    masks = torch.ones(gts.shape[:3], dtype=torch.bool)
    tr = tq.Trainer(model, lo.parameters(), lr=3e-3, loss_every=1, accum=2, clip=10.0).attach()
    dev = torch.device("cpu")
    losses = []
    try:
        for ep in range(6):
            pf = tq.run_pass(model, tr, (imgs, gts, masks), True, 7, budget, dev)
            losses.append(float(np.nanmean(pf)))
        fin = tq.run_pass(model, tr, (imgs, gts, masks), False, 7, budget, dev)
    finally:
        tr.detach()
    moved = max(float(mm.B.abs().max()) for mm in lo.mods)
    print(f"[3] steps {tr.steps}, |B| max {moved:.2e}, train losses {np.round(losses, 4)}, eval after {np.nanmean(fin):.4f}")
    ok &= tr.steps > 0 and moved > 0 and np.isfinite(losses).all() and np.isfinite(fin).all()
    left = [n for n, mod in [("agg", model.aggregator), ("pt", model.point_head), ("cam", model.camera_head)]
            if "forward" in mod.__dict__]
    ok &= not left

    with tempfile.TemporaryDirectory() as td:
        path = os.path.join(td, "a.pt")
        torch.save(lo.state(), path)
        lo.detach()
        ok &= all(isinstance(b.attn.qkv, nn.Linear) for b in model.aggregator.global_blocks)
        h = ql.install(model, path=path)
        d_tr = maxdiff(off, run(model, frames, budget))
        h.detach()
        d_back = maxdiff(off, run(model, frames, budget))
    print(f"[4] trained adapter vs official diff {d_tr:.2e}; after detach {d_back:.2e}")
    ok &= d_tr > 1e-5 and d_back < 1e-6
    ql.register(av)
    assert "qlora" in av.VARIANTS and av.inference_overrides("qlora") == {}
    print("ALL OK" if ok else "FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
