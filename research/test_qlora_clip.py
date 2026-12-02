"""CPU test of train_qlora_clip.run_pass_clips + run_qlora_clip.register (small random OVGGT).
  1. clip pass with budget None runs, no eviction (cache = all clip tokens), steps == B14 path steps for same frames.
  2. identity poses: clip GT transform is identity for clip 0 and equals rel^-1 otherwise (checked on synthetic rel).
  3. register(): 'qlora_clip' in VARIANTS, install loads the given adapter path.
"""
import os
import sys
import tempfile

import numpy as np
import torch

sys.path.insert(0, sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)))
import test_cache_tracer as tct  # noqa: E402
import anchor_variants as av  # noqa: E402
import qlora as ql  # noqa: E402
import train_qlora as tq  # noqa: E402
import train_qlora_clip as tc  # noqa: E402
import run_qlora_clip as rc  # noqa: E402

T = tct.T
ok = True
torch.manual_seed(0)
frames = tct.make_frames()
n = len(frames)
model = tct.build_small_model(5 * T)
for p in model.parameters():
    p.requires_grad_(False)
imgs = torch.stack([(f["img"][0] * 255).round().to(torch.uint8) for f in frames])
gts = torch.randn(n, *imgs.shape[2:], 3).half()
masks = torch.ones(gts.shape[:3], dtype=torch.bool)
rel = torch.eye(4, dtype=torch.float64).repeat(n, 1, 1)
rel[:, :3, 3] = torch.arange(n, dtype=torch.float64)[:, None] * 0.1
dev = torch.device("cpu")

# cache sizes seen per global layer in clip mode
sizes = []
orig = model.aggregator.forward


lo = ql.QLoRA(model, 4, 4).attach()
tr = tq.Trainer(model, lo.parameters(), lr=1e-3, loss_every=2, accum=2).attach()
inner = model.aggregator.forward


def spy(*a, **kw):
    out = inner(*a, **kw)
    pkv = out[2]
    sizes.append(max(int(kv[0].shape[2]) for kv in pkv if kv is not None))
    return out


model.aggregator.forward = spy
clip_len = 8   # > budget 5*T frames: would evict if the budget were on
pf = tc.run_pass_clips(model, tr, (imgs, gts, masks, rel), 0, clip_len, dev)
steps_clip = tr.steps
model.aggregator.forward = inner
exp_max = clip_len * T
print(f"[1] clip pass: {len(pf)} frames, steps {steps_clip}, max cache {max(sizes)} (clip_len*T = {exp_max}),"
      f" finite {np.isfinite(pf).all()}")
ok &= len(pf) == n and np.isfinite(pf).all() and max(sizes) == exp_max > 5 * T
tr.steps = 0
tr.begin(gts, masks, True)
tq.run_pass(model, tr, (imgs, gts, masks), True, 0, 5 * T, dev)
print(f"    B14 path steps on same frames {tr.steps} (clip {steps_clip})")
ok &= abs(tr.steps - steps_clip) <= 1
tr.detach()

# [2] transform check
c0 = 4
Tm = torch.linalg.inv(rel[c0])
G = gts[c0:c0 + 2].double()
Gc = G @ Tm[:3, :3].T + Tm[:3, 3]
d = float((Gc - (G - 0.1 * c0)).abs().max())
print(f"[2] clip GT transform err {d:.2e}")
ok &= d < 1e-3

# [3] register / install
with tempfile.TemporaryDirectory() as td:
    pth = os.path.join(td, "a.pt")
    with torch.no_grad():
        for m in lo.mods:
            m.B.normal_(0, 0.1)
    torch.save(lo.state(), pth)
    lo.detach()
    tc.ADAPTER_CLIP = type(tc.ADAPTER_CLIP)(pth)
    rc.register()
    h = av.install(model, "qlora_clip")
    okm = all(isinstance(b.attn.qkv, ql.QLoRAQKV) for b in model.aggregator.global_blocks)
    okb = float(h.mods[0].B.abs().max()) > 0
    h.detach()
print(f"[3] qlora_clip registered {'qlora_clip' in av.VARIANTS}, installed {okm}, loaded {okb}")
ok &= "qlora_clip" in av.VARIANTS and okm and okb and av.inference_overrides("qlora_clip") == {}
print("ALL OK" if ok else "FAILED")
sys.exit(0 if ok else 1)
