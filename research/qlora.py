"""
Query-side LoRA for OVGGT global attention (B14, "train what you infer").

Hypothesis [untested]: StreamVGGT was trained on short clips of WHOLE frames; under OVGGT eviction each global layer reads
thin slices (~2-3% of patches) of many frames + anchors -> out-of-distribution memory -> slow placement drift and fov_h
drift (docs/results.md "B13", docs/long_horizon_analysis.md). Fix tried here: keep OVGGT (weights, eviction, anchors)
unchanged and learn a low-rank update of the QUERY projection of the 24 global-attention layers, trained with OVGGT's
real evicted cache in the loop (research/train_qlora.py). Only q changes (k, v projections untouched); the adapter still
changes the current frame's hidden states, hence later layers' K/V and eviction scores -> training rebuilds the cache
online with the current adapter (truncated BPTT, window 1 frame).

  q = W_q x + (alpha / r) * B A x      A: r x C (kaiming), B: C x r (zeros)  -> at init identical to OVGGT.

Variant "qlora" (anchor_variants registry, in-process only): loads ADAPTER; everything else = official.
CPU test: research/test_qlora.py.
"""
from pathlib import Path

import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
ADAPTER_REL = "research/weights/qlora_B14.pt"
ADAPTER = HERE.parent / ADAPTER_REL
EXTRA_CODE = ["research/qlora.py", "research/run_qlora.py", "research/train_qlora.py", ADAPTER_REL]


class QLoRAQKV(nn.Module):
    """Wraps attn.qkv (Linear C -> 3C); adds a low-rank term to the q third only."""

    def __init__(self, base: nn.Linear, rank: int = 8, alpha: float = 8.0):
        super().__init__()
        self.base = base
        self.dim = base.out_features // 3
        self.A = nn.Parameter(torch.empty(rank, base.in_features, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=5 ** 0.5)
        self.B = nn.Parameter(torch.zeros(self.dim, rank, device=base.weight.device))
        self.scale = alpha / rank

    def forward(self, x):
        out = self.base(x)
        d = (x @ self.A.t().to(x.dtype)) @ self.B.t().to(x.dtype)
        return torch.cat([out[..., :self.dim] + (self.scale * d).to(out.dtype), out[..., self.dim:]], dim=-1)


class QLoRA:
    def __init__(self, model, rank: int = 8, alpha: float = 8.0):
        self.model, self.rank, self.alpha = model, int(rank), float(alpha)
        self.mods, self._orig, self.events = [], [], []

    def attach(self):
        for blk in self.model.aggregator.global_blocks:
            base = blk.attn.qkv
            self._orig.append((blk.attn, base))
            m = QLoRAQKV(base, self.rank, self.alpha)
            blk.attn.qkv = m
            self.mods.append(m)
        return self

    def detach(self):
        for attn, base in reversed(self._orig):
            attn.qkv = base
        self._orig, self.mods = [], []

    def parameters(self):
        return [p for m in self.mods for p in (m.A, m.B)]

    def state(self):
        return {"rank": self.rank, "alpha": self.alpha,
                "A": [m.A.detach().cpu() for m in self.mods], "B": [m.B.detach().cpu() for m in self.mods]}

    def load(self, st):
        assert st["rank"] == self.rank and len(st["A"]) == len(self.mods)
        with torch.no_grad():
            for m, a, b in zip(self.mods, st["A"], st["B"]):
                m.A.copy_(a)
                m.B.copy_(b)
        return self


def install(model, variant: str = "qlora", seed: int = 0, check: bool = False, path=None):
    st = torch.load(path or ADAPTER, map_location="cpu", weights_only=True)
    return QLoRA(model, st["rank"], st["alpha"]).attach().load(st)


def register(av):
    """Make "qlora" known to anchor_variants in this process only (no hashed file changes)."""
    if getattr(av, "_qlora_registered", False):
        return
    av.VARIANTS = tuple(av.VARIANTS) + ("qlora",)
    orig_install = av.install

    def _install(model, variant, seed=0, check=False):
        if variant == "qlora":
            return install(model, variant, seed=seed, check=check)
        return orig_install(model, variant, seed=seed, check=check)
    av.install = _install
    av._qlora_registered = True
