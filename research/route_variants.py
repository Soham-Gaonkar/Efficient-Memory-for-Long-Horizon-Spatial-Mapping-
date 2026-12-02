"""
Routed context (B13, training-free, single pass): different keys for different query types in every global layer.

  route<K>   PATCH queries attend to [frame 0 | last K frames | current frame] (whole frames, a FIFO per layer);
             the 5 SPECIAL queries per frame (camera + 4 register tokens) attend to OVGGT's long, evicted cache exactly
             as official (orig forward: same eviction, budget, anchors). Long-range information reaches patches only
             through the special tokens in the following frame-attention layer.
Motivation (B08/B10): a short context gives better per-frame depth shape (NRGBD 7/7 early and late; 7-Scenes late 16/16)
but bad placement; OVGGT's long memory places frames well.
Implementation: wrap each global attn.forward; call the original (keeps OVGGT's cache/eviction/scores identical in
mechanics), then recompute q/k/v of the current frame and overwrite the patch rows of the output with attention over
the window cache. Cost of this research implementation: patch attention is computed twice (OVGGT keys + window keys);
an optimized version would compute specials over the OVGGT cache and patches over the window only.
CPU test: research/test_route_variants.py.
"""
import re

import torch
import torch.nn.functional as F

N_SPECIAL = 5    # camera + 4 register tokens (aggregator.patch_start_idx)


def window_of(variant: str) -> int:
    m = re.fullmatch(r"route(\d+)", variant)
    if not m:
        raise ValueError(variant)
    return int(m.group(1))


class RouteVariant:
    def __init__(self, model, K: int = 8):
        self.model, self.K = model, int(K)
        self.store = [[] for _ in model.aggregator.global_blocks]     # per layer: [(k, v)] frame 0 + last K frames
        self.events, self._wrapped = [], []

    def attach(self):
        for l, blk in enumerate(self.model.aggregator.global_blocks):
            attn = blk.attn
            had_own, prev = "forward" in attn.__dict__, attn.forward
            attn.forward = self._make_forward(prev, l, attn)
            self._wrapped.append((attn, had_own, prev))
        return self

    def detach(self):
        for attn, had_own, prev in reversed(self._wrapped):
            if had_own:
                attn.forward = prev
            else:
                del attn.forward
        self._wrapped, self.store = [], [[] for _ in self.store]

    def _make_forward(self, orig, layer, attn):
        def forward(x, pos=None, attn_mask=None, past_key_values=None, use_cache=False, **kw):
            out = orig(x, pos=pos, attn_mask=attn_mask, past_key_values=past_key_values, use_cache=use_cache, **kw)
            if not use_cache:
                return out
            xo, new_kv, scores = out
            B, N, C = x.shape
            qkv = attn.qkv(x).reshape(B, N, 3, attn.num_heads, attn.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv.unbind(0)
            q, k = attn.q_norm(q), attn.k_norm(k)
            if attn.rope is not None:
                q, k = attn.rope(q, pos), attn.rope(k, pos)
            st = self.store[layer]
            ks = torch.cat([s[0] for s in st] + [k], dim=2)
            vs = torch.cat([s[1] for s in st] + [v], dim=2)
            o = F.scaled_dot_product_attention(q[:, :, N_SPECIAL:], ks, vs, attn_mask=attn_mask)
            o = attn.proj_drop(attn.proj(o.transpose(1, 2).reshape(B, N - N_SPECIAL, C)))
            xo = xo.clone()
            xo[:, N_SPECIAL:] = o
            st.append((k, v))
            if len(st) > 1 + self.K:
                del st[1]                                  # keep frame 0 + the newest K frames
            if layer == 0:
                self.events.append({"kind": "context", "T": N, "past_kept": int(ks.shape[2]) - N,
                                    "past_in": 0 if past_key_values is None else int(past_key_values[0].shape[2])})
            return xo, new_kv, scores
        return forward


def install(model, variant: str, seed: int = 0, check: bool = False):
    return RouteVariant(model, window_of(variant)).attach()


def register(av):
    """Make route variants known to anchor_variants in this process only (no hashed file changes)."""
    if getattr(av, "_route_registered", False):
        return
    names = tuple(f"route{k}" for k in (2, 4, 8, 16, 64))
    av.VARIANTS = tuple(av.VARIANTS) + names
    orig_install = av.install

    def _install(model, variant, seed=0, check=False):
        if variant.startswith("route"):
            return install(model, variant, seed=seed, check=check)
        return orig_install(model, variant, seed=seed, check=check)
    av.install = _install
    av._route_registered = True
