"""
B06 variants: what property of OVGGT's kept memory causes its gain over the full cache?
Instance-level wrappers only (src/ovggt unchanged); installed via anchor_variants.install().
CPU test: research/test_structure_variants.py.

Notation per global layer l and frame t: the official eviction call sees N keys = [zone P | candidates | tail],
zone = frame 0 + history-anchor chunks (never evicted), tail = recent window (0 by default). Official keeps
n_keep candidates. Every variant here keeps EXACTLY the official n_keep for that call (same per-call count),
returns the official score (budget allocator input), and leaves LAYER 0 OFFICIAL (it selects per head).

  official_log      official, outputs untouched; logs per (frame, layer): budget, n_keep, current-frame
                    tokens kept. Reference for budget trajectories of the other variants.
  official_selfkeep layers >= 1 on the hybrid path: keep all current-frame candidates, fill the remaining
                    n_keep - n_cur with the old candidates of highest official diversity score
                    (= official ranking with the current frame forced in). Deterministic given anchors.
  strat_shuffled    layers >= 1: current frame whole; then the 5 special tokens of every past frame; then an
                    equal per-frame patch quota (water-filling under each frame's remaining patches, +1 to the
                    most recent frames), patches chosen by a random priority permutation per (seed, layer, frame).
  strat_aligned     as strat_shuffled, one permutation per (seed, layer) shared by all frames, so every past frame
                    keeps the SAME image positions (maximal 2-D RoPE aliasing across frames).
                    Both strat_* are nested: a frame's kept patches are always its best-ranked present ones, so
                    eviction never needs a token back.
  full_logscale     no eviction; query of every global layer scaled by lam = max(1, ln N / ln(10 T)),
                    N = keys attended (cache + current frame), 10 T = StreamVGGT training length (10 frames).
                    Logits scale by lam (RoPE is a rotation, so q_norm(x) * lam commutes with it).
"""
import hashlib
import math
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from cache_tracer import CacheTracer, N_SPECIAL, TraceError

SELF_VARIANTS = ("official_log", "official_selfkeep")
STRAT_VARIANTS = ("strat_shuffled", "strat_aligned")
SCALE_VARIANTS = ("full_logscale",)
STRUCT_VARIANTS = SELF_VARIANTS + STRAT_VARIANTS + SCALE_VARIANTS
FULL_VARIANTS = ("full_cache",) + SCALE_VARIANTS      # run without a budget
TRAIN_FRAMES = 10                                      # StreamVGGT: "batch of 10 frames" (paper sec. 4.1)


def _seed(*parts) -> int:
    h = hashlib.sha256(",".join(str(int(p)) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _tail(N, cache_budget, P, window_token_count):
    wtc = max(0 if window_token_count is None else int(window_token_count), 0)
    tail = min(wtc, max(cache_budget - P, 0), max(N - P, 0))
    return tail, (N - tail if tail > 0 else N)


class _Hooks:
    """Minimal wrap/restore helper + current frame index (same pattern as anchor_variants.EvictionVariant)."""

    def __init__(self, model):
        self.model, self.frame, self.events, self._wrapped = model, -1, [], []

    def _wrap(self, obj, name, factory):
        had_own = name in obj.__dict__
        prev = getattr(obj, name)
        setattr(obj, name, factory(prev))
        self._wrapped.append((obj, name, had_own, prev))

    def _frame_hook(self):
        def frame_fwd(orig):
            def forward(*args, **kwargs):
                if kwargs.get("use_cache"):
                    self.frame = int(kwargs.get("past_frame_idx", 0))
                return orig(*args, **kwargs)
            return forward
        self._wrap(self.model.aggregator, "forward", frame_fwd)

    def detach(self):
        for obj, name, had_own, prev in reversed(self._wrapped):
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)
        self._wrapped = []


# ============================================================ official_log / official_selfkeep
class SelfKeepVariant(_Hooks):
    def __init__(self, model, mode: str, seed: int = 0):
        if mode not in SELF_VARIANTS:
            raise ValueError(mode)
        super().__init__(model)
        self.mode, self.seed = mode, int(seed)

    def attach(self):
        self._frame_hook()
        for l, blk in enumerate(self.model.aggregator.global_blocks):
            self._wrap(blk.attn, "eviction", lambda orig, l=l: self._make_eviction(orig, l))
        return self

    def _make_eviction(self, orig, layer):
        def eviction(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                     importance_weight=0.5, window_token_count=0):
            out = orig(k, v, cache_budget, num_anchor_tokens, importance_scores=importance_scores,
                       num_new_tokens=num_new_tokens, importance_weight=importance_weight,
                       window_token_count=window_token_count)
            _, _, scores, kept = out
            if kept is None:
                return out
            B, H, N, D = k.shape
            P = int(num_anchor_tokens)
            path = CacheTracer._predict_path(N, cache_budget, P, importance_scores, num_new_tokens, window_token_count)
            tail, tail_start = _tail(N, cache_budget, P, window_token_count)
            n_new_c = max(int(num_new_tokens) - tail, 0)
            n_cand = tail_start - P
            n_old_c = max(n_cand - n_new_c, 0)
            n_keep = kept.shape[1] - P - tail
            cur_off = int((kept[0] >= N - int(num_new_tokens)).sum())
            ev = {"kind": "self", "frame": self.frame, "layer": layer, "budget": int(cache_budget), "n_before": int(N),
                  "n_keep": int(n_keep), "path": path, "cur_cand": n_new_c, "cur_kept_official": cur_off,
                  "cur_kept": cur_off}
            if self.mode == "official_log" or layer == 0 or path != "hybrid" or n_keep < n_new_c or n_new_c == 0:
                self.events.append(ev)
                return out
            # official diversity score of the old candidates, computed exactly as Attention.eviction
            cand_k = k[:, :, P:tail_start, :]
            kn = F.normalize(cand_k, p=2, dim=-1)
            div = (1.0 - (kn * kn.mean(dim=2, keepdim=True)).sum(-1)).mean(dim=1)[0]     # [n_cand]
            n_old_keep = n_keep - n_new_c
            if n_old_keep > 0:
                old_sel = torch.topk(div[:n_old_c], k=n_old_keep).indices.sort().values
            else:
                old_sel = torch.zeros(0, dtype=torch.long, device=k.device)
            idx = torch.cat([torch.arange(P, device=k.device), old_sel + P,
                             torch.arange(P + n_old_c, tail_start, device=k.device),
                             torch.arange(tail_start, N, device=k.device)])
            ev["cur_kept"] = n_new_c
            self.events.append(ev)
            gi = idx.view(1, 1, -1, 1).expand(B, H, idx.numel(), D)
            return torch.gather(k, 2, gi), torch.gather(v, 2, gi), scores, idx.unsqueeze(0).expand(B, -1)
        return eviction


# ============================================================ strat_shuffled / strat_aligned
def water_fill(caps: List[int], total: int) -> List[int]:
    """Equal quotas q_i <= caps[i], sum q = min(total, sum caps). Index order = frame age (last = most recent);
    the remainder goes +1 to the most recent frames that still have room."""
    n = len(caps)
    q = [0] * n
    left, active = total, sorted(range(n), key=lambda i: caps[i])
    while active and left > 0:
        share = left // len(active)
        if caps[active[0]] <= share:
            i = active.pop(0)
            q[i] = caps[i]
            left -= caps[i]
            continue
        for i in active:
            q[i] = share
        left -= share * len(active)
        for i in sorted(active, reverse=True):          # most recent first
            if left <= 0:
                break
            if q[i] < caps[i]:
                q[i] += 1
                left -= 1
        break
    return q


class StratVariant(CacheTracer):
    """Needs token identities, so it reuses CacheTracer (as anchor_variants.FrameRuleVariant)."""

    def __init__(self, model, mode: str, seed: int = 0, check: bool = False):
        if mode not in STRAT_VARIANTS:
            raise ValueError(mode)
        self.mode, self.seed = mode, int(seed)
        super().__init__(model, out_dir=None, check=check, save_ids_every=0, keep_in_memory=False)

    def _reset_sequence(self):
        super()._reset_sequence()
        self.events: List[dict] = []
        self._rank: Dict[int, torch.Tensor] = {}      # layer -> [n_frames_alloc, n_patch] rank of each patch

    def _ranks(self, layer: int, frames: torch.Tensor, n_patch: int, device) -> torch.Tensor:
        """Rank table of `layer`, covering frames up to max(frames) (lower rank = kept first)."""
        need = int(frames.max()) + 1
        tab = self._rank.get(layer)
        if tab is None or tab.shape[0] < need:
            old = 0 if tab is None else tab.shape[0]
            rows = []
            for f in range(old, max(need, 2 * old)):
                key = (self.seed, layer) if self.mode == "strat_aligned" else (self.seed, layer, f)
                g = torch.Generator(device="cpu").manual_seed(_seed(*key))
                perm = torch.randperm(n_patch, generator=g)
                r = torch.empty(n_patch, dtype=torch.long)
                r[perm] = torch.arange(n_patch)
                rows.append(r)
            new = torch.stack(rows).to(device)
            tab = new if tab is None else torch.cat([tab, new])
            self._rank[layer] = tab
        return tab

    def _make_eviction(self, orig, layer):
        if layer == 0:
            return super()._make_eviction(orig, layer)     # official per-head selection, tracked

        def select(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                   importance_weight=0.5, window_token_count=0):
            out = orig(k, v, cache_budget, num_anchor_tokens, importance_scores=importance_scores,
                       num_new_tokens=num_new_tokens, importance_weight=importance_weight,
                       window_token_count=window_token_count)
            _, _, scores, kept = out
            if kept is None or cache_budget <= num_anchor_tokens:
                return out
            B, H, N, D = k.shape
            P, T, t = int(num_anchor_tokens), self.T, self.frame
            tail, tail_start = _tail(N, cache_budget, P, window_token_count)
            n_keep = kept.shape[1] - P - tail
            if n_keep <= 0:
                return out
            prev = self.ids[layer]
            new = torch.arange(T, device=k.device, dtype=torch.long) + t * T
            if prev is not None and not bool((prev == prev[:1]).all()):
                raise TraceError(f"{self.mode}: frame {t} layer {layer}: heads hold different tokens")
            ids0 = new if prev is None else torch.cat([prev[0].to(k.device), new])
            if ids0.numel() != N:
                raise TraceError(f"{self.mode}: frame {t} layer {layer}: ids {ids0.numel()} != N {N}")
            cand = torch.arange(P, tail_start, device=k.device)
            gid = ids0[cand]
            fr, tok = gid // T, gid % T
            is_cur = fr == t
            keep = torch.zeros(cand.numel(), dtype=torch.bool, device=k.device)
            cur_pos = is_cur.nonzero(as_tuple=True)[0]
            keep[cur_pos[:n_keep]] = True
            left = n_keep - int(keep.sum())
            n_spec = 0
            if left > 0:                                      # past specials, most recent frame first
                sp = (~is_cur & (tok < N_SPECIAL)).nonzero(as_tuple=True)[0]
                sp = sp[torch.argsort(fr[sp], descending=True, stable=True)][:left]
                keep[sp] = True
                n_spec = int(sp.numel())
                left -= n_spec
            quotas, spread = [], 0
            if left > 0:                                      # past patches: equal quota per frame
                pp = (~is_cur & (tok >= N_SPECIAL)).nonzero(as_tuple=True)[0]
                if pp.numel():
                    pf, ptok = fr[pp], tok[pp] - N_SPECIAL
                    uf, inv, caps = torch.unique(pf, return_inverse=True, return_counts=True)   # ascending = oldest first
                    quotas = water_fill(caps.tolist(), left)
                    unc = [a for a, c in zip(quotas, caps.tolist()) if a < c]     # frames not capped by what is left
                    spread = (max(unc) - min(unc)) if unc else 0
                    q = torch.tensor(quotas, device=k.device)
                    rank = self._ranks(layer, uf, T - N_SPECIAL, k.device)[pf, ptok]
                    order = torch.argsort(inv * (T + 1) + rank)          # group by frame, best rank first
                    start = torch.cumsum(caps, 0) - caps
                    within = torch.empty_like(order)
                    within[order] = torch.arange(order.numel(), device=k.device) - start[inv[order]]
                    keep[pp[within < q[inv]]] = True
            sel = cand[keep]
            if sel.numel() != n_keep:
                raise TraceError(f"{self.mode}: frame {t} layer {layer}: kept {sel.numel()} != official {n_keep}")
            idx = torch.cat([torch.arange(P, device=k.device), sel, torch.arange(tail_start, N, device=k.device)])
            kf = fr[keep]
            self.events.append({"kind": "strat", "frame": t, "layer": layer, "budget": int(cache_budget),
                                "n_before": int(N), "n_keep": int(n_keep), "cur_cand": int(is_cur.sum()),
                                "cur_kept_official": int((ids0[kept[0]] // T == t).sum()),
                                "cur_kept": int((kf == t).sum()), "n_specials": n_spec,
                                "n_past_frames": int(torch.unique(kf[kf != t]).numel()),
                                "quota_min": min(quotas) if quotas else 0, "quota_max": max(quotas) if quotas else 0,
                                "quota_spread_uncapped": spread})
            gi = idx.view(1, 1, -1, 1).expand(B, H, idx.numel(), D)
            return torch.gather(k, 2, gi), torch.gather(v, 2, gi), scores, idx.unsqueeze(0).expand(B, -1)
        return super()._make_eviction(select, layer)


# ============================================================ full_logscale
class _ScaledNorm(nn.Module):
    def __init__(self, inner: nn.Module, holder):
        super().__init__()
        self.inner = inner
        object.__setattr__(self, "holder", holder)     # plain reference, not a submodule

    def forward(self, x):
        return self.inner(x) * self.holder.lam


class LogScaleVariant(_Hooks):
    """Requires total_budget = None (no eviction): the caller's job, as for full_cache."""

    def __init__(self, model, mode: str = "full_logscale", seed: int = 0):
        if mode not in SCALE_VARIANTS:
            raise ValueError(mode)
        super().__init__(model)
        self.mode, self.lam = mode, 1.0
        self._norms = []

    def attach(self):
        self._frame_hook()
        for l, blk in enumerate(self.model.aggregator.global_blocks):
            attn = blk.attn
            self._wrap(attn, "forward", lambda orig, l=l: self._make_forward(orig, l))
            self._norms.append((attn, attn.q_norm))
            attn.q_norm = _ScaledNorm(attn.q_norm, self)
        return self

    def detach(self):
        for attn, qn in self._norms:
            attn.q_norm = qn
        self._norms = []
        super().detach()

    def _make_forward(self, orig, layer):
        def forward(x, *args, past_key_values=None, use_cache=False, **kwargs):
            n_cur = x.shape[1]
            past = int(past_key_values[0].shape[2]) if (use_cache and past_key_values is not None) else 0
            n_keys = n_cur + past
            self.lam = max(1.0, math.log(n_keys) / math.log(TRAIN_FRAMES * n_cur)) if use_cache else 1.0
            if layer == 0 and use_cache:
                self.events.append({"kind": "scale", "frame": self.frame, "n_keys": n_keys, "lam": round(self.lam, 5)})
            try:
                return orig(x, *args, past_key_values=past_key_values, use_cache=use_cache, **kwargs)
            finally:
                self.lam = 1.0
        return forward


def install(model, variant: str, seed: int = 0, check: bool = False):
    if variant in SELF_VARIANTS:
        return SelfKeepVariant(model, variant, seed=seed).attach()
    if variant in STRAT_VARIANTS:
        return StratVariant(model, variant, seed=seed, check=check).attach()
    if variant in SCALE_VARIANTS:
        return LogScaleVariant(model, variant, seed=seed).attach()
    raise ValueError(variant)
