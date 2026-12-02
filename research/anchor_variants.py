"""
Ablation variants for OVGGT's memory (anchor protection and eviction selection).

Every variant changes behaviour only through instance-level wrappers that are installed for one
`model.inference` call and removed afterwards; `src/ovggt/` is not modified. Use via `install()`.
CPU verification: research/test_anchor_variants.py.

Variants (B01 = anchor ablation, B02 = eviction headroom; see docs/research_plan.md §8 E0.4):
  official        upstream OVGGT, no hooks.
  no_anchor       history anchors off (strategy 'none'); frame 0 still fully protected.
  id_survivors    fix F1 only: at an anchor event, protect the anchor frame's tokens by identity,
                  chosen among tokens that survived eviction (priority: 5 special tokens, then
                  patches by pooled point confidence = the official ranking). If fewer than `chunk`
                  frame-t tokens survived in a (layer, head), the rest of the zone is filled with the
                  newest non-zone tokens; the shortfall is logged (it is the F2 effect).
  restore_conf    fix F1 + F2 ("write-after-decode" for anchor tokens): the exact official picks
                  (5 special + 47 most confident patches) are protected; picks already evicted are
                  re-inserted from a snapshot of frame t's pre-eviction K/V (same tensors, same RoPE).
  restore_random  as restore_conf, but the 47 patches are uniformly random (specials kept). Tests
                  whether confidence-based selection matters once protection works.
  evict_random    eviction keeps a uniformly random subset of non-anchor candidates (signal-free);
                  per-layer budgets, anchors, window and the score fed to the budget allocator come
                  from the official call, only the token choice changes.
  evict_recent    as evict_random but keeps the newest candidates (sink + sliding window).
  evict_uniform   signal-free, frame-level: same kept count / anchors / window as official, but the other
                  candidates are whole frames evenly spaced in time (dyadic grid, see _uniform_pick).
                  Tests token scoring vs uniform frame writes (SceneBound / Eco3R baseline) at equal budget.
  frame_uniform   evict_uniform fixed (B05 gate): the current frame is always kept whole, then whole past
                  frames on the dyadic time grid. Same kept count / anchors / window as official.
  frame_random    as frame_uniform, past frames in a random order (seeded per (seed, frame); same order
                  in every layer, so layers with larger budgets keep a superset of frames).
  frame_recent    as frame_uniform, newest past frames first (sliding window of whole frames).
                  All frame_* variants log how many current-frame tokens the official call would have kept.
  full_cache      no eviction (total_budget=None); upper bound where it fits in GPU memory.
  uniform_l0off   (B06) frame_uniform with layer 0 left official (per-head), as all B06 variants.
  uniform_prev    (B06) uniform_l0off + the previous frame kept whole right after the current frame
                  (views vs temporal adjacency).
  official_log, official_selfkeep, strat_shuffled, strat_aligned, full_logscale: see structure_variants.py.
  ctx_current, ctx_window8 (gate d, no budget, no history anchors): see context_variants.py.

Anchor-zone layout kept by all variants (same as upstream): [frame 0: T][anchor_1: chunk]...[anchor_n: chunk].
FIFO (max anchors reached) moves the oldest history anchor's chunk to the end of the cache.
restore_*: a pick can be present in some heads and evicted in others (fallback-path layers keep
different tokens per head, F6). To keep one cache length across heads, head h then drops its
(max_present - present_h) oldest non-zone tokens; logged as eq_drop (0 in hybrid-path layers).
"""
import hashlib
from typing import Dict, List, Optional

import torch
import torch.nn.functional as F

from cache_tracer import CacheTracer, N_SPECIAL, TraceError
from ovggt.utils.history_anchor import HistoryAnchorManager

ANCHOR_VARIANTS = ("id_survivors", "restore_conf", "restore_random")
EVICT_VARIANTS = ("evict_random", "evict_recent")
FRAME_VARIANTS = ("evict_uniform",)
FRAME_RULE_VARIANTS = ("frame_uniform", "frame_random", "frame_recent", "uniform_l0off", "uniform_prev")
L0_OFFICIAL = ("uniform_l0off", "uniform_prev")   # B06: layer 0 left official (per-head), like structure_variants
from structure_variants import STRUCT_VARIANTS, install as _install_struct  # noqa: E402  (B06)
from context_variants import CTX_VARIANTS, install as _install_ctx  # noqa: E402  (gate d)
VARIANTS = ("official", "no_anchor") + ANCHOR_VARIANTS + EVICT_VARIANTS + FRAME_VARIANTS + FRAME_RULE_VARIANTS + \
    ("full_cache",) + STRUCT_VARIANTS + CTX_VARIANTS


def _seed(*parts) -> int:
    """Deterministic 63-bit seed from ints (stable across processes, unlike hash())."""
    h = hashlib.sha256(",".join(str(int(p)) for p in parts).encode()).digest()
    return int.from_bytes(h[:8], "little") & ((1 << 63) - 1)


def _stats(x) -> List[float]:
    x = torch.as_tensor(x).float()
    return [round(float(x.min()), 2), round(float(x.mean()), 2), round(float(x.max()), 2)]


# ============================================================ anchor variants
class AnchorVariantTracer(CacheTracer):
    """Reuses CacheTracer's per-head token identities (verified: shadow ids == cache every frame) and
    replaces `Aggregator.sync_anchor_change` with an identity-based version."""

    def __init__(self, model, mode: str, seed: int = 0, check: bool = False):
        if mode not in ANCHOR_VARIANTS:
            raise ValueError(mode)
        self.mode = mode
        self.seed = int(seed)
        super().__init__(model, out_dir=None, check=check, save_ids_every=0, keep_in_memory=False)

    def _reset_sequence(self):
        super()._reset_sequence()
        self._snap: Dict[int, tuple] = {}   # layer -> (k_new, v_new) [B, H, T, D] of the current frame, pre-eviction
        self._conf: Optional[torch.Tensor] = None  # [B, H_img, W_img] point confidence of the current frame
        self.events: List[dict] = []         # one compact record per anchor event

    def attach(self):
        if self._wrapped:
            return self
        super().attach()  # wraps aggregator.forward, eviction (id bookkeeping), sync (-> self._make_sync), camera
        for l, blk in enumerate(self.agg.global_blocks):
            self._wrap(blk.attn, "eviction", lambda orig, l=l: self._make_snapshot(orig, l))
        self._wrap(self.agg, "forward", self._make_frame_start)
        self._wrap(self.model.point_head, "forward", self._make_point_head)
        return self

    # -------------------------------------------------------------- hooks
    def _make_frame_start(self, orig):
        def forward(*args, **kwargs):
            if kwargs.get("use_cache"):
                self._snap = {}
                self._conf = None
            return orig(*args, **kwargs)
        return forward

    def _make_snapshot(self, orig, layer):
        def eviction(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                     importance_weight=0.5, window_token_count=0):
            if self.mode != "id_survivors" and num_new_tokens > 0:
                # legacy single-stage path: k = cat(past, current) -> last num_new_tokens are frame t, tokens 0..T-1
                self._snap[layer] = (k[:, :, -num_new_tokens:].clone(), v[:, :, -num_new_tokens:].clone())
            return orig(k, v, cache_budget, num_anchor_tokens, importance_scores=importance_scores,
                        num_new_tokens=num_new_tokens, importance_weight=importance_weight,
                        window_token_count=window_token_count)
        return eviction

    def _make_point_head(self, orig):
        def forward(*args, **kwargs):
            out = orig(*args, **kwargs)
            if isinstance(out, tuple) and len(out) == 2 and out[1].dim() == 4:
                self._conf = out[1][:, 0].detach()  # the tensor ovggt.inference passes to _select_anchor_token_indices
            return out
        return forward

    # ------------------------------------------------------- token choice
    def _priority(self, sel: torch.Tensor) -> torch.Tensor:
        """Full ranking of frame t's T tokens: the official picks `sel` first (in their order), then the
        remaining patches by confidence pooled exactly as ovggt.inference._select_anchor_token_indices."""
        gh, gw = self.grid
        pooled = F.adaptive_avg_pool2d(self._conf[:1].unsqueeze(1), (gh, gw)).reshape(-1)
        order = torch.argsort(pooled, descending=True).to(sel.device) + N_SPECIAL
        prio = torch.cat([sel, order[~torch.isin(order, sel)]])
        if prio.numel() != gh * gw + N_SPECIAL:
            raise RuntimeError("priority ranking is not a permutation of the frame's tokens")
        return prio

    def _wanted(self, sel: torch.Tensor, T: int) -> torch.Tensor:
        """Token indices (0..T-1) to protect for restore_* variants, length chunk."""
        if self.mode == "restore_conf":
            return sel
        g = torch.Generator(device="cpu").manual_seed(_seed(self.seed, self.frame, 7))
        n_patch = sel.numel() - N_SPECIAL
        patches = torch.randperm(T - N_SPECIAL, generator=g)[:n_patch] + N_SPECIAL
        return torch.cat([torch.arange(N_SPECIAL), patches]).to(sel.device)

    # --------------------------------------------------------------- sync
    def _make_sync(self, orig):
        def sync(past_key_values, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
                 anchor_token_indices=None, is_fifo=False):
            t, T = self.frame, tokens_per_frame
            if anchor_token_indices is None:
                raise RuntimeError("anchor variants need anchor_token_indices (point head present)")
            sel = anchor_token_indices[0].long()
            sel = sel[(sel >= 0) & (sel < T)]
            chunk = int(sel.numel())
            if sel[:N_SPECIAL].tolist() != list(range(N_SPECIAL)):
                raise RuntimeError("expected the 5 special tokens first in the official picks")
            self.anchor_chunk = chunk
            n_live_before = len(self.anchors)
            zone_old = T + n_live_before * chunk
            n_live_after = n_live_before if is_fifo else n_live_before + 1
            if anchor_token_count != T + n_live_after * chunk:
                raise RuntimeError(f"anchor zone mismatch: P={anchor_token_count}, expected {T + n_live_after * chunk}")

            if self.mode == "id_survivors":
                prio = self._priority(sel)
                rank = torch.empty(T, dtype=torch.long, device=prio.device)
                rank[prio] = torch.arange(T, device=prio.device)
            else:
                wanted = self._wanted(sel, T)

            layers = []
            for l in range(self.depth):
                kv, ids = past_key_values[l], self.ids[l]
                if kv is None or ids is None:
                    continue
                k, v = kv
                B, Hh, N, D = k.shape
                if B != 1:
                    raise RuntimeError("anchor variants support B=1")
                if self.mode == "id_survivors" and N - zone_old < chunk:
                    # too few non-zone slots to fill the chunk (not expected: real layer budgets >> zone)
                    layers.append({"layer": l, "skipped": True})
                    continue
                dev = k.device
                ids = ids.to(dev)
                keep_front = torch.arange(zone_old, device=dev)
                demoted = torch.empty(0, dtype=torch.long, device=dev)
                if is_fifo:
                    demoted = torch.arange(T, T + chunk, device=dev)
                    keep_front = torch.cat([torch.arange(T, device=dev), torch.arange(T + chunk, zone_old, device=dev)])
                rest_slots = torch.arange(zone_old, N, device=dev)
                rec = {"layer": l, "skipped": False}

                if self.mode == "id_survivors":
                    rank_d = rank.to(dev)
                    orders, short, n_cur = [], [], []
                    for h in range(Hh):
                        r_ids = ids[h, zone_old:]
                        is_cur = (r_ids // T) == t
                        cur_slots = rest_slots[is_cur]
                        chosen = cur_slots[torch.argsort(rank_d[r_ids[is_cur] % T])][:chunk]
                        n_cur.append(int(is_cur.sum()))
                        s = chunk - chosen.numel()
                        short.append(s)
                        if s > 0:  # fill with the newest non-zone, not-yet-chosen slots
                            free = rest_slots[~torch.isin(rest_slots, chosen)]
                            chosen = torch.cat([chosen, free[-s:]])
                        others = rest_slots[~torch.isin(rest_slots, chosen)]
                        orders.append(torch.cat([keep_front, chosen, others, demoted]))
                    order = torch.stack(orders)                               # [H, N]
                    gi = order.view(1, Hh, N, 1).expand(1, Hh, N, D)
                    k_new, v_new = torch.gather(k, 2, gi), torch.gather(v, 2, gi)
                    ids_new = torch.gather(ids, 1, order)
                    rec.update({"cur_survivors": _stats(n_cur), "shortfall": _stats(short)})
                else:
                    want = wanted.to(dev)
                    want_ids = want + t * T                                   # [chunk]
                    snap = self._snap.get(l)
                    per_head, n_present = [], []
                    for h in range(Hh):
                        hit = ids[h, zone_old:].unsqueeze(0) == want_ids.unsqueeze(1)   # [chunk, N_rest]
                        has = hit.any(1)
                        pos = torch.full((chunk,), -1, dtype=torch.long, device=dev)
                        pos[has] = rest_slots[hit[has].long().argmax(1)]
                        per_head.append((pos, has))
                        n_present.append(int(has.sum()))
                    n_present_max = max(n_present)
                    if snap is None and min(n_present) < chunk:
                        raise RuntimeError(f"layer {l}: picks missing but no snapshot (eviction not called?)")
                    if snap is None:
                        src_k, src_v, src_ids = k, v, ids
                    else:                                                     # snapshot token j at slot N + j
                        src_k = torch.cat([k, snap[0].to(k.dtype)], dim=2)
                        src_v = torch.cat([v, snap[1].to(v.dtype)], dim=2)
                        src_ids = torch.cat([ids, (torch.arange(T, device=dev) + t * T).unsqueeze(0).expand(Hh, T)], dim=1)
                    orders, drops = [], []
                    for pos, has in per_head:
                        chosen = torch.where(has, pos, N + want)              # in cache -> move, else snapshot
                        others = rest_slots[~torch.isin(rest_slots, pos[has])]
                        d = n_present_max - int(has.sum())                    # equalise length across heads
                        drops.append(d)
                        orders.append(torch.cat([keep_front, chosen, others[d:], demoted]))
                    order = torch.stack(orders)                               # [H, N + chunk - n_present_max]
                    M = order.shape[1]
                    gi = order.view(1, Hh, M, 1).expand(1, Hh, M, D)
                    k_new, v_new = torch.gather(src_k, 2, gi), torch.gather(src_v, 2, gi)
                    ids_new = torch.gather(src_ids, 1, order)
                    rec.update({"present": _stats(n_present), "restored": _stats([chunk - p for p in n_present]),
                                "eq_drop": _stats(drops)})
                past_key_values[l] = (k_new, v_new)
                self.ids[l] = ids_new
                zone_new = ids_new[:, anchor_token_count - chunk:anchor_token_count]
                rec["zone_from_t"] = _stats(((zone_new // T) == t).sum(1))   # chunk = fully protected
                layers.append(rec)

            if is_fifo and self.anchors:
                self.anchors.pop(0)
            self.anchors.append(t)
            self.events.append({"frame": t, "is_fifo": bool(is_fifo), "P": int(anchor_token_count),
                                "chunk": chunk, "anchors_after": list(self.anchors), "layers": layers})
            if self._cur is not None:
                self._cur["anchor_event"] = {"frame": t, "is_fifo": bool(is_fifo)}
            return past_key_values
        return sync


# =========================================================== eviction variants
class EvictionVariant:
    """Replaces only the token choice of Attention.eviction; budget, anchors, window and the returned
    score come from the official call (so the per-layer budget allocator is unchanged)."""

    def __init__(self, model, mode: str, seed: int = 0):
        if mode not in EVICT_VARIANTS:
            raise ValueError(mode)
        self.model, self.mode, self.seed = model, mode, int(seed)
        self.frame = -1
        self.events: List[dict] = []
        self._wrapped = []

    def _wrap(self, obj, name, factory):
        had_own = name in obj.__dict__
        prev = getattr(obj, name)
        setattr(obj, name, factory(prev))
        self._wrapped.append((obj, name, had_own, prev))

    def attach(self):
        agg = self.model.aggregator

        def frame_fwd(orig):
            def forward(*args, **kwargs):
                if kwargs.get("use_cache"):
                    self.frame = int(kwargs.get("past_frame_idx", 0))
                return orig(*args, **kwargs)
            return forward

        self._wrap(agg, "forward", frame_fwd)
        for l, blk in enumerate(agg.global_blocks):
            self._wrap(blk.attn, "eviction", lambda orig, l=l: self._make_eviction(orig, l))
        return self

    def detach(self):
        for obj, name, had_own, prev in reversed(self._wrapped):
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)
        self._wrapped = []

    def _make_eviction(self, orig, layer):
        def eviction(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                     importance_weight=0.5, window_token_count=0):
            out = orig(k, v, cache_budget, num_anchor_tokens, importance_scores=importance_scores,
                       num_new_tokens=num_new_tokens, importance_weight=importance_weight,
                       window_token_count=window_token_count)
            _, _, scores, kept = out
            if kept is None or cache_budget <= num_anchor_tokens:
                return out
            B, H, N, D = k.shape
            # same tail arithmetic as Attention.eviction
            wtc = max(0 if window_token_count is None else int(window_token_count), 0)
            tail = min(wtc, max(cache_budget - num_anchor_tokens, 0), max(N - num_anchor_tokens, 0))
            tail_start = N - tail if tail > 0 else N
            n_cand_keep = kept.shape[1] - num_anchor_tokens - tail
            if n_cand_keep <= 0:
                return out
            cand = torch.arange(num_anchor_tokens, tail_start, device=k.device)
            if n_cand_keep > cand.numel():
                raise RuntimeError("eviction variant: more kept candidates than candidates")
            if self.mode == "evict_recent":
                sel = cand[-n_cand_keep:]
            else:
                g = torch.Generator(device="cpu").manual_seed(_seed(self.seed, self.frame, layer))
                sel = cand[torch.randperm(cand.numel(), generator=g)[:n_cand_keep].to(k.device).sort().values]
            idx = torch.cat([torch.arange(num_anchor_tokens, device=k.device), sel,
                             torch.arange(tail_start, N, device=k.device)])
            gi = idx.view(1, 1, -1, 1).expand(B, H, idx.numel(), D)
            return torch.gather(k, 2, gi), torch.gather(v, 2, gi), scores, idx.unsqueeze(0).expand(B, -1)
        return eviction


# ==================================================== frame-uniform eviction
def _uniform_pick(frames: torch.Tensor, n_keep: int) -> torch.Tensor:
    """frames: [n] frame index of each candidate slot. Returns sorted positions (into `frames`) of n_keep
    slots. Frames are ranked by the 2-adic valuation of their index (largest power of two dividing it;
    frame 0 first), ties newest first, so any prefix of the ranking is evenly spaced in time and the kept
    set stays nested as the budget shrinks. Whole frames are taken in rank order; the first frame that does
    not fit keeps an evenly strided subset of its slots."""
    if n_keep >= frames.numel():
        return torch.arange(frames.numel(), device=frames.device)
    uniq = torch.unique(frames).tolist()
    level = {f: (64 if f == 0 else (f & -f).bit_length() - 1) for f in uniq}
    order = sorted(uniq, key=lambda f: (-level[f], -f))
    picked, left = [], n_keep
    for f in order:
        if left <= 0:
            break
        pos = (frames == f).nonzero(as_tuple=True)[0]
        if pos.numel() <= left:
            picked.append(pos)
            left -= pos.numel()
        else:
            picked.append(pos[(torch.arange(left, device=pos.device) * pos.numel()) // left])
            left = 0
    return torch.cat(picked).sort().values


class UniformFrameVariant(CacheTracer):
    """evict_uniform. Needs token identities, so it reuses CacheTracer (verified: shadow ids == cache).
    Kept count, anchor zone, recent window and the score for the budget allocator come from the official
    call; only the choice among the other candidates changes. Same slots in every head."""

    def __init__(self, model, seed: int = 0, check: bool = False):
        self.seed = int(seed)  # unused (deterministic); kept for a uniform install() signature
        super().__init__(model, out_dir=None, check=check, save_ids_every=0, keep_in_memory=False)

    def _reset_sequence(self):
        super()._reset_sequence()
        self.events: List[dict] = []

    def _make_eviction(self, orig, layer):
        def select(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                   importance_weight=0.5, window_token_count=0):
            out = orig(k, v, cache_budget, num_anchor_tokens, importance_scores=importance_scores,
                       num_new_tokens=num_new_tokens, importance_weight=importance_weight,
                       window_token_count=window_token_count)
            _, _, scores, kept = out
            if kept is None or cache_budget <= num_anchor_tokens:
                return out
            B, H, N, D = k.shape
            wtc = max(0 if window_token_count is None else int(window_token_count), 0)
            tail = min(wtc, max(cache_budget - num_anchor_tokens, 0), max(N - num_anchor_tokens, 0))
            tail_start = N - tail if tail > 0 else N
            n_keep = kept.shape[1] - num_anchor_tokens - tail
            if n_keep <= 0:
                return out
            prev = self.ids[layer]
            new = torch.arange(self.T, device=k.device, dtype=torch.long) + self.frame * self.T
            if prev is not None and not bool((prev == prev[:1]).all()):
                raise TraceError(f"evict_uniform: frame {self.frame} layer {layer}: heads hold different tokens")
            ids0 = new if prev is None else torch.cat([prev[0].to(k.device), new])
            if ids0.numel() != N:
                raise TraceError(f"evict_uniform: frame {self.frame} layer {layer}: ids {ids0.numel()} != N {N}")
            cand = torch.arange(num_anchor_tokens, tail_start, device=k.device)
            sel = cand[_uniform_pick(ids0[cand] // self.T, n_keep)]
            idx = torch.cat([torch.arange(num_anchor_tokens, device=k.device), sel,
                             torch.arange(tail_start, N, device=k.device)])
            gi = idx.view(1, 1, -1, 1).expand(B, H, idx.numel(), D)
            return torch.gather(k, 2, gi), torch.gather(v, 2, gi), scores, idx.unsqueeze(0).expand(B, -1)
        return super()._make_eviction(select, layer)


def _pick_in_order(frames: torch.Tensor, n_keep: int, order: List[int]) -> torch.Tensor:
    """frames: [n] frame index of each candidate slot. Takes whole frames in `order`; the first frame that
    does not fit keeps an evenly strided subset of its slots. Returns sorted positions into `frames`."""
    if n_keep >= frames.numel():
        return torch.arange(frames.numel(), device=frames.device)
    picked, left = [], n_keep
    for f in order:
        if left <= 0:
            break
        pos = (frames == f).nonzero(as_tuple=True)[0]
        if pos.numel() == 0:
            continue
        if pos.numel() <= left:
            picked.append(pos)
            left -= pos.numel()
        else:
            picked.append(pos[(torch.arange(left, device=pos.device) * pos.numel()) // left])
            left = 0
    return torch.cat(picked).sort().values


def _frame_order(mode: str, past: List[int], cur: int, seed: int) -> List[int]:
    """Current frame first, then past frames by rule."""
    if mode in ("frame_uniform", "uniform_l0off", "uniform_prev"):
        lv = {f: (64 if f == 0 else (f & -f).bit_length() - 1) for f in past}
        rest = sorted(past, key=lambda f: (-lv[f], -f))
        if mode == "uniform_prev" and (cur - 1) in past:          # previous frame right after the current one
            rest = [cur - 1] + [f for f in rest if f != cur - 1]
    elif mode == "frame_recent":
        rest = sorted(past, reverse=True)
    elif mode == "frame_random":
        g = torch.Generator(device="cpu").manual_seed(_seed(seed, cur))
        perm = torch.randperm(len(past), generator=g).tolist()
        rest = [sorted(past)[i] for i in perm]
    else:
        raise ValueError(mode)
    return [cur] + rest


class FrameRuleVariant(CacheTracer):
    """frame_uniform / frame_random / frame_recent (see module docstring). Reuses CacheTracer's identities.
    Only the choice among non-anchor, non-window candidates changes; the current frame is kept first."""

    def __init__(self, model, mode: str, seed: int = 0, check: bool = False):
        if mode not in FRAME_RULE_VARIANTS:
            raise ValueError(mode)
        self.mode, self.seed = mode, int(seed)
        super().__init__(model, out_dir=None, check=check, save_ids_every=0, keep_in_memory=False)

    def _reset_sequence(self):
        super()._reset_sequence()
        self.events: List[dict] = []
        self._order = None   # (frame, order) cache: same order for every layer of a frame

    def _make_eviction(self, orig, layer):
        if layer == 0 and self.mode in L0_OFFICIAL:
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
            wtc = max(0 if window_token_count is None else int(window_token_count), 0)
            tail = min(wtc, max(cache_budget - num_anchor_tokens, 0), max(N - num_anchor_tokens, 0))
            tail_start = N - tail if tail > 0 else N
            n_keep = kept.shape[1] - num_anchor_tokens - tail
            if n_keep <= 0:
                return out
            prev = self.ids[layer]
            new = torch.arange(self.T, device=k.device, dtype=torch.long) + self.frame * self.T
            if prev is not None and not bool((prev == prev[:1]).all()):
                raise TraceError(f"{self.mode}: frame {self.frame} layer {layer}: heads hold different tokens")
            ids0 = new if prev is None else torch.cat([prev[0].to(k.device), new])
            if ids0.numel() != N:
                raise TraceError(f"{self.mode}: frame {self.frame} layer {layer}: ids {ids0.numel()} != N {N}")
            cand = torch.arange(num_anchor_tokens, tail_start, device=k.device)
            fr = ids0[cand] // self.T
            if self._order is None or self._order[0] != self.frame:
                past = sorted(set(fr.tolist()) - {self.frame})
                self._order = (self.frame, _frame_order(self.mode, past, self.frame, self.seed))
            order = [f for f in self._order[1] if bool((fr == f).any())]
            sel = cand[_pick_in_order(fr, n_keep, order)]
            idx = torch.cat([torch.arange(num_anchor_tokens, device=k.device), sel,
                             torch.arange(tail_start, N, device=k.device)])
            cur_off = int((ids0[cand] // self.T == self.frame).sum())
            self.events.append({"frame": self.frame, "layer": layer, "n_keep": int(n_keep),
                                "cur_cand": cur_off,
                                "cur_kept_official": int((ids0[kept[0]] // self.T == self.frame).sum()),
                                "cur_kept": int((ids0[sel] // self.T == self.frame).sum()),
                                "n_past_frames": len({f for f in (ids0[sel] // self.T).tolist()} - {self.frame})})
            gi = idx.view(1, 1, -1, 1).expand(B, H, idx.numel(), D)
            return torch.gather(k, 2, gi), torch.gather(v, 2, gi), scores, idx.unsqueeze(0).expand(B, -1)
        return super()._make_eviction(select, layer)


# ================================================================== install
class _Null:
    def __init__(self):
        self.events: List[dict] = []

    def attach(self):
        return self

    def detach(self):
        pass


def inference_overrides(variant: str) -> dict:
    """Keyword overrides for OVGGT.inference (everything else = official defaults)."""
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant {variant}; choose from {VARIANTS}")
    return {"history_anchor_strategy": "none"} if variant == "no_anchor" or variant in CTX_VARIANTS else {}


def install(model, variant: str, seed: int = 0, check: bool = False):
    """Attach the hooks for `variant`; returns an object with .detach() and .events.
    full_cache needs the caller to set model.total_budget = None."""
    if variant in ANCHOR_VARIANTS:
        return AnchorVariantTracer(model, variant, seed=seed, check=check).attach()
    if variant in EVICT_VARIANTS:
        return EvictionVariant(model, variant, seed=seed).attach()
    if variant in FRAME_VARIANTS:
        return UniformFrameVariant(model, seed=seed, check=check).attach()
    if variant in FRAME_RULE_VARIANTS:
        return FrameRuleVariant(model, variant, seed=seed, check=check).attach()
    if variant in STRUCT_VARIANTS:
        return _install_struct(model, variant, seed=seed, check=check)
    if variant in CTX_VARIANTS:
        return _install_ctx(model, variant, seed=seed, check=check)
    inference_overrides(variant)  # validates the name
    return _Null()


class AnchorLog:
    """Records registered history-anchor frames (class-level wrap; behaviour unchanged)."""

    def __init__(self):
        self.frames: List[int] = []
        self._orig = None

    def __enter__(self):
        self._orig = HistoryAnchorManager.register_anchor
        log = self

        def register_anchor(mgr, frame_idx):
            log.frames.append(int(frame_idx))
            return log._orig(mgr, frame_idx)

        HistoryAnchorManager.register_anchor = register_anchor
        return self

    def __exit__(self, *exc):
        HistoryAnchorManager.register_anchor = self._orig
