"""
Cache-trace instrumentation for OVGGT (design: 3d_project/docs/cache_trace_design.md).

Tracks the identity of every token held in each global layer's KV cache, frame by frame,
WITHOUT changing any eviction or anchor decision. Nothing in src/ovggt/ is edited: the tracer
wraps methods on the model *instances* (and one HistoryAnchorManager class attribute) and
restores them on detach().

Token identity:  gid = frame * T + tok,  T = tokens per frame (1041 at 518x392),
tok 0 = camera, 1..4 = register, 5.. = patch (row, col) = divmod(tok - 5, grid_w).

Usage:
    tracer = CacheTracer(model, out_dir)
    with tracer:
        model.inference(frames, cache_results=False)
"""

import json
import os
import time
from typing import Dict, List, Optional

import numpy as np
import torch

from ovggt.utils.history_anchor import HistoryAnchorManager

N_SPECIAL = 5  # camera (1) + register (4)


class TraceError(RuntimeError):
    """The shadow token identities no longer match the real cache."""


def _stats(x: torch.Tensor) -> List[float]:
    """min / mean / max over heads of a per-head count."""
    x = x.float()
    return [int(x.min().item()), round(float(x.mean().item()), 2), int(x.max().item())]


class CacheTracer:
    def __init__(
        self,
        model,
        out_dir: Optional[str] = None,
        check: bool = True,
        save_ids_every: int = 1,
        keep_in_memory: bool = False,
    ):
        agg = model.aggregator
        if getattr(model, "intra_frame_keep_ratio", 1.0) < 1.0 or agg.intra_frame_keep_ratio < 1.0:
            raise ValueError("CacheTracer supports only the default single-stage path (intra_frame_keep_ratio=1.0)")
        self.model = model
        self.agg = agg
        self.depth = agg.depth
        self.H = agg.global_blocks[0].attn.num_heads
        self.check = check
        self.save_ids_every = max(int(save_ids_every), 0)
        self.keep_in_memory = keep_in_memory
        self.out_dir = out_dir

        self.records: List[dict] = []        # per-frame records (only if keep_in_memory)
        self.anchor_records: List[dict] = []  # per (anchor event, layer) records (only if keep_in_memory)
        self._wrapped = []                    # (obj, name, had_own_attr, previous)
        self._cls_orig = None
        self._f_frames = None
        self._f_anchor = None
        self._reset_sequence()

    # ------------------------------------------------------------------ state
    def _reset_sequence(self):
        self.ids: List[Optional[torch.Tensor]] = [None] * self.depth  # [H, N_l] int64, slot-aligned with the cache
        self.frame = -1
        self.T = None
        self.grid = None
        self.anchors: List[int] = []   # live history-anchor frames (FIFO), mirrors HistoryAnchorManager
        self.anchor_chunk = None       # tokens promoted per anchor (52 by default)
        self._cur = None               # record of the frame in progress
        self._evict: Dict[int, dict] = {}
        self._coverage = None
        self._cam_len = None
        self._t_start = None

    # --------------------------------------------------------------- attach
    def _wrap(self, obj, name, factory):
        had_own = name in obj.__dict__
        prev = getattr(obj, name)
        setattr(obj, name, factory(prev))
        self._wrapped.append((obj, name, had_own, prev))

    def attach(self):
        if self._wrapped:
            return self
        if self.out_dir:
            os.makedirs(self.out_dir, exist_ok=True)
            if self.save_ids_every:
                os.makedirs(os.path.join(self.out_dir, "ids"), exist_ok=True)
            self._f_frames = open(os.path.join(self.out_dir, "trace_frames.jsonl"), "w")
            self._f_anchor = open(os.path.join(self.out_dir, "anchor_events.jsonl"), "w")

        self._wrap(self.agg, "forward", self._make_agg_forward)
        for l, blk in enumerate(self.agg.global_blocks):
            self._wrap(blk.attn, "eviction", lambda orig, l=l: self._make_eviction(orig, l))
        self._wrap(self.agg, "sync_anchor_change", self._make_sync)
        if getattr(self.model, "camera_head", None) is not None:
            self._wrap(self.model.camera_head, "forward", self._make_cam_forward)

        orig_cov = HistoryAnchorManager.should_become_anchor_coverage
        tracer = self

        def cov(mgr, frame_idx, current_depth, current_pose):
            out = orig_cov(mgr, frame_idx, current_depth, current_pose)
            tracer._coverage = {"value": float(out[3]), "register": bool(out[0]), "fifo": bool(out[1]), "reason": out[2]}
            return out

        self._cls_orig = orig_cov
        HistoryAnchorManager.should_become_anchor_coverage = cov
        return self

    def detach(self):
        for obj, name, had_own, prev in reversed(self._wrapped):
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)
        self._wrapped = []
        if self._cls_orig is not None:
            HistoryAnchorManager.should_become_anchor_coverage = self._cls_orig
            self._cls_orig = None

    def close(self):
        self._flush()
        self.detach()
        for f in (self._f_frames, self._f_anchor):
            if f is not None:
                f.close()
        self._f_frames = self._f_anchor = None

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.close()
        return False

    # ------------------------------------------------------ hook: aggregator
    def _make_agg_forward(self, orig):
        def forward(images, past_key_values=None, use_cache=False, past_frame_idx=0, total_budget=0,
                    anchor_token_count=None, importance_weight=0.5, window_token_count=0):
            if not use_cache:
                return orig(images, past_key_values=past_key_values, use_cache=use_cache,
                            past_frame_idx=past_frame_idx, total_budget=total_budget,
                            anchor_token_count=anchor_token_count, importance_weight=importance_weight,
                            window_token_count=window_token_count)
            self._flush()  # finalise the previous frame (its anchor sync has run by now)
            t = int(past_frame_idx)
            if t == 0 or all(kv is None for kv in past_key_values):
                self._reset_sequence()
            B, S, _, Hh, Ww = images.shape
            if B != 1 or S != 1:
                raise ValueError(f"CacheTracer expects B=1, S=1 per call, got B={B}, S={S}")
            p = self.agg.patch_size
            self.grid = (Hh // p, Ww // p)
            self.T = N_SPECIAL + self.grid[0] * self.grid[1]
            self.frame = t
            self._evict = {}
            self._coverage = None
            self._cam_len = None
            budgets = self.agg._calculate_dynamic_budgets(total_budget)  # pure function of last_scores
            n_prev = [0 if x is None else int(x.shape[1]) for x in self.ids]
            self._cur = {
                "frame": t,
                "T": self.T,
                "total_budget": None if total_budget is None else int(total_budget),
                "budget": None if budgets is None else [int(b) for b in budgets.tolist()],
                "last_scores_in": [round(float(s), 5) for s in self.agg.last_scores.tolist()],
                "protected_in": None if anchor_token_count is None else int(anchor_token_count),
                "n_prev": n_prev,
            }
            self._t_start = time.perf_counter()

            out = orig(images, past_key_values=past_key_values, use_cache=use_cache,
                       past_frame_idx=past_frame_idx, total_budget=total_budget,
                       anchor_token_count=anchor_token_count, importance_weight=importance_weight,
                       window_token_count=window_token_count)
            kv = out[2]
            self._apply_frame(kv)
            return out
        return forward

    def _apply_frame(self, kv):
        t, T, H = self.frame, self.T, self.H
        dev = kv[0][0].device
        new = (torch.arange(T, device=dev, dtype=torch.long) + t * T).unsqueeze(0).expand(H, T)
        path, n_before, n_after, protected = [], [], [], []
        for l in range(self.depth):
            prev = self.ids[l]
            full = new.clone() if prev is None else torch.cat([prev.to(dev), new], dim=1)
            rec = self._evict.get(l)
            if rec is None:
                path.append("none")
                n_before.append(int(full.shape[1]))
                protected.append(None)
            else:
                path.append(rec["path"])
                n_before.append(rec["n_before"])
                protected.append(rec["protected"])
                if rec["n_before"] != full.shape[1]:
                    raise TraceError(f"frame {t} layer {l}: eviction saw N={rec['n_before']}, shadow has {full.shape[1]}")
                if rec["slots"] is not None:
                    full = torch.gather(full, 1, rec["slots"])
            n_real = int(kv[l][0].shape[2])
            if full.shape[1] != n_real:
                raise TraceError(f"frame {t} layer {l}: shadow ids N={full.shape[1]} but cache N={n_real}")
            self.ids[l] = full
            n_after.append(n_real)
        self._cur.update({"path": path, "n_before": n_before, "n_after": n_after, "protected": protected})

    # ------------------------------------------------------- hook: eviction
    @staticmethod
    def _predict_path(N, cache_budget, num_anchor_tokens, importance_scores, num_new_tokens, window_token_count):
        """Same branch logic as Attention.eviction (attention.py:128-189)."""
        if N <= cache_budget:
            return "keep_all"
        if cache_budget <= num_anchor_tokens:
            return "anchors_only"
        wtc = max(0 if window_token_count is None else int(window_token_count), 0)
        tail = min(wtc, max(cache_budget - num_anchor_tokens, 0), max(N - num_anchor_tokens, 0))
        n_cand = (N - tail if tail > 0 else N) - num_anchor_tokens
        keep = min(max(cache_budget - num_anchor_tokens - tail, 0), n_cand)
        n_new_c = max(num_new_tokens - tail, 0)
        n_old_c = max(n_cand - n_new_c, 0)
        if keep >= n_cand:
            return "keep_all"
        if keep <= 0:
            return "anchors_only"
        imp = importance_scores
        if imp is not None and n_new_c > 0:
            imp = imp[:, :n_new_c]
        hybrid = imp is not None and imp.shape[1] == n_new_c and n_new_c > 0 and n_old_c > 0
        return "hybrid" if hybrid else "fallback"

    def _make_eviction(self, orig, layer):
        def eviction(k, v, cache_budget, num_anchor_tokens, importance_scores=None, num_new_tokens=0,
                     importance_weight=0.5, window_token_count=0):
            kw = dict(importance_scores=importance_scores, num_new_tokens=num_new_tokens,
                      importance_weight=importance_weight, window_token_count=window_token_count)
            out = orig(k, v, cache_budget, num_anchor_tokens, **kw)
            fk, _, _, kept = out
            B, H, N, D = k.shape
            path = self._predict_path(N, cache_budget, num_anchor_tokens, importance_scores,
                                      num_new_tokens, window_token_count)
            if kept is None:
                slots = None
                if fk.shape[2] != N:
                    raise TraceError(f"layer {layer}: eviction returned no indices but changed N {N}->{fk.shape[2]}")
            elif path == "fallback":
                # Per-head selection: replay the same call with v = slot numbers; gather moves them like v.
                slot_v = torch.arange(N, device=k.device, dtype=torch.float32).view(1, 1, N, 1).expand(B, H, N, D)
                _, slot_out, _, _ = orig(k, slot_v, cache_budget, num_anchor_tokens, **kw)
                slots = slot_out[0, :, :, 0].round().long()
                if not torch.equal(slots[0], kept[0].long()):
                    raise TraceError(f"layer {layer}: replayed head-0 slots differ from kept_indices")
            else:
                slots = kept[0].long().unsqueeze(0).expand(H, -1).contiguous()
            if self.check and slots is not None:
                ref = torch.gather(k, 2, slots.unsqueeze(0).unsqueeze(-1).expand(B, H, slots.shape[1], D))
                if not torch.equal(ref, fk):
                    raise TraceError(f"frame {self.frame} layer {layer} ({path}): gather(k, slots) != evicted k")
            self._evict[layer] = {"path": path, "n_before": int(N), "budget": int(cache_budget),
                                  "protected": int(num_anchor_tokens), "slots": slots}
            return out
        return eviction

    # ---------------------------------------------------- hook: anchor sync
    def _make_sync(self, orig):
        def sync(past_key_values, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
                 anchor_token_indices=None, is_fifo=False):
            t, T = self.frame, tokens_per_frame
            if anchor_token_indices is not None:
                sel = anchor_token_indices[0].long()
            else:
                sel = torch.arange(max(int(T * anchor_keep_ratio), 1))
            sel = sel[(sel >= 0) & (sel < T)]
            chunk = int(sel.numel())
            self.anchor_chunk = chunk

            pre = []
            for l in range(self.depth):
                ids = self.ids[l]
                if ids is None:
                    pre.append(None)
                    continue
                N = ids.shape[1]
                nfs = N - T
                d = {"layer": l, "N": int(N), "new_frame_start": int(nfs)}
                s = sel.to(ids.device)
                cur = (ids // T) == t
                d["cur_total"] = _stats(cur.sum(1))
                if nfs >= 0:
                    promoted = ids[:, nfs + s]                     # what sync takes as "the new frame's" tokens
                    d["promoted_exact"] = _stats(torch.isin(promoted, s + t * T).sum(1))  # intended tokens that end up protected
                    d["promoted_from_current"] = _stats(((promoted // T) == t).sum(1))     # any token of frame t
                    fr, cnt = torch.unique(promoted // T, return_counts=True)
                    d["promoted_frames"] = {str(int(a)): round(int(b) / ids.shape[0], 2) for a, b in zip(fr, cnt)}
                    d["promoted_special_from_current"] = _stats(((promoted[:, :N_SPECIAL] // T) == t).sum(1))
                    d["cur_in_window"] = _stats(cur[:, nfs:].sum(1))
                intended = (s + t * T)
                d["intended_in_cache"] = _stats(torch.isin(ids, intended).sum(1))
                pre.append(d)

            if self.out_dir and self.save_ids_every:  # cache ids right before sync, for research/explain_anchor.py
                np.savez_compressed(os.path.join(self.out_dir, "ids", f"anchor_pre_frame_{t:06d}.npz"), T=np.int32(T),
                                    grid=np.array(self.grid, dtype=np.int32),
                                    **{f"L{l:02d}": x.to(torch.int32).cpu().numpy() for l, x in enumerate(self.ids) if x is not None})
            pre_k = [None if kv is None else kv[0] for kv in past_key_values]
            out = orig(past_key_values, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
                       anchor_token_indices=anchor_token_indices, is_fifo=is_fifo)

            # Replay the original method on slot numbers to get the exact permutation per layer.
            shadow = []
            for l in range(self.depth):
                if self.ids[l] is None:
                    shadow.append(None)
                    continue
                Hh, N = self.ids[l].shape
                sl = torch.arange(N, device=self.ids[l].device).view(1, 1, N, 1).expand(1, Hh, N, 1).contiguous()
                shadow.append((sl, sl))
            idx = None if anchor_token_indices is None else anchor_token_indices.to(self.ids[0].device)
            shadow = orig(shadow, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
                          anchor_token_indices=idx, is_fifo=is_fifo)

            if is_fifo and self.anchors:
                self.anchors.pop(0)
            self.anchors.append(t)
            live = torch.tensor([0] + self.anchors, device=self.ids[0].device)

            for l in range(self.depth):
                if self.ids[l] is None:
                    continue
                perm = shadow[l][0][0, :, :, 0]                   # [H, N]
                ids_new = torch.gather(self.ids[l], 1, perm)
                k_new = out[l][0]
                if k_new.shape[2] != perm.shape[1]:
                    raise TraceError(f"sync layer {l}: cache N={k_new.shape[2]} vs shadow N={perm.shape[1]}")
                if self.check:
                    Bk, Hk, Nk, Dk = pre_k[l].shape
                    if perm.shape[0] == 1:
                        perm_k = perm.expand(Hk, -1)
                    else:
                        perm_k = perm
                    ref = torch.gather(pre_k[l], 2, perm_k.unsqueeze(0).unsqueeze(-1).expand(Bk, Hk, Nk, Dk))
                    if not torch.equal(ref, k_new):
                        raise TraceError(f"sync layer {l}: replayed permutation does not reproduce the cache")
                d = pre[l]
                d["skipped"] = bool(torch.equal(perm, torch.arange(perm.shape[1], device=perm.device).expand_as(perm)))
                zone = ids_new[:, :anchor_token_count]
                d["zone_bad_after"] = _stats((~torch.isin(zone // T, live)).sum(1))
                d["zone_from_current_after"] = _stats(((zone // T) == t).sum(1))
                self.ids[l] = ids_new

            event = {"frame": t, "is_fifo": bool(is_fifo), "anchor_token_count": int(anchor_token_count),
                     "chunk": chunk, "anchors_after": list(self.anchors),
                     "selected_tok": [int(x) for x in sel.tolist()]}
            for d in pre:
                if d is None:
                    continue
                row = {**event, **d}
                if d["layer"] != 0:
                    row.pop("selected_tok")  # same for every layer; kept on the layer-0 row only
                self._emit(self._f_anchor, self.anchor_records, row)
            if self._cur is not None:
                self._cur["anchor_event"] = event
            return out
        return sync

    # ----------------------------------------------------- hook: camera head
    def _make_cam_forward(self, orig):
        def forward(*args, **kwargs):
            out = orig(*args, **kwargs)
            if kwargs.get("use_cache") and isinstance(out, tuple) and len(out) == 2:
                self._cam_len = [0 if kv is None else int(kv[0].shape[2]) for kv in out[1]]
            return out
        return forward

    # ----------------------------------------------------------------- output
    def _emit(self, f, store, row):
        if f is not None:
            f.write(json.dumps(row) + "\n")
            f.flush()
        if self.keep_in_memory:
            store.append(row)

    def _flush(self):
        """Finalise the frame in progress: end-of-frame state (after eviction and anchor sync)."""
        if self._cur is None:
            return
        t, T = self.frame, self.T
        rec = self._cur
        live = torch.tensor([0] + self.anchors, device=self.ids[0].device)
        protected_now = T + (self.anchor_chunk or 0) * len(self.anchors)
        cur_kept, spec, spec_nonanchor, zone_bad, heads_differ = [], [], [], [], []
        for l in range(self.depth):
            ids = self.ids[l]
            fr = ids // T
            cur_kept.append(_stats((fr == t).sum(1)))
            is_spec = (ids % T) < N_SPECIAL
            spec.append(_stats(is_spec.sum(1)))
            spec_nonanchor.append(_stats((is_spec & ~torch.isin(fr, live)).sum(1)))
            zone_bad.append(_stats((~torch.isin(fr[:, :protected_now], live)).sum(1)))
            heads_differ.append(bool(ids.shape[0] > 1 and not torch.equal(ids, ids[:1].expand_as(ids))))
        rec.update({
            "cur_kept": cur_kept,                 # [min, mean, max] over heads, per layer
            "special_alive": spec,
            "special_alive_nonanchor": spec_nonanchor,
            "protected_now": protected_now,
            "zone_bad": zone_bad,
            "heads_differ": heads_differ,
            "anchors": list(self.anchors),
            "coverage": self._coverage,
            "cam_len": self._cam_len,
            "last_scores_out": [round(float(s), 5) for s in self.agg.last_scores.tolist()],
            "time_s": round(time.perf_counter() - self._t_start, 4) if self._t_start else None,
        })
        rec.setdefault("anchor_event", None)
        self._emit(self._f_frames, self.records, rec)

        if self.out_dir and self.save_ids_every and (t % self.save_ids_every == 0 or rec["anchor_event"]):
            arrays = {}
            for l, ids in enumerate(self.ids):
                a = ids if heads_differ[l] else ids[:1]
                arrays[f"L{l:02d}"] = a.to(torch.int32).cpu().numpy()
            np.savez_compressed(os.path.join(self.out_dir, "ids", f"frame_{t:06d}.npz"),
                                T=np.int32(T), grid=np.array(self.grid, dtype=np.int32), **arrays)
        self._cur = None
