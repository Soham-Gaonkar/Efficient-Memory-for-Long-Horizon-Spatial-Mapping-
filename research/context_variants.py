"""
Gate (d) context variants: does long memory improve per-frame SHAPE, or only the gauge (pose / scale)?
Instance-level wrappers only (src/ovggt unchanged); installed via anchor_variants.install().
All run without a budget (total_budget = None, like full_cache) and without history anchors
(history_anchor_strategy = "none"), so they are deterministic: one seed suffices.
CPU test: research/test_context_variants.py.

  ctx_current   no memory at all: every global layer attends to the current frame only, and the camera
                head trunk gets an empty cache every frame. Each frame is predicted as if it were frame 0
                (points in its own camera frame; frame-0 camera/register tokens), i.e. exactly a fresh
                single-frame inference. Only per-frame-aligned metrics are meaningful.
  ctx_window8   global layers attend to [frame 0 | last 8 past frames | current frame]: the cache is cut to
                frame 0 + the newest 8 T keys before each attention call (T = tokens per frame), so
                ~10 T = 10.4K keys/layer incl. the current frame, close to the official 200K budget per
                layer (8.3K). Camera head as in full_cache (its own 384-token budget).

Cache layout without history anchors and without eviction (checked in the CPU test): past keys are whole
frames in time order, [frame 0: T][frame 1: T]...[frame t-1: T], so slicing by T is exact.
"""
import re

import torch

CTX_VARIANTS = ("ctx_current", "ctx_window8")


def window_of(variant: str) -> int:
    """Past frames kept besides frame 0 (ctx_current: 0, and frame 0 is dropped too)."""
    if variant == "ctx_current":
        return 0
    m = re.fullmatch(r"ctx_window(\d+)", variant)
    if not m:
        raise ValueError(variant)
    return int(m.group(1))


class ContextVariant:
    def __init__(self, model, variant: str = "ctx_window8", window: int = None):
        self.model, self.variant = model, variant
        self.current_only = variant == "ctx_current"
        self.K = window_of(variant) if window is None else int(window)
        self.events, self._wrapped = [], []

    def _wrap(self, obj, name, factory):
        had_own = name in obj.__dict__
        prev = getattr(obj, name)
        setattr(obj, name, factory(prev))
        self._wrapped.append((obj, name, had_own, prev))

    def attach(self):
        for l, blk in enumerate(self.model.aggregator.global_blocks):
            self._wrap(blk.attn, "forward", lambda orig, l=l: self._make_forward(orig, l))
        if self.current_only:
            # every frame as frame 0: the aggregator gives frame 0 its own camera/register tokens
            # (aggregator.slice_expand_and_flatten picks token 0 iff S_true = past_frame_idx + 1 == 1)
            def agg_fwd(orig):
                def forward(*args, **kwargs):
                    if kwargs.get("use_cache"):
                        kwargs["past_frame_idx"] = 0
                    return orig(*args, **kwargs)
                return forward
            self._wrap(self.model.aggregator, "forward", agg_fwd)
        if self.current_only and self.model.camera_head is not None:
            def cam_fwd(orig):
                def forward(*args, past_key_values_camera=None, **kwargs):
                    if past_key_values_camera is not None:
                        past_key_values_camera = [None] * len(past_key_values_camera)
                    return orig(*args, past_key_values_camera=past_key_values_camera, **kwargs)
                return forward
            self._wrap(self.model.camera_head, "forward", cam_fwd)
        return self

    def detach(self):
        for obj, name, had_own, prev in reversed(self._wrapped):
            if had_own:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)
        self._wrapped = []

    def _make_forward(self, orig, layer):
        def forward(x, *args, past_key_values=None, use_cache=False, **kwargs):
            T = x.shape[1]                                   # tokens of the current frame
            past_in = 0
            if use_cache and past_key_values is not None:
                pk, pv = past_key_values[0], past_key_values[1]
                past_in = int(pk.shape[2])
                if past_in % T:
                    raise RuntimeError(f"{self.variant}: layer {layer}: cache {past_in} not a multiple of T={T} "
                                       "(history anchors or eviction active?)")
                if self.current_only:
                    past_key_values = None
                elif past_in > (1 + self.K) * T:
                    lo = past_in - self.K * T
                    past_key_values = (torch.cat([pk[:, :, :T], pk[:, :, lo:]], dim=2),
                                       torch.cat([pv[:, :, :T], pv[:, :, lo:]], dim=2))
            if layer == 0 and use_cache:
                kept = 0 if past_key_values is None else int(past_key_values[0].shape[2])
                self.events.append({"kind": "context", "past_in": past_in, "past_kept": kept, "T": T})
            return orig(x, *args, past_key_values=past_key_values, use_cache=use_cache, **kwargs)
        return forward


def install(model, variant: str, seed: int = 0, check: bool = False):
    if variant not in CTX_VARIANTS:
        raise ValueError(variant)
    return ContextVariant(model, variant).attach()
