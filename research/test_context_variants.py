"""
CPU test for research/context_variants.py (gate d). No checkpoint, dataset or GPU; small random-weight
model of research/test_cache_tracer.py (real OVGGT classes, 24 global layers).

Checks:
  layout      : full cache, no anchors, no budget -> past keys at frame t are frames 0..t-1 in order
                (length t*T, and the past at t+1 starts with the past at t): the assumption ctx_window uses.
  ctx_window  : K >= n_frames -> identical to full cache (no anchors); K = 3 -> layer 0 sees
                min(t, 1 + K) * T past keys, identical to full cache while t <= 1 + K, differs after;
                the cut cache is [frame 0 | frames t-K..t-1] of the full-cache run (keys compared).
  ctx_current : every frame == a fresh single-frame inference of that frame (aggregator + camera head);
                camera head cache emptied.
  overrides   : ctx_* run without history anchors.
  detach      : official identical before/after; no wrapper left on attn / camera_head.
Run from OVGGT/:   python research/test_context_variants.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import test_anchor_variants as tav  # noqa: E402
import test_cache_tracer as tct  # noqa: E402
import anchor_variants as av  # noqa: E402
import context_variants as cv  # noqa: E402

T = tct.T
NO_ANCHOR = {"history_anchor_strategy": "none"}


def run(model, frames, hooks=None, budget=None, kw=None):
    """One inference, no budget by default; returns per-frame preds."""
    tav.reset(model)
    b = model.total_budget
    model.total_budget = budget
    preds = []

    def writer(i, frame, res):
        preds.append({k: res[k].clone() for k in ("pts3d_in_other_view", "depth", "camera_pose")})

    try:
        with torch.no_grad():
            model.inference(frames, frame_writer=writer, cache_results=False, **(kw or NO_ANCHOR))
    finally:
        if hooks is not None:
            hooks.detach()
        model.total_budget = b
    return preds


class PastRecorder:
    """Records the past K that layer `layer` actually attends to (wrap inside the variant)."""

    def __init__(self, model, layer):
        self.attn, self.past = model.aggregator.global_blocks[layer].attn, []
        orig = self.attn.forward

        def forward(x, *a, past_key_values=None, use_cache=False, **k):
            if use_cache:
                self.past.append(None if past_key_values is None else past_key_values[0].clone())
            return orig(x, *a, past_key_values=past_key_values, use_cache=use_cache, **k)
        self.attn.forward = forward

    def detach(self):
        del self.attn.forward


def maxdiff(a, b):
    return max(float((x[k] - y[k]).abs().max()) for x, y in zip(a, b) for k in x)


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    F = len(frames)
    model = tct.build_small_model(5 * T)
    ok = True

    def report(name, cond, msg=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {msg}")

    report("window_of", cv.window_of("ctx_window8") == 8 and cv.window_of("ctx_current") == 0)
    report("ctx variants: no history anchors, no budget",
           all(av.inference_overrides(v) == NO_ANCHOR for v in cv.CTX_VARIANTS))

    ref = run(model, frames, budget=model.total_budget, kw=tav.COV)       # official, for detach check

    # ---- layout of the uncut cache
    rec = PastRecorder(model, 5)
    full = run(model, frames)
    rec.detach()
    lens = [0 if p is None else p.shape[2] for p in rec.past]
    prefix = all(torch.equal(rec.past[t + 1][:, :, :rec.past[t].shape[2]], rec.past[t]) for t in range(1, F - 1))
    report("layout: past at t = t*T keys, append-only", lens == [t * T for t in range(F)] and prefix, f"lens[:4]={lens[:4]}")
    full_past = rec.past

    # ---- ctx_window, K >= F
    h = cv.ContextVariant(model, "ctx_window8", window=F).attach()
    big = run(model, frames, hooks=h)
    report("ctx_window K>=F == full cache (no anchors)", maxdiff(big, full) == 0.0, f"maxdiff={maxdiff(big, full):.2e}")

    # ---- ctx_window, K = 3
    K = 3
    rec = PastRecorder(model, 5)                   # inner: sees the cut cache
    h = cv.ContextVariant(model, "ctx_window8", window=K).attach()
    win = run(model, frames, hooks=h)
    rec.detach()
    lens = [0 if p is None else p.shape[2] for p in rec.past]
    report("ctx_window K=3: past = min(t, 1+K) * T", lens == [min(t, 1 + K) * T for t in range(F)], f"lens={lens[:7]}")
    ev_ok = [e["past_kept"] for e in h.events] == [min(t, 1 + K) * T for t in range(F)]
    report("ctx_window K=3: layer-0 events match", ev_ok and len(h.events) == F)
    same_early = maxdiff(win[:K + 2], full[:K + 2]) == 0.0
    diff_late = maxdiff(win[K + 2:], full[K + 2:]) > 0.0
    report("ctx_window K=3: == full while t <= 1+K, differs after", same_early and diff_late)
    # keys of frame 0 and of the first K+1 frames are computed identically in both runs (same context so far)
    t = K + 2
    cut = rec.past[t]
    report("ctx_window K=3: frame-0 block of the cut cache == full cache frame 0",
           torch.equal(cut[:, :, :T], full_past[t][:, :, :T]))
    report("ctx_window K=3: oldest kept block at t=K+2 == frame t-K of full run (computed before any cut)",
           torch.equal(cut[:, :, -K * T:-(K - 1) * T], full_past[t][:, :, 2 * T:3 * T]))

    # ---- ctx_current
    h = cv.ContextVariant(model, "ctx_current").attach()
    cur = run(model, frames, hooks=h)
    single = [run(model, [f])[0] for f in frames]
    md = maxdiff(cur, single)
    report("ctx_current == fresh single-frame inference per frame", md < 1e-5, f"maxdiff={md:.2e}")
    report("ctx_current: past kept 0 every frame", all(e["past_kept"] == 0 for e in h.events))
    report("ctx_current differs from full cache", maxdiff(cur[1:], full[1:]) > 0)

    # ---- install() path + detach
    for v in cv.CTX_VARIANTS:
        hk = av.install(model, v)
        hk.detach()
    after = run(model, frames, budget=model.total_budget, kw=tav.COV)
    leftover = [n for blk in model.aggregator.global_blocks for n in ("forward",) if n in blk.attn.__dict__]
    leftover += [n for n, o in (("camera_head", model.camera_head), ("aggregator", model.aggregator)) if "forward" in o.__dict__]
    report("detach restores model (official identical)", tav.same(ref, after) and not leftover, f"leftover={leftover}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
