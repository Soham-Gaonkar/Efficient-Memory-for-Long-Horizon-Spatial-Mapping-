"""
CPU test for research/anchor_variants.py. No checkpoint, dataset or GPU needed.

Small random-weight OVGGT (research/test_cache_tracer.py), noise frames, forced coverage anchors
reaching FIFO, and a tight budget so the current frame is partly evicted (the condition behind F1).

Checks, at the start of every frame, independently of the variant's own bookkeeping:
  C1 content   every cache slot's K equals the K that token had when it was computed (bank),
               so the per-head identities are right, including tokens re-inserted from a snapshot;
  C2 ids       unique per head; frame 0 occupies slots [0, T) in order;
  C3 zone      the anchor zone is unchanged since the last anchor event (protection holds).
At every anchor event:
  official      : intended picks actually protected < chunk in some layer (the test detects F1);
  restore_conf  : zone chunk == the official picks, in every layer and head;
  restore_random: zone chunk == specials + random patches (from frame t), every layer and head;
  id_survivors  : zone chunk == top-ranked frame-t survivors (count = min(chunk, survivors)).
Eviction variants: same kept count and score as the official call, anchors kept, recent = newest,
random = deterministic per (seed, frame, layer) and different across seeds. full_cache: no eviction.
Install/detach leaves the model unchanged (official outputs identical before and after).

Run from OVGGT/:   python research/test_anchor_variants.py
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import test_cache_tracer as tct  # noqa: E402  (sets up stubs, small model, frames)
from cache_tracer import CacheTracer, N_SPECIAL  # noqa: E402
import anchor_variants as av  # noqa: E402

T = tct.T
COV = dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3, anchor_keep_ratio=0.2)
CHUNK = int(T * 0.2)


class Checker:
    """Bank of each token's K at creation; verifies cache content and zone persistence every frame."""

    def __init__(self, model, idsrc):
        self.model, self.idsrc = model, idsrc   # idsrc: object with .ids (CacheTracer or subclass)
        self.bank = {}                           # (frame, layer) -> K [H, T, D]
        self.frame = -1
        self.zone_after_event = None             # ids[l][:, :P] right after the latest anchor event
        self.events = []                         # per event: {frame, P, per-layer zone ids, pre ids}
        self.n_checked = 0
        self._wrapped = []

    def _wrap(self, obj, name, factory):
        had = name in obj.__dict__
        prev = getattr(obj, name)
        setattr(obj, name, factory(prev))
        self._wrapped.append((obj, name, had, prev))

    def attach(self):
        agg = self.model.aggregator
        for l, blk in enumerate(agg.global_blocks):
            self._wrap(blk.attn, "eviction", lambda orig, l=l: self._evict(orig, l))
        self._wrap(agg, "forward", self._forward)
        self._wrap(agg, "sync_anchor_change", self._sync)
        return self

    def detach(self):
        for obj, name, had, prev in reversed(self._wrapped):
            if had:
                setattr(obj, name, prev)
            else:
                delattr(obj, name)
        self._wrapped = []

    def _evict(self, orig, l):
        def f(k, v, *a, num_new_tokens=0, **kw):
            if num_new_tokens:
                self.bank[(self.frame, l)] = k[0, :, -num_new_tokens:].clone()
            return orig(k, v, *a, num_new_tokens=num_new_tokens, **kw)
        return f

    def _check(self, past):
        for l, kv in enumerate(past):
            if kv is None:
                continue
            k = kv[0][0]                                   # [H, N, D]
            ids = self.idsrc.ids[l]
            assert ids.shape == k.shape[:2], f"layer {l}: ids {tuple(ids.shape)} vs cache {tuple(k.shape[:2])}"
            for h in range(ids.shape[0]):
                g = ids[h]
                assert len(set(g.tolist())) == g.numel(), f"layer {l} head {h}: duplicate ids"     # C2
                assert torch.equal(g[:T], torch.arange(T)), f"layer {l} head {h}: frame 0 not at [0, T)"
                fr, tok = g // T, g % T
                ref = torch.stack([self.bank[(int(a), l)][h, int(b)] for a, b in zip(fr, tok)])
                assert torch.equal(ref, k[h]), f"layer {l} head {h}: cache content != bank (frame {self.frame})"  # C1
            if self.zone_after_event is not None:                                                     # C3
                z = self.zone_after_event[l]
                assert torch.equal(ids[:, :z.shape[1]], z), f"layer {l}: anchor zone changed since last event"
        self.n_checked += 1

    def _forward(self, orig):
        def f(images, past_key_values=None, use_cache=False, past_frame_idx=0, **kw):
            if use_cache and past_frame_idx > 0:
                self._check(past_key_values)
            self.frame = int(past_frame_idx)
            out = orig(images, past_key_values=past_key_values, use_cache=use_cache, past_frame_idx=past_frame_idx, **kw)
            for l, kv in enumerate(out[2]):              # layers without an eviction call kept all of frame t
                if (self.frame, l) not in self.bank:
                    self.bank[(self.frame, l)] = kv[0][0, :, -T:].clone()
            return out
        return f

    def _sync(self, orig):
        def f(past_key_values, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
              anchor_token_indices=None, is_fifo=False):
            pre = [None if x is None else x.clone() for x in self.idsrc.ids]
            out = orig(past_key_values, anchor_token_count, tokens_per_frame, anchor_keep_ratio,
                       anchor_token_indices=anchor_token_indices, is_fifo=is_fifo)
            P = int(anchor_token_count)
            self.zone_after_event = [x[:, :P].clone() for x in self.idsrc.ids]
            self.events.append({"frame": self.frame, "P": P, "pre": pre,
                                "sel": anchor_token_indices[0].long().clone(),
                                "zone": [x[:, P - CHUNK:P].clone() for x in self.idsrc.ids]})
            return out
        return f


def reset(model):
    model.aggregator.last_scores = torch.zeros(model.aggregator.depth)
    model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
    for blk in model.aggregator.global_blocks:
        blk.attn._reset_cache_state()


def infer(model, frames, variant, seed=0, checker=True, extra=None):
    """One inference with variant hooks (+ id tracer for official/eviction variants, + checker)."""
    reset(model)
    torch.manual_seed(seed)
    kw = {**COV, **av.inference_overrides(variant), **(extra or {})}
    budget = model.total_budget
    if variant == "full_cache":
        model.total_budget = None
    hooks = av.install(model, variant, seed=seed, check=True)
    ids = hooks if isinstance(hooks, CacheTracer) else CacheTracer(model, check=True).attach()
    chk = Checker(model, ids).attach() if checker else None
    preds, anchors = [], av.AnchorLog()

    def writer(i, frame, res):
        preds.append({k: res[k].clone() for k in ("pts3d_in_other_view", "depth", "camera_pose")})

    try:
        with torch.no_grad(), anchors:
            model.inference(frames, frame_writer=writer, cache_results=False, **kw)
    finally:
        if chk:
            chk.detach()
        if ids is not hooks:
            ids.close()
        hooks.detach()
        model.total_budget = budget
    return preds, chk, hooks, ids, anchors.frames


def same(a, b):
    return all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)


def zone_report(chk, wanted_fn):
    """Per event, per layer: min over heads of |zone chunk ∩ wanted ids|."""
    out = []
    for e in chk.events:
        t = e["frame"]
        want = wanted_fn(e) + t * T
        out.append([int(torch.isin(z, want).sum(1).min()) for z in e["zone"]])
    return out


def test_uniform_pick():
    fr = torch.arange(1, 17).repeat_interleave(4)          # frames 1..16, 4 slots each
    got = sorted(set(fr[av._uniform_pick(fr, 16)].tolist()))
    ok1 = got == [4, 8, 12, 16]
    got8 = fr[av._uniform_pick(fr, 8)].tolist()             # frames 16, 8 whole
    ok2 = sorted(set(got8)) == [8, 16] and len(got8) == 8
    sel = av._uniform_pick(fr, 18)                           # 16, 8, 12, 4 whole + 2 slots of frame 14
    part = fr[sel].tolist()
    ok3 = part.count(14) == 2 and sel.numel() == 18 and bool((sel.diff() > 0).all())
    ok4 = av._uniform_pick(fr, 100).numel() == fr.numel()
    return ok1 and ok2 and ok3 and ok4, f"{got} {sorted(set(got8))} partial14={part.count(14)}"


def test_frame_order():
    fr = torch.tensor([0] * 4 + [3] * 4 + [5] * 4 + [6] * 4 + [9] * 4)     # 9 = current frame
    o_rec = av._frame_order("frame_recent", [0, 3, 5, 6], 9, 0)
    o_uni = av._frame_order("frame_uniform", [0, 3, 5, 6], 9, 0)
    o_r1 = av._frame_order("frame_random", list(range(1, 30)), 40, 0)
    o_r1b = av._frame_order("frame_random", list(range(1, 30)), 40, 0)
    o_r2 = av._frame_order("frame_random", list(range(1, 30)), 40, 1)
    ok = o_rec == [9, 6, 5, 3, 0] and o_uni == [9, 0, 6, 5, 3]
    ok &= o_r1 == o_r1b and o_r1 != o_r2 and o_r1[0] == 40 and sorted(o_r1[1:]) == list(range(1, 30))
    sel = av._pick_in_order(fr, 10, o_rec)                  # frame 9 whole, frame 6 whole, 2 slots of 5
    got = fr[sel].tolist()
    ok &= got.count(9) == 4 and got.count(6) == 4 and got.count(5) == 2 and bool((sel.diff() > 0).all())
    return ok, f"recent={o_rec} uniform={o_uni} pick={got}"


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    ok = True

    def report(name, cond, msg=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {msg}")

    c, m = test_uniform_pick()
    report("_uniform_pick: dyadic grid, nested, partial frame strided", c, m)
    c, m = test_frame_order()
    report("_frame_order/_pick_in_order: current first, rule order, partial strided", c, m)

    for budget_frames in (5, 2):   # 5 = loose (as test_cache_tracer), 2 = tight: current frame partly evicted
        model = tct.build_small_model(total_budget=24 * budget_frames * T)
        print(f"== budget {budget_frames} frames/layer (T={T}, chunk={CHUNK})")

        ref, chk, _, _, anc = infer(model, frames, "official")
        report("official: checker passes", chk.n_checked == tct.N_FRAMES - 1, f"frames checked={chk.n_checked} anchors={anc}")
        exact = zone_report(chk, lambda e: e["sel"])
        worst = min(min(r) for r in exact)
        print(f"     official intended picks protected (min over layers, per event): {[min(r) for r in exact]}")
        if budget_frames == 2:
            report("official: F1 reproduced (some layer protects < chunk picks)", worst < CHUNK, f"worst={worst}")
        ref_plain = infer(model, frames, "official", checker=False)[0]
        report("tracer+checker change nothing", same(ref, ref_plain))

        # ---- anchor variants
        p, chk, hk, _, anc = infer(model, frames, "restore_conf")
        exact = zone_report(chk, lambda e: e["sel"])
        report("restore_conf: checker passes", chk.n_checked == tct.N_FRAMES - 1, f"anchors={anc}")
        report("restore_conf: zone == official picks in every layer/head", all(min(r) == CHUNK for r in exact),
               f"min={min(min(r) for r in exact)}")
        rest = [x["restored"][2] for e in hk.events for x in e["layers"] if not x["skipped"]]
        drop = [x["eq_drop"][2] for e in hk.events for x in e["layers"] if not x["skipped"]]
        skipped = sum(x["skipped"] for e in hk.events for x in e["layers"])
        print(f"     max restored per layer={max(rest)}  max eq_drop={max(drop)}  skipped layers={skipped}")
        if budget_frames == 2:
            report("restore_conf: snapshot path exercised", max(rest) > 0)
        report("restore_conf: no skipped layers", skipped == 0)

        p2, chk, hk, _, _ = infer(model, frames, "restore_random", seed=3)

        def rnd(e):
            hk_f = hk.frame
            hk.frame = e["frame"]
            w = hk._wanted(e["sel"], T)
            hk.frame = hk_f
            return w
        exact = zone_report(chk, rnd)
        report("restore_random: checker passes", chk.n_checked == tct.N_FRAMES - 1)
        report("restore_random: zone == specials + random patches", all(min(r) == CHUNK for r in exact))
        w = rnd(chk.events[0])
        report("restore_random: picks differ from official", set(w.tolist()) != set(chk.events[0]["sel"].tolist())
               and w[:N_SPECIAL].tolist() == list(range(N_SPECIAL)))
        p3 = infer(model, frames, "restore_random", seed=3, checker=False)[0]
        p4 = infer(model, frames, "restore_random", seed=4, checker=False)[0]
        report("restore_random: same seed reproducible, other seed differs", same(p2, p3) and not same(p2, p4))

        p, chk, hk, _, _ = infer(model, frames, "id_survivors")
        report("id_survivors: checker passes", chk.n_checked == tct.N_FRAMES - 1)
        good = True
        short_any = 0
        skipped = {(e["frame"], x["layer"]) for e in hk.events for x in e["layers"] if x["skipped"]}
        for e in chk.events:
            t = e["frame"]
            for l, (z, pre) in enumerate(zip(e["zone"], e["pre"])):
                if (t, l) in skipped:
                    continue
                for h in range(z.shape[0]):
                    surv = pre[h][(pre[h] // T) == t] % T
                    n_exp = min(CHUNK, surv.numel())
                    got = z[h][(z[h] // T) == t] % T
                    short_any += CHUNK - n_exp
                    # expected: the n_exp best-ranked survivors (official picks first, then by confidence)
                    good &= got.numel() == n_exp
                    sel = e["sel"]
                    in_sel = torch.isin(surv, sel)
                    if in_sel.sum() >= n_exp:
                        good &= bool(torch.isin(got, sel).all())
                    else:
                        good &= bool(torch.isin(surv[in_sel], got).all())
        report("id_survivors: zone == top-ranked survivors", good,
               f"total shortfall slots={short_any}, skipped (event, layer)={len(skipped)}")

        # ---- other variants
        p, chk, _, _, anc = infer(model, frames, "no_anchor")
        report("no_anchor: no anchors, checker passes", anc == [] and chk.n_checked == tct.N_FRAMES - 1)

        for mode in ("evict_recent", "evict_random", "evict_uniform"):
            calls = {"n": 0, "bad": 0}
            agg = model.aggregator

            def probe(orig, l, mode=mode, calls=calls):
                real = type(agg.global_blocks[l].attn).eviction.__get__(agg.global_blocks[l].attn)

                def f(k, v, cache_budget, num_anchor_tokens, **kw):
                    out = orig(k, v, cache_budget, num_anchor_tokens, **kw)
                    ref_out = real(k, v, cache_budget, num_anchor_tokens, **kw)
                    if out[3] is not None:
                        calls["n"] += 1
                        kept = out[3][0]
                        P = num_anchor_tokens
                        ok_ = kept.numel() == ref_out[3].shape[1] and out[2] == ref_out[2]
                        ok_ &= torch.equal(kept[:P], torch.arange(P)) and bool((kept.diff() > 0).all())
                        if mode == "evict_recent":
                            ok_ &= torch.equal(kept[P:], torch.arange(k.shape[2] - (kept.numel() - P), k.shape[2]))
                        calls["bad"] += not ok_
                    return out
                return f
            # probe wraps the variant: install variant, then probe on top
            reset(model)
            torch.manual_seed(0)
            hooks = av.install(model, mode, seed=0)
            tr = CacheTracer(model, check=True).attach()
            saved = [blk.attn.eviction for blk in agg.global_blocks]
            for l, blk in enumerate(agg.global_blocks):
                blk.attn.eviction = probe(saved[l], l)
            with torch.no_grad():
                model.inference(frames, cache_results=False, **COV)
            for l, blk in enumerate(agg.global_blocks):
                blk.attn.eviction = saved[l]
            tr.close()
            hooks.detach()
            report(f"{mode}: kept count/score == official, anchors kept, ordering", calls["n"] > 0 and calls["bad"] == 0,
                   f"evictions={calls['n']}")
        r1 = infer(model, frames, "evict_random", seed=0, checker=False)[0]
        r2 = infer(model, frames, "evict_random", seed=0, checker=False)[0]
        r3 = infer(model, frames, "evict_random", seed=1, checker=False)[0]
        report("evict_random: same seed reproducible, other seed differs", same(r1, r2) and not same(r1, r3))

        # ---- evict_uniform: content checker (every slot vs its original K) + reproducibility
        p, chk, _, ids, anc = infer(model, frames, "evict_uniform")
        report("evict_uniform: checker passes", chk.n_checked == tct.N_FRAMES - 1, f"anchors={anc}")
        p2 = infer(model, frames, "evict_uniform", seed=1, checker=False)[0]
        p3 = infer(model, frames, "evict_uniform", seed=1, checker=False)[0]
        report("evict_uniform: reproducible", same(p2, p3))

        # ---- frame_* variants (B05 gate): checker, kept count == official, current frame kept, reproducible
        for mode in av.FRAME_RULE_VARIANTS:
            p, chk, hk, ids, anc = infer(model, frames, mode)
            ev = hk.events
            cur_ok = all(e["cur_kept"] == min(e["cur_cand"], e["n_keep"]) for e in ev)
            report(f"{mode}: checker passes", chk.n_checked == tct.N_FRAMES - 1, f"anchors={anc} evictions={len(ev)}")
            report(f"{mode}: current frame kept first (all of it when it fits)", len(ev) > 0 and cur_ok,
                   f"official keeps cur frac={sum(e['cur_kept_official'] for e in ev) / max(sum(e['cur_cand'] for e in ev), 1):.2f}")
            if mode == "frame_recent":
                report(f"{mode}: n_past_frames > 0 somewhere", any(e["n_past_frames"] > 0 for e in ev))
            q1 = infer(model, frames, mode, seed=0, checker=False)[0]
            q2 = infer(model, frames, mode, seed=0, checker=False)[0]
            q3 = infer(model, frames, mode, seed=1, checker=False)[0]
            if mode == "frame_random":
                report(f"{mode}: same seed reproducible, other seed differs", same(q1, q2) and not same(q1, q3))
            else:
                report(f"{mode}: deterministic (seed-independent)", same(q1, q2) and same(q1, q3))

        p, chk, _, ids, _ = infer(model, frames, "full_cache")
        report("full_cache: checker passes", chk.n_checked == tct.N_FRAMES - 1)
        n_last = [x.shape[1] for x in ids.ids]
        report("full_cache: cache holds all frames", all(n == tct.N_FRAMES * T for n in n_last), f"N={set(n_last)}")

        after = infer(model, frames, "official", checker=False)[0]
        leftover = [n for blk in model.aggregator.global_blocks for n in ("eviction",) if n in blk.attn.__dict__]
        leftover += [n for n in ("forward", "sync_anchor_change") if n in model.aggregator.__dict__]
        leftover += ["point_head.forward"] if "forward" in model.point_head.__dict__ else []
        report("detach restores model (official identical before/after variants)", same(ref, after) and not leftover,
               f"leftover={leftover}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
