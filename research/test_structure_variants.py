"""
CPU test for research/structure_variants.py (B06) and the B06 frame rules in anchor_variants.py.
No checkpoint, dataset or GPU. Uses the small random-weight model and the content checker of
research/test_anchor_variants.py (every cache slot == the K its token had when computed; zone unchanged).

Checks (two budgets: loose 5 frames/layer; tight 3 frames/layer, where official evicts part of the current
frame but n_keep > T, as on the real model where n_keep >= ~5.8K >> T = 1041):
  official_log      : predictions identical to official; one event per eviction call with the budget.
  official_selfkeep : checker; kept count + score == official on the same inputs; current frame kept whole in
                      layers >= 1 (hybrid); its old tokens are a subset of official's old tokens (same ranking).
  strat_*           : checker; kept count == official (asserted inside); current frame whole; past specials kept;
                      uncapped quotas equal up to +1; aligned -> equal-quota non-anchor frames keep identical positions,
                      shuffled -> not; same seed reproducible, other seed differs.
  uniform_prev      : order puts frame t-1 right after t.
  layer 0           : official per-head selection kept by all B06 variants (heads hold different tokens).
  full_logscale     : lam = max(1, ln N / ln(10 T)); identical to full_cache while lam == 1, differs after.
  detach            : official identical before/after; q_norm restored.
Run from OVGGT/:   python research/test_structure_variants.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402

import test_anchor_variants as tav  # noqa: E402  (small model, frames, Checker, infer)
import test_cache_tracer as tct  # noqa: E402
import anchor_variants as av  # noqa: E402
import structure_variants as sv  # noqa: E402
from cache_tracer import CacheTracer, N_SPECIAL  # noqa: E402

T = tct.T


def infer(model, frames, variant, seed=0, checker=True):
    if variant in sv.FULL_VARIANTS:
        b = model.total_budget
        model.total_budget = None
        try:
            return tav.infer(model, frames, variant, seed=seed, checker=checker)
        finally:
            model.total_budget = b
    return tav.infer(model, frames, variant, seed=seed, checker=checker)


def probe_run(model, frames, variant, seed=0):
    """Run `variant` with a probe on top of its eviction: compare against the real official call on the same
    inputs. Returns list of (layer, N, P, num_new, kept_variant, kept_official, score_v, score_o)."""
    agg = model.aggregator
    rec = []

    def probe(orig, l):
        real = type(agg.global_blocks[l].attn).eviction.__get__(agg.global_blocks[l].attn)

        def f(k, v, cache_budget, num_anchor_tokens, **kw):
            out = orig(k, v, cache_budget, num_anchor_tokens, **kw)
            ref = real(k, v, cache_budget, num_anchor_tokens, **kw)
            if out[3] is not None:
                rec.append((l, k.shape[2], int(num_anchor_tokens), int(kw.get("num_new_tokens", 0)),
                            out[3][0].clone(), ref[3][0].clone(), out[2], ref[2]))
            return out
        return f
    tav.reset(model)
    torch.manual_seed(seed)
    hooks = av.install(model, variant, seed=seed)
    tr = hooks if isinstance(hooks, CacheTracer) else CacheTracer(model, check=True).attach()
    saved = [blk.attn.eviction for blk in agg.global_blocks]
    for l, blk in enumerate(agg.global_blocks):
        blk.attn.eviction = probe(saved[l], l)
    try:
        with torch.no_grad():
            model.inference(frames, cache_results=False, **tav.COV)
    finally:
        for l, blk in enumerate(agg.global_blocks):
            blk.attn.eviction = saved[l]
        if tr is not hooks:
            tr.close()
        hooks.detach()
    return rec, hooks


def main():
    torch.manual_seed(0)
    frames = tct.make_frames()
    ok = True

    def report(name, cond, msg=""):
        nonlocal ok
        ok &= bool(cond)
        print(f"  [{'ok' if cond else 'FAIL'}] {name} {msg}")

    # unit tests
    report("water_fill: equal, capped, +1 to most recent",
           sv.water_fill([10, 10, 10], 20) == [6, 7, 7] and sv.water_fill([2, 10, 10], 20) == [2, 9, 9]
           and sv.water_fill([1, 1], 5) == [1, 1] and sum(sv.water_fill([5, 3, 8, 8], 17)) == 17)
    o = av._frame_order("uniform_prev", [0, 3, 5, 6, 8], 9, 0)
    report("uniform_prev order: t, t-1, then dyadic", o[:2] == [9, 8] and set(o) == {0, 3, 5, 6, 8, 9}, f"{o}")
    report("uniform_l0off order == frame_uniform order",
           av._frame_order("uniform_l0off", [0, 3, 5, 6], 9, 0) == av._frame_order("frame_uniform", [0, 3, 5, 6], 9, 0))

    for budget_frames in (5, 3):
        model = tct.build_small_model(total_budget=24 * budget_frames * T)
        print(f"== budget {budget_frames} frames/layer (T={T})")
        ref = infer(model, frames, "official", checker=False)[0]

        # ---- official_log
        p, chk, hk, _, _ = infer(model, frames, "official_log")
        report("official_log: identical to official", tav.same(p, ref))
        report("official_log: checker passes, events logged", chk.n_checked == tct.N_FRAMES - 1 and len(hk.events) > 0
               and all("budget" in e for e in hk.events), f"events={len(hk.events)}")

        # ---- official_selfkeep
        p, chk, hk, ids, _ = infer(model, frames, "official_selfkeep")
        report("selfkeep: checker passes", chk.n_checked == tct.N_FRAMES - 1)
        hyb = [e for e in hk.events if e["layer"] > 0 and e["path"] == "hybrid" and e["n_keep"] >= e["cur_cand"] > 0]
        report("selfkeep: current frame whole in layers >= 1 (hybrid)", len(hyb) > 0 and all(e["cur_kept"] == e["cur_cand"] for e in hyb),
               f"hybrid calls={len(hyb)}, official kept cur frac={sum(e['cur_kept_official'] for e in hyb) / max(sum(e['cur_cand'] for e in hyb), 1):.2f}")
        report("selfkeep: layer 0 heads differ (official per-head path kept)", not bool((ids.ids[0] == ids.ids[0][:1]).all()))
        rec, _ = probe_run(model, frames, "official_selfkeep")
        good = n_cmp = 0
        for l, N, P, nn_, kv, ko, sv_, so in rec:
            good += kv.numel() == ko.numel() and sv_ == so
            if l > 0:
                old_v = set(kv[(kv >= P) & (kv < N - nn_)].tolist())
                old_o = set(ko[(ko >= P) & (ko < N - nn_)].tolist())
                n_cmp += 1
                good -= not old_v <= old_o
        report("selfkeep: count + score == official; old tokens subset of official's", good == len(rec) and n_cmp > 0,
               f"calls={len(rec)}")
        if any(e["cur_kept_official"] < e["cur_cand"] for e in hyb):
            report("selfkeep: differs from official (official dropped current tokens)", not tav.same(p, ref))

        # ---- strat_*
        out = {}
        for mode in sv.STRAT_VARIANTS:
            p, chk, hk, ids, anc = infer(model, frames, mode, seed=0)
            out[mode] = (p, hk, ids, anc)
            ev = hk.events
            report(f"{mode}: checker passes", chk.n_checked == tct.N_FRAMES - 1, f"evictions={len(ev)} anchors={anc}")
            report(f"{mode}: current frame whole", len(ev) > 0 and all(e["cur_kept"] == min(e["cur_cand"], e["n_keep"]) for e in ev))
            spec_ok = all(e["n_specials"] == 0 or e["quota_max"] == 0 or e["n_specials"] >= N_SPECIAL * min(e["n_past_frames"], 1) for e in ev)
            last = ids.ids[1][0]
            fr, tok = last // T, last % T
            past = [f for f in torch.unique(fr).tolist() if f not in (0, tct.N_FRAMES - 1)]
            n_sp = [int(((fr == f) & (tok < N_SPECIAL)).sum()) for f in past]
            report(f"{mode}: past frames keep their 5 specials (layer 1, last frame)", spec_ok and min(n_sp) == N_SPECIAL,
                   f"min specials/frame={min(n_sp)}")
            qs = [e["quota_spread_uncapped"] for e in ev if e["quota_max"] > 0]
            capped = sum(e["quota_max"] - e["quota_min"] > 1 for e in ev if e["quota_max"] > 0)
            report(f"{mode}: uncapped quotas equal up to +1", len(qs) > 0 and max(qs) <= 1,
                   f"calls with patches={len(qs)}, calls with capped frames={capped}")
            report(f"{mode}: layer 0 heads differ (official per-head)", not bool((ids.ids[0] == ids.ids[0][:1]).all()))
            q1 = infer(model, frames, mode, seed=0, checker=False)[0]
            q2 = infer(model, frames, mode, seed=1, checker=False)[0]
            report(f"{mode}: same seed reproducible, other seed differs", tav.same(p, q1) and not tav.same(p, q2))

        def positions(ids, layer, anc):
            g = ids.ids[layer][0]
            fr, tok = g // T, g % T
            d = {}
            for f in torch.unique(fr).tolist():
                if f in (0, tct.N_FRAMES - 1) or f in anc:     # anchor frames lost patches to the zone
                    continue
                d[f] = frozenset(tok[(fr == f) & (tok >= N_SPECIAL)].tolist())
            return d
        for mode, expect_same in (("strat_aligned", True), ("strat_shuffled", False)):
            d = positions(out[mode][2], 5, out[mode][3])
            by_n = {}
            for f, s in d.items():
                by_n.setdefault(len(s), []).append(s)
            groups = [g for n, g in by_n.items() if n > 0 and len(g) >= 2]      # >= 2 frames with that count
            n_distinct = [len(set(g)) for g in groups]
            cond = all(x == 1 for x in n_distinct) if expect_same else all(x == len(g) for x, g in zip(n_distinct, groups))
            if not groups and budget_frames != 5:
                print(f"  [skip] {mode}: positions check (no two non-anchor frames share a patch count at this budget)")
                continue
            report(f"{mode}: equal-quota non-anchor frames keep {'identical' if expect_same else 'all different'} positions",
                   len(groups) > 0 and cond, f"(frames, distinct sets) per count={[(len(g), x) for g, x in zip(groups, n_distinct)]}")

        # ---- uniform_prev / uniform_l0off (also covered by test_anchor_variants frame_* loop)
        for mode in ("uniform_l0off", "uniform_prev"):
            p, chk, hk, ids, _ = infer(model, frames, mode)
            report(f"{mode}: checker passes, layer 0 per-head", chk.n_checked == tct.N_FRAMES - 1
                   and not bool((ids.ids[0] == ids.ids[0][:1]).all()))

        # ---- full_logscale
        pf, chk, hk, ids, _ = infer(model, frames, "full_cache")
        pl, chk2, hl, _, _ = infer(model, frames, "full_logscale")
        lam_ok = all(abs(e["lam"] - max(1.0, math.log(e["n_keys"]) / math.log(10 * T))) < 1e-4 for e in hl.events)
        report("full_logscale: lam = max(1, ln N / ln 10T) per frame", lam_ok and len(hl.events) == tct.N_FRAMES,
               f"lam last={hl.events[-1]['lam']} N={hl.events[-1]['n_keys']}")
        first = next(i for i, e in enumerate(hl.events) if e["lam"] > 1.0)
        same_before = all(torch.equal(pf[i][k], pl[i][k]) for i in range(first) for k in pf[i])
        diff_after = not all(torch.equal(pf[i][k], pl[i][k]) for i in range(first, tct.N_FRAMES) for k in pf[i])
        report("full_logscale: == full_cache while lam == 1, differs after", same_before and diff_after,
               f"first scaled frame={first}")
        report("full_logscale: checker passes (no eviction)", chk2.n_checked == tct.N_FRAMES - 1)

        after = infer(model, frames, "official", checker=False)[0]
        qn = [type(blk.attn.q_norm).__name__ for blk in model.aggregator.global_blocks]
        leftover = [n for blk in model.aggregator.global_blocks for n in ("eviction", "forward") if n in blk.attn.__dict__]
        report("detach restores model (official identical, q_norm restored)", tav.same(ref, after) and not leftover
               and "_ScaledNorm" not in qn, f"leftover={leftover}")

    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
