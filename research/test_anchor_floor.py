"""
CPU test for research/anchor_floor.py (random-weight small OVGGT from test_cache_tracer.py, noise frames, eviction ON).
  1. solve_floor hits the target mass (or b = 0 when already above); apply_bias == explicit softmax(qk/sqrt(D) + b sel) v
     with one b shared by heads and per-head key sets; cap_sink == explicit zero-value null key,
  2. cap_plain: outputs bit-identical to the run without any hook (eviction + anchors active),
  3. floors (x0.5 / x1 / x2): frame-0 mass after == max(before, scale x target) on every call, measured attention
     agrees; cap_sink / cap_f1floor: null-key / frame-1 mass rise == the matched frame-0 delta; F restored after each,
  4. registration (budget applies: not in FULL_VARIANTS).
Run from OVGGT/:   python research/test_anchor_floor.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cache_tracer as tct  # noqa: E402  (installs test-only stubs)

import numpy as np  # noqa: E402
import torch  # noqa: E402

import ovggt.layers.attention as attn_mod  # noqa: E402
import frame0_attn as f0  # noqa: E402
import anchor_floor as af  # noqa: E402

ok = True


def report(name, cond, msg=""):
    global ok
    ok &= bool(cond)
    print(f"[{'ok' if cond else 'FAIL'}] {name} {msg}")


def same(a, b):
    return all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)


def main():
    g = torch.Generator().manual_seed(0)
    f0.CHUNK = 16
    for N in (23, 61):
        q, k, v = (torch.randn(1, 4, n, 16, generator=g) for n in (12, N, N))
        sel = torch.rand(4, N, generator=g) > 0.7
        sel[2] = False                                              # a head without selected keys
        qf = q * 0.25
        L = af.lse_all(qf, k)
        report(f"lse_all == logsumexp (N={N})", torch.allclose(L, torch.logsumexp(qf @ k.transpose(-1, -2), -1), atol=1e-5))
        P, OA = af.group(qf, k, v, sel, L)
        m0 = af.mean_mass(P, OA)
        for tgt in (m0 + 0.2, m0 * 0.5):
            b = af.solve_floor(P, OA, tgt)
            out = af.apply_bias(torch.nn.functional.scaled_dot_product_attention(q, k, v), P, OA, b)
            lg = q @ k.transpose(-1, -2) / 4.0 + b * sel.float()[None, :, None, :]
            p = torch.softmax(lg, -1)
            ref = p @ v
            hs = [0, 1, 3]
            mass = float((p * sel.float()[None, :, None, :]).sum(-1)[:, hs, f0.N_SPECIAL:].mean())
            want = max(m0, tgt)
            report(f"floor target {tgt:.3f} (N={N}): b={b:.3f}, mass {mass:.4f} == {want:.4f}, output exact",
                   abs(mass - want) < 1e-4 and torch.allclose(out, ref, atol=1e-5) and (b == 0) == (tgt <= m0),
                   f"max {float((out - ref).abs().max()):.1e}")

    frames = tct.make_frames()
    kw = dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3, anchor_keep_ratio=0.2)
    budget = 24 * 3 * tct.T              # ~3 frames per global layer -> eviction from frame ~3 on
    orig_F = attn_mod.F
    torch.manual_seed(0)
    m = tct.build_small_model(total_budget=budget)
    plain = tct.run(m, frames, kw)
    res = {}
    for var in af.AF_VARIANTS:
        torch.manual_seed(0)
        m = tct.build_small_model(total_budget=budget)
        h = af.FloorHook(m, var, every=3, ref_budget=budget, target=[0.3] * 24)
        preds = tct.run(m, frames, kw, tracer=h)
        res[var] = h
        report(f"{var}: F restored", attn_mod.F is orig_F and all("forward" not in b.attn.__dict__
                                                                  for b in m.aggregator.global_blocks))
        n_meas = len([t for t in range(len(frames)) if t % 3 == 2])
        report(f"{var}: records", len(h.mass) == n_meas * 24, f"({len(h.mass)})")
        tot = np.array([r["f0"] + r["cur"] + r["spec"] + r["other"] for r in h.mass])
        report(f"{var}: masses sum to 1", np.allclose(tot, 1, atol=1e-4))
        if var == "cap_plain":
            report("cap_plain: outputs bit-identical to no hook (eviction on)", same(plain, preds))
        elif h.n_biased > 0:
            report(f"{var}: output differs from plain ({h.n_biased} biased calls)", not same(plain, preds))
        else:                                   # e.g. x0.5 target below the natural mass: floor never active
            report(f"{var}: no biased call -> outputs identical to plain", same(plain, preds))

    TGT = 0.3
    for var, sc in af.FLOOR.items():
        rows = np.array(res[var].bias_log)                              # t, layer, b, before, after, delta
        err = np.abs(rows[:, 4] - np.maximum(rows[:, 3], min(sc * TGT, af.MAX_TARGET)))
        report(f"{var}: frame-0 mass after == max(before, {sc} x target) on every call", err.max() < 1e-4,
               f"(max err {err.max():.1e}, {int((rows[:, 2] > 0).sum())}/{len(rows)} calls biased)")
    rows = np.array(res["cap_f0floor"].bias_log)
    rec = {(r["t"], r["layer"]): r["f0"] for r in res["cap_f0floor"].mass}
    after = {(int(r[0]), int(r[1])): r[4] for r in rows}
    d = [abs(rec[kk] - after[kk]) for kk in rec if kk in after]
    report("cap_f0floor: measured frame-0 mass agrees with the solved mass", max(d) < 1e-3, f"(max {max(d):.1e})")
    sk = np.array(res["cap_sink"].bias_log)
    report("cap_sink: null-key mass == matched frame-0 delta", np.abs(sk[:, 4] - sk[:, 5]).max() < 1e-4 and (sk[:, 5] > 0).any(),
           f"(max err {np.abs(sk[:, 4] - sk[:, 5]).max():.1e})")
    f1 = np.array([r for r in res["cap_f1floor"].bias_log if r[2] > 0])
    report("cap_f1floor: frame-1 mass rise == matched delta", len(f1) > 0 and np.abs(f1[:, 4] - f1[:, 3] - f1[:, 5]).max() < 1e-4,
           f"({len(f1)} biased calls)")
    report("cap_f1floor: no bias at t = 1", all(r[2] == 0 for r in res["cap_f1floor"].bias_log if r[0] == 1))
    kp = {(r["t"], r["layer"]): r for r in res["cap_plain"].mass}
    kf1 = {(r["t"], r["layer"]): r for r in res["cap_f1floor"].mass}
    com = [kk for kk in kp if kk in kf1 and kk[0] >= 5]
    report("cap_f1floor: frame-0 mass not raised vs plain (median)",
           np.median([kf1[kk]["f0"] - kp[kk]["f0"] for kk in com]) < 0.05)
    report("budget_for", af.budget_for({"variant_budgets": {"off_f0floor": 200000}}, "off_f0floor", 1250000) == 200000
           and af.budget_for({}, "cap_f0floor", 1250000) == 1250000 and af.budget_for(None, "x", 5) == 5)

    # sink output == explicit attention with an extra zero-value key of mass d
    g2 = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 2, n, 8, generator=g2) for n in (9, 30, 30))
    sel = torch.zeros(2, 30, dtype=torch.bool)
    sel[:, :7] = True
    qf = q / math.sqrt(8)
    Ls = af.lse_all(qf, k)
    P, OA = af.group(qf, k, v, sel, Ls)
    bb = 1.3
    dd = torch.sigmoid(torch.logit(P) + bb) - P
    lg = qf @ k.transpose(-1, -2)
    s_null = torch.log(dd / (1 - dd)) + Ls                              # e^s / (Z + e^s) = d
    pe = torch.softmax(torch.cat([lg, s_null.unsqueeze(-1)], -1), -1)
    ref = pe[..., :30] @ v
    got = torch.nn.functional.scaled_dot_product_attention(q, k, v) * (1 - dd).unsqueeze(-1)
    report("sink == explicit zero-value null key", torch.allclose(got, ref, atol=1e-5))

    ra = af.register()
    import anchor_variants as av
    report("registered (budget applies)", set(af.AF_VARIANTS) <= set(av.VARIANTS)
           and not set(af.AF_VARIANTS) & set(ra.FULL_VARIANTS) and av.inference_overrides("cap_f0floor") == {})
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
