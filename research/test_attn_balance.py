"""
CPU test for research/attn_balance.py (random-weight small OVGGT from test_cache_tracer.py, noise frames).
  1. balanced_sdpa: per-head bias == explicit softmax(qk/sqrt(D) + b_h sel) v; target mode hits the target mass;
     b = 0 == plain SDPA,
  2. every ab_* variant: runs, F restored, one record per measured (frame, layer), masses sum to 1, output differs from
     the plain full cache,
  3. ab_all raises current-frame and special mass vs f0_full; ab_f0cur raises current, not specials;
     ab_f0match brings frame-0 mass to the target closer than f0_full; temperatures sharpen (lower mass on 'other'),
  4. registration (and f0_* still registered).
Run from OVGGT/:   python research/test_attn_balance.py
"""
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import test_cache_tracer as tct  # noqa: E402  (installs test-only stubs)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import ovggt.layers.attention as attn_mod  # noqa: E402
import frame0_attn as f0  # noqa: E402
import attn_balance as ab  # noqa: E402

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
    for N in (20, 57):
        q, k, v = (torch.randn(1, 4, n, 16, generator=g) for n in (11, N, N))
        sel = torch.rand(4, N, generator=g) > 0.6
        b = torch.tensor([1.7, -0.5, 0.0, 3.0])
        ref = torch.softmax(q @ k.transpose(-1, -2) / 4.0 + b[None, :, None, None] * sel.float()[None, :, None, :], -1) @ v
        out, bu = ab.balanced_sdpa(q, k, v, sel, b=b)
        report(f"per-head bias == explicit (N={N})", torch.allclose(out, ref, atol=1e-5) and torch.allclose(bu, b),
               f"max {float((out - ref).abs().max()):.1e}")
        out0, _ = ab.balanced_sdpa(q, k, v, sel, b=torch.zeros(4))
        report(f"b = 0 == SDPA (N={N})", torch.allclose(out0, TF.scaled_dot_product_attention(q, k, v), atol=1e-6))
        out_t, bt = ab.balanced_sdpa(q, k, v, sel, target=0.4)
        p = torch.softmax(q @ k.transpose(-1, -2) / 4.0 + bt[None, :, None, None] * sel.float()[None, :, None, :], -1)
        mass = (p * sel.float()[None, :, None, :]).sum(-1).mean(-1)                 # [1, H] query-mean mass
        ref_t = p @ v
        report(f"target mode: output == explicit with returned b (N={N})", torch.allclose(out_t, ref_t, atol=1e-5))
        report(f"target mode: query-mean mass near 0.4 (N={N})", float((mass - 0.4).abs().max()) < 0.08,
               f"(masses {[round(float(x), 3) for x in mass[0]]})")

    frames = tct.make_frames()
    kw = dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3, anchor_keep_ratio=0.2)
    budget = 24 * 5 * tct.T
    orig_F = attn_mod.F

    def model():
        m = tct.build_small_model(total_budget=budget)
        m.total_budget = None
        return m

    torch.manual_seed(0)
    m = model()
    hf = f0.Frame0Hook(m, "f0_full", every=3, ref_budget=budget)
    pf = tct.run(m, frames, kw, tracer=hf)
    key = lambda h: {(r["t"], r["layer"]): r for r in h.mass}  # noqa: E731
    kf = key(hf)
    res = {}
    for var in ab.AB_VARIANTS:
        torch.manual_seed(0)
        m = model()
        h = ab.BalanceHook(m, var, every=3, ref_budget=budget, target=[0.3] * 24)
        preds = tct.run(m, frames, kw, tracer=h)
        res[var] = h
        report(f"{var}: F restored", attn_mod.F is orig_F and all("forward" not in b.attn.__dict__
                                                                  for b in m.aggregator.global_blocks))
        n_meas = len([t for t in range(len(frames)) if t % 3 == 2])
        report(f"{var}: records", len(h.mass) == n_meas * 24, f"({len(h.mass)})")
        tot = np.array([r["f0"] + r["cur"] + r["spec"] + r["other"] for r in h.mass])
        report(f"{var}: masses sum to 1", np.allclose(tot, 1, atol=1e-4))
        report(f"{var}: output differs from full cache", not same(pf, preds))

    def dmean(var, grp):
        kb = key(res[var])
        late = [kk for kk in kb if kk[0] >= 5]
        return float(np.mean([kb[kk][grp] - kf[kk][grp] for kk in late]))
    report("ab_all raises current-frame mass", dmean("ab_all", "cur") > 0, f"({dmean('ab_all', 'cur'):+.4f})")
    report("ab_all raises past-special mass", dmean("ab_all", "spec") > 0, f"({dmean('ab_all', 'spec'):+.4f})")
    report("ab_f0cur raises current, lowers specials", dmean("ab_f0cur", "cur") > 0 and dmean("ab_f0cur", "spec") < 0)
    report("ab_f0spec raises specials, lowers current", dmean("ab_f0spec", "spec") > 0 and dmean("ab_f0spec", "cur") < 0)
    km = key(res["ab_f0match"])
    late = [kk for kk in km if kk[0] >= 5]
    em = np.mean([abs(km[kk]["f0"] - 0.3) for kk in late])
    ef = np.mean([abs(kf[kk]["f0"] - 0.3) for kk in late])
    report("ab_f0match: frame-0 mass closer to target than f0_full", em < 0.5 * ef, f"(|err| {em:.4f} vs {ef:.4f})")
    s = [np.mean([r["other"] for r in res[v].mass]) for v in ("ab_temp110", "ab_temp130")]
    report("temperature changes attention (x1.30 differs from x1.10)", abs(s[1] - s[0]) > 1e-4, f"({s[0]:.4f} vs {s[1]:.4f})")

    ra = ab.register()
    import anchor_variants as av
    report("registered", set(ab.AB_VARIANTS) <= set(av.VARIANTS) and set(ab.AB_VARIANTS) <= set(ra.FULL_VARIANTS)
           and set(f0.F0_VARIANTS) <= set(av.VARIANTS) and av.inference_overrides("ab_all") == {})
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
