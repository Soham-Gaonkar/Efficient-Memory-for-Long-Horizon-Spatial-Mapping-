"""
CPU test for research/frame0_attn.py (random-weight small OVGGT from test_cache_tracer.py, noise frames).
  1. biased_sdpa == explicit softmax(qk/sqrt(D) + b*sel) v (fp32), and == plain SDPA when b = 0,
  2. f0_official / f0_full (measurement only) are bit-identical to official / full cache without hooks,
  3. measured masses (frame 0, current, specials, other) sum to 1; one record per measured (frame, layer),
  4. f0_full_bias: bias is applied, frame-0 mass rises vs f0_full, outputs change; prevbias raises t-1 instead,
  5. registration: variants visible to anchor_variants / run_ablation, F restored after detach.
Run from OVGGT/:   python research/test_frame0_attn.py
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

ok = True


def report(name, cond, msg=""):
    global ok
    ok &= bool(cond)
    print(f"[{'ok' if cond else 'FAIL'}] {name} {msg}")


def same(a, b):
    return all(torch.equal(x[k], y[k]) for x, y in zip(a, b) for k in x)


def main():
    g = torch.Generator().manual_seed(0)
    f0.CHUNK = 16  # exercise the chunked logsumexp
    for N in (20, 57):
        q, k, v = (torch.randn(1, 4, n, 16, generator=g) for n in (11, N, N))
        sel = torch.rand(4, N, generator=g) > 0.6
        b = 1.7
        ref = torch.softmax(q @ k.transpose(-1, -2) / 4.0 + b * sel.float()[:, None, :], -1) @ v
        out = f0.biased_sdpa(q, k, v, sel, b)
        report(f"biased_sdpa == explicit (N={N})", torch.allclose(out, ref, atol=1e-5), f"max {float((out-ref).abs().max()):.1e}")
        out0 = f0.biased_sdpa(q, k, v, sel, 0.0)
        report(f"biased_sdpa b=0 == SDPA (N={N})", torch.allclose(out0, TF.scaled_dot_product_attention(q, k, v), atol=1e-6))

    frames = tct.make_frames()
    T = tct.T
    kw = dict(history_anchor_strategy="coverage", coverage_threshold=1.01, min_anchor_interval=3, anchor_keep_ratio=0.2)
    budget = 24 * 5 * T
    orig_F = attn_mod.F

    def model(full):
        m = tct.build_small_model(total_budget=budget)
        m.total_budget = None if full else budget
        return m

    res = {}
    for name, full, var in (("official", False, "f0_official"), ("full", True, "f0_full"),
                            ("bias", True, "f0_full_bias"), ("prev", True, "f0_full_prevbias")):
        torch.manual_seed(0)
        m = model(full)
        ref = tct.run(m, frames, kw) if name in ("official", "full") else None
        hook = f0.Frame0Hook(m, var, every=3, ref_budget=budget)
        preds = tct.run(m, frames, kw, tracer=hook)
        res[name] = (ref, preds, hook)
        report(f"{var}: F restored after detach", attn_mod.F is orig_F
               and all("forward" not in b.attn.__dict__ for b in m.aggregator.global_blocks))
        n_meas = len([t for t in range(len(frames)) if t % 3 == 2])
        report(f"{var}: one record per measured (frame, layer)", len(hook.mass) == n_meas * 24, f"({len(hook.mass)})")
        tot = np.array([r["f0"] + r["cur"] + r["spec"] + r["other"] for r in hook.mass])
        report(f"{var}: masses sum to 1", np.allclose(tot, 1, atol=1e-4), f"(range {tot.min():.5f}-{tot.max():.5f})")
        if ref is not None:
            report(f"{var}: bit-identical to the unhooked run", same(ref, preds))
    _, pb, hb = res["bias"]
    _, pf, hf = res["full"]
    report("bias applied", hb.n_biased > 0 and max(r["bias"] for r in hb.mass) > 0,
           f"(calls {hb.n_biased}, max b {max(r['bias'] for r in hb.mass):.2f})")
    key = lambda h: {(r["t"], r["layer"]): r for r in h.mass}  # noqa: E731
    kb, kf, kp = key(hb), key(hf), key(res["prev"][2])
    late = [k for k in kb if kb[k]["bias"] > 0]
    d0 = np.mean([kb[k]["f0"] - kf[k]["f0"] for k in late])
    report("bias raises frame-0 mass vs full cache", d0 > 0, f"(mean +{d0:.4f} over {len(late)} calls)")
    dp = np.mean([kp[k]["f0"] - kf[k]["f0"] for k in late])
    report("prevbias does not raise frame-0 mass", dp <= 1e-6, f"(mean {dp:+.4f})")
    report("bias changes predictions", not same(pf, pb))
    ra = f0.register()
    import anchor_variants as av
    report("registered", set(f0.F0_VARIANTS) <= set(av.VARIANTS) and set(f0.F0_FULL) <= set(ra.FULL_VARIANTS)
           and av.inference_overrides("f0_full") == {})
    print("ALL OK" if ok else "SOME CHECKS FAILED")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
