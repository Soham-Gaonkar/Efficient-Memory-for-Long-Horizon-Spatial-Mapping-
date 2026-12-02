"""
Anchor-mass floor (B12, training-free). Follows B08 (a 1.25M cache places late frames better but early frames worse
than OVGGT 200K) and B09 (frame-0 attention mass falls ~1/t as the cache grows; restoring it helps, frame-0-specific).
Question: with a large cache, does keeping frame 0's attention mass at the level the model has under OVGGT's 200K
budget remove the cost of the larger cache, and is the effect specific to frame 0 (critic 2026-11-30: matched-mass
controls, dose, equal-memory arm)?

Variants (eviction ON; budget = protocol total_budget, or protocol "variant_budgets"[variant]; all 24 global layers;
registered into anchor_variants / run_ablation at import like frame0_attn.py; no hashed file is modified):
  cap_plain        no change (measurement only; sanity: outputs == official at the same budget and seed)
  cap_f0floor      per (layer, call): ONE bias b >= 0 on frame-0 keys, shared by all heads, the smallest such that the
                   head- and patch-query-mean frame-0 mass >= F0_TARGET[layer] (attn_balance.F0_TARGET = OVGGT 200K
                   per-layer median at t >= 99, B09 attention measurement, not tuned on accuracy). Solved exactly:
                   biased mass of one query = sigmoid(logit p + b), bisection on b. Never suppresses (b = 0 if above).
  cap_f0floor_x05 / _x2   dose: target x0.5 / x2 (capped at MAX_TARGET)
  off_f0floor      the same floor at OVGGT's own budget (equal-memory arm; set "variant_budgets": {"off_f0floor": 200000})
  cap_sink         control, content-free: the mass the floor would add to frame 0 (per head and query) goes to a
                   null key with zero value instead: out = O (1 - d), d = sigmoid(logit p + b) - p
  cap_f1floor      control, non-reference frame: the same mean mass delta is added to frame 1 (adjacent view of
                   frame 0, similar content, but not the coordinate reference); t < 2 or delta = 0 -> no bias
Bias applied as the exact correction of the plain fused SDPA output (frame0_attn.biased_sdpa):
  out = (O + c out_A) / (1 + c), c = (e^b - 1) p_A, p_A = exp(lse_A - L), L = chunked logsumexp over all keys.
Measurement as B09 (attn_mass.json every 10th frame, includes the bias / temperature); bias_log.json = b per call.
  python research/anchor_floor.py --bench ../outputs/benchmarks/B12_anchor_floor --list_tasks
  (NRGBD protocols, sequences "nrgbd/<scene>", go through research/run_nrgbd.py automatically)
CPU test: python research/test_anchor_floor.py
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import frame0_attn as f0  # noqa: E402
import attn_balance as ab  # noqa: E402

FLOOR = {"cap_f0floor": 1.0, "off_f0floor": 1.0, "cap_f0floor_x05": 0.5, "cap_f0floor_x2": 2.0}   # target scale
AF_VARIANTS = ("cap_plain", "cap_sink", "cap_f1floor") + tuple(FLOOR)
B_MAX = 12.0
ITERS = 40
MAX_TARGET = 0.95
# b applied; mass of the selected group (frame 0 / null key / frame 1) before and after; delta = mass the frame-0
# floor adds at this call (the matched amount for the controls)
LOG_COLUMNS = ["t", "layer", "b", "sel_mass_before", "sel_mass_after", "f0_floor_delta"]


def lse_all(qf, k):
    """logsumexp over all keys of qf @ k^T, chunked (no full [Lq, N] matrix). qf [B, H, Lq, D] fp32 (pre-scaled)."""
    return torch.logsumexp(torch.stack([torch.logsumexp(qf @ k[:, :, i:i + f0.CHUNK].float().transpose(-1, -2), -1)
                                        for i in range(0, k.shape[2], f0.CHUNK)]), 0)          # [B, H, Lq]


def group(qf, k, v, sel, L):
    """Unbiased mass p [B, H, Lq] on keys sel [H, N] and the attention output restricted to them (per head, or None
    if the head has no selected key)."""
    P, OA = torch.zeros_like(L), []
    for h in range(qf.shape[1]):
        idx = sel[h].nonzero().squeeze(1)
        if idx.numel() == 0:
            OA.append(None)
            continue
        lg = qf[:, h] @ k[:, h, idx].float().transpose(-1, -2)                                  # [B, Lq, nA]
        P[:, h] = torch.exp(torch.logsumexp(lg, -1) - L[:, h])
        OA.append(torch.softmax(lg, -1) @ v[:, h, idx].float())
    return P.clamp(1e-12, 1 - 1e-6), OA


def mean_mass(P, OA, b=0.0):
    """Head mean (heads with selected keys) of the patch-query mean of the mass after adding b to the logits."""
    hs = [h for h, o in enumerate(OA) if o is not None]
    if not hs:
        return 0.0
    p = P[:, hs, f0.N_SPECIAL:]
    return float(torch.sigmoid(torch.logit(p) + b).mean()) if b else float(p.mean())


def solve_floor(P, OA, target):
    """Smallest b in [0, B_MAX] with mean_mass(b) >= target (bisection; mass is increasing in b)."""
    hs = [h for h, o in enumerate(OA) if o is not None]
    if not hs or mean_mass(P, OA) >= target:
        return 0.0
    lp = torch.logit(P[:, hs, f0.N_SPECIAL:]).flatten()
    lo, hi = 0.0, B_MAX
    if float(torch.sigmoid(lp + hi).mean()) < target:
        return hi
    for _ in range(ITERS):
        mid = 0.5 * (lo + hi)
        if float(torch.sigmoid(lp + mid).mean()) < target:
            lo = mid
        else:
            hi = mid
    return hi


def apply_bias(out, P, OA, b):
    """out [B, H, Lq, D] fp32 = plain attention output -> output with +b on the selected keys (exact)."""
    if b <= 0:
        return out
    for h, oa in enumerate(OA):
        if oa is None:
            continue
        c = (math.exp(b) - 1.0) * P[:, h].unsqueeze(-1)
        out[:, h] = (out[:, h] + c * oa) / (1.0 + c)
    return out


class FloorHook(ab.BalanceHook):
    def __init__(self, model, variant, seed=0, check=False, every=f0.EVERY, ref_budget=f0.REF_BUDGET, target=None):
        assert variant in AF_VARIANTS, variant
        f0.Frame0Hook.__init__(self, model, "f0_official", seed=seed, check=check, every=every, ref_budget=ref_budget)
        self.variant = variant
        self.target = list(ab.F0_TARGET if target is None else target)
        self.bias_log = []          # LOG_COLUMNS per call of the biased variants

    def sdpa(self, q, k, v, *a, **kw):
        l, tr = self.cur_layer, self.tracer
        if l is None or tr.T is None or q.shape[2] != tr.T:
            return TF.scaled_dot_product_attention(q, k, v, *a, **kw)
        assert not a, "expects keyword arguments only"
        assert kw.get("attn_mask") is None and not kw.get("dropout_p"), "expects no mask / dropout"
        t, T, H = tr.frame, tr.T, q.shape[1]
        ids = self._ids(l, k.shape[2], H, q.device)
        meas = t % self.every == self.every - 1
        if self.variant == "cap_plain" or t < 1:
            if meas:
                self._measure_h(q, k, ids, None, None, t, l)
            return TF.scaled_dot_product_attention(q, k, v, **kw)
        O = TF.scaled_dot_product_attention(q, k, v, **kw)
        fid = ids // T
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            qf = q.float() * (kw.get("scale") or 1.0 / math.sqrt(q.shape[-1]))
            L = lse_all(qf, k)
            sel = fid == 0
            P, OA = group(qf, k, v, sel, L)
            b = solve_floor(P, OA, min(FLOOR.get(self.variant, 1.0) * self.target[l], MAX_TARGET))
            m0, m1 = mean_mass(P, OA), mean_mass(P, OA, b)
            delta, out, b_meas = m1 - m0, O, b          # delta = mean frame-0 mass the floor adds
            if self.variant in FLOOR:
                if b > 0:
                    out = apply_bias(O.float(), P, OA, b).to(O.dtype)
            elif self.variant == "cap_sink":           # selected group = the null key
                b_meas, m0, m1 = 0.0, 0.0, 0.0
                if b > 0:
                    d = torch.sigmoid(torch.logit(P) + b) - P                                   # [B, H, Lq]
                    d[:, [h for h, o in enumerate(OA) if o is None]] = 0.0
                    out = (O.float() * (1.0 - d).unsqueeze(-1)).to(O.dtype)
                    m1 = mean_mass(d.clamp(1e-12, 1 - 1e-6), OA)
            else:                                        # cap_f1floor
                b = b_meas = m0 = m1 = 0.0
                sel = fid == 1
                if t >= 2 and delta > 0:
                    P1, OA1 = group(qf, k, v, sel, L)
                    m0 = mean_mass(P1, OA1)
                    b = b_meas = solve_floor(P1, OA1, min(m0 + delta, 0.999))
                    m1 = mean_mass(P1, OA1, b)
                    if b > 0:
                        out = apply_bias(O.float(), P1, OA1, b).to(O.dtype)
        self.bias_log.append([int(t), int(l), round(b, 4), round(m0, 5), round(m1, 5), round(delta, 5)])
        if b > 0:
            self.n_biased += 1
        if meas:
            self._measure_h(q, k, ids, torch.full((H,), b_meas) if b_meas > 0 else None, sel, t, l)
        return out

    def detach(self):
        path = f0._RUN_DIR["path"]
        super().detach()
        if path is not None and self.bias_log:
            with open(os.path.join(path, "bias_log.json"), "w") as fh:
                json.dump({"variant": self.variant, "target": self.target, "columns": LOG_COLUMNS,
                           "rows": self.bias_log}, fh)


def file_hash(path=None):
    with open(os.path.abspath(path or __file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def budget_for(proto, variant, default):
    """Per-variant budget: protocol "variant_budgets"[variant] if present, else the protocol total budget."""
    return (proto or {}).get("variant_budgets", {}).get(variant, default)


def register():
    import anchor_variants as av
    ra = ab.register()          # f0_* and ab_* variants + run_one wrapper that sets f0._RUN_DIR
    if AF_VARIANTS[0] in av.VARIANTS:
        return ra
    av.VARIANTS = tuple(av.VARIANTS) + AF_VARIANTS       # NOT in FULL_VARIANTS: the protocol budget applies
    orig_install, orig_over, orig_run_one = av.install, av.inference_overrides, ra.run_one

    def run_one(a, variant, seed, run_dir, proto):       # a.budget is read inside run_one (model + run_config)
        keep = a.budget
        a.budget = budget_for(proto, variant, keep)
        try:
            return orig_run_one(a, variant, seed, run_dir, proto)
        finally:
            a.budget = keep
    ra.run_one = run_one

    def install(model, variant, seed=0, check=False):
        if variant in AF_VARIANTS:
            return FloorHook(model, variant, seed=seed, check=check).attach()
        return orig_install(model, variant, seed=seed, check=check)

    def inference_overrides(variant):
        return {} if variant in AF_VARIANTS else orig_over(variant)
    av.install, av.inference_overrides = install, inference_overrides
    return ra


def main():
    ra = register()
    proto = None
    if "--bench" in sys.argv:
        bench = sys.argv[sys.argv.index("--bench") + 1]
        proto = json.load(open(os.path.join(bench, "protocol.json")))
        if "--list_tasks" not in sys.argv and "--allow_code_change" not in sys.argv:
            for rel, path in (("research/anchor_floor.py", __file__), ("research/attn_balance.py", ab.__file__),
                              ("research/frame0_attn.py", f0.__file__)):
                if proto["code"].get(rel) != file_hash(path):
                    sys.exit(f"{rel} hash {file_hash(path)} != protocol {proto['code'].get(rel)}")
    if proto is not None and proto["sequences"][0].startswith("nrgbd/"):
        import run_nrgbd
        run_nrgbd.main()
    else:
        ra.main()


if __name__ == "__main__":
    main()
