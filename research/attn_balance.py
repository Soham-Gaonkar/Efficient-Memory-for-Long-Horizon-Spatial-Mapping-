"""
Attention-balance test (training-free, B11). Follows B09 (frame-0 bias recovers part of the full-cache gap).
Questions: (A) does uniform sharpening (Eco3R, arXiv 2611.18099: logits x1.15 helps full VGGT) do as well as a
targeted bias? (B) which token groups matter beyond frame 0 (current frame, past special tokens)? (C) does matching
OVGGT's per-layer frame-0 mass close the gap (B09 used one scalar bias for all 24 layers)?

Variants (full cache, all 24 global layers; registered into anchor_variants / run_ablation at import, like
frame0_attn.py; no hashed file is modified):
  ab_temp110 / ab_temp115 / ab_temp130   logits x s for every key (q scaled by s), s = 1.10 / 1.15 / 1.30
  ab_f0cur      +b_t on frame-0 keys and current-frame keys
  ab_f0spec     +b_t on frame-0 keys and the special tokens (camera + registers) of past frames 1..t-1
  ab_all        +b_t on frame 0, current frame and past special tokens
  ab_f0match    frame-0 keys only, per (layer, head, call) bias chosen so the query-averaged frame-0 mass equals
                OVGGT's per-layer frame-0 mass (B09 f0_official, median over t >= 99 and seqs; F0_TARGET below)
  b_t = max(0, ln(N_t / N_ref)), N_ref = 200000 / 24 (as B09). The B09 variants f0_full / f0_full_bias are the
  references (same code path, same environment).
Bias = exact correction of the plain fused SDPA output (frame0_attn.biased_sdpa, generalised to a per-head bias).
Measurement as B09 (attn_mass.json every 10th frame; includes the bias / temperature).
  python research/attn_balance.py --bench ../outputs/benchmarks/B11_attn_balance --list_tasks
CPU test: python research/test_attn_balance.py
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

TEMPS = {"ab_temp110": 1.10, "ab_temp115": 1.15, "ab_temp130": 1.30}
GROUPS = {"ab_f0cur": ("f0", "cur"), "ab_f0spec": ("f0", "spec"), "ab_all": ("f0", "cur", "spec"),
          "ab_f0match": ("f0",)}
AB_VARIANTS = tuple(TEMPS) + tuple(GROUPS)
# B09 f0_official frame-0 mass per global layer (median over t >= 99 of the median over 18 seqs), b09_mass_by_layer.csv
F0_TARGET = [0.1127, 0.1418, 0.082, 0.0682, 0.0655, 0.0746, 0.0647, 0.0561, 0.0894, 0.0708, 0.1826, 0.223,
             0.2257, 0.2556, 0.5829, 0.4463, 0.2521, 0.1488, 0.1776, 0.2611, 0.0966, 0.1623, 0.1065, 0.1292]
B_CLAMP = 12.0


def balanced_sdpa(q, k, v, sel, b=None, target=None, **kw):
    """Softmax attention with +b[h] on the logits of keys where sel [H, N] is True. q, k, v [B, H, N, D].
    b: [H] tensor, or None with target (float): b[h] = logit(target) - logit(mean_q p_A[h]), p_A = unbiased mass on
    the selected keys, so the query-averaged biased mass on them is ~target. Returns (out, b used [H]).
    Exact: out = (O + c out_A) / (1 + c), c = (e^b - 1) p_A (see frame0_attn.biased_sdpa)."""
    assert kw.get("attn_mask") is None and not kw.get("dropout_p"), "expects no mask / dropout"
    O = TF.scaled_dot_product_attention(q, k, v, **kw)
    scale = kw.get("scale") or 1.0 / math.sqrt(q.shape[-1])
    H = q.shape[1]
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf = q.float() * scale
        L = torch.logsumexp(torch.stack([torch.logsumexp(qf @ k[:, :, i:i + f0.CHUNK].float().transpose(-1, -2), -1)
                                         for i in range(0, k.shape[2], f0.CHUNK)]), 0)            # [B, H, Lq]
        out = O.float()
        b_used = torch.zeros(H, dtype=torch.float32, device=q.device)
        for h in range(H):
            idx = sel[h].nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            lg = qf[:, h] @ k[:, h, idx].float().transpose(-1, -2)                                  # [B, Lq, nA]
            p_a = torch.exp(torch.logsumexp(lg, -1) - L[:, h]).clamp(1e-12, 1 - 1e-7)               # [B, Lq]
            if target is not None:
                pb = float(p_a.mean())
                bh = math.log(target / (1 - target)) - math.log(pb / (1 - pb))
                bh = max(-B_CLAMP, min(B_CLAMP, bh))
            else:
                bh = float(b[h])
            b_used[h] = bh
            if bh == 0:
                continue
            out_a = torch.softmax(lg, -1) @ v[:, h, idx].float()
            c = (math.exp(bh) - 1.0) * p_a.unsqueeze(-1)
            out[:, h] = (out[:, h] + c * out_a) / (1.0 + c)
    return out.to(O.dtype), b_used


class BalanceHook(f0.Frame0Hook):
    def __init__(self, model, variant, seed=0, check=False, every=f0.EVERY, ref_budget=f0.REF_BUDGET, target=None):
        assert variant in AB_VARIANTS, variant
        super().__init__(model, "f0_full", seed=seed, check=check, every=every, ref_budget=ref_budget)
        self.variant = variant
        self.target = list(F0_TARGET if target is None else target)

    def sdpa(self, q, k, v, *a, **kw):
        l, tr = self.cur_layer, self.tracer
        if l is None or tr.T is None or q.shape[2] != tr.T:
            return TF.scaled_dot_product_attention(q, k, v, *a, **kw)
        assert not a, "expects keyword arguments only"
        t, T, H = tr.frame, tr.T, q.shape[1]
        ids = self._ids(l, k.shape[2], H, q.device)
        if self.variant in TEMPS:
            q = q * TEMPS[self.variant]
            if t % self.every == self.every - 1:
                self._measure_h(q, k, ids, None, None, t, l)
            return TF.scaled_dot_product_attention(q, k, v, **kw)
        if t < 1:
            if t % self.every == self.every - 1:
                self._measure_h(q, k, ids, None, None, t, l)
            return TF.scaled_dot_product_attention(q, k, v, **kw)
        fid, tok = ids // T, ids % T
        masks = {"f0": fid == 0, "cur": fid == t, "spec": (fid > 0) & (fid < t) & (tok < f0.N_SPECIAL)}
        sel = torch.zeros_like(masks["f0"])
        for g in GROUPS[self.variant]:
            sel |= masks[g]
        if self.variant == "ab_f0match":
            out, b = balanced_sdpa(q, k, v, sel, target=self.target[l], **kw)
        else:
            bt = max(0.0, math.log(k.shape[2] / self.n_ref))
            if bt == 0:
                out, b = TF.scaled_dot_product_attention(q, k, v, **kw), None
            else:
                out, b = balanced_sdpa(q, k, v, sel, b=torch.full((H,), bt), **kw)
        if b is not None:
            self.n_biased += 1
        if t % self.every == self.every - 1:
            self._measure_h(q, k, ids, b, sel, t, l)
        return out

    def _measure_h(self, q, k, ids, b, sel, t, l):
        """frame0_attn._measure with a per-head bias b [H] (or None); records the head-mean bias."""
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            T = self.tracer.T
            fid, tok = ids // T, ids % T
            groups = {"f0": fid == 0, "cur": fid == t, "spec": (fid > 0) & (fid < t) & (tok < f0.N_SPECIAL)}
            groups["other"] = ~(groups["f0"] | groups["cur"] | groups["spec"])
            acc = {g: 0.0 for g in groups}
            D, H = q.shape[-1], q.shape[1]
            for h in range(H):
                lg = (q[0, h, f0.N_SPECIAL:].float() @ k[0, h].float().T) / math.sqrt(D)
                if b is not None and float(b[h]) != 0:
                    lg = lg + float(b[h]) * sel[h].float().unsqueeze(0)
                p = torch.softmax(lg, -1).mean(0)
                for g, m in groups.items():
                    acc[g] += float(p[m[h]].sum()) / H
            self.mass.append({"t": int(t), "layer": int(l), "n_keys": int(k.shape[2]),
                              "bias": round(float(b.mean()), 4) if b is not None else 0.0,
                              **{g: round(v, 6) for g, v in acc.items()}})


def file_hash(path=None):
    with open(os.path.abspath(path or __file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def register():
    import anchor_variants as av
    import run_ablation as ra
    ra = f0.register()               # f0_* variants + run_one wrapper that sets f0._RUN_DIR (attn_mass.json)
    if AB_VARIANTS[0] in av.VARIANTS:
        return ra
    av.VARIANTS = tuple(av.VARIANTS) + AB_VARIANTS
    ra.FULL_VARIANTS = tuple(ra.FULL_VARIANTS) + AB_VARIANTS
    orig_install, orig_over = av.install, av.inference_overrides

    def install(model, variant, seed=0, check=False):
        if variant in AB_VARIANTS:
            return BalanceHook(model, variant, seed=seed, check=check).attach()
        return orig_install(model, variant, seed=seed, check=check)

    def inference_overrides(variant):
        return {} if variant in AB_VARIANTS else orig_over(variant)
    av.install, av.inference_overrides = install, inference_overrides
    return ra


def main():
    ra = register()
    if "--bench" in sys.argv and "--list_tasks" not in sys.argv and "--allow_code_change" not in sys.argv:
        bench = sys.argv[sys.argv.index("--bench") + 1]
        proto = json.load(open(os.path.join(bench, "protocol.json")))
        for rel, path in (("research/attn_balance.py", __file__), ("research/frame0_attn.py", f0.__file__)):
            if proto["code"].get(rel) != file_hash(path):
                sys.exit(f"{rel} hash {file_hash(path)} != protocol {proto['code'].get(rel)}")
    ra.main()


if __name__ == "__main__":
    main()
