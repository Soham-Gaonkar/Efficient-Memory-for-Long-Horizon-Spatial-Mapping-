"""
Frame-0 attention test (training-free, B09). Hypothesis H-f0: the point head outputs every frame in frame-0
coordinates (VGGT txt l.366-388); in the full cache frame 0 is 1 of t+1 frames and gets little attention, so
placement degrades; OVGGT keeps frame 0 whole and only a few % of every other frame, so frame 0 keeps a large share.

Variants (registered into anchor_variants / run_ablation at import; those files are NOT modified, so running B08
protocols keep their code hashes):
  f0_official        OVGGT official settings + measurement
  f0_full            full cache + measurement
  f0_full_bias       full cache, logit offset +b_t on every frame-0 key in all 24 global layers,
                     b_t = max(0, ln(N_t / N_ref)), N_t = keys in the call, N_ref = REF_BUDGET / 24 (OVGGT's per-layer
                     budget). Frame 0 then gets the prior weight it would have in a context of OVGGT's size.
  f0_full_prevbias   control: the same b_t on the keys of the previous frame t-1 instead of frame 0
Measurement (frames t with t % EVERY == EVERY - 1, all global layers): attention of the current frame's patch queries,
head-averaged, split into frame-0 keys / current-frame keys / special tokens of other past frames / other past
patches; written to <run>/attn_mass.json (bias included when the variant has one).
Bias: exact logit offset, computed as a correction of the plain fused SDPA output (see biased_sdpa; v2 2026-11-29,
v1's padded-channel version ran out of GPU memory in the B09 smoke run, job 81501, at frame ~160).
v3 (2026-11-29): LeanCacheTracer, see _lean_tracer_cls (job 81513: all full-cache variants OOM at frames 130-190).
Needs a CacheTracer (key identities), attached inside the hook.

Run through run_ablation.py's protocol machinery (same eval, seeds, hash checks + this file's hash):
  python research/frame0_attn.py --bench ../outputs/benchmarks/B09_frame0 --list_tasks
  python research/frame0_attn.py --bench ../outputs/benchmarks/B09_frame0 --task_id 0
CPU test: python research/test_frame0_attn.py
"""
import hashlib
import json
import math
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import ovggt.layers.attention as attn_mod  # noqa: E402
from cache_tracer import CacheTracer  # noqa: E402

F0_VARIANTS = ("f0_official", "f0_full", "f0_full_bias", "f0_full_prevbias")
F0_FULL = ("f0_full", "f0_full_bias", "f0_full_prevbias")
REF_BUDGET = 200000      # OVGGT's total budget; N_ref = REF_BUDGET / depth
EVERY = 10               # measure at t = 9, 19, 29, ...
N_SPECIAL = 5
CHUNK = 4096             # keys per chunk for the logsumexp in biased_sdpa (~0.3 GB fp32 at 16 heads x 1041 queries)
_RUN_DIR = {"path": None}


def biased_sdpa(q, k, v, sel, b, **kw):
    """SDPA with +b added to the logits of keys where sel [H, N] is True. q, k, v [B, H, N, D].
    Exact and without copies of k/v (v1 padded k/v to D+8 and ran out of memory at ~160 frames of full cache):
      O = plain fused SDPA, L = logsumexp of all logits (computed in key chunks), A = selected keys,
      p_A = exp(lse_A - L) = unbiased attention mass on A, c = (e^b - 1) p_A,
      out = (O + c * out_A) / (1 + c)   (= softmax with +b on A, renormalised)."""
    assert kw.get("attn_mask") is None and not kw.get("dropout_p"), "bias path expects no mask / dropout"
    O = TF.scaled_dot_product_attention(q, k, v, **kw)
    if b <= 0:
        return O
    scale = kw.get("scale") or 1.0 / math.sqrt(q.shape[-1])
    with torch.autocast(device_type=q.device.type, enabled=False):
        qf = q.float() * scale
        L = torch.logsumexp(torch.stack([torch.logsumexp(qf @ k[:, :, i:i + CHUNK].float().transpose(-1, -2), -1)
                                         for i in range(0, k.shape[2], CHUNK)]), 0)            # [B, H, Lq]
        out = O.float()
        for h in range(q.shape[1]):
            idx = sel[h].nonzero().squeeze(1)
            if idx.numel() == 0:
                continue
            lg = qf[:, h] @ k[:, h, idx].float().transpose(-1, -2)                                  # [B, Lq, nA]
            lse_a = torch.logsumexp(lg, -1)
            out_a = torch.softmax(lg, -1) @ v[:, h, idx].float()                                    # [B, Lq, D]
            c = (math.exp(b) - 1.0) * torch.exp(lse_a - L[:, h]).unsqueeze(-1)
            out[:, h] = (out[:, h] + c * out_a) / (1.0 + c)
    return out.to(O.dtype)


def _lean_tracer_cls():
    """CacheTracer whose anchor-sync wrapper does not keep the pre-sync keys of all layers alive when check=False.
    CacheTracer.sync stores pre_k = [k of every layer] (used only by check) for the duration of the sync, while the
    original sync replaces layers one at a time; in the full cache that holds one extra copy of all keys
    (~16 GB fp32 at 160 frames) -> B09 job 81513 OOM at anchor frames. cache_tracer.py is hashed by many protocols,
    so the one line is patched here at import (exact match asserted); behaviour is unchanged when check=False."""
    import inspect
    import textwrap
    import cache_tracer as ct
    old = "pre_k = [None if kv is None else kv[0] for kv in past_key_values]"
    src = textwrap.dedent(inspect.getsource(ct.CacheTracer._make_sync))
    assert src.count(old) == 1, "cache_tracer.CacheTracer._make_sync changed; update frame0_attn._lean_tracer_cls"
    ns = {}
    exec(compile(src.replace(old, old + " if self.check else None"), ct.__file__, "exec"), vars(ct).copy(), ns)
    return type("LeanCacheTracer", (CacheTracer,), {"_make_sync": ns["_make_sync"]})


LeanCacheTracer = _lean_tracer_cls()


class _FProxy:
    def __init__(self, hook):
        self._hook = hook

    def __getattr__(self, name):
        return getattr(TF, name)

    def scaled_dot_product_attention(self, q, k, v, *a, **kw):
        return self._hook.sdpa(q, k, v, *a, **kw)


class Frame0Hook:
    def __init__(self, model, variant, seed=0, check=False, every=EVERY, ref_budget=REF_BUDGET):
        assert variant in F0_VARIANTS, variant
        self.model, self.variant, self.every = model, variant, every
        self.n_ref = ref_budget / model.aggregator.depth
        self.tracer = LeanCacheTracer(model, out_dir=None, check=check, save_ids_every=0)
        self.events = []
        self.mass = []           # dicts {t, layer, n_keys, bias, f0, cur, spec, other}
        self.cur_layer = None
        self._wrapped, self._orig_F = [], None
        self.n_biased = 0

    # -------------------------------------------------------------- attach / detach
    def attach(self):
        self.tracer.attach()
        for l, blk in enumerate(self.model.aggregator.global_blocks):
            orig = blk.attn.forward

            def fwd(*a, _orig=orig, _l=l, **kw):
                self.cur_layer = _l
                try:
                    return _orig(*a, **kw)
                finally:
                    self.cur_layer = None
            blk.attn.forward = fwd
            self._wrapped.append(blk.attn)
        self._orig_F = attn_mod.F
        attn_mod.F = _FProxy(self)
        return self

    def detach(self):
        for m in self._wrapped:
            del m.forward
        self._wrapped = []
        if self._orig_F is not None:
            attn_mod.F = self._orig_F
            self._orig_F = None
        self.tracer.close()
        if _RUN_DIR["path"] is not None:
            with open(os.path.join(_RUN_DIR["path"], "attn_mass.json"), "w") as fh:
                json.dump({"variant": self.variant, "every": self.every, "n_ref": self.n_ref,
                           "n_biased_calls": self.n_biased, "records": self.mass}, fh)

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
        return False

    # -------------------------------------------------------------- per call
    def _ids(self, l, n_keys, H, dev):
        """Key identities (gid = frame * T + tok) of layer l's attention call at the current frame
        (same logic as attn_corr_probe.AttnCorrProbe._attended_ids)."""
        tr = self.tracer
        t, T = tr.frame, tr.T
        new = (torch.arange(T, device=dev, dtype=torch.long) + t * T).unsqueeze(0).expand(H, T)
        prev = tr.ids[l]
        full = new if prev is None else torch.cat([prev.to(dev), new], 1)
        rec = tr._evict.get(l)
        if rec is not None and rec["slots"] is not None:
            full = torch.gather(full, 1, rec["slots"].to(dev))
        if full.shape[1] != n_keys:
            raise RuntimeError(f"frame {t} layer {l}: ids N={full.shape[1]} but attention k N={n_keys}")
        return full

    def sdpa(self, q, k, v, *a, **kw):
        l, tr = self.cur_layer, self.tracer
        if l is None or tr.T is None or q.shape[2] != tr.T:
            return TF.scaled_dot_product_attention(q, k, v, *a, **kw)
        t, T = tr.frame, tr.T
        H = q.shape[1]
        ids = self._ids(l, k.shape[2], H, q.device)
        fid = ids // T
        b, sel = 0.0, None
        if self.variant in ("f0_full_bias", "f0_full_prevbias") and t >= 1:
            b = max(0.0, math.log(k.shape[2] / self.n_ref))
            sel = fid == (0 if self.variant == "f0_full_bias" else t - 1)
        if t % self.every == self.every - 1:
            self._measure(q, k, ids, b, sel, t, l)
        if b > 0:
            self.n_biased += 1
            assert not a, "bias path expects keyword arguments only"
            return biased_sdpa(q, k, v, sel, b, **kw)
        return TF.scaled_dot_product_attention(q, k, v, *a, **kw)

    def _measure(self, q, k, ids, b, sel, t, l):
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            T = self.tracer.T
            fid, tok = ids // T, ids % T
            groups = {"f0": fid == 0, "cur": fid == t, "spec": (fid > 0) & (fid < t) & (tok < N_SPECIAL)}
            groups["other"] = ~(groups["f0"] | groups["cur"] | groups["spec"])
            acc = {g: 0.0 for g in groups}
            D, H = q.shape[-1], q.shape[1]
            for h in range(H):
                lg = (q[0, h, N_SPECIAL:].float() @ k[0, h].float().T) / math.sqrt(D)      # [T-5, N]
                if b > 0:
                    lg = lg + b * sel[h].float().unsqueeze(0)
                p = torch.softmax(lg, -1).mean(0)                                          # [N]
                for g, m in groups.items():
                    acc[g] += float(p[m[h]].sum()) / H
            self.mass.append({"t": int(t), "layer": int(l), "n_keys": int(k.shape[2]), "bias": round(b, 4),
                              **{g: round(v, 6) for g, v in acc.items()}})


# ------------------------------------------------------------------ registration into the existing runner
def file_hash():
    with open(os.path.abspath(__file__), "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()[:16]


def register():
    import anchor_variants as av
    import run_ablation as ra
    if "f0_official" in av.VARIANTS:
        return ra
    av.VARIANTS = tuple(av.VARIANTS) + F0_VARIANTS
    ra.FULL_VARIANTS = tuple(ra.FULL_VARIANTS) + F0_FULL
    orig_install, orig_over, orig_run_one = av.install, av.inference_overrides, ra.run_one

    def install(model, variant, seed=0, check=False):
        if variant in F0_VARIANTS:
            return Frame0Hook(model, variant, seed=seed, check=check).attach()
        return orig_install(model, variant, seed=seed, check=check)

    def inference_overrides(variant):
        return {} if variant in F0_VARIANTS else orig_over(variant)

    def run_one(a, variant, seed, run_dir, proto):
        _RUN_DIR["path"] = str(run_dir)
        try:
            return orig_run_one(a, variant, seed, run_dir, proto)
        finally:
            _RUN_DIR["path"] = None
    av.install, av.inference_overrides, ra.run_one = install, inference_overrides, run_one
    return ra


def main():
    ra = register()
    if "--bench" in sys.argv and "--list_tasks" not in sys.argv and "--allow_code_change" not in sys.argv:
        bench = sys.argv[sys.argv.index("--bench") + 1]
        proto = json.load(open(os.path.join(bench, "protocol.json")))
        want = proto["code"].get("research/frame0_attn.py")
        if want != file_hash():
            sys.exit(f"research/frame0_attn.py hash {file_hash()} != protocol {want}")
    ra.main()


if __name__ == "__main__":
    main()
