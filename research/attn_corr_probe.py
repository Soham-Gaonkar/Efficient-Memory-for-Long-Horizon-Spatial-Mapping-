"""
C1 feasibility probe: are OVGGT's global-attention weights usable 3D correspondences to the cached memory, good
enough for a robust pose solver? (docs/arch_ideation.md, "the KV cache is the map, the gauge is solved").

At the real attention call of every global layer (same q, k as the model: post q_norm + RoPE, after eviction), for
probe frames t and a fixed random subset of the current frame's patch queries with valid GT, per head:
  probs  = softmax(q k^T / sqrt(d)) over ALL attended keys (exactly the model's attention)
  key subsets: "all" = cached patch keys of frames < t with GT;  "old" = same with age t - f >= --old_age
    (matches to recent frames only give relative pose / drift; the gauge needs old keys)
  matchers per subset (each query -> one key):
    top1     argmax-logit key in the subset
    samepos  same patch index (row, col) in the most recent cached frame of the subset that holds it
             (2-D RoPE gives every frame the same grid -> the trivial positional baseline)
    random   uniform key of the subset (signal-free)
    oracle   nearest key in GT 3D (best any matcher could do with this cache)
  per matcher: p10 = fraction of matches with GT 3D error < 10 cm, med = median error,
    solver = RANSAC SE(3) from the queries' GT camera-frame points to the matched keys' GT world points
             -> rotation error (deg) and camera-centre error (m) vs the GT pose, inlier fraction (10 cm)
  any_past = fraction of queries whose overall argmax (all keys incl. specials / current frame) is a past patch
  top1_any_p10 = overall argmax is a past patch with GT AND within 10 cm (no silent runner-up)
  soft_p10 (attention-weighted mean point), pixel offset of top1 (patches), attention mass on past patches /
  past specials / current frame.
Per-query records (top1 frame/tok overall and in "all", logit margin) are saved for later re-cuts.
Predicted camera poses are saved for the camera-head baseline (aggregate mode).
GT: 7-Scenes depth + pose, one world point per 14x14 patch (research/covis_cache.py:patch_points; the 640x480 ->
518x392 resize is anisotropic, no crop). Key identities: research/cache_tracer.py (gid = frame*T + tok).
Model outputs are unchanged (CPU test: research/test_attn_corr_probe.py).

Run (GPU, sbatch slurm/attn_corr_probe.sh):  python research/attn_corr_probe.py --variant official
Aggregate (CPU):  python research/attn_corr_probe.py --aggregate ../outputs/experiments/attn_corr_official_<job>
  (layer, head) chosen on the 9 even-index seqs of TEST_SEQS, reported on the 9 odd-index seqs.
"""
import argparse
import json
import os
import socket
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
PROJECT_ROOT = os.path.dirname(REPO_ROOT)
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
sys.path.insert(0, HERE)

import torch  # noqa: E402
import torch.nn.functional as TF  # noqa: E402

import ovggt.layers.attention as attn_mod  # noqa: E402
from cache_tracer import CacheTracer, N_SPECIAL  # noqa: E402

TEST_SEQS = ["chess/seq-03", "chess/seq-05", "fire/seq-03", "fire/seq-04", "heads/seq-01", "office/seq-02",
             "office/seq-06", "office/seq-07", "office/seq-09", "pumpkin/seq-01", "pumpkin/seq-07",
             "redkitchen/seq-03", "redkitchen/seq-04", "redkitchen/seq-06", "redkitchen/seq-12", "redkitchen/seq-14",
             "stairs/seq-01", "stairs/seq-04"]
THR = 0.10        # metres (a patch covers ~6 cm of surface at 1-3 m)
SUBSETS = ("all", "old")
MATCHERS = ("top1", "samepos", "random", "oracle")
SCALAR = ["any_past", "top1_any_p10", "soft_p10", "top1_pixoff", "mass_past_patch", "mass_past_special",
          "mass_current", "n_keys", "n_queries"]
PER_SUB = ["n_keys_sub"] + [f"{m}_{s}" for m in MATCHERS for s in ("p10", "med", "rot", "pos", "inl")]
STATS = SCALAR + [f"{s}_{k}" for s in SUBSETS for k in PER_SUB]


def kabsch(S, D):
    """Batched rigid fit D ~ R S + t.  S, D: [B, n, 3] -> R [B, 3, 3], t [B, 3]."""
    ms, md = S.mean(1, keepdim=True), D.mean(1, keepdim=True)
    H = (S - ms).transpose(1, 2) @ (D - md)
    U, _, Vt = torch.linalg.svd(H)
    d = torch.sign(torch.det(Vt.transpose(1, 2) @ U.transpose(1, 2)))
    E = torch.diag_embed(torch.stack([torch.ones_like(d), torch.ones_like(d), d], -1))
    R = Vt.transpose(1, 2) @ E @ U.transpose(1, 2)
    return R, (md - ms @ R.transpose(1, 2)).squeeze(1)


def ransac_se3(src, dst, gen, iters=256, thr=THR):
    """Robust rigid fit dst ~ R src + t (3-point RANSAC + refit on inliers). Returns R, t, inlier fraction."""
    n = len(src)
    if n < 3:
        return None
    idx = torch.randint(n, (iters, 3), generator=gen).to(src.device)
    R, t = kabsch(src[idx], dst[idx])
    r = ((src[None] @ R.transpose(1, 2)) + t[:, None] - dst[None]).norm(dim=-1)   # [iters, n]
    inl = r < thr
    b = int(inl.sum(1).argmax())
    m = inl[b]
    if m.sum() >= 3:
        R1, t1 = kabsch(src[m][None], dst[m][None])
        R, t = R1[0], t1[0]
    else:
        R, t = R[b], t[b]
    inl_frac = float(((src @ R.T + t - dst).norm(dim=1) < thr).float().mean())
    return R, t, inl_frac


class _FProxy:
    """Stand-in for torch.nn.functional inside ovggt.layers.attention; only SDPA is intercepted."""

    def __init__(self, probe):
        self._probe = probe

    def __getattr__(self, name):
        return getattr(TF, name)

    def scaled_dot_product_attention(self, q, k, v, *a, **kw):
        self._probe.on_sdpa(q, k)
        return TF.scaled_dot_product_attention(q, k, v, *a, **kw)


class AttnCorrProbe:
    """Attach AFTER the CacheTracer (needs its shadow ids and eviction slots).
    gt_pts [S, P, 3] world point per patch (nan = no GT), gt_pose [S, 4, 4] cam2world (GT)."""

    def __init__(self, model, tracer, gt_pts, gt_pose, probe_frames, grid_w, n_queries=256, old_age=30, seed=0,
                 check_keys=False):
        self.model, self.tracer = model, tracer
        self.gt = torch.as_tensor(gt_pts, dtype=torch.float32)
        self.pose = torch.as_tensor(gt_pose, dtype=torch.float32)
        self.probe_frames = sorted(probe_frames)
        self.grid_w, self.n_queries, self.old_age, self.seed = grid_w, n_queries, old_age, seed
        L, H = model.aggregator.depth, model.aggregator.global_blocks[0].attn.num_heads
        nP = len(self.probe_frames)
        self.res = {s: np.full((nP, L, H), np.nan, np.float32) for s in STATS}
        self.q_rec = {k: np.full((nP, L, H, n_queries), -1, np.int32)
                      for k in ("q_patch", "any_frame", "any_tok", "all_frame", "all_tok")}
        self.q_rec["margin"] = np.full((nP, L, H, n_queries), np.nan, np.float16)
        self.cur_layer = None
        self._wrapped = []
        self._orig_F = None
        self.n_calls = 0
        self.check_keys = check_keys        # test only: store k rows at insertion, compare when attended later
        self._krows = {}
        self.n_key_checks = 0

    def attach(self):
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

    def __enter__(self):
        return self.attach()

    def __exit__(self, *exc):
        self.detach()
        return False

    # ------------------------------------------------------------------
    def _attended_ids(self, l, n_keys, H, dev):
        """Identity of every key in the attention call of layer l at the current frame: CacheTracer._apply_frame
        logic evaluated inside the forward (eviction has run, SDPA not yet)."""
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
        return full  # [H, N]

    def _check_key_rows(self, l, ids, k):
        """Test mode: a key row must be identical every time its id is attended (post-RoPE rows never change)."""
        H = ids.shape[0]
        for h in range(H):
            for j in range(0, ids.shape[1], max(1, ids.shape[1] // 50)):
                key = (l, h, int(ids[h, j]))
                row = k[0, h, j].detach().clone()
                if key in self._krows:
                    if not torch.equal(self._krows[key], row):
                        raise RuntimeError(f"layer {l} head {h} id {key[2]}: key row changed -> wrong identity")
                    self.n_key_checks += 1
                else:
                    self._krows[key] = row

    def on_sdpa(self, q, k):
        # the model runs under autocast (bf16); the probe must compute logits / SVD in fp32
        with torch.no_grad(), torch.autocast(device_type=q.device.type, enabled=False):
            self._on_sdpa(q, k)

    def _on_sdpa(self, q, k):
        l, tr = self.cur_layer, self.tracer
        if l is None or tr.T is None or q.shape[2] != tr.T:
            return
        t, T, dev = tr.frame, tr.T, q.device
        B, H, Nq, D = q.shape
        ids = self._attended_ids(l, k.shape[2], H, dev)                     # [H, N]
        if self.check_keys:
            self._check_key_rows(l, ids, k)
        if t not in self.probe_frames:
            return
        self.n_calls += 1
        f_id, tok = ids // T, ids % T
        gt = self.gt.to(dev)
        P, Wg = gt.shape[1], self.grid_w
        g = torch.Generator().manual_seed(self.seed * 100003 + t)
        qvalid = torch.nonzero(torch.isfinite(self.gt[t]).all(1)).squeeze(1)
        qp = qvalid[torch.randperm(len(qvalid), generator=g)[: self.n_queries]].to(dev)
        if len(qp) < 3:
            return
        nq = len(qp)
        Xq = gt[t, qp]                                                       # [nq, 3] GT world
        Pg = self.pose[t].to(dev)
        Xq_loc = (Xq - Pg[:3, 3]) @ Pg[:3, :3]                               # GT camera frame
        row = self.probe_frames.index(t)
        r, qr = self.res, self.q_rec
        scale = D ** -0.5
        for h in range(H):
            fh, th = f_id[h], tok[h]
            is_patch = th >= N_SPECIAL
            pidx = (th - N_SPECIAL).clamp(min=0, max=P - 1)
            Xk = gt[fh.clamp(max=gt.shape[0] - 1), pidx]                     # [N, 3]
            has_gt = torch.isfinite(Xk).all(1)
            past_patch = (fh < t) & is_patch
            logits = (q[0, h, N_SPECIAL + qp].float() @ k[0, h].float().T) * scale   # [nq, N]
            probs = torch.softmax(logits, dim=-1)
            r["n_keys"][row, l, h] = k.shape[2]
            r["n_queries"][row, l, h] = nq
            r["mass_past_patch"][row, l, h] = float(probs[:, past_patch].sum(1).mean())
            r["mass_past_special"][row, l, h] = float(probs[:, (fh < t) & ~is_patch].sum(1).mean())
            r["mass_current"][row, l, h] = float(probs[:, fh == t].sum(1).mean())
            amax = logits.argmax(1)                                          # overall argmax, all keys
            a_ok = past_patch[amax] & has_gt[amax]
            a_err = torch.where(a_ok, (Xk[amax] - Xq).norm(dim=1), torch.full_like(Xq[:, 0], float("inf")))
            r["any_past"][row, l, h] = float(past_patch[amax].float().mean())
            r["top1_any_p10"][row, l, h] = float((a_err < THR).float().mean())
            qr["q_patch"][row, l, h, :nq] = qp.cpu().numpy()
            qr["any_frame"][row, l, h, :nq] = fh[amax].cpu().numpy()
            qr["any_tok"][row, l, h, :nq] = th[amax].cpu().numpy()
            for sub in SUBSETS:
                sel = past_patch & has_gt & ((fh <= t - self.old_age) if sub == "old" else (fh < t))
                r[f"{sub}_n_keys_sub"][row, l, h] = int(sel.sum())
                if sel.sum() < 3:
                    continue
                kidx = torch.nonzero(sel).squeeze(1)
                Xs, ls = Xk[kidx], logits[:, kidx]
                m_top = ls.argmax(1)
                if sub == "all":
                    w = probs[:, kidx] / probs[:, kidx].sum(1, keepdim=True).clamp_min(1e-30)
                    r["soft_p10"][row, l, h] = float(((w @ Xs - Xq).norm(dim=1) < THR).float().mean())
                    pq, pk = qp, pidx[kidx][m_top]
                    off = torch.stack([(pq // Wg - pk // Wg).abs(), (pq % Wg - pk % Wg).abs()], 1).float().norm(dim=1)
                    r["top1_pixoff"][row, l, h] = float(off.median())
                    top2 = ls.topk(2, dim=1).values
                    qr["margin"][row, l, h, :nq] = (top2[:, 0] - top2[:, 1]).cpu().numpy().astype(np.float16)
                    qr["all_frame"][row, l, h, :nq] = fh[kidx][m_top].cpu().numpy()
                    qr["all_tok"][row, l, h, :nq] = th[kidx][m_top].cpu().numpy()
                # samepos: same patch index, most recent cached frame of the subset holding it
                fs, ps = fh[kidx], pidx[kidx]
                o2 = torch.argsort(ps * (t + 1) + fs)                       # by patch, then frame (unique pairs)
                srt_p, srt_i = ps[o2], kidx[o2]
                last = torch.ones_like(srt_p, dtype=torch.bool)
                last[:-1] = srt_p[1:] != srt_p[:-1]                         # last of each patch = newest frame
                lut = torch.full((P,), -1, dtype=torch.long, device=dev)
                lut[srt_p[last]] = srt_i[last]
                sp = lut[qp]
                gr = torch.Generator().manual_seed(self.seed * 7919 + t * 31 + l * 17 + h)
                matches = {
                    "top1": kidx[m_top],
                    "samepos": sp,
                    "random": kidx[torch.randint(len(kidx), (nq,), generator=gr).to(dev)],
                    "oracle": kidx[torch.cdist(Xq, Xs).argmin(1)],
                }
                for mname, mk in matches.items():
                    ok = mk >= 0
                    if ok.sum() < 3:
                        continue
                    err = (Xk[mk[ok]] - Xq[ok]).norm(dim=1)
                    pre = f"{sub}_{mname}"
                    r[f"{pre}_p10"][row, l, h] = float((err < THR).float().sum() / nq)   # missing = failure
                    r[f"{pre}_med"][row, l, h] = float(err.median())
                    fit = ransac_se3(Xq_loc[ok], Xk[mk[ok]], gr)
                    if fit is None:
                        continue
                    R_est, t_est, inl = fit
                    c = (torch.trace(R_est @ Pg[:3, :3].T) - 1) / 2
                    r[f"{pre}_rot"][row, l, h] = float(torch.rad2deg(torch.arccos(c.clamp(-1, 1))))
                    r[f"{pre}_pos"][row, l, h] = float((t_est - Pg[:3, 3]).norm())
                    r[f"{pre}_inl"][row, l, h] = inl


# ---------------------------------------------------------------------- GT + run
def load_gt_seq(seq_dir, paths, grid):
    from covis_cache import load_gt, patch_points
    ids = [int(os.path.basename(p).split("-")[1].split(".")[0]) for p in paths]
    D, P = load_gt(seq_dir, ids)
    return patch_points(D, P, grid).astype(np.float32), P.astype(np.float32)


def aggregate(root, old_age_key="old"):
    """Choose (layer, head) on even-index seqs by median camera-centre error of the attention solver on OLD keys;
    report on odd-index seqs vs samepos / random / oracle and the camera head (Sim3-aligned trajectory)."""
    from pose_drift import pred_cam2world, umeyama
    seqs = [s for s in TEST_SEQS if os.path.isfile(os.path.join(root, s.replace("/", "_"), "probe.npz"))]
    data = {s: np.load(os.path.join(root, s.replace("/", "_"), "probe.npz")) for s in seqs}
    sel = [s for i, s in enumerate(TEST_SEQS) if i % 2 == 0 and s in data]
    rep = [s for i, s in enumerate(TEST_SEQS) if i % 2 == 1 and s in data]
    key = f"{old_age_key}_top1_pos"
    with np.errstate(all="ignore"):
        score = np.nanmedian(np.stack([np.nanmedian(data[s][key], axis=0) for s in sel]), axis=0)   # [L, H]
    l, h = np.unravel_index(np.nanargmin(score), score.shape)
    out = {"root": root, "chosen_on": sel, "reported_on": rep, "layer": int(l), "head": int(h),
           "selection_score_m": float(score[l, h]), "per_seq": {}}
    for s in rep:
        z = data[s]
        d = {}
        for sub in SUBSETS:
            for m in MATCHERS:
                for st in ("p10", "pos", "rot", "inl"):
                    d[f"{sub}_{m}_{st}"] = float(np.nanmedian(z[f"{sub}_{m}_{st}"][:, l, h]))
        d["any_past"] = float(np.nanmedian(z["any_past"][:, l, h]))
        d["top1_any_p10"] = float(np.nanmedian(z["top1_any_p10"][:, l, h]))
        # camera head: whole trajectory Sim3-aligned to GT camera centres, error at the probe frames
        Pc = pred_cam2world(z["pred_pose_enc"])
        Gc = z["gt_pose"]
        s_, R_, t_ = umeyama(Pc[:, :3, 3], Gc[:, :3, 3])
        cen = (s_ * Pc[:, :3, 3] @ R_.T + t_)
        pf = z["probe_frames"]
        d["camera_head_pos"] = float(np.median(np.linalg.norm(cen[pf] - Gc[pf, :3, 3], axis=1)))
        out["per_seq"][s] = d
    keys = list(next(iter(out["per_seq"].values())).keys()) if out["per_seq"] else []
    out["median_over_reported"] = {k: float(np.nanmedian([out["per_seq"][s][k] for s in rep])) for k in keys}
    with open(os.path.join(root, "aggregate.json"), "w") as f:
        json.dump(out, f, indent=1)
    mo = out["median_over_reported"]
    print(f"layer {l} head {h} (chosen on {len(sel)} seqs, reported on {len(rep)})")
    for sub in SUBSETS:
        print(f"  {sub:3s}: camera-centre error (m)  attention {mo.get(f'{sub}_top1_pos', np.nan):.3f} | samepos "
              f"{mo.get(f'{sub}_samepos_pos', np.nan):.3f} | random {mo.get(f'{sub}_random_pos', np.nan):.3f} | "
              f"oracle {mo.get(f'{sub}_oracle_pos', np.nan):.3f} || p10 attention {mo.get(f'{sub}_top1_p10', np.nan):.2f}"
              f" samepos {mo.get(f'{sub}_samepos_p10', np.nan):.2f} oracle {mo.get(f'{sub}_oracle_p10', np.nan):.2f}")
    print(f"  camera head (Sim3-aligned trajectory): {mo.get('camera_head_pos', np.nan):.3f} m")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--aggregate", default=None, help="probe output root -> aggregate.json (CPU)")
    ap.add_argument("--variant", choices=["official", "full_cache"], default="official")
    ap.add_argument("--seqs", nargs="+", default=TEST_SEQS)
    ap.add_argument("--data_root", default=os.path.join(REPO_ROOT, "..", "..", "datasets", "7scenes"))
    ap.add_argument("--ckpt", default=os.path.join(REPO_ROOT, "..", "..", "ckpt", "checkpoints.pth"))
    ap.add_argument("--out_root", default=os.path.join(PROJECT_ROOT, "outputs", "experiments"))
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--max_frames", type=int, default=200)
    ap.add_argument("--probe_from", type=int, default=40)
    ap.add_argument("--probe_every", type=int, default=10)
    ap.add_argument("--old_age", type=int, default=30, help="frames; keys at least this old count as 'old'")
    ap.add_argument("--n_queries", type=int, default=256)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--total_budget", type=int, default=200000)
    args = ap.parse_args()
    if args.aggregate:
        aggregate(args.aggregate)
        return

    from run_trace import LazyFrames, git_info, image_paths
    from ovggt.models.ovggt import OVGGT
    from ovggt.utils.load_fn import load_and_preprocess_images

    tag = os.environ.get("SLURM_JOB_ID") or time.strftime("%Y%m%d_%H%M%S")
    root = os.path.join(args.out_root, f"attn_corr_{args.variant}_{tag}")
    os.makedirs(root, exist_ok=False)
    model = OVGGT(total_budget=args.total_budget)
    model.load_state_dict(torch.load(args.ckpt, map_location="cpu", weights_only=True), strict=True)
    model = model.to("cuda").eval()
    if args.variant == "full_cache":
        model.total_budget = None  # as research/run_ablation.py:166 (camera head keeps camera_budget=384)
    dtype = torch.bfloat16 if torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    inf_kwargs = dict(history_anchor_strategy="coverage", anchor_interval=250, min_anchor_interval=100,
                      window_protect_frames=0, max_anchors=3, coverage_threshold=0.2, anchor_keep_ratio=0.05)

    for seq in args.seqs:
        seq_dir = os.path.join(args.data_root, seq)
        paths = image_paths(seq_dir, args.stride, args.max_frames)
        out = os.path.join(root, seq.replace("/", "_"))
        os.makedirs(out)
        p = model.aggregator.patch_size
        Hh, Ww = load_and_preprocess_images([paths[0]])[0].shape[-2:]
        gt, gt_pose = load_gt_seq(seq_dir, paths, (Hh // p, Ww // p))
        probe_frames = list(range(args.probe_from, len(paths), args.probe_every))
        torch.manual_seed(args.seed)
        model.aggregator.last_scores = torch.zeros_like(model.aggregator.last_scores)
        model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
        for blk in model.aggregator.global_blocks:
            blk.attn._reset_cache_state()
        tracer = CacheTracer(model, out_dir=None, check=True, save_ids_every=0)
        probe = AttnCorrProbe(model, tracer, gt, gt_pose, probe_frames, grid_w=Ww // p, n_queries=args.n_queries,
                              old_age=args.old_age, seed=args.seed)
        pose_enc = []
        t0 = time.perf_counter()
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad(), torch.cuda.amp.autocast(dtype=dtype):
            tracer.attach()
            probe.attach()
            try:
                model.inference(LazyFrames(paths, "cuda"), cache_results=False,
                                frame_writer=lambda i, f, r: pose_enc.append(r["camera_pose"].float().reshape(-1).cpu().numpy()),
                                **inf_kwargs)
            finally:
                probe.detach()
                tracer.close()
        expect = len(probe_frames) * model.aggregator.depth
        if probe.n_calls != expect:
            raise RuntimeError(f"{seq}: probed {probe.n_calls} (frame, layer) calls, expected {expect}")
        np.savez_compressed(os.path.join(out, "probe.npz"), probe_frames=np.array(probe_frames), gt_pose=gt_pose,
                            pred_pose_enc=np.stack(pose_enc), **probe.res, **probe.q_rec)
        with open(os.path.join(out, "run_config.json"), "w") as f:
            json.dump({"args": vars(args), "seq": seq, "n_frames": len(paths), "probe_frames": probe_frames,
                       "git": git_info(), "host": socket.gethostname(), "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
                       "gpu": torch.cuda.get_device_name(0), "dtype": str(dtype),
                       "wall_s": round(time.perf_counter() - t0, 1),
                       "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2)}, f, indent=1)
        with np.errstate(all="ignore"):
            best = np.nanmin(np.nanmedian(probe.res["old_top1_pos"], axis=0))
            sp = np.nanmedian(probe.res["old_samepos_pos"])
            orc = np.nanmedian(probe.res["old_oracle_pos"])
        print(f"[probe] {seq}: old-key solver camera-centre error: best (layer, head) {best:.3f} m | samepos "
              f"{sp:.3f} | oracle {orc:.3f}  ({time.perf_counter() - t0:.0f} s)", flush=True)
    aggregate(root)


if __name__ == "__main__":
    main()
