"""
B14: train the query-side LoRA (research/qlora.py) WITH OVGGT's eviction in the loop ("train what you infer").

Per pass = one full streaming run of official OVGGT (200K budget, coverage anchors, official kwargs) over a training
sequence, with the adapter attached. The KV cache is rebuilt online by the current adapter (forward is exactly what
inference will see). Gradients: truncated BPTT with a 1-frame window: on every `loss_every`-th frame the current frame's
forward (aggregator + point head) is differentiable; the cache it reads is detached. (Critic 2026-12-01: the adapter
also changes what later frames read -> that path gets no gradient; documented limitation.)

Loss (point head, the official output): GT points in frame-0 camera coordinates (as launch.py's criterion), scale fixed
per pass by frame 0: e = || P_t / s_pred - G_t / s_gt ||, s_* = median point distance of frame 0 (pred detached);
mean over valid pixels of min(e, clip). Penalises placement, scale drift and shape relative to frame 0.

Train data: NRGBD 7 x first 1000 frames (stride 1); held-out test: 7-Scenes 16 x 500 (stride 2) = B08 protocol, via
research/run_qlora.py. At the end (real run only) writes outputs/benchmarks/B14_qlora_7s500/protocol.json with code
hashes incl. the adapter, so the eval job can only use this adapter.

Usage (from OVGGT/, GPU job; never on the login node):
  python research/train_qlora.py                                   # real run (adapter -> research/weights/qlora_B14.pt)
  python research/train_qlora.py --smoke                           # 1 scene x 60 frames x 4 epochs -> outputs/experiments
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402  (puts src/ on sys.path)
import qlora as ql  # noqa: E402

NRGBD7 = ["nrgbd/breakfast_room", "nrgbd/complete_kitchen", "nrgbd/green_room", "nrgbd/grey_white_room",
          "nrgbd/kitchen", "nrgbd/staircase", "nrgbd/whiteroom"]
WINDOWS = [(0, 200), (200, 500), (500, 800), (800, 1000)]


def _detach(x):
    if isinstance(x, torch.Tensor):
        return x.detach()
    if isinstance(x, list):
        return [_detach(e) for e in x]
    if isinstance(x, tuple):
        return tuple(_detach(e) for e in x)
    return x


def _has_grad(x):
    if isinstance(x, torch.Tensor):
        return x.requires_grad
    if isinstance(x, (list, tuple)):
        return any(_has_grad(e) for e in x)
    return False


def detach_state(root: nn.Module):
    """Detach tensors kept as plain attributes (scores, importance, anchor state) so no graph spans frames."""
    for m in root.modules():
        for k, v in list(m.__dict__.items()):
            if k in ("_parameters", "_buffers", "_modules") or isinstance(v, nn.Parameter):
                continue
            if _has_grad(v):
                m.__dict__[k] = _detach(v)


def reset_state(model, budget):
    model.aggregator.last_scores = torch.zeros(model.aggregator.depth)          # as run_ablation (fresh per run)
    model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
    for blk in model.aggregator.global_blocks:
        blk.attn._reset_cache_state()
    model.total_budget = budget


class Trainer:
    """Hooks model.inference: differentiable aggregator + point head on train frames, no grad elsewhere."""

    def __init__(self, model, params, lr=1e-4, loss_every=2, accum=8, clip=1.0, grad_clip=1.0):
        self.model, self.params = model, list(params)
        self.opt = torch.optim.AdamW(self.params, lr=lr, weight_decay=0.0)
        self.loss_every, self.accum, self.clip, self.grad_clip = loss_every, accum, clip, grad_clip
        self.steps, self._wrapped, self.train, self.train_frame, self.captured = 0, [], False, False, None

    def _wrap(self, mod, make):
        had_own, prev = "forward" in mod.__dict__, mod.forward
        mod.forward = make(prev)
        self._wrapped.append((mod, had_own, prev))

    def attach(self):
        m = self.model

        def agg(orig):
            def f(*args, **kw):
                self.train_frame = self.train and kw.get("past_frame_idx", 0) % self.loss_every == 0
                with torch.set_grad_enabled(self.train_frame):
                    out = orig(*args, **kw)
                detach_state(m.aggregator)
                if isinstance(out, tuple) and len(out) == 3:
                    out = (out[0], out[1], _detach(out[2]))
                return out
            return f

        def point(orig):
            def f(*args, **kw):
                with torch.set_grad_enabled(self.train_frame):
                    out = orig(*args, **kw)
                self.captured = out[0][:, 0]                     # [B, H, W, 3], frame-0 coordinates
                return out
            return f

        def nograd(orig):
            def f(*args, **kw):
                with torch.no_grad():
                    return orig(*args, **kw)
            return f
        self._wrap(m.aggregator, agg)
        self._wrap(m.point_head, point)
        self._wrap(m.depth_head, nograd)
        self._wrap(m.camera_head, nograd)
        return self

    def detach(self):
        for mod, had_own, prev in reversed(self._wrapped):
            if had_own:
                mod.forward = prev
            else:
                del mod.forward
        self._wrapped = []

    def begin(self, gts, masks, train):
        self.gts, self.masks, self.train = gts, masks, train
        self.per_frame, self.n_acc, self.s = [], 0, None

    def _step(self):
        torch.nn.utils.clip_grad_norm_(self.params, self.grad_clip)
        self.opt.step()
        self.opt.zero_grad(set_to_none=True)
        self.n_acc, self.steps = 0, self.steps + 1

    def writer(self, i, frame, res):
        P = self.captured[0].float()
        dev = P.device
        G = self.gts[i].to(dev).float()
        M = self.masks[i].to(dev) & torch.isfinite(G).all(-1)
        if i == 0:
            self.s = (P.detach()[M].norm(dim=-1).median().clamp_min(1e-6), G[M].norm(dim=-1).median().clamp_min(1e-6))
        if M.sum() < 100:
            self.per_frame.append(float("nan"))
            return
        e = torch.nan_to_num((P / self.s[0] - G / self.s[1]).norm(dim=-1)[M], nan=self.clip)
        loss = e.clamp(max=self.clip).mean()
        self.per_frame.append(float(loss.detach()))
        if self.train_frame and loss.requires_grad:
            (loss / self.accum).backward()
            self.n_acc += 1
            if self.n_acc == self.accum:
                self._step()
        self.captured = None

    def end(self):
        if self.train and self.n_acc:
            self._step()
        return np.array(self.per_frame, np.float64)


def load_scene(seq, n_frames, data_root):
    import run_nrgbd
    _, NRGBDSeq = run_nrgbd.nrgbd_class()
    sc, sq = seq.split("/")
    ds = NRGBDSeq(split="test", ROOT=str(data_root), resolution=(518, 392), num_seq=1, full_video=True,
                  kf_every=1, test_id=sc, seq_id=sq, max_frames=n_frames)
    views = ds[0]
    w2c0 = np.linalg.inv(np.asarray(views[0]["camera_pose"], np.float64))
    imgs, gts, masks = [], [], []
    for v in views:
        img = torch.as_tensor(v["img"]).float()                     # [3, H, W] in [-1, 1]
        imgs.append(((img + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8))
        P = np.asarray(v["pts3d"], np.float64)
        gts.append(torch.from_numpy((P @ w2c0[:3, :3].T + w2c0[:3, 3]).astype(np.float32)).half())
        masks.append(torch.as_tensor(np.asarray(v["valid_mask"], bool)))
    return torch.stack(imgs), torch.stack(gts), torch.stack(masks)


def run_pass(model, trainer, data, train, seed, budget, dev):
    imgs, gts, masks = data
    reset_state(model, budget)
    torch.manual_seed(seed)                                          # coverage anchors use randperm
    frames = [{"img": (imgs[t].to(dev).float() / 255.0)[None]} for t in range(len(imgs))]
    trainer.begin(gts, masks, train)
    cuda = dev.type == "cuda"
    with torch.enable_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda):
        model.inference(frames, frame_writer=trainer.writer, cache_results=False)
    return trainer.end()


def windows(pf):
    return {f"{a}_{b}": float(np.nanmean(pf[a:b])) for a, b in WINDOWS if a < len(pf)}


def write_protocol(a, log):
    ref = json.loads(Path(a.ref_protocol).read_text())
    for f in ql.EXTRA_CODE:
        if f not in ra.CODE_FILES:
            ra.CODE_FILES.append(f)
    keep = ("n_frames", "stride", "total_budget", "dataset", "sequences", "resolution", "checkpoint",
            "official_settings", "metrics", "storage", "gpu")
    p = {k: ref[k] for k in keep if k in ref}
    p.update({
        "id": Path(a.bench).name,
        "question": "B14: does a query-side LoRA trained with OVGGT's real evicted cache in the loop (NRGBD 7x1000, "
                    "truncated BPTT) improve OVGGT's point head on HELD-OUT 7-Scenes 16x500 (B08 protocol), early and late?",
        "variants": ["qlora"],
        "variant_definitions": {"qlora": "official OVGGT 200K + research/qlora.py adapter (rank %d) on the q projection of "
                                         "the 24 global layers; weights %s" % (a.rank, ql.ADAPTER_REL)},
        "seeds": [0, 1, 2], "save_points_seeds": [0, 1, 2],
        "seed_note": "coverage anchors use torch randperm -> 3 seeds, as B08 official",
        "reference": "official = outputs/benchmarks/B08_horizon500 (same sequences, frames, stride, budget, ckpt, seeds "
                     "0-2); the shared code hashes (run_ablation, anchor_variants, launch, data, ...) equal B08's (checked "
                     "2026-12-01). Same GPU type not guaranteed -> no timing claims.",
        "decision_rule_preregistered": {
            "primary": "per seq (seed mean) ratio qlora / B08 official for launch Acc (metrics.json acc) and late-window "
                       "head_res_all [350,500) (horizon_metrics.json); median over 16 seqs, bootstrap 95% CI over seqs",
            "GO": "both primaries median <= 0.90 with CI hi < 1, and the Acc difference exceeds official seed spread "
                  "(median over seqs of official seed std / mean)",
            "ALL_ASPECTS": "GO and comp <= 1.0, nc >= official (ratio of nc >= 1.0), early head_res_all [0,200) <= 1.0, "
                           "peak_alloc_GB <= 1.05x official",
            "KILL": "Acc median > 0.90 or CI hi >= 1 or within seed spread -> write up analysis (FoV drift + square pixel)",
        },
        "training": {k: log[k] for k in ("args", "steps", "hours", "fit") if k in log},
        "runner": "RUNNER=research/run_qlora.py slurm/pack_array.sh (SCORE=horizon)",
        "analysis": "python research/qlora_summary.py ../outputs/benchmarks/B14_qlora_7s500 ../outputs/benchmarks/B08_horizon500",
        "code": ra.code_hashes(),
    })
    Path(a.bench).mkdir(parents=True, exist_ok=True)
    (Path(a.bench) / "protocol.json").write_text(json.dumps(p, indent=1))
    print("wrote", Path(a.bench) / "protocol.json")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=NRGBD7)
    ap.add_argument("--n_frames", type=int, default=1000)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--loss_every", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--clip", type=float, default=1.0, help="per-pixel error clamp (frame-0-normalised units)")
    ap.add_argument("--budget", type=int, default=200000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=7.0, help="stop training (then fit pass + save) after this")
    ap.add_argument("--no_eval_passes", action="store_true", help="skip the no-update passes before/after training")
    ap.add_argument("--out", default=str(ql.ADAPTER))
    ap.add_argument("--bench", default=str(ra.PROJECT / "outputs" / "benchmarks" / "B14_qlora_7s500"))
    ap.add_argument("--ref_protocol", default=str(ra.PROJECT / "outputs" / "benchmarks" / "B08_horizon500" / "protocol.json"))
    ap.add_argument("--ckpt", default=str(ra.PROJECT.parent / "ckpt" / "checkpoints.pth"))
    ap.add_argument("--data_root", default=str(ra.PROJECT.parent / "datasets"))
    ap.add_argument("--smoke", action="store_true", help="1 scene x 60 frames, 4 epochs, outputs/experiments/B14_smoke")
    a = ap.parse_args()
    if a.smoke:
        a.scenes, a.n_frames, a.epochs = ["nrgbd/kitchen"], 60, 4
        a.out = str(ra.PROJECT / "outputs" / "experiments" / "B14_smoke" / "adapter.pt")
        a.bench = str(ra.PROJECT / "outputs" / "experiments" / "B14_smoke")
    real = Path(a.out).resolve() == ql.ADAPTER.resolve()
    random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = torch.device("cuda")
    t_start = time.time()

    from ovggt.models.ovggt import OVGGT
    model = OVGGT(total_budget=a.budget)
    model.load_state_dict(torch.load(a.ckpt, map_location="cpu", weights_only=True), strict=True)
    model = model.to(dev).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    lora = ql.QLoRA(model, a.rank, a.alpha).attach()
    trainer = Trainer(model, lora.parameters(), lr=a.lr, loss_every=a.loss_every, accum=a.accum, clip=a.clip).attach()
    print(f"[qlora] {sum(p.numel() for p in lora.parameters())} trainable params; scenes {a.scenes}", flush=True)

    data = {}
    for s in a.scenes:
        t0 = time.time()
        data[s] = load_scene(s, a.n_frames, a.data_root)
        print(f"[data] {s}: {len(data[s][0])} frames in {time.time() - t0:.0f}s", flush=True)

    log = {"args": vars(a), "passes": [], "fit": {}}
    Path(a.bench).mkdir(parents=True, exist_ok=True)
    log_path = Path(a.bench) / ("train_log.json" if real else "smoke_log.json")

    def do_pass(tag, s, train):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        pf = run_pass(model, trainer, data[s], train, a.seed, a.budget, dev)
        rec = {"tag": tag, "scene": s, "train": train, "steps": trainer.steps, "sec": round(time.time() - t0, 1),
               "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "loss_mean": float(np.nanmean(pf)),
               "loss_win": windows(pf)}
        log["passes"].append(rec)
        print(f"[{tag}] {s}: loss {rec['loss_mean']:.4f} win {rec['loss_win']} steps {trainer.steps} "
              f"{rec['sec']}s peak {rec['peak_GB']}GB", flush=True)
        log_path.write_text(json.dumps(log, indent=1))
        return rec

    if not a.no_eval_passes:
        for s in a.scenes:
            log["fit"].setdefault(s, {})["before"] = do_pass("before", s, False)["loss_win"]
    stop = False
    for ep in range(a.epochs):
        order = list(a.scenes)
        random.shuffle(order)
        for s in order:
            if (time.time() - t_start) / 3600 > a.max_hours:
                stop = True
                break
            do_pass(f"train_ep{ep}", s, True)
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
            torch.save(lora.state(), a.out)
        if stop:
            print("[qlora] max_hours reached, stopping training", flush=True)
            break
    torch.save(lora.state(), a.out)
    if not a.no_eval_passes:
        for s in a.scenes:
            log["fit"][s]["after"] = do_pass("after", s, False)["loss_win"]
    log["steps"], log["hours"] = trainer.steps, round((time.time() - t_start) / 3600, 2)
    log_path.write_text(json.dumps(log, indent=1))
    print(f"[qlora] saved {a.out}; {trainer.steps} steps, {log['hours']} h", flush=True)
    if real:
        write_protocol(a, log)


if __name__ == "__main__":
    main()
