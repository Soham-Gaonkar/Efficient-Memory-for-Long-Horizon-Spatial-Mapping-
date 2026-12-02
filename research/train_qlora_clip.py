"""
B14c control for B14 (research/train_qlora.py): SAME adapter, init, data, frames, loss, gradient frames, steps, lr and
scene order, but trained WITHOUT eviction: each NRGBD 1000-frame sequence is cut into consecutive clips of --clip_len
frames (default 10) and every clip is a fresh full-cache streaming run (model.total_budget = None: whole frames, no
fragments), i.e. the regime the base model was trained in (StreamVGGT 2507.11539 Sec. 4.1: "randomly sampled a batch of 10 frames"; their clips are sampled from a scene, ours are consecutive).
Gradient accumulation carries across clips, so optimizer steps match B14 (~62.5 / scene / epoch).
GT per clip is re-expressed in the clip's first camera (the model's output frame); loss scale fixed per clip by its
first frame (otherwise the same loss as B14).

Question: is B14's gain on 7-Scenes caused by training WITH eviction in the loop, or by plain fine-tuning on NRGBD?
Fit passes (before/after) run exactly as in B14 (full 1000-frame sequences WITH eviction, 200K), so the two fit tables
are comparable. Eval: variant "qlora_clip" via research/run_qlora_clip.py on the B08/B14 7-Scenes protocol.

The hashed files of B14 (qlora.py, run_qlora.py, train_qlora.py) are imported, not modified.
Usage (from OVGGT/, GPU job; never on the login node):
  python research/train_qlora_clip.py            # adapter -> research/weights/qlora_B14c.pt, protocol -> B14c bench
  python research/train_qlora_clip.py --smoke    # 1 scene x 96 frames, 2 epochs -> outputs/experiments/B14c_smoke
"""
import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run_ablation as ra  # noqa: E402
import qlora as ql  # noqa: E402
import train_qlora as tq  # noqa: E402

ADAPTER_CLIP_REL = "research/weights/qlora_B14c.pt"
ADAPTER_CLIP = HERE.parent / ADAPTER_CLIP_REL
EXTRA_CODE_CLIP = ["research/qlora.py", "research/train_qlora.py", "research/train_qlora_clip.py",
                   "research/run_qlora_clip.py", ADAPTER_CLIP_REL]
BENCH = ra.PROJECT / "outputs" / "benchmarks" / "B14c_qlora_clip_7s500"


def load_scene_pose(seq, n_frames, data_root):
    """tq.load_scene plus rel[k] = (frame-0 cam <- cam k), 4x4 float64, to move GT into each clip's first camera."""
    import run_nrgbd
    _, NRGBDSeq = run_nrgbd.nrgbd_class()
    sc, sq = seq.split("/")
    ds = NRGBDSeq(split="test", ROOT=str(data_root), resolution=(518, 392), num_seq=1, full_video=True,
                  kf_every=1, test_id=sc, seq_id=sq, max_frames=n_frames)
    views = ds[0]
    w2c0 = np.linalg.inv(np.asarray(views[0]["camera_pose"], np.float64))
    imgs, gts, masks, rel = [], [], [], []
    for v in views:
        img = torch.as_tensor(v["img"]).float()
        imgs.append(((img + 1) / 2 * 255).round().clamp(0, 255).to(torch.uint8))
        P = np.asarray(v["pts3d"], np.float64)
        gts.append(torch.from_numpy((P @ w2c0[:3, :3].T + w2c0[:3, 3]).astype(np.float32)).half())
        masks.append(torch.as_tensor(np.asarray(v["valid_mask"], bool)))
        rel.append(torch.from_numpy(w2c0 @ np.asarray(v["camera_pose"], np.float64)))
    return torch.stack(imgs), torch.stack(gts), torch.stack(masks), torch.stack(rel)


def run_pass_clips(model, trainer, data, seed, clip_len, dev):
    """Training pass over consecutive clips, each a fresh full-cache run (no eviction); accumulation carries over."""
    imgs, gts, masks, rel = data
    trainer.begin(gts, masks, True)
    cuda = dev.type == "cuda"
    for c0 in range(0, len(imgs), clip_len):
        c1 = min(c0 + clip_len, len(imgs))
        if c1 - c0 < 2:
            break
        T = torch.linalg.inv(rel[c0])                                     # clip-start cam <- frame-0 cam
        G = gts[c0:c1].double()
        trainer.gts = (G @ T[:3, :3].T + T[:3, 3]).half()
        trainer.masks, trainer.s = masks[c0:c1], None
        tq.reset_state(model, None)                                       # total_budget None = no eviction
        torch.manual_seed(seed + c0)
        frames = [{"img": (imgs[t].to(dev).float() / 255.0)[None]} for t in range(c0, c1)]
        with torch.enable_grad(), torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=cuda):
            model.inference(frames, frame_writer=trainer.writer, cache_results=False)
    return trainer.end()


def write_protocol(a, log):
    ref = json.loads(Path(a.ref_protocol).read_text())
    for f in EXTRA_CODE_CLIP:
        if f not in ra.CODE_FILES:
            ra.CODE_FILES.append(f)
    keep = ("n_frames", "stride", "total_budget", "dataset", "sequences", "resolution", "checkpoint",
            "official_settings", "metrics", "storage", "gpu", "seeds", "save_points_seeds", "seed_note")
    p = {k: ref[k] for k in keep if k in ref}
    p.update({
        "id": Path(a.bench).name,
        "question": "B14c control: same q-LoRA, data, loss and steps as B14 but trained on %d-frame full-cache clips "
                    "(no eviction). Is B14's 7-Scenes gain caused by training with eviction in the loop, or by plain "
                    "fine-tuning on NRGBD?" % a.clip_len,
        "variants": ["qlora_clip"],
        "variant_definitions": {"qlora_clip": "official OVGGT 200K + qlora adapter trained without eviction; weights "
                                              + ADAPTER_CLIP_REL},
        "reference": "B14_qlora_7s500 (qlora) and B08_horizon500 (official): same sequences, frames, stride, budget, "
                     "ckpt, seeds 0-2; shared code hashes compared below.",
        "decision_rule_preregistered": {
            "metric": "per seq seed-mean ratio B14 qlora / B14c qlora_clip for launch Acc and late head_res_all "
                      "[350,500); median over 16 seqs, bootstrap 95% CI (qlora_summary.py, 5000, seed 0)",
            "EVICTION_IN_LOOP_MATTERS": "both medians <= 0.95 and CI hi < 1",
            "FINETUNE_EXPLAINS": "both medians in [0.97, 1.03], or qlora_clip better (median > 1.03)",
            "INCONCLUSIVE": "otherwise",
            "caveat": "one trained adapter per arm (training seed 0); training-seed variance not measured",
        },
        "training": {k: log[k] for k in ("args", "steps", "hours", "fit") if k in log},
        "runner": "RUNNER=research/run_qlora_clip.py slurm/pack_array.sh (SCORE=horizon)",
        "analysis": "python research/qlora_summary.py ../outputs/benchmarks/B14_qlora_7s500 "
                    "../outputs/benchmarks/B14c_qlora_clip_7s500 --var qlora --ref_var qlora_clip --tag vs_B14c",
        "code": ra.code_hashes(),
    })
    shared = {k: v for k, v in ref.get("code", {}).items() if k in p["code"] and k not in EXTRA_CODE_CLIP}
    p["shared_code_equal_to_B14"] = all(p["code"][k] == v for k, v in shared.items())
    Path(a.bench).mkdir(parents=True, exist_ok=True)
    (Path(a.bench) / "protocol.json").write_text(json.dumps(p, indent=1))
    print("wrote", Path(a.bench) / "protocol.json", "shared code equal to B14:", p["shared_code_equal_to_B14"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenes", nargs="+", default=tq.NRGBD7)
    ap.add_argument("--n_frames", type=int, default=1000)
    ap.add_argument("--clip_len", type=int, default=10)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--alpha", type=float, default=8.0)
    ap.add_argument("--loss_every", type=int, default=2)
    ap.add_argument("--accum", type=int, default=8)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--budget", type=int, default=200000, help="eviction budget of the fit passes only")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_hours", type=float, default=7.0)
    ap.add_argument("--no_eval_passes", action="store_true")
    ap.add_argument("--out", default=str(ADAPTER_CLIP))
    ap.add_argument("--bench", default=str(BENCH))
    ap.add_argument("--ref_protocol",
                    default=str(ra.PROJECT / "outputs" / "benchmarks" / "B14_qlora_7s500" / "protocol.json"))
    ap.add_argument("--ckpt", default=str(ra.PROJECT.parent / "ckpt" / "checkpoints.pth"))
    ap.add_argument("--data_root", default=str(ra.PROJECT.parent / "datasets"))
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    if a.smoke:
        a.scenes, a.n_frames, a.epochs = ["nrgbd/kitchen"], 96, 2
        a.out = str(ra.PROJECT / "outputs" / "experiments" / "B14c_smoke" / "adapter.pt")
        a.bench = str(ra.PROJECT / "outputs" / "experiments" / "B14c_smoke")
    real = Path(a.out).resolve() == ADAPTER_CLIP.resolve()
    random.seed(a.seed)                     # same scene order and adapter init as B14 (same seed, same call order)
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
    trainer = tq.Trainer(model, lora.parameters(), lr=a.lr, loss_every=a.loss_every, accum=a.accum,
                         clip=a.clip).attach()
    print(f"[qlora_clip] {sum(p.numel() for p in lora.parameters())} params; clip_len {a.clip_len}; "
          f"scenes {a.scenes}", flush=True)

    data = {}
    for s in a.scenes:
        t0 = time.time()
        data[s] = load_scene_pose(s, a.n_frames, a.data_root)
        print(f"[data] {s}: {len(data[s][0])} frames in {time.time() - t0:.0f}s", flush=True)

    log = {"args": vars(a), "passes": [], "fit": {}}
    Path(a.bench).mkdir(parents=True, exist_ok=True)
    log_path = Path(a.bench) / ("train_log.json" if real else "smoke_log.json")

    def do_pass(tag, s, train):
        t0 = time.time()
        torch.cuda.reset_peak_memory_stats()
        if train:
            pf = run_pass_clips(model, trainer, data[s], a.seed, a.clip_len, dev)
        else:                                                             # fit pass: as B14 (eviction, full seq)
            pf = tq.run_pass(model, trainer, data[s][:3], False, a.seed, a.budget, dev)
        rec = {"tag": tag, "scene": s, "train": train, "steps": trainer.steps, "sec": round(time.time() - t0, 1),
               "peak_GB": round(torch.cuda.max_memory_allocated() / 2**30, 2), "loss_mean": float(np.nanmean(pf)),
               "loss_win": tq.windows(pf)}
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
            print("[qlora_clip] max_hours reached, stopping training", flush=True)
            break
    torch.save(lora.state(), a.out)
    if not a.no_eval_passes:
        for s in a.scenes:
            log["fit"][s]["after"] = do_pass("after", s, False)["loss_win"]
    log["steps"], log["hours"] = trainer.steps, round((time.time() - t_start) / 3600, 2)
    log_path.write_text(json.dumps(log, indent=1))
    print(f"[qlora_clip] saved {a.out}; {trainer.steps} steps, {log['hours']} h", flush=True)
    if real:
        write_protocol(a, log)


if __name__ == "__main__":
    main()
