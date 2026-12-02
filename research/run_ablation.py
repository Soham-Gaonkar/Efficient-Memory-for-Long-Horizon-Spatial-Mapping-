"""
Benchmark runner for memory ablations (research/anchor_variants.py) on the OFFICIAL mv_recon eval.

Metrics (Acc / Comp / NC, mean and median) come from src/eval/mv_recon/launch.py:main, called
unchanged. This wrapper only injects, inside its own process:
  - the sequence (SevenScenes test_id/seq_id), stride (kf_every) and frame count (max_frames);
  - per run: torch seed (coverage randperm), reset of model state, variant hooks, budget;
  - no .ply/.npy dumps unless --keep_outputs (~3 GB per sequence; pure I/O, metrics unaffected).
Settings are read from <bench>/protocol.json and enforced (variant, seq, seed, frames, stride, budget,
code hashes). Layout (CLAUDE.md protocol):
  <bench>/runs/<variant>/<scene>_<seq>/seed<k>/ run_config.json metrics.json run_summary.json
                                                 poses.npz anchor_events.json 7scenes/logs_*.txt

Usage (from OVGGT/; GPU + OVGGT env with open3d/accelerate):
  python research/run_ablation.py --bench ../outputs/benchmarks/B01_anchor_ablation --list_tasks
  python research/run_ablation.py --bench ../outputs/benchmarks/B01_anchor_ablation --task_id 0
  python research/run_ablation.py --bench ... --variant restore_conf --scene chess --seq seq-03 --seeds 0
  python research/run_ablation.py --smoke --variant restore_conf          # short forced-anchor check
  python research/run_ablation.py --code_hashes                            # for protocol.json
Aggregate: python research/aggregate_runs.py ../outputs/benchmarks/<bench>
"""
import argparse
import gc
import hashlib
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent            # OVGGT/research
REPO = HERE.parent                                # OVGGT
SRC = REPO / "src"
PROJECT = REPO.parent                             # 3d_project
sys.path.insert(0, str(SRC))
sys.path.insert(0, str(HERE))

CODE_FILES = ["research/run_ablation.py", "research/anchor_variants.py", "research/cache_tracer.py",
              "research/structure_variants.py", "research/context_variants.py",
              "src/eval/mv_recon/launch.py", "src/eval/mv_recon/data.py"]
FULL_VARIANTS = ("full_cache", "full_logscale", "ctx_current", "ctx_window8")    # run without a budget
#   (structure_variants.FULL_VARIANTS + context_variants.CTX_VARIANTS)
SMOKE = dict(n_frames=50, min_anchor_interval=10, coverage_threshold=1.01)  # forces anchors at ~10,20,30 + FIFO at 40


def sha256(path, chunk=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def code_hashes():
    return {f: sha256(REPO / f)[:16] for f in CODE_FILES}


def git_info():
    def run(*cmd):
        try:
            return subprocess.check_output(cmd, cwd=REPO, stderr=subprocess.DEVNULL, text=True).strip()
        except Exception:
            return None
    model_dirty = run("git", "status", "--porcelain", "--", "src/ovggt")
    return {"commit": run("git", "rev-parse", "HEAD"), "branch": run("git", "rev-parse", "--abbrev-ref", "HEAD"),
            "src_ovggt_dirty": None if model_dirty is None else bool(model_dirty)}


def tasks(proto):
    return [(v, s) for v in proto["variants"] for s in proto["sequences"]]


def parse_metrics(log_path, scene_id, regex):
    lines = [l for l in Path(log_path).read_text().splitlines() if l.startswith("Idx:")]
    if len(lines) != 1:
        raise RuntimeError(f"{log_path}: expected 1 result line, found {len(lines)}")
    m = regex.match(lines[0])
    if m is None or m["scene_id"].strip() != scene_id:
        raise RuntimeError(f"{log_path}: cannot parse result for {scene_id}: {lines[0][:120]}")
    d = {k: float(v) for k, v in m.groupdict().items() if k != "scene_id"}
    d["nc"] = (d["nc1"] + d["nc2"]) / 2          # as launch.py's logs_all.txt summary
    d["nc_med"] = (d["nc1_med"] + d["nc2_med"]) / 2
    return d


def summarize_events(events):
    if events and "kind" in events[0]:                # B06 structure_variants: per (frame, layer) or per frame
        if events[0]["kind"] == "context":
            return {"n_frames": len(events), "past_kept_max": max(e["past_kept"] for e in events),
                    "past_in_max": max(e["past_in"] for e in events)}
        if events[0]["kind"] == "scale":
            return {"n_frames": len(events), "lam_max": max(e["lam"] for e in events),
                    "n_keys_max": max(e["n_keys"] for e in events)}
        full = [e for e in events if e["cur_cand"] > 0]
        by_l = {}
        for e in events:
            by_l.setdefault(e["layer"], []).append(e["budget"])
        s = {"n_evictions": len(events),
             "cur_kept_frac_official_mean": round(sum(e["cur_kept_official"] / e["cur_cand"] for e in full) / max(len(full), 1), 3),
             "cur_kept_frac_mean": round(sum(e["cur_kept"] / e["cur_cand"] for e in full) / max(len(full), 1), 3),
             "budget_mean_by_layer": [round(sum(v) / len(v)) for _, v in sorted(by_l.items())]}
        if "n_past_frames" in events[0]:
            s["n_past_frames_mean"] = round(sum(e["n_past_frames"] for e in events) / len(events), 2)
            s["quota_min_mean"] = round(sum(e["quota_min"] for e in events) / len(events), 2)
        return s
    if events and "layers" not in events[0]:          # frame_* variants: one record per (frame, layer) eviction
        n = len(events)
        full = [e for e in events if e["cur_cand"] > 0]
        return {"n_evictions": n,
                "cur_kept_frac_official_mean": round(sum(e["cur_kept_official"] / e["cur_cand"] for e in full) / max(len(full), 1), 3),
                "cur_kept_frac_mean": round(sum(e["cur_kept"] / e["cur_cand"] for e in full) / max(len(full), 1), 3),
                "n_past_frames_mean": round(sum(e["n_past_frames"] for e in events) / n, 2)}
    rows = [x for e in events for x in e["layers"]]
    used = [x for x in rows if not x["skipped"]]
    s = {"n_events": len(events), "skipped_layers": sum(x["skipped"] for x in rows)}
    if used:
        s["zone_from_t_min"] = min(x["zone_from_t"][0] for x in used)
        for key in ("restored", "eq_drop", "shortfall", "cur_survivors"):
            if key in used[0]:
                s[f"{key}_mean"] = round(sum(x[key][1] for x in used) / len(used), 2)
                s[f"{key}_max"] = max(x[key][2] for x in used)
    return s


class Patches:
    """Process-local patches around launch.main; all restored on exit."""

    def __init__(self, a, variant, seed, run_dir, info, overrides):
        self.a, self.variant, self.seed, self.run_dir, self.info, self.overrides = a, variant, seed, run_dir, info, overrides
        self._undo = []

    def _set(self, obj, name, value):
        self._undo.append((obj, name, getattr(obj, name)))
        setattr(obj, name, value)

    def __enter__(self):
        import numpy as np
        import torch
        import anchor_variants as av
        from eval.mv_recon import data as mv_data
        from ovggt.models.ovggt import OVGGT

        a, variant, seed, run_dir, info, overrides = self.a, self.variant, self.seed, self.run_dir, self.info, self.overrides
        orig_init = mv_data.SevenScenes.__init__

        def init(ds, *args, **kw):
            info["launch_dataset_kwargs"] = {k: v for k, v in kw.items() if isinstance(v, (int, float, str, bool, type(None)))}
            kw.update(test_id=a.scene, seq_id=a.seq, kf_every=a.stride, max_frames=a.n_frames)
            orig_init(ds, *args, **kw)
            if ds.scene_list != [f"{a.scene}/{a.seq}"]:
                raise RuntimeError(f"dataset selected {ds.scene_list}, expected {a.scene}/{a.seq}")

        self._set(mv_data.SevenScenes, "__init__", init)
        orig_inf = OVGGT.inference

        def inference(model, frames, *args, **kw):
            kw = {**kw, **av.inference_overrides(variant), **overrides}
            model.aggregator.last_scores = torch.zeros(model.aggregator.depth)          # fresh state per run
            model.camera_head.last_scores = torch.zeros_like(model.camera_head.last_scores)
            for blk in model.aggregator.global_blocks:
                blk.attn._reset_cache_state()
            torch.manual_seed(seed)
            budget, cam_budget = model.total_budget, model.camera_head.total_budget
            model.total_budget = None if variant in FULL_VARIANTS else a.budget
            if a.camera_budget is not None:                # protocol "camera_budget" (default: model's 384)
                model.camera_head.total_budget = a.camera_budget
            hooks = av.install(model, variant, seed=seed, check=a.check)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            t0 = time.perf_counter()
            try:
                with av.AnchorLog() as alog:
                    out = orig_inf(model, frames, *args, **kw)
            finally:
                hooks.detach()
                model.total_budget = budget
                model.camera_head.total_budget = cam_budget
            torch.cuda.synchronize()
            wall = time.perf_counter() - t0
            info.update({
                "n_frames_run": len(frames), "first_label": frames[0]["label"][0], "last_label": frames[-1]["label"][0],
                "inference_kwargs": kw, "total_budget": None if variant in FULL_VARIANTS else a.budget,
                "camera_budget": model.camera_head.total_budget if a.camera_budget is None else a.camera_budget,
                "wall_s": round(wall, 2), "s_per_frame": round(wall / len(frames), 4),
                "peak_alloc_GB": round(torch.cuda.max_memory_allocated() / 2**30, 3),
                "anchor_frames": alog.frames, "variant_events": summarize_events(hooks.events),
            })
            if hooks.events:
                (run_dir / "anchor_events.json").write_text(json.dumps(hooks.events))
            if a.save_points:   # current-frame point confidence, cropped like launch.py (central 224x224)
                confs = []
                for r in out.ress:
                    c = r["conf"].float()[0].cpu().numpy()
                    H, W = c.shape
                    confs.append(c[H // 2 - 112:H // 2 + 112, W // 2 - 112:W // 2 + 112])
                self.confs = np.stack(confs).astype(np.float16)
                # gate (d): depth + camera unprojection, exactly as launch.py --use_proj (VGGT: more accurate
                # than the point head), same central 224x224 crop; pred world frame = first predicted camera
                from ovggt.utils.pose_enc import pose_encoding_to_extri_intri
                from ovggt.utils.geometry import unproject_depth_map_to_point_map
                pose_enc = torch.stack([r["camera_pose"] for r in out.ress], dim=1)
                depth_map = torch.stack([r["depth"] for r in out.ress], dim=1)
                extr, intr = pose_encoding_to_extri_intri(pose_enc, out.views[0]["img"].shape[-2:])
                pp = unproject_depth_map_to_point_map(depth_map.squeeze(0), extr.squeeze(0), intr.squeeze(0))
                H, W = pp.shape[1:3]
                self.pts_proj = np.asarray(pp[:, H // 2 - 112:H // 2 + 112, W // 2 - 112:W // 2 + 112], np.float32)
            np.savez_compressed(
                run_dir / "poses.npz",
                pred_pose_enc=torch.cat([r["camera_pose"].float() for r in out.ress]).numpy(),     # [S, 9]
                gt_cam2world=torch.cat([v["camera_pose"].float() for v in out.views]).numpy(),    # [S, 4, 4]
                labels=np.array([v["label"][0] for v in out.views]))
            return out

        self._set(OVGGT, "inference", inference)
        if a.save_points:
            # points.npz for offline fusion / metric replay: exactly the arrays launch.py scores (after its crop)
            def save(path, obj, *x, **k):
                if isinstance(obj, dict) and "pts_all" in obj:
                    np.savez_compressed(run_dir / "points.npz", pts=obj["pts_all"].astype(np.float32),
                                        gt=obj["pts_gt_all"].astype(np.float32), mask=obj["masks_all"],
                                        img=(obj["images_all"] * 255).clip(0, 255).astype(np.uint8),
                                        conf=getattr(self, "confs", np.zeros(0, np.float16)),
                                        pts_proj=getattr(self, "pts_proj", np.zeros(0, np.float32)))
            self._set(np, "save", save)
        if not a.keep_outputs:
            import open3d
            if not a.save_points:
                self._set(np, "save", lambda *x, **k: None)
            self._set(open3d.io, "write_point_cloud", lambda *x, **k: True)
        return self

    def __exit__(self, *exc):
        for obj, name, prev in reversed(self._undo):
            setattr(obj, name, prev)


def run_one(a, variant, seed, run_dir, proto):
    import torch
    import eval.mv_recon.launch as launch

    if (run_dir / "metrics.json").exists():
        print(f"[skip] {run_dir} has metrics.json")
        return
    if run_dir.exists():                                 # incomplete earlier attempt: keep it, aside
        run_dir.rename(run_dir.with_name(f"{run_dir.name}.incomplete_{time.strftime('%Y%m%d_%H%M%S')}"))
    run_dir.mkdir(parents=True)
    cuda = torch.cuda.get_device_name(0)
    cfg = {"variant": variant, "scene": a.scene, "seq": a.seq, "seed": seed, "n_frames": a.n_frames,
           "stride": a.stride, "budget": None if variant in FULL_VARIANTS else a.budget, "resolution": [518, 392],
           "overrides": a.overrides, "smoke": a.smoke, "argv": sys.argv, "protocol": None if proto is None else proto["id"],
           "code": code_hashes(), "git": git_info(), "ckpt": str(Path(a.ckpt).resolve()),
           "ckpt_bytes": os.path.getsize(a.ckpt), "data_root": str(Path(a.data_root).resolve()),
           "gpu": cuda, "torch": torch.__version__, "cuda": torch.version.cuda, "host": socket.gethostname(),
           "slurm_job_id": os.environ.get("SLURM_JOB_ID"), "slurm_array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
           "time": time.strftime("%Y-%m-%d %H:%M:%S")}
    (run_dir / "run_config.json").write_text(json.dumps(cfg, indent=1))
    print(f"[run] {variant} {a.scene}/{a.seq} seed{seed} -> {run_dir}", flush=True)

    info = {}
    largs = launch.get_args_parser().parse_args([
        "--weights", str(a.ckpt), "--output_dir", str(run_dir), "--model_name", "OVGGT",
        "--data_root", str(a.data_root), "--size", "518"])
    t0 = time.perf_counter()
    with Patches(a, variant, seed, run_dir, info, a.overrides):
        launch.main(largs)
    info["total_wall_s"] = round(time.perf_counter() - t0, 1)
    metrics = parse_metrics(run_dir / "7scenes" / "logs_0.txt", f"{a.scene}/{a.seq}", launch.regex)
    (run_dir / "run_summary.json").write_text(json.dumps(info, indent=1))
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=1))   # written last = run complete
    print(f"[done] {variant} {a.scene}/{a.seq} seed{seed}: acc={metrics['acc']:.4f} comp={metrics['comp']:.4f} "
          f"nc={metrics['nc']:.4f} anchors={info.get('anchor_frames')} {info.get('variant_events')}", flush=True)
    gc.collect()
    torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", type=Path, help="outputs/benchmarks/<id> with protocol.json")
    ap.add_argument("--task_id", type=int, help="index into (variant x sequence) of the protocol")
    ap.add_argument("--list_tasks", action="store_true")
    ap.add_argument("--variant")
    ap.add_argument("--scene")
    ap.add_argument("--seq")
    ap.add_argument("--seeds", type=int, nargs="+")
    ap.add_argument("--smoke", action="store_true", help=f"outputs/experiments, overrides {SMOKE}, parent checks on")
    ap.add_argument("--save_points", action="store_true", help="write points.npz (cropped pred/GT points, mask, conf; ~0.3 GB/seq)")
    ap.add_argument("--keep_outputs", action="store_true", help="keep launch.py's .ply/.npy dumps (~3 GB/seq)")
    ap.add_argument("--allow_code_change", action="store_true", help="run although code hashes differ from protocol")
    ap.add_argument("--code_hashes", action="store_true", help="print code hashes and exit")
    ap.add_argument("--ckpt", default=str(PROJECT.parent / "ckpt" / "checkpoints.pth"))
    ap.add_argument("--data_root", default=str(PROJECT.parent / "datasets" / "7scenes"))
    a = ap.parse_args()
    if a.code_hashes:
        print(json.dumps(code_hashes(), indent=1))
        return

    a.overrides, a.check, proto, a.camera_budget = {}, False, None, None
    if a.smoke:
        a.variant = a.variant or "official"
        a.scene, a.seq = a.scene or "chess", a.seq or "seq-03"
        a.seeds = a.seeds or [0]
        a.n_frames, a.stride, a.budget, a.check = SMOKE["n_frames"], 2, 200000, True
        a.overrides = {"min_anchor_interval": SMOKE["min_anchor_interval"], "coverage_threshold": SMOKE["coverage_threshold"]}
        root = PROJECT / "outputs" / "experiments" / f"smoke_ablation_{os.environ.get('SLURM_JOB_ID') or time.strftime('%Y%m%d_%H%M%S')}"
    else:
        if a.bench is None:
            sys.exit("--bench required (or --smoke)")
        proto = json.loads((a.bench / "protocol.json").read_text())
        if a.list_tasks:
            for i, (v, s) in enumerate(tasks(proto)):
                print(i, v, s)
            print(f"{len(tasks(proto))} tasks -> sbatch --array=0-{len(tasks(proto)) - 1}")
            return
        if a.task_id is not None:
            a.variant, sq = tasks(proto)[a.task_id]
            a.scene, a.seq = sq.split("/")
        if a.seeds is None:   # protocol may give deterministic variants fewer seeds
            a.seeds = proto.get("variant_seeds", {}).get(a.variant, proto["seeds"])
        bad = [n for n, ok in [("variant", a.variant in proto["variants"]),
                               ("sequence", f"{a.scene}/{a.seq}" in proto["sequences"]),
                               ("seeds", set(a.seeds) <= set(proto["seeds"]))] if not ok]
        if bad:
            sys.exit(f"not in protocol {proto['id']}: {bad}")
        a.n_frames, a.stride, a.budget = proto["n_frames"], proto["stride"], proto["total_budget"]
        a.camera_budget = proto.get("camera_budget")
        diff = {k: (v, proto["code"].get(k)) for k, v in code_hashes().items() if proto["code"].get(k) != v}
        if diff and not a.allow_code_change:
            sys.exit(f"code differs from protocol {proto['id']} (fix, or re-issue the protocol): {diff}")
        root = a.bench / "runs"

    import anchor_variants as av
    if a.variant not in av.VARIANTS:
        sys.exit(f"unknown variant {a.variant}; choose from {av.VARIANTS}")
    save_seeds = set() if proto is None else set(proto.get("save_points_seeds", []))
    cli_save = a.save_points
    for seed in a.seeds:
        a.save_points = cli_save or seed in save_seeds      # protocol can request points.npz for some seeds
        run_one(a, a.variant, seed, root / a.variant / f"{a.scene}_{a.seq}" / f"seed{seed}", proto)


if __name__ == "__main__":
    main()
