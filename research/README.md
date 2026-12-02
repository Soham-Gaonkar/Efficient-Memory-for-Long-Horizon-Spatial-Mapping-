# research/: file guide

Project code on top of OVGGT. `src/ovggt/` is not modified; variants wrap the model at run time.
Every `test_*.py` is a CPU test on a small random-weight model (no GPU, checkpoint or data).
Bxx = benchmark folder `../../outputs/benchmarks/Bxx_*` with its `protocol.json`.

## Running benchmarks

| File | Purpose |
| --- | --- |
| `run_ablation.py` | Runner on the official 7-Scenes evaluation; enforces `protocol.json` (sequences, frames, seeds, code hashes) |
| `run_nrgbd.py` | Same on NRGBD |
| `anchor_variants.py` | Registry of memory variants (eviction, anchors, full cache) used by the runners |
| `aggregate_runs.py` | Seed mean / std per sequence, then across sequences |

## Instrumentation

| File | Purpose |
| --- | --- |
| `cache_tracer.py`, `run_trace.py`, `compare_runs.py` | Log which tokens the cache keeps per frame and layer; check the tracer changes nothing |
| `analyze_trace.py`, `explain_anchor.py` | Figures and token-level explanation of anchor events |
| `covis_cache.py` | Co-visibility of the kept memory with the current frame (GT-based) |
| `viz_dataset.py` | Visualise a 7-Scenes scene |

## Analysis experiments (training-free)

| File | Benchmark | Question |
| --- | --- | --- |
| `structure_variants.py` | B06 | Which property of OVGGT's kept memory causes its gain over the full cache? |
| `context_variants.py`, `gate_score.py`, `gauge_decomp.py` | B07 | Does memory improve per-frame shape, or only placement (pose, scale)? |
| `horizon_score.py`, `pose_drift.py` | B08, B10 | Does placement error grow with sequence length; does memory size change it? |
| `frame0_attn.py`, `frame0_analyze.py` | B09 | Does frame 0 lose attention share in a large cache; does restoring it help? |
| `attn_balance.py` | B11 | Attention sharpening / balance tests |
| `anchor_floor.py`, `anchor_floor_analyze.py` | B12 | Minimum attention mass on frame 0 |
| `dual_context.py` | B12 | Long memory for placement + short context for shape (two passes) |
| `route_variants.py`, `route_run.py` | B13 | Routed context in one pass; square-pixel correction of the camera output |
| `fov_drift.py` | — | Tests of the field-of-view drift (from saved outputs, CPU) |
| `revisit_stats.py` | — | Camera revisits in the test sequences (GT poses) |
| `attn_corr_probe.py`, `fuse_eval.py` | — | Feasibility probes |

## Trained adapter (B14)

| File | Purpose |
| --- | --- |
| `qlora.py` | Low-rank update of the query projection in the 24 global layers (starts identical to OVGGT) |
| `train_qlora.py` | Training with OVGGT's eviction in the loop (NRGBD) |
| `train_qlora_clip.py` | Control: same training on short full-memory clips, no eviction (B14c) |
| `run_qlora.py`, `run_qlora_clip.py` | Evaluation runners (7-Scenes protocol) |
| `qlora_summary.py` | Per-sequence ratios vs OVGGT, bootstrap CI, pre-registered verdict |
| `time_qlora.py` | Latency, one run at a time |
