# research/ — instrumentation (design: `../../docs/cache_trace_design.md`)
| File | Purpose |
| --- | --- |
| `cache_tracer.py` | Logs cache token identities per frame/layer; self-checks |
| `run_trace.py` | Runs one sequence with/without tracer → `../outputs/experiments/<run_id>/` |
| `compare_runs.py` | Traced vs untraced predictions must be identical |
| `analyze_trace.py` | Figures + `summary.md` |
| `explain_anchor.py` | One anchor event, token by token: wanted vs got (log + figure) |
| `test_cache_tracer.py` | CPU test, small random model, no checkpoint |
| `anchor_variants.py` | Ablation hooks: anchor variants (id_survivors, restore_conf, restore_random) and eviction variants (evict_random, evict_recent, full_cache) |
| `run_ablation.py` | Benchmark runner on the official mv_recon `launch.main`; enforces `outputs/benchmarks/<B>/protocol.json` |
| `test_anchor_variants.py` | CPU test for the variants: every cache slot checked against each token's original K |
