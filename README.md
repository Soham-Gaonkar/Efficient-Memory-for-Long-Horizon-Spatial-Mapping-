# Bounded Memory for Long-Horizon Streaming 3D Reconstruction

Soham Gaonkar, Indian Institute of Science (IISc), Bengaluru

Analysis of the bounded KV-cache memory in streaming 3D reconstruction, built on
[OVGGT](https://arxiv.org/abs/2603.05959) (ECCV 2026) and [StreamVGGT](https://arxiv.org/abs/2507.11539).
The project measures what the memory contributes, how errors grow on long sequences, and tests training-free and
lightweight trained fixes.

- `src/`: OVGGT code, unchanged (original README: [README_OVGGT.md](README_OVGGT.md)).
- `research/`: project code (memory variants, instrumentation, scoring, trained adapter). Variants wrap the model at run
  time; `src/ovggt/` is not modified. File guide: [research/README.md](research/README.md).

Status: work in progress. Project review slides: [docs/review_deck.pdf](docs/review_deck.pdf).

## Setup

- Input: RGB frames, streamed one at a time. Output per frame: point map (first-frame coordinates), depth, camera.
- Data: 7-Scenes (18 × 200 frames, 16 × 500 frames, stride 2), NRGBD (7 × 1000 frames). Dataset depth and poses are
  used only as ground truth.
- Metrics: OVGGT's evaluator (Accuracy, Completeness, Normal consistency), plus per-frame shape/placement error and
  camera error (`research/gate_score.py`, `research/horizon_score.py`).
- Protocol: same frames and checkpoint for all methods; 3 seeds; median of per-sequence ratios with 95% bootstrap CI.

## Results so far

| Finding | Result |
| --- | --- |
| Reproduction | 7-Scenes Acc 0.0237 m vs 0.024 m reported (200 frames) |
| Role of memory | Without memory: per-frame shape error unchanged (2.3 cm), map error 3.0 → 14.0 cm |
| Drift | Placement error 6.4 → 11.8 cm (frames 0–200 vs 350–500); 6× larger memory: ×1.23 early, ×0.80 late, +55% GPU memory |
| Field of view | Predicted vertical FoV shrinks under eviction (7-Scenes 47.5° → 35.7°); square-pixel correction reduces late depth+camera error by ~45% |
| Frame-0 attention | Full cache: frame-0 attention share decays ~1/t; restoring it recovers ~1/4 of the gap |
| Trained adapter | Query LoRA (0.4M params) trained with eviction in the loop: late error ×0.94 [0.90, 0.98], Acc ×0.94 (CI includes 1), Comp ×1.05; +1% latency |

## Installation

```bash
conda create -n OVGGT python=3.11 cmake=3.14.0
conda activate OVGGT
pip install -r requirements.txt
conda install 'llvm-openmp<16'
```

Checkpoint: [StreamVGGT](https://huggingface.co/lch01/StreamVGGT/) at `../ckpt/checkpoints.pth`. Datasets in `../datasets/`.

## Usage

```bash
# CPU tests (random small model, no GPU or data)
python research/test_anchor_variants.py
python research/test_qlora.py

# benchmark (SLURM, from the project folder; settings fixed in outputs/benchmarks/<B>/protocol.json)
sbatch --array=0-1 -c 24 --export=ALL,BENCH=B08_horizon500,P=3,STRIDE=2 slurm/pack_array.sh
python research/aggregate_runs.py ../outputs/benchmarks/B08_horizon500

# trained adapter
python research/train_qlora.py
python research/qlora_summary.py ../outputs/benchmarks/B14_qlora_7s500 ../outputs/benchmarks/B08_horizon500
```

Expected project layout: `3d_project/{OVGGT, slurm, outputs/benchmarks, docs}`, with `../ckpt` and `../datasets`
alongside.

## Acknowledgements

Built on [OVGGT](https://github.com/VAISR/OVGGT) and [StreamVGGT](https://github.com/wzzheng/StreamVGGT); see
[README_OVGGT.md](README_OVGGT.md) and [LICENSE.txt](LICENSE.txt). Citation of OVGGT (from its README):

```bibtex
@article{lu2026ovggt,
  title={OVGGT: O(1) Constant-Cost Streaming Visual Geometry Transformer},
  author={Si-Yu Lu and Po-Ting Chen and Hui-Che Hsu and Sin-Ye Jhong and Wen-Huang Cheng and Yung-Yao Chen},
  journal={arXiv preprint arXiv:2603.05959},
  year={2026}
}
```
