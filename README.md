# LA-JEPA-LI03

Independent reproduction of **La-JEPA** (*Compact Robot Policies with Latent World Modeling*, [arXiv:2611.08156](https://arxiv.org/abs/2611.08156)).

This repository is **not** the official `mt-clemente/lajepa` release. It reimplements the paper recipe for training and evaluation on LIBERO / LIBERO-Plus / RoboTwin under the name **LA-JEPA-LI03**.

> **代码快照说明**：本目录由当前项目根目录代码于 2026-12-16 独立整理，包含当前核心代码、配置、评测、测试和可复现脚本；不包含数据、权重、训练产物和本地一次性实验脚本。来源、范围和验证见 [`SOURCE.md`](SOURCE.md)。

## Features

- Frozen V-JEPA 2.1 ViT-L features + FLAN-T5-large language conditioning
- Dual-stream World / Action DiT with tripartite attention masks
- Joint action and future-feature flow matching in tube-motion feature space
- Camera / proprioception dropout, observation augmentation, encoder LoRA
- Mean pooling for LIBERO and patch grouping for RoboTwin
- EMA evaluation, 10 Euler steps, 10-action execution chunks on LIBERO
- Stability controls: world head norm, time/modulation bounds, residual stream cap, loss clamp, gradient skip, non-finite protection
- Success-filtered LIBERO data pipeline and 400 / 2,000-episode evaluation scripts
- LIBERO-Plus corrected-instruction evaluation

## Repository layout

```
LA-JEPA-LI03/
├── configs/          # model × data × recipe
├── lajepa/           # model, flow matching, data, training, inference
├── eval/             # LIBERO / LIBERO-Plus / RoboTwin / latency
├── scripts/          # prepare → precompute → train → eval
├── assets/           # LIBERO-Plus instruction correction examples
├── tests/            # unit checks for indices, mask, flow, training, forward
├── checkpoints/      # weight download instructions (weights not shipped)
└── data/             # data directory placeholder (data not shipped)
```

## Requirements

- Python ≥ 3.10
- CUDA GPU(s); paper defaults assume 4× RTX 4090 for full runs
- Distilled **V-JEPA 2.1 ViT-L** weights (`vjepa2_1_vitl_dist_vitG_384.pt`)
- LIBERO demonstration HDF5 (four suites)
- Optional: LIBERO / LIBERO-Plus / RoboTwin simulators for closed-loop eval

```bash
# Create an env, then install a CUDA build of PyTorch for your platform.
pip install -r requirements.txt
pip install -e .
```

Copy `.env.example` and set paths:

```bash
export VJEPA_CHECKPOINT=/path/to/vjepa2_1_vitl_dist_vitG_384.pt
export LIBERO_DATA=/path/to/libero_hdf5   # contains libero_spatial|object|goal|10
```

## Quick start (LIBERO, model S)

```bash
# 1) Build a manifest from the four LIBERO suites
python scripts/prepare_libero.py \
  --hdf5-root "$LIBERO_DATA" \
  --output data/libero_all \
  --max-frames 24000

# 2) Offline V-JEPA feature store (2x2 pooled for LIBERO)
python scripts/precompute_features.py \
  --manifest data/libero_all/manifest_all.json \
  --output data/libero_all/features \
  --checkpoint "$VJEPA_CHECKPOINT" \
  --pool-factor 2 \
  --batch-windows 4 \
  --device cuda

# 3) Action / state / feature normalization statistics
python scripts/compute_norm_stats.py \
  --manifest data/libero_all/manifest_all.json \
  --feature-store data/libero_all/features \
  --output data/libero_all/stats_all.pt

# 4) Train (1 GPU example; global batch 128 via gradient accumulation)
NPROC=1 bash scripts/train.sh \
  model=s data=libero_all recipe=final batch_size=32 num_workers=8
```

Multi-GPU (paper-style 4-GPU DDP):

```bash
NPROC=4 bash scripts/train.sh model=s data=libero_all recipe=final
```

### Optional: filter successful demonstrations

The paper replays recorded LIBERO actions and keeps only successful demonstrations. The same pipeline is included:

```bash
python scripts/filter_libero_success.py \
  --manifest data/libero_all/manifest_all.json \
  --output data/libero_all/manifest_filtered.json \
  --report data/libero_all/filter_report.json

python scripts/compute_filtered_stats.py \
  --manifest data/libero_all/manifest_filtered.json \
  --source-stats data/libero_all/stats_all.pt \
  --output data/libero_all/stats_filtered.pt

NPROC=1 bash scripts/train.sh \
  model=s data=libero_all_filtered recipe=final batch_size=32 num_workers=8
```

`libero_all_filtered.yaml` uses the filtered manifest and statistics.

## Evaluation

```bash
# Single-suite closed-loop LIBERO evaluation (requires libero installed)
bash scripts/eval_libero.sh \
  --checkpoint path/to/checkpoint.pt \
  --suite libero_spatial \
  --episodes 50 \
  --output path/to/eval/libero_spatial/episodes.jsonl

# All four suites, 2,000 episodes (50 states/task, EMA by default)
bash scripts/eval_one_libero.sh \
  path/to/checkpoint.pt my_tag ema 50

# LIBERO-Plus corrected instructions
bash scripts/eval_libero_plus.sh --help

# Denoising latency (batch=1, paper-style)
bash scripts/eval.sh latency --size s --steps 10
```

Inference defaults follow Appendix B: **EMA weights**, **noise scale 1.0** redrawn every replan, **10** denoising steps, and **10-action execution chunks** on LIBERO. `eval_one_libero.sh` runs four suites in parallel and merges their summaries.

## Configs

| Key | Options |
|---|---|
| `model` | `s` (0.10B), `b` (0.34B), `l` (1.14B), `tiny` (tests) |
| `data` | `libero`, `libero_all`, `libero_all_filtered`, `libero_plus`, `robotwin` |
| `recipe` | `final`, `baseline`, `ablation_*` |

Override any Hydra field on the command line, for example:

```bash
bash scripts/train.sh model=s data=libero_all recipe=final learning_rate=2.5e-4
```

The `final` recipe includes the paper-style joint objective and the repository's stability options in `configs/recipe/final.yaml`. `configs/train.yaml` exposes gradient skipping, non-finite checks, and future-stream monitoring; see the comments in those files for defaults.

## Tests

```bash
python -m unittest tests.test_lajepa
```

Run `scripts/run_tests.sh` to run all tests and append a timestamped result to `tests/test_history.log`.

## Data and checkpoints

Data, feature stores, training checkpoints, and V-JEPA weights are intentionally **not** included in this repository. See `checkpoints/README.md` for weight download instructions.

## Citation

If you use this code, please cite the original La-JEPA paper:

```bibtex
@article{lajepa2026,
  title   = {La-JEPA: Compact Robot Policies with Latent World Modeling},
  journal = {arXiv preprint arXiv:2611.08156},
  year    = {2026}
}
```

And refer to this reproduction as **LA-JEPA-LI03**.

## License

MIT — see [LICENSE](LICENSE).

Upstream assets (V-JEPA weights, LIBERO / LIBERO-Plus / RoboTwin, FLAN-T5) remain under their own licenses.
