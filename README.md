# UQ Training Engine

**uq-training-engine** is a training repository for urban perception modeling that uses a ViT multi-head architecture to learn category-specific preferences from pairwise comparisons, supports TrueSkill-derived global targets, and provides a reproducible CLI workflow for single-run training, hyperparameter optimization with Optuna, and structured experiment outputs.

![Python](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white) ![PyTorch](https://img.shields.io/badge/pytorch-2.x-EE4C2C?logo=pytorch&logoColor=white) ![CUDA](https://img.shields.io/badge/GPU-CUDA-76B900?logo=nvidia&logoColor=white) ![DINOv2](https://img.shields.io/badge/model-DINOv2-6f42c1) ![timm](https://img.shields.io/badge/backbone-timm-FF6F00) ![Optuna](https://img.shields.io/badge/search-Optuna-3C2F80) ![TrueSkill](https://img.shields.io/badge/ranking-TrueSkill-0A7EA4) ![Poetry](https://img.shields.io/badge/deps-Poetry-60A5FA?logo=poetry&logoColor=white)

The installable package is **`uq-training-engine`** (`pyproject.toml`); import and module path are **`uq_training_engine`**.

**Run training:** `python -m uq_training_engine train ...` or `uq-train ...` (console script: `uq-train`).

---

## Quick Start

```bash
poetry install
python -m uq_training_engine train --train-csv data/train.csv --val-csv data/val.csv --images-root data/images --output-dir outputs --device auto
```

---

## Overview

This project learns urban perception preferences from pairwise image comparisons (`left` vs `right`).

The model predicts 6 category scores per image:

- `safer`
- `wealthier`
- `more beautiful`
- `livelier`
- `less depressing`
- `less boring`

Training objective is a weighted combination of two complementary components:

- **Pairwise margin ranking loss** — learns which image should rank higher for the active category in each training pair.
- **Auxiliary Smooth L1 regression to TrueSkill targets** — anchors predictions to vote-aggregated quality scores and stabilizes optimization across categories.

Hyperparameter search is supported via **Optuna (TPE sampler)**.

---

## Training Strategy

The current training setup is designed for robust preference learning on noisy pairwise labels:

- **Backbone + head with separate learning rates** — `AdamW` uses two parameter groups: one LR for the ViT backbone (`--lr-backbone`) and one for the prediction head (`--lr-head`). A shared `OneCycleLR` scheduler updates both groups through training, while preserving different LR scales. This keeps large pretrained features stable and lets the small task-specific head adapt faster.
- **TrueSkill-regularized ranking objective** — Training combines pairwise ranking with auxiliary regression to per-category TrueSkill maps fitted from the training pairs only, so validation labels do not leak into the auxiliary targets. `--lambda-bt` controls the loss balance between pairwise ranking and auxiliary regression. Validation Spearman diagnostics use a separate TrueSkill ranking: `--trueskill-json` or `--votes-csv` when provided, otherwise maps fitted from `val.csv` alone.
- **Unfrozen backbone by default** — The default config trains with an unfrozen backbone (`--freeze-backbone` is optional). This allows the pretrained ViT representation to adapt to the urban perception domain instead of relying only on a fixed feature extractor.
- **Augmentation choices for urban perception** — The training pipeline uses geometric augmentation (e.g. `RandomHorizontalFlip`, `RandomResizedCrop`) without color augmentation, to avoid altering visual cues that may directly affect human perception labels.
- **Why DINOv2 ViT backbone** — The default `vit_base_patch14_reg4_dinov2.lvd142m` backbone is chosen for strong transferable visual representations and good spatial/scene understanding (depth perception), which are important for perception tasks such as safety, beauty, and liveliness ranking. Mean pooling uses spatial patch tokens only and skips CLS/register prefix tokens.
- **Dense early validation** — Each epoch is validated on a two-zone grid: every 2% of steps through the first 20%, then every 10% through 100%. This captures early training dynamics without evaluating after every batch.

---

## Feature Highlights

- `timm` Vision Transformer backbone (default: `vit_base_patch14_reg4_dinov2.lvd142m`)
- 6-head prediction architecture (`N x 6` outputs)
- Automatic Mixed Precision (AMP)
- Optional multi-GPU training via `DataParallel`
- Built-in evaluation:
  - pairwise accuracy
  - Spearman rho vs TrueSkill
- Bradley-Terry expected win-rate calibration export per epoch (standard training mode)
- Attention map helpers for raw and gradient-weighted per-category maps
- Simple CLI with `train` and `optuna` commands

---

## Requirements

| Component | Version |
|------|--------|
| **Python** | `>=3.12, <3.15` |
| **Core libs** | `torch`, `torchvision`, `timm`, `numpy`, `pandas`, `scipy`, `scikit-learn`, `optuna`, `trueskill`, `pillow` |

Install dependencies:

```bash
# Poetry (recommended)
poetry install

# or pip
pip install -r requirements.txt
```

Development tools:

```bash
pip install -r requirements-dev.txt
```

---

## Input Data

The CLI requires 2 CSV files:

- `train.csv` – training pairs
- `val.csv` – validation pairs

Optional TrueSkill sources for validation diagnostics:

- `votes.csv` – full vote set used to fit global TrueSkill maps
- TrueSkill JSON via `--trueskill-json` – precomputed maps (`category -> {image_id: mu}`)

If neither optional source is provided, validation TrueSkill maps are fitted from `val.csv`. Training auxiliary targets are always fitted from `train.csv`.

Required CSV columns:

| Column | Description |
|------|--------|
| `study_question` | one of the 6 categories |
| `left` | left image filename/id |
| `right` | right image filename/id |
| `choice` | winner (`left` or `right`) |

Images are provided with `--images-root` and searched recursively (`.jpg`, `.jpeg`, `.png`). If `final_photo_dataset` exists under this root, it is preferred automatically.

---

## CLI Usage

Use either:

- `python -m uq_training_engine ...`
- `uq-train ...` (if installed as script)

### Train (single run)

```bash
python -m uq_training_engine train \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --images-root data/images \
  --output-dir outputs \
  --epochs 2 \
  --batch-size 32 \
  --lr-backbone 2e-6 \
  --lr-head 5e-5 \
  --lambda-bt 0.6 \
  --device auto
```

Optional validation TrueSkill ranking:

```bash
python -m uq_training_engine train \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --votes-csv data/votes.csv \
  --images-root data/images \
  --output-dir outputs \
  --device auto
```

`--trueskill-json data/trueskill.json` can be used instead of `--votes-csv`. If both are set, the JSON file takes precedence.

### Kaggle notebook (single copy-paste cell)

```python
# Paste this into one Kaggle notebook cell and run.
# It installs dependencies, downloads a runnable script from GitHub, imports core modules,
# and launches a short training run.

!pip -q install uq-training-engine
!wget -q -O sample_run.py https://raw.githubusercontent.com/UrbanQuality-AI/uq-training-engine/main/src/uq_training_engine/examples/sample_run.py

import os
import subprocess
import pandas as pd
import torch

from uq_training_engine import Config, fit_trueskill_large, run_training, set_seed
from uq_training_engine.logging_config import configure_logging

INPUT_DIR = "/kaggle/input/placepulse-project"
OUTPUT_DIR = "/kaggle/working/output"
IMAGES_DIR = f"{INPUT_DIR}/images"

configure_logging()

train_df = pd.read_csv(f"{INPUT_DIR}/train.csv").dropna(subset=["study_question", "left", "right", "choice"])
val_df = pd.read_csv(f"{INPUT_DIR}/val.csv").dropna(subset=["study_question", "left", "right", "choice"])
votes_df = pd.read_csv(f"{INPUT_DIR}/all_votes.csv").dropna(subset=["study_question", "left", "right", "choice"])

categories = ["safer", "wealthier", "more beautiful", "livelier", "less depressing", "less boring"]
# Train aux targets from the training split only.
ts_maps = {
    cat: fit_trueskill_large(train_df[train_df["study_question"] == cat])
    for cat in categories
}
# Optional global ranking for validation Spearman diagnostics.
val_ts_maps = {
    cat: fit_trueskill_large(votes_df[votes_df["study_question"] == cat])
    for cat in categories
}

cfg = Config(
    model_name="vit_base_patch14_reg4_dinov2.lvd142m",
    images_root=IMAGES_DIR,
    output_dir=OUTPUT_DIR,
    epochs=2,
    batch_size=32,
    lr_backbone=2e-6,
    lr_head=5e-5,
    lambda_bt=0.6,
)

set_seed(cfg.seed)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
score = run_training(cfg, train_df, val_df, ts_maps, device, val_ts_maps=val_ts_maps)
print("Training finished. Best score:", score)
```

Kaggle note:

- input data should come from `/kaggle/input/...` (read-only)
- write outputs to `/kaggle/working/...`

Common flags:

- `--freeze-backbone` freeze ViT backbone
- `--no-amp` disable mixed precision
- `--num-workers` set DataLoader workers
- `--weight-decay`, `--seed`, `--image-size`, `--model-name`
- `--votes-csv` optional global votes for validation TrueSkill maps
- `--trueskill-json` optional precomputed TrueSkill maps for validation

### Optuna (hyperparameter search)

```bash
python -m uq_training_engine optuna \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --images-root data/images \
  --output-dir outputs_optuna \
  --n-trials 20 \
  --device auto
```

Persist/resume study:

```bash
python -m uq_training_engine optuna \
  --train-csv data/train.csv \
  --val-csv data/val.csv \
  --images-root data/images \
  --output-dir outputs_optuna \
  --n-trials 20 \
  --storage sqlite:///optuna.db \
  --study-name uq_training_engine \
  --load-if-exists
```

Each trial trains for 1 epoch and searches:

- `lr_backbone` in `[5e-7, 1e-5]` (log scale)
- `lr_head` in `[2e-5, 5e-4]` (log scale)
- `lambda_bt` in `[0.4, 0.8]`

---

## Output Artifacts

### `train`

Saved under `OUTPUT_DIR/final/`:

- `model_final_ep{N}.pt` - model checkpoint after epoch `N`
- `train_history.csv` - per-step losses and learning rates
- `val_history.csv` - validation metrics on the two-zone schedule
- `run_summary.json` - config, device, parameter counts, timings, and best validation score
- `calibrators_epoch_{N}/`
  - `calibrators_meta.json` - per-category Bradley-Terry `alpha`, reference quantiles, and calibration metrics
  - `calibration_samples.csv` - raw scores, calibrated scores, and TrueSkill targets for unique validation images

Calibration maps a raw category score to an expected pairwise win rate on a 0-100 scale versus the validation reference distribution.

### `optuna`

Each trial writes to `OUTPUT_DIR/trial_<trial_number>/`.

After the study finishes, the CLI also writes:

- `OUTPUT_DIR/optuna_trials.csv`
- `OUTPUT_DIR/best_params.json`

---

## Example Results

Results from one Optuna search and one full training run.

### Optuna search

The search ran **20 trials** (1 epoch each) on **80,000** training pairs and the shared validation set of **24,999** pairs:

- **12** trials completed
- **8** trials were pruned

Best trial: **#11**

| Parameter | Value |
|------|--------|
| `lr_backbone` | `4.75e-6` |
| `lr_head` | `1.82e-4` |
| `lambda_bt` | `0.428` |

### Full 1-epoch training run

A follow-up run trained on the full **958,653** training pairs for **1 epoch** with the Optuna-best hyperparameters, batch size 56, and image size 294:

- wall time: about **7.5 h** on two Tesla T4 GPUs
- inference: about **25 ms / image**
- train loss fell quickly, then flattened: total loss **13.94 → 2.11**
- pairwise ranking loss rose from about **0.19** to about **0.48** while auxiliary TrueSkill loss dropped from about **24.3** to **3.41**

Mean training loss by progress:

| Progress | Total loss | Pairwise loss | Aux loss |
|------|------:|------:|------:|
| 0-10% | 4.292 | 0.294 | 7.288 |
| 10-20% | 2.248 | 0.420 | 3.619 |
| 40-50% | 2.211 | 0.450 | 3.530 |
| 70-80% | 2.168 | 0.478 | 3.435 |
| 90-100% | 2.154 | 0.482 | 3.408 |

Validation pairwise accuracy rose from about **52%** at the start of the epoch to about **67%**, then stayed near that level:

![Validation accuracy during epoch 1](docs/figures/val_accuracy_epoch1.png)

| Progress | Mean pairwise acc | safer | wealthier | more beautiful | livelier | less depressing | less boring |
|------|------:|------:|------:|------:|------:|------:|------:|
| 0% | 0.517 | 0.510 | 0.555 | 0.498 | 0.561 | 0.478 | 0.500 |
| 10% | 0.669 | 0.668 | 0.697 | 0.699 | 0.659 | 0.673 | 0.616 |
| 20% | 0.674 | 0.669 | 0.711 | 0.700 | 0.663 | 0.670 | 0.630 |
| 50% | 0.673 | 0.672 | 0.703 | 0.710 | 0.662 | 0.674 | 0.616 |
| 100% | 0.668 | 0.670 | 0.695 | 0.701 | 0.657 | 0.664 | 0.619 |

Pairwise accuracy around **67%** is already close to the practical ceiling of this dataset. Urban-quality judgements are subjective, and respondents often disagree on the same pair, so even a strong model cannot be expected to match every vote.

---

## Project Layout

```
src/uq_training_engine/
├── __main__.py              # CLI entry (train / optuna)
├── config.py                # training configuration
├── data/
│   ├── dataset.py           # PlacePulse dataset
│   └── trueskill.py         # TrueSkill fitting
├── models/
│   └── vit_multihead.py     # ViT + 6-head predictor
└── training/
    ├── train.py             # training loop
    ├── evaluation.py        # metrics
    ├── calibration.py       # Bradley-Terry calibrators
    └── objective.py         # Optuna objective
```

---

## Notes

> [!IMPORTANT]
> `--train-csv`, `--val-csv`, and `--images-root` are validated before execution.
> Optional `--votes-csv` and `--trueskill-json` are checked only when provided.
> If any required path is missing, CLI exits with code `2`.
>
> The output directory is created automatically.
