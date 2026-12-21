import json
import logging
import time
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path
from typing import Any

import optuna
import pandas as pd
import timm
import torch
import torch.nn.functional as torch_f
from torch.utils.data import DataLoader
from torchvision import transforms

from uq_training_engine.config import Config
from uq_training_engine.data.dataset import PlacePulse
from uq_training_engine.models.vit_multihead import ViTMultiHead
from uq_training_engine.training.calibration import calibrate_model
from uq_training_engine.training.evaluation import evaluate_model
from uq_training_engine.training.losses import smooth_l1_masked
from uq_training_engine.utils.reproducibility import set_seed

logger = logging.getLogger(__name__)

BatchType = tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, str, str]

_CAT_SLUGS = (
    "safer",
    "wealthier",
    "more_beautiful",
    "livelier",
    "less_depressing",
    "less_boring",
)

# Two-zone validation grid within each epoch (dense early, sparse plateau).
_VAL_EPOCH_PCTS: tuple[float, ...] = (
    0,
    2,
    4,
    6,
    8,
    10,
    12,
    14,
    16,
    18,
    20,  # Zone I: 0–20% every 2%
    30,
    40,
    50,
    60,
    70,
    80,
    90,
    100,  # Zone II: 30–100% every 10%
)


def _val_checkpoints(steps_per_epoch: int) -> list[tuple[int, float]]:
    """
    Map the two-zone percentage grid to unique ``(step_in_epoch, nominal_pct)`` checkpoints.

    Step ``0`` means validate before any training step in the epoch.

    :param steps_per_epoch: Number of training batches in one epoch.
    :return: Ordered list of unique ``(step, nominal_pct)`` validation points.

    Example::
        In: _val_checkpoints(100)
        Out: [(0, 0.0), (2, 2.0), ..., (100, 100.0)]
    """
    checkpoints: list[tuple[int, float]] = []
    seen_steps: set[int] = set()
    for pct in _VAL_EPOCH_PCTS:
        if pct <= 0:
            step = 0
        elif pct >= 100:
            step = steps_per_epoch
        else:
            step = int(round(pct / 100.0 * steps_per_epoch))
            step = max(1, min(steps_per_epoch, step))
        if step not in seen_steps:
            seen_steps.add(step)
            checkpoints.append((step, float(pct)))
    return checkpoints


def setup_training_env(config: Config, trial: optuna.trial.Trial | None = None) -> Path:
    """
    Configure logging, seeds, and create the output directory for checkpoints.

    :param config: Training configuration object.
    :param trial: Optional Optuna trial for unique directory naming.
    :return: Path object pointing to the output directory.

    Example::
        In: setup_training_env(cfg, trial)
        Out: PosixPath('outputs/trial_0')
    """
    root = logging.getLogger()
    if not root.handlers:
        from uq_training_engine.logging_config import configure_logging

        configure_logging()

    set_seed(config.seed)

    trial_id = trial.number if trial is not None else None
    out_dir = Path(config.output_dir)

    if trial_id is not None:
        out_dir = out_dir / f"trial_{trial_id}"
    else:
        out_dir = out_dir / "final"

    out_dir.mkdir(exist_ok=True, parents=True)
    return out_dir


def get_data_transforms(
    config: Config, model_mean: list[float] | tuple[float, ...], model_std: list[float] | tuple[float, ...]
) -> tuple[transforms.Compose, transforms.Compose]:
    """
    Create training and validation torchvision transformations.

    :param config: Training configuration containing image size.
    :param model_mean: Normalization mean from the model config.
    :param model_std: Normalization standard deviation from the model config.
    :return: Tuple of (train_transforms, val_transforms).

    Example::
        In: get_data_transforms(cfg, [0.5], [0.5])
        Out: (Compose(...), Compose(...))
    """
    train_tf = transforms.Compose(
        [
            transforms.Resize(config.image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomResizedCrop(config.image_size, scale=(0.8, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(model_mean, model_std),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize(config.image_size),
            transforms.CenterCrop(config.image_size),
            transforms.ToTensor(),
            transforms.Normalize(model_mean, model_std),
        ]
    )

    return train_tf, val_tf


def prepare_dataloaders(
    config: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ts_maps: Mapping[str, Mapping[str, float]],
    train_tf: transforms.Compose,
    val_tf: transforms.Compose,
    val_ts_maps: Mapping[str, Mapping[str, float]] | None = None,
) -> tuple[DataLoader[BatchType], DataLoader[BatchType]]:
    """
    Initialize PlacePulse datasets and wrap them in DataLoaders.

    :param config: Configuration for batch size and workers.
    :param train_df: Training DataFrame.
    :param val_df: Validation DataFrame.
    :param ts_maps: TrueSkill maps for training auxiliary targets.
    :param train_tf: Training transformations.
    :param val_tf: Validation transformations.
    :param val_ts_maps: Optional TrueSkill maps for validation diagnostics; defaults to ``ts_maps``.
    :return: Tuple of (train_loader, val_loader).

    Example::
        In: prepare_dataloaders(cfg, df1, df2, maps, t1, t2, val_ts_maps=val_maps)
        Out: (DataLoader(...), DataLoader(...))
    """
    img_root = Path(config.images_root)
    val_maps = val_ts_maps if val_ts_maps is not None else ts_maps
    use_cuda = torch.cuda.is_available()

    # pin_memory + persistent_workers reduce host-to-device copies and worker startup cost.
    train_loader = DataLoader(
        PlacePulse(train_df, img_root, train_tf, ts_maps),
        batch_size=config.batch_size,
        shuffle=True,
        num_workers=config.num_workers,
        pin_memory=use_cuda,
        persistent_workers=config.num_workers > 0,
    )

    val_loader = DataLoader(
        PlacePulse(val_df, img_root, val_tf, val_maps),
        batch_size=config.batch_size,
        shuffle=False,
        num_workers=config.num_workers,
        pin_memory=use_cuda,
        persistent_workers=config.num_workers > 0,
    )

    return train_loader, val_loader


class _AmpModule(torch.nn.Module):
    """
    Ensure AMP autocast stays active inside DataParallel worker threads.

    Example::
        In: _AmpModule(model, enabled=True)(batch)
        Out: tensor of shape (B, 6)
    """

    def __init__(self, module: ViTMultiHead, enabled: bool) -> None:
        """
        Wrap a multi-head model and remember whether AMP is enabled.

        :param module: Underlying ``ViTMultiHead``.
        :param enabled: If True, wrap ``forward`` in CUDA autocast.
        :return: None.

        Example::
            In: _AmpModule(model, enabled=True)
            Out: wrapper ready for DataParallel
        """
        super().__init__()
        self.module = module
        self.enabled = enabled

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Run the wrapped model under optional CUDA autocast.

        :param x: Batch of images ``(B, C, H, W)``.
        :return: Tensor ``(B, 6)`` of category scores.

        Example::
            In: wrapped(batch_tensor)
            Out: tensor of shape (32, 6)
        """
        with torch.amp.autocast("cuda", enabled=self.enabled):
            return self.module(x)


def unwrap_model(model: torch.nn.Module) -> ViTMultiHead:
    """
    Return the underlying ``ViTMultiHead`` from DataParallel / ``_AmpModule`` wrappers.

    :param model: Possibly wrapped training model.
    :return: Unwrapped ``ViTMultiHead``.

    Example::
        In: unwrap_model(data_parallel_model)
        Out: ViTMultiHead(...)
    """
    while isinstance(model, torch.nn.DataParallel | _AmpModule):
        model = model.module
    return model  # type: ignore[return-value]


def initialize_model(config: Config, device: torch.device) -> tuple[torch.nn.Module, dict[str, Any]]:
    """
    Instantiate the Multi-Head ViT and resolve its data configuration.

    On multi-GPU CUDA with an unindexed device, wraps the model in DataParallel.

    :param config: Config containing model name and freeze settings.
    :param device: Torch device to move the model to.
    :return: Tuple of (model, timm_data_config).

    Example::
        In: initialize_model(cfg, torch.device("cuda"))
        Out: (ViTMultiHead(...), {'mean': [...], 'std': [...]})
    """
    base_model = ViTMultiHead(config.model_name, freeze=config.freeze_backbone).to(device)
    m_cfg = timm.data.resolve_data_config({}, model=base_model.backbone)

    if device.type == "cuda" and device.index is None and torch.cuda.device_count() > 1:
        logger.info("Wrapping model in DataParallel across %d GPUs.", torch.cuda.device_count())
        # Autocast does not propagate into DataParallel worker threads without this wrapper.
        model: torch.nn.Module = torch.nn.DataParallel(_AmpModule(base_model, enabled=config.amp))
    else:
        model = base_model

    return model, m_cfg


def setup_optimization(
    config: Config, model: torch.nn.Module, steps_per_epoch: int
) -> tuple[torch.optim.AdamW, torch.amp.GradScaler, torch.optim.lr_scheduler.OneCycleLR]:
    """
    Initialize the optimizer, AMP scaler, and OneCycleLR scheduler.

    :param config: Training hyperparameters.
    :param model: The model to optimize (optionally wrapped).
    :param steps_per_epoch: Number of batches per epoch for the scheduler.
    :return: Tuple of (optimizer, scaler, scheduler).

    Example::
        In: setup_optimization(cfg, model, 100)
        Out: (AdamW(...), GradScaler(...), OneCycleLR(...))
    """
    raw_model = unwrap_model(model)
    optimizer = torch.optim.AdamW(
        [
            {"params": filter(lambda p: p.requires_grad, raw_model.backbone.parameters()), "lr": config.lr_backbone},
            {"params": filter(lambda p: p.requires_grad, raw_model.head.parameters()), "lr": config.lr_head},
        ],
        weight_decay=config.weight_decay,
    )

    is_cuda = next(raw_model.parameters()).device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=config.amp and is_cuda)

    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=[config.lr_backbone, config.lr_head],
        total_steps=steps_per_epoch * config.epochs,
        pct_start=0.2,
        anneal_strategy="cos",
    )

    return optimizer, scaler, scheduler


def train_one_step(
    model: torch.nn.Module,
    batch: BatchType,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    config: Config,
    device: torch.device,
) -> dict[str, float]:
    """
    Perform a single forward and backward pass for one batch.

    :param model: The multi-head model.
    :param batch: Tuple of data from the DataLoader.
    :param optimizer: Torch optimizer.
    :param scaler: AMP GradScaler.
    :param scheduler: Learning rate scheduler.
    :param config: Training configuration for loss weighting and AMP.
    :param device: Torch device.
    :return: Dict with ``loss_total``, ``loss_pair``, and ``loss_aux``.

    Example::
        In: train_one_step(model, batch, opt, scaler, sched, cfg, device)
        Out: {"loss_total": 0.456, "loss_pair": 0.31, "loss_aux": 0.62}
    """
    img_l, img_r, cat_idx, y_rank, l_aux, r_aux, _, _ = batch

    # Move data to device (non_blocking overlaps copies when pin_memory is enabled).
    img_l, img_r, cat_idx, y_rank, l_aux, r_aux = [
        t.to(device, non_blocking=True) for t in [img_l, img_r, cat_idx, y_rank, l_aux, r_aux]
    ]

    optimizer.zero_grad(set_to_none=True)

    # Forward pass with AMP; score both sides of each pair in one concatenated batch.
    with torch.amp.autocast("cuda", enabled=config.amp and device.type == "cuda"):
        sl, sr = model(torch.cat([img_l, img_r], dim=0)).chunk(2, dim=0)
        idx_col = cat_idx.view(-1, 1).long()

        # Pairwise loss on the head column for this row's study_question.
        s_l = torch.gather(sl, 1, idx_col).squeeze(1)
        s_r = torch.gather(sr, 1, idx_col).squeeze(1)

        loss_pair = torch_f.margin_ranking_loss(s_l, s_r, y_rank, margin=0.2)
        loss_aux = 0.5 * (smooth_l1_masked(sl, l_aux) + smooth_l1_masked(sr, r_aux))
        loss = config.lambda_bt * loss_pair + (1.0 - config.lambda_bt) * loss_aux

    # Backward and optimize.
    scaler.scale(loss).backward()
    scaler.step(optimizer)
    scaler.update()
    scheduler.step()

    return {
        "loss_total": float(loss.item()),
        "loss_pair": float(loss_pair.item()),
        "loss_aux": float(loss_aux.item()),
    }


def _flatten_val_details(details: dict[str, Any]) -> dict[str, float | int]:
    """
    Flatten ``details["per_category"]`` into CSV-friendly columns.

    :param details: Evaluation details returned by ``evaluate_model``.
    :return: Dict with ``acc_*``, ``rho_*``, ``n_pairs_*``, and ``n_img_*`` keys.

    Example::
        In: _flatten_val_details(details)
        Out: {"acc_safer": 0.71, "rho_safer": 0.44, ...}
    """
    flat: dict[str, float | int] = {}
    per_cat = details["per_category"]
    for name, slug in zip(
        ["safer", "wealthier", "more beautiful", "livelier", "less depressing", "less boring"],
        _CAT_SLUGS,
        strict=True,
    ):
        metrics = per_cat[name]
        flat[f"acc_{slug}"] = metrics["acc"]
        flat[f"rho_{slug}"] = metrics["rho"]
        flat[f"n_pairs_{slug}"] = metrics["n_pairs"]
        flat[f"n_img_{slug}"] = metrics["n_images"]
    return flat


def _measure_inference_ms_per_image(
    model: torch.nn.Module, val_loader: DataLoader[BatchType], device: torch.device
) -> float:
    """
    Measure average forward-pass time per image on one validation batch.

    :param model: Trained model (optionally wrapped).
    :param val_loader: Validation loader used to draw one batch.
    :param device: Torch device for the timed forward pass.
    :return: Mean inference latency in milliseconds per image.

    Example::
        In: _measure_inference_ms_per_image(model, val_loader, device)
        Out: 12.4
    """
    raw_model = unwrap_model(model)
    raw_model.eval()
    batch = next(iter(val_loader))
    img_l = batch[0].to(device)

    # Warm-up pass so the timed run excludes first-call kernel setup.
    with torch.no_grad():
        _ = raw_model(img_l)
    if device.type == "cuda":
        torch.cuda.synchronize()

    t0 = time.perf_counter()
    with torch.no_grad():
        _ = raw_model(img_l)
    if device.type == "cuda":
        torch.cuda.synchronize()
    elapsed = time.perf_counter() - t0
    return (elapsed / max(img_l.shape[0], 1)) * 1000.0


def run_training(
    config: Config,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    ts_maps: Mapping[str, Mapping[str, float]],
    device: torch.device,
    trial: optuna.trial.Trial | None = None,
    val_ts_maps: Mapping[str, Mapping[str, float]] | None = None,
) -> float:
    """
    Train the multi-head ViT on pairwise data, validate periodically, optionally report to Optuna.

    Writes checkpoints under ``output_dir/final`` or ``output_dir/trial_<id>``; when not in an Optuna
    trial, saves per-epoch weights and runs calibration on the validation loader.
    Also persists ``train_history.csv``, ``val_history.csv``, and ``run_summary.json``.

    :param config: Training hyperparameters and paths (``Config``).
    :param train_df: Training pairs DataFrame.
    :param val_df: Validation pairs DataFrame.
    :param ts_maps: Per-category TrueSkill maps for training auxiliary targets (train-only).
    :param device: Torch device for model and batches.
    :param trial: Optional Optuna trial for intermediate reporting and pruning.
    :param val_ts_maps: Optional TrueSkill maps for validation diagnostics (Spearman).
    :return: Best validation score ``(mean_acc + mean_rho) / 2`` seen during training.

    Example::
        In: run_training(cfg, train_df, val_df, ts_maps, torch.device("cuda"), val_ts_maps=val_maps)
        Out: 0.42  # example composite score
    """
    # --- Setup ---
    out_dir = setup_training_env(config, trial)
    model, m_cfg = initialize_model(config, device)

    # --- Data ---
    train_tf, val_tf = get_data_transforms(config, m_cfg["mean"], m_cfg["std"])
    train_loader, val_loader = prepare_dataloaders(
        config, train_df, val_df, ts_maps, train_tf, val_tf, val_ts_maps=val_ts_maps
    )

    # --- Optimization ---
    optimizer, scaler, scheduler = setup_optimization(config, model, len(train_loader))

    log_interval = max(1, len(train_loader) // 100)
    best_val_score = 0.0
    train_history: list[dict[str, Any]] = []
    val_history: list[dict[str, Any]] = []
    steps_per_epoch = len(train_loader)
    total_steps = steps_per_epoch * config.epochs
    val_checkpoints = _val_checkpoints(steps_per_epoch)
    val_step_to_pct = {step: pct for step, pct in val_checkpoints}
    val_step_to_idx = {step: idx for idx, (step, _) in enumerate(val_checkpoints)}
    train_t0 = time.perf_counter()

    logger.info(
        "Training on %s | Backbone Max LR: %.1e | Head Max LR: %.1e", device, config.lr_backbone, config.lr_head
    )
    logger.info(
        "Validation grid (%d pts/epoch): %s",
        len(val_checkpoints),
        ", ".join(f"{pct:g}%" for _, pct in val_checkpoints),
    )

    def _run_validation(epoch: int, step_in_epoch: int, global_step: int, progress_pct: float) -> None:
        nonlocal best_val_score
        nominal_pct = val_step_to_pct[step_in_epoch]
        logger.info("--- Validation at %.0f%% (step %d/%d) ---", nominal_pct, step_in_epoch, steps_per_epoch)

        acc, rho, details = evaluate_model(model, val_loader, device)
        model.train()  # restore training mode (Dropout) after evaluate_model
        score = (acc + rho) / 2
        best_val_score = max(best_val_score, score)

        val_row: dict[str, Any] = {
            "epoch": epoch + 1,
            "step_in_epoch": step_in_epoch,
            "global_step": global_step,
            "progress_pct": progress_pct,
            "epoch_pct": nominal_pct,
            "mean_acc": acc,
            "mean_rho": rho,
            "composite_score": score,
            "eval_time_sec": details["eval_time_sec"],
        }
        val_row.update(_flatten_val_details(details))
        val_history.append(val_row)

        # Optuna reporting and pruning.
        if trial is not None:
            report_step = epoch * len(val_checkpoints) + val_step_to_idx[step_in_epoch]
            trial.report(score, report_step)
            if trial.should_prune():
                pd.DataFrame(train_history).to_csv(out_dir / "train_history.csv", index=False)
                pd.DataFrame(val_history).to_csv(out_dir / "val_history.csv", index=False)
                raise optuna.exceptions.TrialPruned()

    # --- Main Training Loop ---
    for epoch in range(config.epochs):
        model.train()
        epoch_loss = 0.0
        logger.info("--- Epoch %d/%d ---", epoch + 1, config.epochs)

        # Zone-I 0%: baseline before any updates in this epoch
        if 0 in val_step_to_pct:
            _run_validation(epoch, 0, epoch * steps_per_epoch, epoch / max(config.epochs, 1) * 100.0)

        for i, batch in enumerate(train_loader):
            step_metrics = train_one_step(model, batch, optimizer, scaler, scheduler, config, device)
            epoch_loss += step_metrics["loss_total"]

            step_in_epoch = i + 1
            global_step = epoch * steps_per_epoch + step_in_epoch
            progress_pct = global_step / total_steps * 100.0

            train_history.append(
                {
                    "epoch": epoch + 1,
                    "step_in_epoch": step_in_epoch,
                    "global_step": global_step,
                    "progress_pct": progress_pct,
                    "loss_total": step_metrics["loss_total"],
                    "loss_pair": step_metrics["loss_pair"],
                    "loss_aux": step_metrics["loss_aux"],
                    "lr_backbone": float(optimizer.param_groups[0]["lr"]),
                    "lr_head": float(optimizer.param_groups[-1]["lr"]),
                }
            )

            # Logging
            if step_in_epoch % log_interval == 0:
                logger.info(
                    "Step [%4d/%d] | %3.0f%% | Loss: %.4f | Head LR: %.2e",
                    step_in_epoch,
                    steps_per_epoch,
                    step_in_epoch / steps_per_epoch * 100,
                    epoch_loss / step_in_epoch,
                    optimizer.param_groups[-1]["lr"],
                )

            # Two-zone periodic validation (skip step 0 — already handled above)
            if step_in_epoch in val_step_to_pct:
                _run_validation(epoch, step_in_epoch, global_step, progress_pct)

        # End of epoch: persist weights and calibrate (skip if Optuna trial)
        if trial is None:
            torch.save(unwrap_model(model).state_dict(), out_dir / f"model_final_ep{epoch + 1}.pt")
            calibrate_model(model, val_loader, device, out_dir, epoch + 1)

        # Persist histories after each epoch (survive interrupted Kaggle sessions)
        pd.DataFrame(train_history).to_csv(out_dir / "train_history.csv", index=False)
        pd.DataFrame(val_history).to_csv(out_dir / "val_history.csv", index=False)

    # --- Run summary ---
    total_train_time_sec = time.perf_counter() - train_t0
    avg_epoch_time_sec = total_train_time_sec / max(config.epochs, 1)
    inference_ms_per_image = _measure_inference_ms_per_image(model, val_loader, device)

    raw_model = unwrap_model(model)
    total_params = sum(p.numel() for p in raw_model.parameters())
    trainable_params = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
    gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None

    run_summary = {
        "config": asdict(config),
        "device": str(device),
        "gpu_name": gpu_name,
        "total_params": int(total_params),
        "trainable_params": int(trainable_params),
        "n_train_pairs": int(len(train_df)),
        "n_val_pairs": int(len(val_df)),
        "best_val_score": float(best_val_score),
        "total_train_time_sec": float(total_train_time_sec),
        "avg_epoch_time_sec": float(avg_epoch_time_sec),
        "inference_ms_per_image": float(inference_ms_per_image),
    }
    with open(out_dir / "run_summary.json", "w", encoding="utf-8") as f:
        json.dump(run_summary, f, indent=4)

    return best_val_score
