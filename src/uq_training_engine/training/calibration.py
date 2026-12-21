import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from scipy.optimize import minimize_scalar
from scipy.special import expit
from scipy.stats import spearmanr
from sklearn.model_selection import KFold
from torch import nn
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

CATEGORIES = (
    "safer",
    "wealthier",
    "more beautiful",
    "livelier",
    "less depressing",
    "less boring",
)


def _bt_nll(alpha: float, diffs: np.ndarray, y: np.ndarray) -> float:
    """
    Compute numerically stable binary cross-entropy for Bradley-Terry logits ``z = alpha * diffs``.

    :param alpha: Positive scale applied to pairwise score differences.
    :param diffs: Array of ``score_left - score_right`` for one category.
    :param y: Binary labels (``1`` if left wins, else ``0``).
    :return: Mean negative log-likelihood.

    Example::
        In: _bt_nll(1.0, np.array([0.4, -0.2]), np.array([1.0, 0.0]))
        Out: 0.57  # example NLL
    """
    z = alpha * diffs
    return float(np.mean(np.logaddexp(0.0, z) - y * z))


def _fit_bt_alpha(diffs: np.ndarray, y: np.ndarray) -> float:
    """
    Fit a positive Bradley-Terry scale ``alpha`` by bounded 1D maximum likelihood.

    :param diffs: Pairwise score differences.
    :param y: Binary win labels aligned with ``diffs``.
    :return: Fitted ``alpha`` in ``[1e-4, 50]``.

    Example::
        In: _fit_bt_alpha(diffs, y)
        Out: 2.35
    """
    res = minimize_scalar(
        _bt_nll,
        bounds=(1e-4, 50.0),
        args=(diffs, y),
        method="bounded",
    )
    return float(res.x)


def _compute_ece(probs: np.ndarray, y: np.ndarray, n_bins: int = 10) -> float:
    """
    Compute Expected Calibration Error on pairwise win probabilities.

    :param probs: Predicted win probabilities in ``[0, 1]``.
    :param y: Binary labels aligned with ``probs``.
    :param n_bins: Number of equal-width bins on ``[0, 1]``.
    :return: ECE as a float.

    Example::
        In: _compute_ece(np.array([0.2, 0.8]), np.array([0.0, 1.0]))
        Out: 0.2
    """
    bin_edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y)
    for lo, hi in zip(bin_edges[:-1], bin_edges[1:], strict=True):
        mask = (probs >= lo) & (probs < hi) if hi < 1.0 else (probs >= lo) & (probs <= hi)
        if np.any(mask):
            ece += (mask.sum() / n) * abs(float(y[mask].mean()) - float(probs[mask].mean()))
    return float(ece)


def _pairwise_calibration_metrics(diffs: np.ndarray, y: np.ndarray, n_splits: int = 5) -> dict[str, float]:
    """
    Evaluate pairwise probability calibration out-of-fold.

    Reports NLL, Brier, and ECE before scaling (``alpha=1``) and after OOF Bradley-Terry scaling.

    :param diffs: Pairwise score differences.
    :param y: Binary win labels aligned with ``diffs``.
    :param n_splits: Number of CV folds when enough pairs are available.
    :return: Dict with ``*_before`` and ``*_after_oof`` metric keys.

    Example::
        In: _pairwise_calibration_metrics(diffs, y)
        Out: {"nll_before": 0.69, "nll_after_oof": 0.61, ...}
    """
    probs_raw = expit(diffs)
    nll_before = _bt_nll(1.0, diffs, y)
    brier_before = float(np.mean((probs_raw - y) ** 2))
    ece_before = _compute_ece(probs_raw, y)

    if len(y) < n_splits * 2:
        # Too few pairs for CV: fit and score on the same set.
        alpha = _fit_bt_alpha(diffs, y)
        probs_oof = expit(alpha * diffs)
    else:
        kf = KFold(n_splits=n_splits, shuffle=True, random_state=42)
        probs_oof = np.empty_like(y, dtype=np.float64)
        for tr_idx, va_idx in kf.split(diffs):
            a_fold = _fit_bt_alpha(diffs[tr_idx], y[tr_idx])
            probs_oof[va_idx] = expit(a_fold * diffs[va_idx])

    eps = 1e-12
    p_clip = np.clip(probs_oof, eps, 1.0 - eps)
    nll_after = float(-np.mean(y * np.log(p_clip) + (1.0 - y) * np.log(1.0 - p_clip)))
    brier_after = float(np.mean((probs_oof - y) ** 2))
    ece_after = _compute_ece(probs_oof, y)

    return {
        "nll_before": nll_before,
        "nll_after_oof": nll_after,
        "brier_before": brier_before,
        "brier_after_oof": brier_after,
        "ece_before": ece_before,
        "ece_after_oof": ece_after,
    }


def apply_bt_expected_win_rate(scores: np.ndarray, alpha: float, ref_quantiles: np.ndarray) -> np.ndarray:
    """
    Map raw scores to ``(0, 100)`` as expected pairwise win rate vs. a reference distribution.

    :param scores: Raw model scores for one category.
    :param alpha: Fitted Bradley-Terry scale.
    :param ref_quantiles: Reference score quantiles used as comparison opponents.
    :return: Calibrated scores on a 0-100 scale.

    Example::
        In: apply_bt_expected_win_rate(np.array([0.1, 1.2]), 1.5, np.array([-1.0, 0.0, 1.0]))
        Out: array([42.0, 71.0])  # example win-rate percentages
    """
    scores_arr = np.asarray(scores, dtype=np.float64)
    ref_arr = np.asarray(ref_quantiles, dtype=np.float64)
    probs = expit(alpha * (scores_arr[:, None] - ref_arr[None, :])).mean(axis=1)
    return 100.0 * probs


def collect_data_for_calibration(
    model: nn.Module, loader: DataLoader[Any], device: torch.device
) -> tuple[dict[int, dict[str, list[float]]], dict[str, np.ndarray], dict[str, np.ndarray]]:
    """
    Collect pairwise score differences and deduplicated per-image predictions.

    Pairwise diffs/labels are used to fit Bradley-Terry ``alpha``. Unique image predictions
    and TrueSkill targets define the reference distribution and diagnostics.

    :param model: The model used for inference.
    :param loader: DataLoader providing PlacePulse batches.
    :param device: Torch device for computation.
    :return: Tuple ``(pair_data, unique_preds, unique_targets)``.

    Example::
        In: collect_data_for_calibration(model, loader, device)
        Out: ({0: {"diffs": [...], "y": [...]}}, {"img1": array([...])}, {"img1": array([...])})
    """
    pair_data: dict[int, dict[str, list[float]]] = {c: {"diffs": [], "y": []} for c in range(len(CATEGORIES))}
    unique_preds: dict[str, np.ndarray] = {}
    unique_targets: dict[str, np.ndarray] = {}
    use_amp = device.type == "cuda"

    with torch.no_grad():
        # Score left and right images in one forward pass, then split the batch.
        for img_l, img_r, cat_idx, y_rank, l_aux, r_aux, l_ids, r_ids in loader:
            both = torch.cat([img_l, img_r], dim=0).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", enabled=use_amp):
                pred_l_t, pred_r_t = model(both).chunk(2, dim=0)
            pred_l = pred_l_t.float().cpu().numpy()
            pred_r = pred_r_t.float().cpu().numpy()

            cat_np = cat_idx.numpy()
            y_np = (y_rank.numpy() > 0).astype(np.float64)
            l_aux_np = l_aux.numpy()
            r_aux_np = r_aux.numpy()

            for i in range(len(l_ids)):
                c = int(cat_np[i])
                pair_data[c]["diffs"].append(float(pred_l[i, c] - pred_r[i, c]))
                pair_data[c]["y"].append(float(y_np[i]))

                # Keep the first occurrence of each image so the reference set is unique.
                l_id, r_id = l_ids[i], r_ids[i]
                if l_id not in unique_preds:
                    unique_preds[l_id] = pred_l[i]
                    unique_targets[l_id] = l_aux_np[i]
                if r_id not in unique_preds:
                    unique_preds[r_id] = pred_r[i]
                    unique_targets[r_id] = r_aux_np[i]

    return pair_data, unique_preds, unique_targets


def calibrate_model(
    model: nn.Module,
    loader: DataLoader[Any],
    device: torch.device,
    out_dir: Path | str,
    epoch: int,
    n_ref_quantiles: int = 500,
) -> None:
    """
    Fit per-category Bradley-Terry expected win-rate calibrators and persist them.

    Writes ``calibrators_epoch_<epoch>/`` with ``calibrators_meta.json`` (``alpha``,
    reference quantiles, metrics) and ``calibration_samples.csv``.

    :param model: Trained ``ViTMultiHead`` used for forward passes.
    :param loader: Validation ``DataLoader`` yielding PlacePulse batches.
    :param device: Torch device for inference.
    :param out_dir: Base directory (e.g. ``.../final``); calibrator subfolder is created inside.
    :param epoch: Epoch index used in the output subdirectory name.
    :param n_ref_quantiles: Number of reference score quantiles stored per category.
    :return: None.

    Example::
        In: calibrate_model(model, val_loader, device, Path("out/final"), 2)
        Out: creates out/final/calibrators_epoch_2/ with json + csv
    """
    logger.info("--- Calibration phase (Bradley-Terry, epoch %d) ---", epoch)
    model.eval()

    # --- Data Collection ---
    pair_data, unique_preds, unique_targets = collect_data_for_calibration(model, loader, device)

    # --- Setup Output Directory ---
    calib_dir = Path(out_dir) / f"calibrators_epoch_{epoch}"
    calib_dir.mkdir(exist_ok=True, parents=True)

    img_ids = sorted(unique_preds.keys())
    all_unique_preds = np.vstack([unique_preds[iid] for iid in img_ids])
    all_unique_targets = np.vstack([unique_targets[iid] for iid in img_ids])

    meta: dict[str, Any] = {}
    sample_frames: list[pd.DataFrame] = []
    q_grid = np.linspace(0.0, 1.0, n_ref_quantiles)

    # --- Category Loop ---
    for cat_id, cat_name in enumerate(CATEGORIES):
        diffs = np.asarray(pair_data[cat_id]["diffs"], dtype=np.float64)
        y = np.asarray(pair_data[cat_id]["y"], dtype=np.float64)

        # Skip categories with too few pairs for a stable Bradley-Terry fit.
        if len(y) < 20:
            logger.warning("Skipping calibration for '%s': too few pairs (%d).", cat_name, len(y))
            continue

        alpha = _fit_bt_alpha(diffs, y)
        oof_metrics = _pairwise_calibration_metrics(diffs, y)

        raw_unique = all_unique_preds[:, cat_id]
        ts_unique = all_unique_targets[:, cat_id]
        ref_quantiles = np.quantile(raw_unique, q_grid)
        calib_unique = apply_bt_expected_win_rate(raw_unique, alpha, ref_quantiles)

        ts_mask = np.isfinite(ts_unique)
        rho_ts = 0.0
        if ts_mask.sum() > 5:
            rho_val, _ = spearmanr(calib_unique[ts_mask], ts_unique[ts_mask])
            rho_ts = 0.0 if np.isnan(rho_val) else float(rho_val)

        p05, p25, p50, p75, p95 = [float(v) for v in np.percentile(calib_unique, [5, 25, 50, 75, 95])]

        meta[cat_name] = {
            "type": "bradley_terry",
            "alpha": alpha,
            "ref_quantiles": [float(v) for v in ref_quantiles],
            "n_val_pairs": int(len(y)),
            "n_unique_ref_images": int(len(raw_unique)),
            "spearman_vs_trueskill": rho_ts,
            "calibrated_percentiles": {"p05": p05, "p25": p25, "p50": p50, "p75": p75, "p95": p95},
            **oof_metrics,
        }

        sample_frames.append(
            pd.DataFrame(
                {
                    "image_id": img_ids,
                    "category": cat_name,
                    "raw_score": raw_unique,
                    "calibrated_score": calib_unique,
                    "trueskill_mu": ts_unique,
                }
            )
        )

        logger.info(
            "[Calib] %-16s | alpha=%.4f | ECE: %.4f -> %.4f | p05=%.1f p50=%.1f p95=%.1f",
            cat_name,
            alpha,
            oof_metrics["ece_before"],
            oof_metrics["ece_after_oof"],
            p05,
            p50,
            p95,
        )

    # --- Metadata Persistence ---
    with open(calib_dir / "calibrators_meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=4)

    if sample_frames:
        pd.concat(sample_frames, ignore_index=True).to_csv(calib_dir / "calibration_samples.csv", index=False)

    logger.info("Calibration finished; wrote metadata to %s", calib_dir)
