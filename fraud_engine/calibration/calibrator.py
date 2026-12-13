"""Probability calibration and Expected Calibration Error (ECE) diagnostics."""

from __future__ import annotations

import logging
from typing import Any, Literal

import numpy as np
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)

CalibrationMethod = Literal["isotonic", "sigmoid"]


def compute_ece(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Expected Calibration Error across equal-width probability bins."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_arr)
    if n == 0:
        return 0.0

    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p_arr >= lo) & (p_arr <= hi)
        else:
            mask = (p_arr >= lo) & (p_arr < hi)
        if np.any(mask):
            bin_acc = float(np.mean(y_arr[mask]))
            bin_conf = float(np.mean(p_arr[mask]))
            ece += (float(np.sum(mask)) / n) * abs(bin_acc - bin_conf)
    return float(ece)


def compute_reliability_bins(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    n_bins: int = 10,
) -> list[dict[str, Any]]:
    """Compute per-bin reliability diagram data (mean predicted prob vs observed fraud rate)."""
    y_arr = np.asarray(y_true, dtype=float)
    p_arr = np.clip(np.asarray(y_prob, dtype=float), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    rows: list[dict[str, Any]] = []
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        mask = (p_arr >= lo) & (p_arr <= hi) if i == n_bins - 1 else (p_arr >= lo) & (p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt > 0:
            rows.append(
                {
                    "bin_lower": round(lo, 4),
                    "bin_upper": round(hi, 4),
                    "count": cnt,
                    "mean_predicted_prob": round(float(np.mean(p_arr[mask])), 6),
                    "observed_fraud_rate": round(float(np.mean(y_arr[mask])), 6),
                }
            )
    return rows


class ProbabilityCalibrator:
    """Post-hoc probability calibrator fitted on held-out validation/calibration predictions."""

    def __init__(self, method: CalibrationMethod = "isotonic") -> None:
        self.method = method
        self._isotonic: IsotonicRegression | None = None
        self._sigmoid: LogisticRegression | None = None
        self.fitted = False

    def fit(self, y_true: np.ndarray, raw_probs: np.ndarray) -> "ProbabilityCalibrator":
        """Fit calibrator on binary labels and raw predicted probabilities."""
        y_arr = np.asarray(y_true, dtype=int)
        p_arr = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)

        if self.method == "isotonic":
            iso = IsotonicRegression(y_min=0.0, y_max=1.0, out_of_bounds="clip")
            iso.fit(p_arr, y_arr)
            self._isotonic = iso
        elif self.method == "sigmoid":
            logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)
            lr = LogisticRegression(C=1.0, max_iter=500)
            lr.fit(logits, y_arr)
            self._sigmoid = lr
        else:
            raise ValueError(f"Unsupported calibration method: {self.method}")

        self.fitted = True
        return self

    def transform(self, raw_probs: np.ndarray) -> np.ndarray:
        """Transform raw ensemble scores into calibrated fraud probabilities."""
        p_arr = np.clip(np.asarray(raw_probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        if not self.fitted:
            return p_arr

        if self.method == "isotonic" and self._isotonic is not None:
            return np.clip(self._isotonic.predict(p_arr), 0.0, 1.0)
        if self.method == "sigmoid" and self._sigmoid is not None:
            logits = np.log(p_arr / (1.0 - p_arr)).reshape(-1, 1)
            return np.clip(self._sigmoid.predict_proba(logits)[:, 1], 0.0, 1.0)
        return p_arr


def fit_and_evaluate_calibrator(
    y_val: np.ndarray,
    raw_val_probs: np.ndarray,
    method: CalibrationMethod = "isotonic",
    n_bins: int = 10,
    random_seed: int = 42,
) -> tuple[ProbabilityCalibrator, dict[str, Any]]:
    """Evaluate calibration via strictly chronological forward-chaining OOF, then fit final calibrator.

    Inputs must be in chronological order. Each forward fold fits strictly on earlier
    validation rows and scores strictly later rows (zero future-information leakage).
    """
    _ = random_seed  # Retained for backwards-compatible signature; chronological split is deterministic
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.clip(np.asarray(raw_val_probs, dtype=np.float64), 0.0, 1.0)
    n = len(y_arr)

    oof_cal = np.full(n, np.nan, dtype=np.float64)
    const_base_probs = np.full(n, np.nan, dtype=np.float64)
    eval_mask = np.zeros(n, dtype=bool)
    protocol = "chronological_forward_chaining"

    if n >= 10 and len(np.unique(y_arr)) == 2 and int((y_arr == 1).sum()) >= 4:
        blocks = np.array_split(np.arange(n), 5)
        for k in range(1, len(blocks)):
            tr_idx = np.concatenate(blocks[:k])
            te_idx = blocks[k]
            if len(te_idx) == 0:
                continue
            y_tr = y_arr[tr_idx]
            if len(np.unique(y_tr)) < 2 or int((y_tr == 1).sum()) < 2:
                continue
            fold_cal = ProbabilityCalibrator(method=method).fit(y_tr, p_arr[tr_idx])
            oof_cal[te_idx] = fold_cal.transform(p_arr[te_idx])
            const_base_probs[te_idx] = float(np.mean(y_tr))
            eval_mask[te_idx] = True

    if eval_mask.any() and len(np.unique(y_arr[eval_mask])) == 2:
        y_eval = y_arr[eval_mask]
        p_raw_eval = p_arr[eval_mask]
        p_cal_eval = oof_cal[eval_mask]
        p_const_eval = const_base_probs[eval_mask]

        brier_before = float(brier_score_loss(y_eval, p_raw_eval))
        ece_before = compute_ece(y_eval, p_raw_eval, n_bins=n_bins)
        brier_after = float(brier_score_loss(y_eval, p_cal_eval))
        ece_after = compute_ece(y_eval, p_cal_eval, n_bins=n_bins)
        const_brier = float(brier_score_loss(y_eval, p_const_eval))
        const_ece = compute_ece(y_eval, p_const_eval, n_bins=n_bins)
        rel_bins = compute_reliability_bins(y_eval, p_cal_eval, n_bins=n_bins)
        evaluated_samples = int(np.sum(eval_mask))
    else:
        protocol = "fallback_insufficient_chronological_positives"
        brier_before = float(brier_score_loss(y_arr, p_arr)) if n > 0 else 0.0
        ece_before = compute_ece(y_arr, p_arr, n_bins=n_bins)
        brier_after = brier_before
        ece_after = ece_before
        prev = float(np.mean(y_arr)) if n > 0 else 0.0
        const_arr = np.full(n, prev, dtype=np.float64)
        const_brier = float(brier_score_loss(y_arr, const_arr)) if n > 0 else 0.0
        const_ece = compute_ece(y_arr, const_arr, n_bins=n_bins)
        rel_bins = compute_reliability_bins(y_arr, p_arr, n_bins=n_bins)
        evaluated_samples = n

    bss_vs_const = (1.0 - (brier_after / const_brier)) if const_brier > 1e-12 else 0.0

    final_calibrator = ProbabilityCalibrator(method=method).fit(y_arr, p_arr)
    report = {
        "method": method,
        "evaluation_protocol": protocol,
        "evaluated_samples": evaluated_samples,
        "brier_before": round(brier_before, 6),
        "brier_after_oof": round(brier_after, 6),
        "ece_before": round(ece_before, 6),
        "ece_after_oof": round(ece_after, 6),
        "constant_prevalence_baseline_brier": round(const_brier, 6),
        "constant_prevalence_baseline_ece": round(const_ece, 6),
        "brier_skill_score_vs_prevalence": round(float(bss_vs_const), 6),
        "improved_brier": brier_after <= brier_before,
        "improved_ece": ece_after <= ece_before,
        "reliability_bins": rel_bins,
    }
    logger.info(
        "Calibration (%s, %s, n=%d): Brier %.5f -> %.5f (const=%.5f) | ECE %.5f -> %.5f",
        method,
        protocol,
        evaluated_samples,
        brier_before,
        brier_after,
        const_brier,
        ece_before,
        ece_after,
    )
    return final_calibrator, report