"""Cost-sensitive Banking Risk Decision Engine (simulated decision support only)."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Literal

import numpy as np

from evaluation.metrics import select_threshold_for_target_fpr

RiskCategory = Literal[
    "LOW_RISK",
    "ADDITIONAL_VERIFICATION",
    "MANUAL_REVIEW",
    "HIGH_RISK",
]

RECOMMENDED_ACTIONS: dict[str, str] = {
    "LOW_RISK": "Allow simulated transfer with standard monitoring",
    "ADDITIONAL_VERIFICATION": "Prompt customer confirmation and payee verification warning",
    "MANUAL_REVIEW": "Route to financial crime analyst queue and verify beneficiary details",
    "HIGH_RISK": "Hold simulated payment pending urgent customer callback verification",
}


@dataclass
class CostModelConfig:
    """Explicit operational cost assumptions for banking fraud threshold optimization."""

    missed_fraud_cost_multiplier: float = 1.0
    investigation_cost_eur: float = 15.0
    genuine_disruption_cost_eur: float = 25.0
    max_review_capacity_per_10k: int = 120
    target_fpr: float = 0.01


@dataclass
class RiskThresholds:
    """Calibrated probability cutoffs mapping fraud probability to banking risk categories."""

    low_risk_max: float
    additional_verification_max: float
    manual_review_max: float
    operating_alert_threshold: float


def compute_operational_cost(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    amounts: np.ndarray,
    threshold: float,
    cost_cfg: CostModelConfig,
) -> dict[str, Any]:
    """Compute total estimated banking operational cost at a given alert threshold.

    Total estimated operational cost =
        estimated missed fraud cost + investigation cost + genuine payment disruption cost.
    """
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    amt_arr = np.asarray(amounts, dtype=float)
    pred = (p_arr >= threshold).astype(int)

    missed_mask = (y_arr == 1) & (pred == 0)
    fp_mask = (y_arr == 0) & (pred == 1)
    flagged_mask = pred == 1

    missed_fraud_cost = float(amt_arr[missed_mask].sum()) * cost_cfg.missed_fraud_cost_multiplier
    investigation_cost = float(flagged_mask.sum()) * cost_cfg.investigation_cost_eur
    disruption_cost = float(fp_mask.sum()) * cost_cfg.genuine_disruption_cost_eur
    total_cost = missed_fraud_cost + investigation_cost + disruption_cost

    n = max(len(y_arr), 1)
    alerts_per_10k = float((flagged_mask.sum() / n) * 10_000.0)
    fp_rate = float(fp_mask.sum() / max(int((y_arr == 0).sum()), 1))
    recall = float(((y_arr == 1) & (pred == 1)).sum() / max(int((y_arr == 1).sum()), 1))

    return {
        "threshold": round(float(threshold), 6),
        "missed_fraud_cost_eur": round(missed_fraud_cost, 2),
        "investigation_cost_eur": round(investigation_cost, 2),
        "genuine_disruption_cost_eur": round(disruption_cost, 2),
        "total_estimated_operational_cost_eur": round(total_cost, 2),
        "alerts_per_10k": round(alerts_per_10k, 2),
        "false_positive_rate": round(fp_rate, 6),
        "recall": round(recall, 6),
        "cost_assumptions": asdict(cost_cfg),
    }


def optimize_risk_thresholds(
    y_val: np.ndarray,
    cal_probs_val: np.ndarray,
    amounts_val: np.ndarray,
    cost_cfg: CostModelConfig | None = None,
    low_risk_factor: float = 0.35,
    high_risk_factor: float = 2.5,
) -> tuple[RiskThresholds, dict[str, Any]]:
    """Select cost-aware operating thresholds on validation data within review capacity."""
    cfg = cost_cfg or CostModelConfig()
    y_arr = np.asarray(y_val, dtype=int)
    p_arr = np.asarray(cal_probs_val, dtype=float)
    amt_arr = np.asarray(amounts_val, dtype=float)

    fpr_cap_thresh = select_threshold_for_target_fpr(y_arr, p_arr, target_fpr=cfg.target_fpr)
    capacity_quantile = 1.0 - min(0.99, cfg.max_review_capacity_per_10k / 10_000.0)
    cap_thresh = float(np.quantile(p_arr, capacity_quantile)) if len(p_arr) > 0 else 0.5
    min_feasible_thresh = max(fpr_cap_thresh, cap_thresh)

    candidate_thresholds = np.unique(
        np.clip(
            np.concatenate(
                [
                    np.linspace(min_feasible_thresh, 0.98, 25),
                    np.array([fpr_cap_thresh, min_feasible_thresh]),
                ]
            ),
            1e-4,
            0.999,
        )
    )

    best_cost_report: dict[str, Any] | None = None
    for t in candidate_thresholds:
        report = compute_operational_cost(y_arr, p_arr, amt_arr, float(t), cfg)
        if report["alerts_per_10k"] <= cfg.max_review_capacity_per_10k * 1.05:
            if (
                best_cost_report is None
                or report["total_estimated_operational_cost_eur"]
                < best_cost_report["total_estimated_operational_cost_eur"]
            ):
                best_cost_report = report

    if best_cost_report is None:
        best_cost_report = compute_operational_cost(y_arr, p_arr, amt_arr, min_feasible_thresh, cfg)

    op_thresh = float(np.clip(best_cost_report["threshold"], 0.02, 0.90))
    low_max = float(np.clip(op_thresh * low_risk_factor, 0.005, op_thresh * 0.75))
    add_verif_max = op_thresh
    manual_max = float(np.clip(max(op_thresh * high_risk_factor, op_thresh + 0.15), op_thresh + 0.05, 0.95))

    thresholds = RiskThresholds(
        low_risk_max=round(low_max, 6),
        additional_verification_max=round(add_verif_max, 6),
        manual_review_max=round(manual_max, 6),
        operating_alert_threshold=round(op_thresh, 6),
    )
    return thresholds, best_cost_report


class BankingRiskDecisionEngine:
    """Maps calibrated fraud probability to simulated banking verification actions."""

    def __init__(self, thresholds: RiskThresholds, cost_cfg: CostModelConfig | None = None) -> None:
        self.thresholds = thresholds
        self.cost_cfg = cost_cfg or CostModelConfig()

    def classify(self, fraud_probability: float) -> tuple[RiskCategory, str]:
        """Classify a single calibrated fraud probability into risk category & recommended action."""
        p = float(fraud_probability)
        if p < self.thresholds.low_risk_max:
            cat: RiskCategory = "LOW_RISK"
        elif p < self.thresholds.additional_verification_max:
            cat = "ADDITIONAL_VERIFICATION"
        elif p < self.thresholds.manual_review_max:
            cat = "MANUAL_REVIEW"
        else:
            cat = "HIGH_RISK"
        return cat, RECOMMENDED_ACTIONS[cat]
