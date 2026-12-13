"""Statistical drift detection (PSI, KS, Wasserstein, JS divergence) and drift classification."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon
from scipy.stats import ks_2samp, wasserstein_distance

NUMERIC_DRIFT_FEATURES: tuple[str, ...] = (
    "amount",
    "acct_txn_count_7d",
    "calc_is_new_beneficiary",
    "amount_to_acct_mean_ratio",
    "fraud_probability",
)

CATEGORICAL_DRIFT_FEATURES: tuple[str, ...] = (
    "persona",
    "remittance_category",
    "country_type",
)


def compute_psi(
    expected: np.ndarray,
    actual: np.ndarray,
    n_bins: int = 10,
) -> float:
    """Compute Population Stability Index (PSI) between reference and current arrays."""
    exp = np.asarray(expected, dtype=np.float64)
    act = np.asarray(actual, dtype=np.float64)
    exp = exp[~np.isnan(exp)]
    act = act[~np.isnan(act)]
    if len(exp) == 0 or len(act) == 0:
        return 0.0

    quantiles = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(exp, quantiles))
    if len(edges) < 2:
        return 0.0
    edges[0] = -np.inf
    edges[-1] = np.inf

    exp_counts, _ = np.histogram(exp, bins=edges)
    act_counts, _ = np.histogram(act, bins=edges)

    eps = 1e-4
    exp_pct = np.clip(exp_counts / max(len(exp), 1), eps, None)
    act_pct = np.clip(act_counts / max(len(act), 1), eps, None)
    exp_pct /= exp_pct.sum()
    act_pct /= act_pct.sum()

    psi = float(np.sum((act_pct - exp_pct) * np.log(act_pct / exp_pct)))
    return round(psi, 6)


def compute_js_divergence(expected_cat: pd.Series, actual_cat: pd.Series) -> float:
    """Compute Jensen-Shannon divergence (base-2 bounded in [0, 1]) for categorical features."""
    exp_vc = expected_cat.astype(str).value_counts(normalize=True)
    act_vc = actual_cat.astype(str).value_counts(normalize=True)
    categories = sorted(set(exp_vc.index) | set(act_vc.index))
    if not categories:
        return 0.0

    eps = 1e-6
    p = np.array([float(exp_vc.get(c, 0.0)) + eps for c in categories], dtype=np.float64)
    q = np.array([float(act_vc.get(c, 0.0)) + eps for c in categories], dtype=np.float64)
    p /= p.sum()
    q /= q.sum()
    js = float(jensenshannon(p, q, base=2.0) ** 2)
    return round(js, 6)


def analyze_window_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    psi_warning: float = 0.10,
    psi_critical: float = 0.25,
    ks_pvalue_threshold: float = 0.01,
    js_warning: float = 0.10,
    performance_degraded: bool = False,
) -> dict[str, Any]:
    """Compute feature, score, and label drift and classify drift type accurately.

    Explicitly avoids diagnosing concept drift solely from input feature drift.
    """
    feature_reports: list[dict[str, Any]] = []
    any_data_drift = False
    critical_data_drift = False

    for col in NUMERIC_DRIFT_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        exp = reference_df[col].dropna().to_numpy(dtype=np.float64)
        act = current_df[col].dropna().to_numpy(dtype=np.float64)
        if len(exp) == 0 or len(act) == 0:
            continue

        psi = compute_psi(exp, act)
        ks_res = ks_2samp(exp, act)
        w_dist = float(wasserstein_distance(exp, act))

        if psi >= psi_critical:
            sev = "critical"
            any_data_drift = True
            critical_data_drift = True
        elif psi >= psi_warning or (float(ks_res.pvalue) < ks_pvalue_threshold and psi >= 0.05):
            sev = "warning"
            any_data_drift = True
        else:
            sev = "normal"

        feature_reports.append(
            {
                "feature_name": col,
                "kind": "numeric",
                "drift_category": "prediction_score_drift" if col == "fraud_probability" else "data_drift",
                "psi": psi,
                "ks_statistic": round(float(ks_res.statistic), 6),
                "ks_pvalue": round(float(ks_res.pvalue), 6),
                "wasserstein_distance": round(w_dist, 6),
                "js_divergence": None,
                "severity": sev,
            }
        )

    for col in CATEGORICAL_DRIFT_FEATURES:
        if col not in reference_df.columns or col not in current_df.columns:
            continue
        js = compute_js_divergence(reference_df[col], current_df[col])
        sev = "warning" if js >= js_warning else "normal"
        if sev != "normal":
            any_data_drift = True
        feature_reports.append(
            {
                "feature_name": col,
                "kind": "categorical",
                "drift_category": "data_drift",
                "psi": None,
                "ks_statistic": None,
                "ks_pvalue": None,
                "wasserstein_distance": None,
                "js_divergence": js,
                "severity": sev,
            }
        )

    # Label distribution drift on mature labels ONLY
    label_drift_info: dict[str, Any] = {"evaluated": False}
    label_drift_detected = False
    if (
        "is_fraud" in reference_df.columns
        and "label_maturity_status" in current_df.columns
        and (current_df["label_maturity_status"] == "mature").sum() >= 100
    ):
        ref_rate = float(reference_df["is_fraud"].mean())
        mature_cur = current_df[current_df["label_maturity_status"] == "mature"]
        cur_rate = float(mature_cur["confirmed_label"].mean())
        abs_diff = abs(cur_rate - ref_rate)
        rel_change = abs_diff / max(ref_rate, 1e-4)
        label_drift_detected = rel_change >= 0.50 and abs_diff >= 0.002

        subtype_js = None
        if "fraud_type" in reference_df.columns and "confirmed_fraud_type" in mature_cur.columns:
            ref_f = reference_df.loc[reference_df["is_fraud"] == 1, "fraud_type"]
            cur_f = mature_cur.loc[mature_cur["confirmed_label"] == 1, "confirmed_fraud_type"]
            if len(ref_f) >= 5 and len(cur_f) >= 5:
                subtype_js = compute_js_divergence(ref_f, cur_f)
                if subtype_js >= js_warning:
                    label_drift_detected = True

        label_drift_info = {
            "evaluated": True,
            "reference_fraud_rate": round(ref_rate, 6),
            "current_mature_fraud_rate": round(cur_rate, 6),
            "subtype_js_divergence": subtype_js,
            "label_distribution_drift_detected": label_drift_detected,
        }

    # Distinguish concept drift / confirmed performance degradation from covariate drift alone
    if performance_degraded and any_data_drift:
        overall_diagnosis = "confirmed_performance_degradation_with_possible_concept_drift"
    elif performance_degraded:
        overall_diagnosis = "confirmed_performance_degradation"
    elif label_drift_detected:
        overall_diagnosis = "label_distribution_drift"
    elif critical_data_drift or any_data_drift:
        overall_diagnosis = "data_drift_only_no_confirmed_degradation"
    else:
        overall_diagnosis = "stable"

    return {
        "overall_diagnosis": overall_diagnosis,
        "data_drift_detected": any_data_drift,
        "critical_data_drift": critical_data_drift,
        "label_distribution_drift_detected": label_drift_detected,
        "label_drift_details": label_drift_info,
        "feature_reports": feature_reports,
    }
