"""Feature importance and SHAP-based transaction risk explainability."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pandas as pd
import shap
from scipy import sparse
from sklearn.compose import ColumnTransformer
from xgboost import XGBClassifier

logger = logging.getLogger(__name__)

# Human-readable banking templates for common risk drivers (model associations, not causal proof)
FEATURE_REASON_MAP: dict[str, str] = {
    "amount_to_acct_mean_ratio": "Unusual payment amount relative to historical account mean",
    "amount_to_acct_median_ratio": "Unusual payment amount relative to historical account median",
    "acct_amount_zscore": "Transaction amount deviates substantially from account history",
    "calc_is_new_beneficiary": "First observed payment to this beneficiary IBAN",
    "missing_bene_history_flag": "No prior payment history with this beneficiary",
    "bene_prev_payments_from_acct": "Limited prior payment history with this beneficiary",
    "bene_hist_distinct_senders": "Beneficiary linked to multiple originating accounts",
    "acct_txn_count_1h": "Elevated 1-hour transaction velocity",
    "acct_txn_count_24h": "Elevated 24-hour transaction velocity",
    "acct_txn_count_7d": "Elevated 7-day transaction activity",
    "acct_freq_change_7d_vs_30d": "Recent shift in account payment frequency",
    "acct_volume_change_7d_vs_30d": "Recent shift in account payment volume",
    "acct_interval_ratio": "Unusual timing interval since previous transfer",
    "acct_new_bene_ratio_hist": "High historical share of transfers to new beneficiaries",
    "acct_distinct_beneficiaries_30d": "Multiple distinct beneficiaries paid in last 30 days",
    "anomaly_score": "Atypical transaction relative to account behavioural baseline",
    "graph_sender_out_degree": "High number of distinct historical beneficiaries for sender",
    "graph_beneficiary_in_degree": "Beneficiary connected to multiple historical senders",
    "graph_sender_shared_bene_count": "Sender connected to shared beneficiary accounts",
    "graph_component_size": "Large historical transfer connected component",
    "amount": "Elevated transfer amount in EUR",
    "log_amount": "Elevated transfer amount scale",
}


def _strip_transformer_prefix(feature_name: str) -> str:
    """Convert ColumnTransformer feature names like 'num__amount' -> 'amount'."""
    if "__" in feature_name:
        return feature_name.split("__", 1)[1]
    return feature_name


def _to_dense_array(X: Any) -> np.ndarray:
    """Convert sparse matrices to dense float64 arrays for SHAP TreeExplainer."""
    if sparse.issparse(X):
        return X.toarray().astype(np.float64)
    return np.asarray(X, dtype=np.float64)


def _normalize_shap_array(shap_values: Any) -> np.ndarray:
    """Handle SHAP output variations across shap versions (2D array, list, or 3D array)."""
    if isinstance(shap_values, list):
        arr = np.asarray(shap_values[-1], dtype=np.float64)
    else:
        arr = np.asarray(shap_values, dtype=np.float64)
    if arr.ndim == 3:
        arr = arr[:, :, -1]
    return arr


def format_risk_explanation(feature_name: str, shap_value: float) -> str:
    """Translate a feature and its SHAP direction into a concise banking risk statement."""
    base = _strip_transformer_prefix(feature_name)
    label = FEATURE_REASON_MAP.get(base)
    if label is None:
        if base.startswith("remittance_category_"):
            cat = base.removeprefix("remittance_category_")
            label = f"Payment purpose category '{cat}'"
        elif base.startswith("persona_"):
            persona = base.removeprefix("persona_")
            label = f"Account persona '{persona}'"
        else:
            label = f"Feature '{base}'"

    direction = "increases risk" if shap_value > 0 else "reduces risk"
    return f"{label} ({direction}, SHAP={shap_value:+.3f})"


def compute_shap_summary_and_explanations(
    model: XGBClassifier,
    preprocessor: ColumnTransformer,
    df: pd.DataFrame,
    feature_columns: list[str],
    y_prob: np.ndarray | None = None,
    sample_size: int = 1000,
    top_k_reasons: int = 4,
    top_risk_cases_to_explain: int = 10,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Compute global mean |SHAP| feature importance and top-risk transaction explanations.

    Explanations reflect model feature associations and do not represent causal proof of fraud.
    """
    if df.empty:
        return {"global_shap_importance": [], "sample_explanations": [], "note": "Empty input."}

    rng = np.random.default_rng(random_seed)
    n = len(df)
    if n > sample_size:
        sample_idx = np.sort(rng.choice(n, size=sample_size, replace=False))
    else:
        sample_idx = np.arange(n)

    sample_df = df.iloc[sample_idx].reset_index(drop=True)
    X_sample = _to_dense_array(preprocessor.transform(sample_df[feature_columns]))
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]

    explainer = shap.TreeExplainer(model)
    raw_shap = explainer.shap_values(X_sample)
    shap_matrix = _normalize_shap_array(raw_shap)

    mean_abs_shap = np.mean(np.abs(shap_matrix), axis=0)
    order = np.argsort(mean_abs_shap)[::-1]
    global_importance = [
        {
            "feature": feature_names[int(i)],
            "base_feature": _strip_transformer_prefix(feature_names[int(i)]),
            "mean_abs_shap": round(float(mean_abs_shap[int(i)]), 6),
        }
        for i in order[:25]
    ]

    # Select highest-probability transactions from sample for concrete risk explanations
    if y_prob is not None:
        sample_probs = np.asarray(y_prob, dtype=float)[sample_idx]
    else:
        sample_probs = model.predict_proba(X_sample)[:, 1]

    top_cases_order = np.argsort(sample_probs)[::-1][:top_risk_cases_to_explain]
    sample_explanations: list[dict[str, Any]] = []
    for row_pos in top_cases_order:
        row_shap = shap_matrix[int(row_pos)]
        # Prioritize positive risk drivers first, then largest magnitude drivers
        pos_order = np.argsort(np.abs(row_shap))[::-1]
        reasons = [
            format_risk_explanation(feature_names[int(fi)], float(row_shap[int(fi)]))
            for fi in pos_order[:top_k_reasons]
        ]
        row = sample_df.iloc[int(row_pos)]
        sample_explanations.append(
            {
                "transaction_id": str(row.get("transaction_id", f"ROW_{row_pos}")),
                "account_id": str(row.get("account_id", "")),
                "amount": float(row.get("amount", 0.0)),
                "predicted_probability": round(float(sample_probs[int(row_pos)]), 6),
                "actual_is_fraud": int(row["is_fraud"]) if "is_fraud" in sample_df.columns else None,
                "fraud_type": str(row.get("fraud_type", "unknown")),
                "explanations": reasons,
            }
        )

    return {
        "evaluated_sample_size": int(len(sample_df)),
        "disclaimer": (
            "SHAP explanations quantify model feature associations for decision support, "
            "not causal proof of fraudulent intent."
        ),
        "global_shap_importance": global_importance,
        "top_risk_explanations": sample_explanations,
    }


def explain_single_transaction(
    model: XGBClassifier,
    preprocessor: ColumnTransformer,
    row_df: pd.DataFrame,
    feature_columns: list[str],
    top_k_reasons: int = 4,
) -> list[str]:
    """Generate top-K SHAP risk explanation strings for a single-row DataFrame."""
    X_row = _to_dense_array(preprocessor.transform(row_df[feature_columns]))
    feature_names = [str(f) for f in preprocessor.get_feature_names_out()]
    explainer = shap.TreeExplainer(model)
    shap_row = _normalize_shap_array(explainer.shap_values(X_row))[0]
    order = np.argsort(np.abs(shap_row))[::-1][:top_k_reasons]
    return [format_risk_explanation(feature_names[int(i)], float(shap_row[int(i)])) for i in order]
