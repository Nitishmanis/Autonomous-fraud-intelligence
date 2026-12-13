"""Leakage-safe baseline feature engineering and preprocessing pipeline (Phase 1)."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logger = logging.getLogger(__name__)

FeatureMode = Literal[
    "robust_baseline",
    "with_supplied_engineered",
    "with_geo_features",
]

FEATURE_PIPELINE_VERSION = "v1.0_phase1_baseline"


@dataclass(frozen=True)
class FeatureSpec:
    """Registry metadata for a single model input feature."""

    name: str
    dtype: str
    category: str
    calculation_method: str
    available_at_prediction_time: bool
    shortcut_risk: str


FEATURE_REGISTRY: dict[str, FeatureSpec] = {
    "amount": FeatureSpec(
        name="amount",
        dtype="numeric",
        category="transaction",
        calculation_method="Raw initiated transfer amount in EUR.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "log_amount": FeatureSpec(
        name="log_amount",
        dtype="numeric",
        category="transaction",
        calculation_method="log1p(clip(amount, 0, inf)) computed at initiation.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "calc_hour_of_day": FeatureSpec(
        name="calc_hour_of_day",
        dtype="numeric",
        category="transaction",
        calculation_method="Hour extracted directly from transaction timestamp (0-23).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "hour_sin": FeatureSpec(
        name="hour_sin",
        dtype="numeric",
        category="transaction",
        calculation_method="sin(2 * pi * calc_hour_of_day / 24).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "hour_cos": FeatureSpec(
        name="hour_cos",
        dtype="numeric",
        category="transaction",
        calculation_method="cos(2 * pi * calc_hour_of_day / 24).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "calc_day_of_week": FeatureSpec(
        name="calc_day_of_week",
        dtype="numeric",
        category="transaction",
        calculation_method="Day of week extracted directly from timestamp (0=Mon..6=Sun).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "calc_is_weekend": FeatureSpec(
        name="calc_is_weekend",
        dtype="numeric",
        category="transaction",
        calculation_method="1 if calc_day_of_week >= 5 else 0.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "calc_time_since_last_txn": FeatureSpec(
        name="calc_time_since_last_txn",
        dtype="numeric",
        category="historical_chronological",
        calculation_method="Seconds elapsed since the account's strictly previous transaction.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "missing_prior_txn_flag": FeatureSpec(
        name="missing_prior_txn_flag",
        dtype="numeric",
        category="cold_start",
        calculation_method="1 if account has no prior observed transaction before current timestamp.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "calc_is_new_beneficiary": FeatureSpec(
        name="calc_is_new_beneficiary",
        dtype="numeric",
        category="historical_chronological",
        calculation_method="1 if (account_id, beneficiary_iban) has zero strictly prior transfers.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "persona": FeatureSpec(
        name="persona",
        dtype="categorical",
        category="account_segment",
        calculation_method="Originating account persona category.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "remittance_category": FeatureSpec(
        name="remittance_category",
        dtype="categorical",
        category="transaction",
        calculation_method="Payment purpose category (subject to shortcut auditing).",
        available_at_prediction_time=True,
        shortcut_risk="medium",
    ),
    "country_type": FeatureSpec(
        name="country_type",
        dtype="categorical",
        category="geography_shortcut_audit",
        calculation_method="Destination border category (excluded in robust_baseline).",
        available_at_prediction_time=True,
        shortcut_risk="high",
    ),
    "beneficiary_country": FeatureSpec(
        name="beneficiary_country",
        dtype="categorical",
        category="geography_shortcut_audit",
        calculation_method="Beneficiary country code (excluded in robust_baseline).",
        available_at_prediction_time=True,
        shortcut_risk="high",
    ),
    "time_since_last_txn": FeatureSpec(
        name="time_since_last_txn",
        dtype="numeric",
        category="supplied_engineered",
        calculation_method="Dataset-supplied time_since_last_txn (for ablation comparison only).",
        available_at_prediction_time=True,
        shortcut_risk="medium",
    ),
    "is_new_beneficiary": FeatureSpec(
        name="is_new_beneficiary",
        dtype="numeric",
        category="supplied_engineered",
        calculation_method="Dataset-supplied is_new_beneficiary (for ablation comparison only).",
        available_at_prediction_time=True,
        shortcut_risk="medium",
    ),
}

ROBUST_NUMERIC_FEATURES: tuple[str, ...] = (
    "amount",
    "log_amount",
    "calc_hour_of_day",
    "hour_sin",
    "hour_cos",
    "calc_day_of_week",
    "calc_is_weekend",
    "calc_time_since_last_txn",
    "missing_prior_txn_flag",
    "calc_is_new_beneficiary",
)

ROBUST_CATEGORICAL_FEATURES: tuple[str, ...] = (
    "persona",
    "remittance_category",
)


def compute_chronological_baseline_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly chronological baseline features without future data leakage.

    Must be called on the chronologically sorted transaction table *before* splitting
    into train/validation/monitoring/test so each transaction's prior history reflects
    only strictly earlier transfers, with zero access to future transactions or labels.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="raise")
    work = work.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )

    work["log_amount"] = np.log1p(np.clip(work["amount"].to_numpy(dtype=np.float64), 0.0, None))
    work["calc_hour_of_day"] = work["timestamp"].dt.hour.astype("int16")
    work["hour_sin"] = np.sin(2.0 * np.pi * work["calc_hour_of_day"] / 24.0)
    work["hour_cos"] = np.cos(2.0 * np.pi * work["calc_hour_of_day"] / 24.0)
    work["calc_day_of_week"] = work["timestamp"].dt.dayofweek.astype("int16")
    work["calc_is_weekend"] = (work["calc_day_of_week"] >= 5).astype("int8")

    # Strictly prior transaction time delta per account (cold-start indicator when NaN)
    delta_seconds = (
        work.groupby("account_id", observed=True)["timestamp"].diff().dt.total_seconds()
    )
    work["missing_prior_txn_flag"] = delta_seconds.isna().astype("int8")
    work["calc_time_since_last_txn"] = delta_seconds

    # Strictly prior (account_id, beneficiary_iban) relationship count
    prior_pair_count = work.groupby(["account_id", "beneficiary_iban"], observed=True).cumcount()
    work["calc_is_new_beneficiary"] = (prior_pair_count == 0).astype("int8")

    return work


def select_feature_columns(mode: FeatureMode = "robust_baseline") -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) allowed for the specified feature mode."""
    num_cols = list(ROBUST_NUMERIC_FEATURES)
    cat_cols = list(ROBUST_CATEGORICAL_FEATURES)

    if mode == "with_supplied_engineered":
        num_cols.extend(["time_since_last_txn", "is_new_beneficiary"])
    elif mode == "with_geo_features":
        cat_cols.extend(["country_type", "beneficiary_country"])
    elif mode != "robust_baseline":
        raise ValueError(f"Unsupported feature mode: {mode}")

    return num_cols, cat_cols


def build_preprocessor(
    numeric_columns: list[str],
    categorical_columns: list[str],
) -> ColumnTransformer:
    """Create a scikit-learn ColumnTransformer with median imputation, scaling, and OHE."""
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="constant", fill_value="unknown")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=True),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_columns),
            ("cat", categorical_pipeline, categorical_columns),
        ],
        remainder="drop",
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Extract output feature names from a fitted ColumnTransformer."""
    return [str(name) for name in preprocessor.get_feature_names_out()]


def save_feature_artifacts(
    preprocessor: ColumnTransformer,
    numeric_columns: list[str],
    categorical_columns: list[str],
    mode: FeatureMode,
    output_dir: str | Path = "data/features",
) -> Path:
    """Persist fitted preprocessing pipeline and feature registry manifest."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    pipeline_path = out_dir / f"preprocessor_{mode}.joblib"
    joblib.dump(preprocessor, pipeline_path)

    registry_payload: dict[str, Any] = {
        "feature_pipeline_version": FEATURE_PIPELINE_VERSION,
        "mode": mode,
        "numeric_columns": numeric_columns,
        "categorical_columns": categorical_columns,
        "registered_specs": {
            col: asdict(FEATURE_REGISTRY[col])
            for col in numeric_columns + categorical_columns
            if col in FEATURE_REGISTRY
        },
    }
    manifest_path = out_dir / f"feature_registry_{mode}.json"
    manifest_path.write_text(json.dumps(registry_payload, indent=2), encoding="utf-8")
    logger.info("Saved feature preprocessor and registry to %s", out_dir)
    return pipeline_path
