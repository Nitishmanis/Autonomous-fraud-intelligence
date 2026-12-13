"""End-to-end Phase 2 runner: Behavioural Features, Isolation Forest, XGBoost, and SHAP."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
import yaml

from data_engineering.behavioural_features import (
    BEHAVIOURAL_PIPELINE_VERSION,
    compute_behavioural_features,
    get_behavioural_registry_payload,
    get_phase2_feature_columns,
)
from data_engineering.features import build_preprocessor, save_feature_artifacts
from data_engineering.preprocessing import ExecutionProfile
from data_engineering.splitting import create_chronological_splits
from fraud_engine.anomaly.isolation_forest import (
    save_isolation_forest,
    train_isolation_forest,
)
from fraud_engine.tabular.explainability import compute_shap_summary_and_explanations
from fraud_engine.tabular.xgboost_model import (
    save_xgboost_baseline,
    train_xgboost_baseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_configs(
    phase1_cfg_path: str | Path = "configs/phase1.yaml",
    phase23_cfg_path: str | Path = "configs/phase2_3.yaml",
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Load Phase 1 and Phase 2/3 YAML configurations."""
    c1 = yaml.safe_load(Path(phase1_cfg_path).read_text(encoding="utf-8"))
    c23 = yaml.safe_load(Path(phase23_cfg_path).read_text(encoding="utf-8"))
    return c1, c23


def run_phase2(
    profile: ExecutionProfile = "lightweight",
    phase1_cfg_path: str | Path = "configs/phase1.yaml",
    phase23_cfg_path: str | Path = "configs/phase2_3.yaml",
) -> dict[str, Any]:
    """Execute Phase 2 behavioural profiling, Isolation Forest, XGBoost, and SHAP."""
    c1, c23 = load_configs(phase1_cfg_path, phase23_cfg_path)
    split_cfg = c1["splitting"]
    beh_cfg = c23["behavioural_features"]
    if_cfg = c23["isolation_forest"]
    xgb_cfg = c23["xgboost"]
    shap_cfg = c23["shap"]
    target_fpr = float(c23["threshold_selection"]["target_fpr"])
    seed = int(xgb_cfg.get("random_seed", 42))

    processed_path = Path(c23["paths"]["processed_dir"]) / f"transactions_{profile}.parquet"
    if not processed_path.exists():
        raise FileNotFoundError(
            f"Processed dataset not found at {processed_path}. Run Phase 1 first."
        )

    artifacts_dir = Path(c23["paths"]["phase2_artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    features_dir = Path(c23["paths"]["features_dir"]) / f"behavioural_{profile}"
    features_dir.mkdir(parents=True, exist_ok=True)

    logger.info("Loading processed transactions from %s", processed_path)
    txns_df = pd.read_parquet(processed_path)

    # 1. Strictly prior-only behavioural features
    featured_df = compute_behavioural_features(
        txns_df,
        low_history_min_txns=beh_cfg["low_history_min_txns"],
        cold_start_default_ratio=beh_cfg["cold_start_default_ratio"],
    )

    # 2. Chronological splitting (holdout_test reserved and untouched)
    splits = create_chronological_splits(
        featured_df,
        train_end=split_cfg["train_end"],
        val_end=split_cfg["val_end"],
        monitor_end=split_cfg["monitor_end"],
        min_fraud_per_split=split_cfg["min_fraud_per_split"],
    )

    # 3. Train Isolation Forest on normal-only training data & score all splits
    if_bundle = train_isolation_forest(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        reference_population=if_cfg["reference_population"],
        n_estimators=if_cfg["n_estimators"],
        max_samples=if_cfg["max_samples"],
        contamination=if_cfg["contamination"],
        max_features=if_cfg["max_features"],
        target_fpr=target_fpr,
        random_seed=if_cfg["random_seed"],
    )
    save_isolation_forest(if_bundle, output_dir=artifacts_dir)

    for part in (
        splits.train,
        splits.validation,
        splits.monitoring,
        splits.holdout_test,
        splits.adaptation_train,
        splits.adaptation_val,
    ):
        part["anomaly_score"] = if_bundle.score_normalized(part)

    # Persist behavioural + anomaly feature splits for Phase 3 & downstream phases
    splits.train.to_parquet(features_dir / "train.parquet", index=False)
    splits.validation.to_parquet(features_dir / "validation.parquet", index=False)
    splits.monitoring.to_parquet(features_dir / "monitoring.parquet", index=False)
    splits.holdout_test.to_parquet(features_dir / "holdout_test.parquet", index=False)
    (features_dir / "behavioural_registry.json").write_text(
        json.dumps(
            {
                "pipeline_version": BEHAVIOURAL_PIPELINE_VERSION,
                "features": get_behavioural_registry_payload(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    # 4. Train XGBoost on behavioural features WITHOUT anomaly_score
    num_cols, cat_cols = get_phase2_feature_columns(
        include_historical_crossborder_ratio=beh_cfg["include_historical_crossborder_ratio"]
    )
    beh_feature_cols = num_cols + cat_cols
    xgb_beh = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols, cat_cols),
        feature_columns=beh_feature_cols,
        xgb_params=xgb_cfg,
        target_fpr=target_fpr,
        random_seed=seed,
    )

    # 5. Train XGBoost WITH anomaly_score to measure anomaly contribution
    num_cols_plus = num_cols + ["anomaly_score"]
    beh_plus_cols = num_cols_plus + cat_cols
    xgb_beh_anom = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols_plus, cat_cols),
        feature_columns=beh_plus_cols,
        xgb_params=xgb_cfg,
        target_fpr=target_fpr,
        random_seed=seed,
    )
    # Persist Phase 2 XGBoost artifacts
    bundle_path = save_xgboost_baseline(xgb_beh_anom, output_dir=artifacts_dir)
    bundle_path.replace(artifacts_dir / "xgboost_phase2_behavioural_anomaly.joblib")
    save_feature_artifacts(
        preprocessor=xgb_beh_anom.preprocessor,
        numeric_columns=num_cols_plus,
        categorical_columns=cat_cols,
        mode="robust_baseline",
        output_dir=features_dir,
    )

    # 6. SHAP explanations on validation set
    X_val = xgb_beh_anom.preprocessor.transform(splits.validation[beh_plus_cols])
    val_probs = xgb_beh_anom.model.predict_proba(X_val)[:, 1]
    shap_report = compute_shap_summary_and_explanations(
        model=xgb_beh_anom.model,
        preprocessor=xgb_beh_anom.preprocessor,
        df=splits.validation,
        feature_columns=beh_plus_cols,
        y_prob=val_probs,
        sample_size=shap_cfg["explain_sample_size"],
        top_k_reasons=shap_cfg["top_k_reasons"],
        random_seed=seed,
    )
    (artifacts_dir / "shap_explanations.json").write_text(
        json.dumps(shap_report, indent=2), encoding="utf-8"
    )

    results = {
        "profile": profile,
        "pipeline_version": BEHAVIOURAL_PIPELINE_VERSION,
        "feature_count_behavioural": len(beh_feature_cols),
        "feature_count_with_anomaly": len(beh_plus_cols),
        "isolation_forest": {
            "reference_population": if_bundle.reference_population,
            "train_seconds": if_bundle.train_seconds,
            "threshold": if_bundle.threshold,
            "validation_metrics": if_bundle.validation_metrics,
            "monitoring_metrics": if_bundle.monitoring_metrics,
        },
        "xgboost_behavioural_only": {
            "train_seconds": xgb_beh.train_seconds,
            "threshold": xgb_beh.threshold,
            "validation_metrics": xgb_beh.validation_metrics,
            "monitoring_metrics": xgb_beh.monitoring_metrics,
            "validation_segments": xgb_beh.validation_segments,
            "top_feature_importance": xgb_beh.feature_importance[:15],
        },
        "xgboost_behavioural_plus_anomaly": {
            "train_seconds": xgb_beh_anom.train_seconds,
            "threshold": xgb_beh_anom.threshold,
            "validation_metrics": xgb_beh_anom.validation_metrics,
            "monitoring_metrics": xgb_beh_anom.monitoring_metrics,
            "validation_segments": xgb_beh_anom.validation_segments,
            "top_feature_importance": xgb_beh_anom.feature_importance[:15],
        },
        "shap_top_10_features": shap_report["global_shap_importance"][:10],
    }
    out_json = artifacts_dir / "phase2_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Phase 2 complete. Results written to %s", out_json)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 2: Behavioural Features, IForest & SHAP")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    args = parser.parse_args()
    run_phase2(profile=args.profile)


if __name__ == "__main__":
    main()
