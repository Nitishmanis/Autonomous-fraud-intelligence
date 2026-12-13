"""End-to-end Phase 1 runner: SynSEPA acquisition, validation, splitting, and baselines."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import yaml

from data_engineering.download import (
    download_synsepa,
    manifest_to_dict,
    resolve_raw_file_paths,
)
from data_engineering.features import (
    FeatureMode,
    build_preprocessor,
    compute_chronological_baseline_features,
    save_feature_artifacts,
    select_feature_columns,
)
from data_engineering.preprocessing import ExecutionProfile, prepare_processed_datasets
from data_engineering.splitting import create_chronological_splits
from data_engineering.validation import generate_quality_and_leakage_report
from fraud_engine.baseline.logistic_regression import (
    save_logistic_baseline,
    train_logistic_regression_baseline,
)
from fraud_engine.tabular.xgboost_model import (
    save_xgboost_baseline,
    train_xgboost_baseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def load_config(config_path: str | Path = "configs/phase1.yaml") -> dict[str, Any]:
    """Load Phase 1 YAML configuration."""
    return yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))


def run_phase1(
    config_path: str | Path = "configs/phase1.yaml",
    profile: ExecutionProfile = "lightweight",
    feature_mode: FeatureMode = "robust_baseline",
    run_shortcut_ablation: bool = False,
    force_download: bool = False,
) -> dict[str, Any]:
    """Execute Phase 1 end-to-end pipeline and persist reports, splits, and models."""
    cfg = load_config(config_path)
    ds_cfg = cfg["dataset"]
    prof_cfg = cfg["profiles"][profile]
    split_cfg = cfg["splitting"]
    model_cfg = cfg["models"]

    artifacts_dir = Path(ds_cfg["artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)

    # 1. Acquire dataset from Hugging Face Hub (with local caching & SHA-256 manifest)
    manifest = download_synsepa(
        raw_dir=ds_cfg["raw_dir"],
        repo_id=ds_cfg["repo_id"],
        force_download=force_download,
    )
    raw_paths = resolve_raw_file_paths(manifest)

    # 2. Preprocess, sort chronologically, apply profile, and save Parquet
    txns_df, accounts_df, processed_paths = prepare_processed_datasets(
        raw_transactions_path=raw_paths["transactions"],
        raw_accounts_path=raw_paths.get("accounts"),
        processed_dir=ds_cfg["processed_dir"],
        profile=profile,
        target_transactions=prof_cfg.get("target_transactions") or 10_000_000,
        random_seed=prof_cfg.get("random_seed", 42),
    )

    # 3. Validation, EDA, and leakage/shortcut audit
    quality_report = generate_quality_and_leakage_report(
        transactions_df=txns_df,
        accounts_df=accounts_df,
        output_dir=artifacts_dir,
        manifest_info=manifest_to_dict(manifest),
    )

    # 4. Chronological baseline feature recomputation (strictly prior-only per account)
    featured_df = compute_chronological_baseline_features(txns_df)

    # 5. Strictly chronological dataset splitting (holdout_test reserved & untouched for selection)
    splits = create_chronological_splits(
        featured_df,
        train_end=split_cfg["train_end"],
        val_end=split_cfg["val_end"],
        monitor_end=split_cfg["monitor_end"],
        min_fraud_per_split=split_cfg["min_fraud_per_split"],
    )

    splits_dir = Path(ds_cfg["processed_dir"]) / f"splits_{profile}"
    splits_dir.mkdir(parents=True, exist_ok=True)
    splits.train.to_parquet(splits_dir / "train.parquet", index=False)
    splits.validation.to_parquet(splits_dir / "validation.parquet", index=False)
    splits.monitoring.to_parquet(splits_dir / "monitoring.parquet", index=False)
    splits.holdout_test.to_parquet(splits_dir / "holdout_test.parquet", index=False)
    splits.adaptation_train.to_parquet(splits_dir / "adaptation_train.parquet", index=False)
    splits.adaptation_val.to_parquet(splits_dir / "adaptation_val.parquet", index=False)

    # 6. Train & evaluate baseline models on primary feature mode
    num_cols, cat_cols = select_feature_columns(feature_mode)
    feature_cols = num_cols + cat_cols
    target_fpr = model_cfg["threshold_selection"]["target_fpr"]
    seed = model_cfg["random_seed"]

    lr_preprocessor = build_preprocessor(num_cols, cat_cols)
    lr_result = train_logistic_regression_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=lr_preprocessor,
        feature_columns=feature_cols,
        c_reg=model_cfg["logistic_regression"]["C"],
        max_iter=model_cfg["logistic_regression"]["max_iter"],
        target_fpr=target_fpr,
        random_seed=seed,
    )
    save_logistic_baseline(lr_result, output_dir=artifacts_dir)

    xgb_preprocessor = build_preprocessor(num_cols, cat_cols)
    xgb_result = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=xgb_preprocessor,
        feature_columns=feature_cols,
        xgb_params=model_cfg["xgboost"],
        target_fpr=target_fpr,
        random_seed=seed,
    )
    save_xgboost_baseline(xgb_result, output_dir=artifacts_dir)
    save_feature_artifacts(
        preprocessor=xgb_result.preprocessor,
        numeric_columns=num_cols,
        categorical_columns=cat_cols,
        mode=feature_mode,
        output_dir=ds_cfg["features_dir"],
    )

    ablation_results: dict[str, Any] = {}
    if run_shortcut_ablation:
        for alt_mode in ("with_supplied_engineered", "with_geo_features"):
            alt_num, alt_cat = select_feature_columns(alt_mode)
            alt_cols = alt_num + alt_cat
            alt_xgb = train_xgboost_baseline(
                train_df=splits.train,
                val_df=splits.validation,
                monitor_df=splits.monitoring,
                preprocessor=build_preprocessor(alt_num, alt_cat),
                feature_columns=alt_cols,
                xgb_params=model_cfg["xgboost"],
                target_fpr=target_fpr,
                random_seed=seed,
            )
            ablation_results[alt_mode] = {
                "validation_metrics": alt_xgb.validation_metrics,
                "monitoring_metrics": alt_xgb.monitoring_metrics,
            }

    results_payload: dict[str, Any] = {
        "profile": profile,
        "is_subset_evaluation": profile == "lightweight",
        "feature_mode": feature_mode,
        "feature_columns": feature_cols,
        "processed_paths": {k: str(v) for k, v in processed_paths.items()},
        "splits_summary": splits.metadata,
        "schema_valid": quality_report["transaction_schema_validation"]["schema_valid"],
        "models": {
            "logistic_regression": {
                "train_seconds": lr_result.train_seconds,
                "threshold": lr_result.threshold,
                "validation_metrics": lr_result.validation_metrics,
                "monitoring_metrics": lr_result.monitoring_metrics,
                "validation_segments": lr_result.validation_segments,
                "top_coefficients": lr_result.top_coefficients,
            },
            "xgboost_phase1": {
                "train_seconds": xgb_result.train_seconds,
                "scale_pos_weight": xgb_result.scale_pos_weight,
                "threshold": xgb_result.threshold,
                "validation_metrics": xgb_result.validation_metrics,
                "monitoring_metrics": xgb_result.monitoring_metrics,
                "validation_segments": xgb_result.validation_segments,
                "feature_importance": xgb_result.feature_importance,
            },
        },
        "shortcut_ablation": ablation_results,
    }

    out_json = artifacts_dir / "phase1_baseline_results.json"
    out_json.write_text(json.dumps(results_payload, indent=2), encoding="utf-8")
    logger.info("Phase 1 complete. Results written to %s", out_json)
    return results_payload


def main() -> None:
    """CLI entrypoint for Phase 1 execution."""
    parser = argparse.ArgumentParser(description="Run Phase 1: SynSEPA Data & Baselines")
    parser.add_argument("--config", default="configs/phase1.yaml", help="Path to YAML config")
    parser.add_argument(
        "--profile",
        choices=["lightweight", "full"],
        default="lightweight",
        help="Execution profile (lightweight account subset or full SynSEPA dataset)",
    )
    parser.add_argument(
        "--feature-mode",
        choices=["robust_baseline", "with_supplied_engineered", "with_geo_features"],
        default="robust_baseline",
        help="Feature group selection for leakage/shortcut control",
    )
    parser.add_argument(
        "--run-ablation",
        action="store_true",
        help="Also run shortcut-sensitivity XGBoost comparisons",
    )
    parser.add_argument(
        "--force-download",
        action="store_true",
        help="Force re-download from Hugging Face Hub",
    )
    args = parser.parse_args()

    run_phase1(
        config_path=args.config,
        profile=args.profile,
        feature_mode=args.feature_mode,
        run_shortcut_ablation=args.run_ablation,
        force_download=args.force_download,
    )


if __name__ == "__main__":
    main()
