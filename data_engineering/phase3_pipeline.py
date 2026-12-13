"""End-to-end Phase 3 runner: Graph Feasibility, Historical Graph Features, Visualization & GNN."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd

from data_engineering.behavioural_features import get_phase2_feature_columns
from data_engineering.features import build_preprocessor
from data_engineering.phase2_pipeline import load_configs
from data_engineering.preprocessing import ExecutionProfile
from data_engineering.splitting import create_chronological_splits
from fraud_engine.graph.feasibility import (
    analyze_graph_feasibility,
    save_graph_feasibility_report,
)
from fraud_engine.graph.features import (
    GRAPH_NUMERIC_FEATURES,
    compute_chronological_graph_features,
)
from fraud_engine.graph.graphsage_model import run_conditional_graphsage
from fraud_engine.graph.visualization import save_sample_graph_visualizations
from fraud_engine.tabular.xgboost_model import (
    save_xgboost_baseline,
    train_xgboost_baseline,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_phase3(
    profile: ExecutionProfile = "lightweight",
    phase1_cfg_path: str | Path = "configs/phase1.yaml",
    phase23_cfg_path: str | Path = "configs/phase2_3.yaml",
) -> dict[str, Any]:
    """Execute Phase 3 graph feasibility, historical graph features, visualization & ablation."""
    c1, c23 = load_configs(phase1_cfg_path, phase23_cfg_path)
    split_cfg = c1["splitting"]
    beh_cfg = c23["behavioural_features"]
    graph_cfg = c23["graph"]
    xgb_cfg = c23["xgboost"]
    target_fpr = float(c23["threshold_selection"]["target_fpr"])
    seed = int(xgb_cfg.get("random_seed", 42))

    beh_dir = Path(c23["paths"]["features_dir"]) / f"behavioural_{profile}"
    if not (beh_dir / "train.parquet").exists():
        raise FileNotFoundError(
            f"Phase 2 feature splits not found in {beh_dir}. Run Phase 2 first."
        )

    artifacts_dir = Path(c23["paths"]["phase3_artifacts_dir"])
    artifacts_dir.mkdir(parents=True, exist_ok=True)
    graph_features_dir = Path(c23["paths"]["features_dir"]) / f"graph_{profile}"
    graph_features_dir.mkdir(parents=True, exist_ok=True)

    # Reconstruct full chronologically sorted table from Phase 2 splits so graph history
    # accumulates continuously across boundaries without any future leakage
    all_parts = [
        pd.read_parquet(beh_dir / name)
        for name in ("train.parquet", "validation.parquet", "monitoring.parquet", "holdout_test.parquet")
    ]
    combined_df = pd.concat(all_parts, ignore_index=True)

    # 1. Compute strictly prior-only chronological graph features
    graph_featured_df = compute_chronological_graph_features(combined_df)

    # 2. Re-split with identical chronological cutoffs
    splits = create_chronological_splits(
        graph_featured_df,
        train_end=split_cfg["train_end"],
        val_end=split_cfg["val_end"],
        monitor_end=split_cfg["monitor_end"],
        min_fraud_per_split=split_cfg["min_fraud_per_split"],
    )

    splits.train.to_parquet(graph_features_dir / "train.parquet", index=False)
    splits.validation.to_parquet(graph_features_dir / "validation.parquet", index=False)
    splits.monitoring.to_parquet(graph_features_dir / "monitoring.parquet", index=False)
    splits.holdout_test.to_parquet(graph_features_dir / "holdout_test.parquet", index=False)

    # 3. Graph connectivity & feasibility analysis on training history ONLY
    feasibility = analyze_graph_feasibility(
        splits.train,
        min_shared_beneficiaries=graph_cfg["min_shared_beneficiaries"],
        min_shared_beneficiary_ratio=graph_cfg["min_shared_beneficiary_ratio"],
        min_largest_component_size=graph_cfg["min_largest_component_size"],
        min_repeated_edge_ratio=graph_cfg["min_repeated_edge_ratio"],
    )
    save_graph_feasibility_report(feasibility, output_dir=artifacts_dir)

    # 4. Sample NetworkX subgraph visualizations (using train + val only, never holdout_test)
    dev_df = pd.concat([splits.train, splits.validation], ignore_index=True)
    save_sample_graph_visualizations(dev_df, output_dir=artifacts_dir, max_examples=3)

    # 5. Evaluate XGBoost WITH vs WITHOUT chronological graph features
    num_cols_beh, cat_cols = get_phase2_feature_columns(
        include_historical_crossborder_ratio=beh_cfg["include_historical_crossborder_ratio"]
    )
    cols_no_graph = num_cols_beh + ["anomaly_score"] + cat_cols
    cols_with_graph = num_cols_beh + ["anomaly_score"] + list(GRAPH_NUMERIC_FEATURES) + cat_cols

    xgb_no_graph = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols_beh + ["anomaly_score"], cat_cols),
        feature_columns=cols_no_graph,
        xgb_params=xgb_cfg,
        target_fpr=target_fpr,
        random_seed=seed,
    )

    xgb_with_graph = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(
            num_cols_beh + ["anomaly_score"] + list(GRAPH_NUMERIC_FEATURES), cat_cols
        ),
        feature_columns=cols_with_graph,
        xgb_params=xgb_cfg,
        target_fpr=target_fpr,
        random_seed=seed,
    )
    bundle_path = save_xgboost_baseline(xgb_with_graph, output_dir=artifacts_dir)
    bundle_path.replace(artifacts_dir / "xgboost_phase3_with_graph.joblib")

    # 6. Conditional GraphSAGE (only runs if justified by feasibility & PyG available)
    gs_cfg = graph_cfg["graphsage"]
    gs_result = run_conditional_graphsage(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        feasibility_report=feasibility,
        enable_graphsage_if_feasible=graph_cfg["enable_graphsage_if_feasible"],
        hidden_channels=gs_cfg["hidden_channels"],
        epochs=gs_cfg["epochs"],
        lr=gs_cfg["lr"],
        random_seed=gs_cfg["random_seed"],
    )

    results = {
        "profile": profile,
        "graph_feature_columns": list(GRAPH_NUMERIC_FEATURES),
        "graph_feasibility": feasibility,
        "graphsage_status": {
            "executed": gs_result.executed,
            "deferred": gs_result.deferred,
            "reason": gs_result.reason,
            "validation_metrics": gs_result.validation_metrics,
            "monitoring_metrics": gs_result.monitoring_metrics,
        },
        "ablation_comparison": {
            "xgboost_without_graph": {
                "validation_metrics": xgb_no_graph.validation_metrics,
                "monitoring_metrics": xgb_no_graph.monitoring_metrics,
            },
            "xgboost_with_graph": {
                "validation_metrics": xgb_with_graph.validation_metrics,
                "monitoring_metrics": xgb_with_graph.monitoring_metrics,
                "validation_segments": xgb_with_graph.validation_segments,
                "top_feature_importance": xgb_with_graph.feature_importance[:15],
            },
        },
    }
    out_json = artifacts_dir / "phase3_results.json"
    out_json.write_text(json.dumps(results, indent=2), encoding="utf-8")
    logger.info("Phase 3 complete. Results written to %s", out_json)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 3: Graph Analysis & Features")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    args = parser.parse_args()
    run_phase3(profile=args.profile)


if __name__ == "__main__":
    main()
