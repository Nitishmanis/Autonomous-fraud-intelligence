"""Banking demonstration scenarios and controlled drift simulations (Sections 56-60)."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from fraud_engine.inference.predictor import FraudPredictor
from monitoring.alerts import MonitoringAlertEngine
from monitoring.delayed_labels import (
    apply_simulated_label_delays,
    materialize_labels_as_of,
)
from monitoring.drift import analyze_window_drift
from monitoring.performance import evaluate_monitoring_window

logger = logging.getLogger(__name__)

SCENARIO_CATALOG: list[dict[str, Any]] = [
    {
        "scenario_id": "genuine_transfer_replay",
        "title": "Scenario 1: Genuine Bank Transfer Replay",
        "is_controlled_simulation": False,
        "description": "Replay legitimate SynSEPA transactions matching established account behaviour (0 frauds).",
    },
    {
        "scenario_id": "corporate_invoice_fraud",
        "title": "Scenario 2: Corporate Invoice Fraud",
        "is_controlled_simulation": False,
        "description": "Replay SynSEPA invoice fraud records alongside legitimate business payments.",
    },
    {
        "scenario_id": "ceo_impersonation_bec",
        "title": "Scenario 3: CEO Impersonation & Business Email Compromise",
        "is_controlled_simulation": False,
        "description": "Evaluate risk scoring on executive impersonation fraud across accounts.",
    },
    {
        "scenario_id": "bank_impersonation_fraud",
        "title": "Scenario 4: Bank Impersonation Fraud",
        "is_controlled_simulation": False,
        "description": "Evaluate detection recall, precision, and anomaly signals on impersonation fraud.",
    },
    {
        "scenario_id": "emerging_fraud_distribution_shift",
        "title": "Scenario 5: Emerging Fraud Pattern & Model Degradation (Controlled Shift)",
        "is_controlled_simulation": True,
        "description": (
            "Constructed temporal distribution shift amplifying novel low-amount/high-velocity "
            "fraud patterns in a monitoring window to trigger confirmed degradation alerts."
        ),
    },
]


def construct_controlled_drift_scenario(
    reference_df: pd.DataFrame,
    base_monitor_df: pd.DataFrame,
    output_dir: str | Path = "data/simulations",
    random_seed: int = 42,
) -> pd.DataFrame:
    """Create a clearly labeled controlled distribution-shift dataset stored separately."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(random_seed)

    shifted = base_monitor_df.copy()
    emerging_mask = (shifted["is_fraud"] == 1) & (shifted["fraud_type"].isin(["invoice", "ceo"]))
    emerging_frauds = shifted[emerging_mask].copy()
    if emerging_frauds.empty:
        emerging_frauds = shifted[shifted["is_fraud"] == 1].copy()

    if not emerging_frauds.empty:
        n_extra = min(len(emerging_frauds) * 3, 250)
        sampled = emerging_frauds.sample(n=n_extra, replace=True, random_state=random_seed).copy()
        sampled["transaction_id"] = [f"SIM_DRIFT_{i:06d}" for i in range(len(sampled))]
        sampled["amount"] = np.clip(sampled["amount"] * rng.uniform(0.20, 0.45, size=len(sampled)), 50.0, None)
        sampled["log_amount"] = np.log1p(sampled["amount"])
        sampled["amount_to_acct_mean_ratio"] = np.clip(sampled["amount_to_acct_mean_ratio"] * 0.25, 0.3, 1.5)
        sampled["amount_to_acct_median_ratio"] = np.clip(sampled["amount_to_acct_median_ratio"] * 0.25, 0.3, 1.5)
        sampled["acct_amount_zscore"] = rng.uniform(-0.4, 0.8, size=len(sampled))
        sampled["calc_is_new_beneficiary"] = 0
        sampled["missing_bene_history_flag"] = 0
        sampled["bene_prev_payments_from_acct"] = rng.integers(2, 6, size=len(sampled))
        sampled["acct_txn_count_7d"] = sampled["acct_txn_count_7d"] + rng.integers(3, 8, size=len(sampled))
        shifted = pd.concat([shifted, sampled], ignore_index=True)

    shifted["is_controlled_simulation"] = True
    shifted["simulation_source"] = "controlled_emerging_fraud_shift_v1"
    shifted = shifted.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )

    sim_path = out_dir / "scenario5_emerging_fraud_shift.parquet"
    shifted.to_parquet(sim_path, index=False)
    logger.info("Saved controlled Scenario 5 drift dataset to %s (%d rows)", sim_path, len(shifted))
    return shifted


def _load_typology_pool(
    mon_df: pd.DataFrame,
    fraud_type: str,
    simulations_dir: str | Path = "data/simulations",
) -> tuple[pd.DataFrame, str]:
    """Pull fraud cases from monitoring split, or disjoint December replay pool if absent in Sep-Oct."""
    direct = mon_df[(mon_df["is_fraud"] == 1) & (mon_df["fraud_type"] == fraud_type)]
    if not direct.empty:
        return direct, "monitoring_split"

    disjoint_path = Path(simulations_dir) / "experiment_b_disjoint_emerging.parquet"
    if disjoint_path.exists():
        disj = pd.read_parquet(disjoint_path)
        found = disj[(disj["is_fraud"] == 1) & (disj["fraud_type"] == fraud_type)]
        if not found.empty:
            return found, "disjoint_december_emerging_cohort"
    return direct, "monitoring_split_none_present"


def execute_scenario(
    scenario_id: str,
    profile: str = "lightweight",
    phase4_dir: str | Path = "artifacts/phase4",
    features_dir: str | Path = "data/features",
    simulations_dir: str | Path = "data/simulations",
) -> dict[str, Any]:
    """Execute one of the 5 banking scenarios and return structured monitoring results."""
    valid_ids = {s["scenario_id"]: s for s in SCENARIO_CATALOG}
    if scenario_id not in valid_ids:
        raise KeyError(f"Unknown scenario_id: {scenario_id}")

    meta = valid_ids[scenario_id]
    feat_path = Path(features_dir) / f"graph_{profile}"
    val_df = pd.read_parquet(feat_path / "validation.parquet")
    mon_df = pd.read_parquet(feat_path / "monitoring.parquet")

    predictor = FraudPredictor.from_artifacts(phase4_dir)
    threshold = predictor.decision_engine.thresholds.operating_alert_threshold
    data_source_note = "monitoring_split"

    if scenario_id == "genuine_transfer_replay":
        scen_df = mon_df[mon_df["is_fraud"] == 0].head(5000).copy()
    elif scenario_id == "corporate_invoice_fraud":
        inv, data_source_note = _load_typology_pool(mon_df, "invoice", simulations_dir)
        legit_biz = mon_df[(mon_df["is_fraud"] == 0) & (mon_df["persona"] == "business")].head(2000)
        scen_df = pd.concat([inv, legit_biz], ignore_index=True)
    elif scenario_id == "ceo_impersonation_bec":
        ceo, data_source_note = _load_typology_pool(mon_df, "ceo", simulations_dir)
        legit = mon_df[mon_df["is_fraud"] == 0].head(2000)
        scen_df = pd.concat([ceo, legit], ignore_index=True)
    elif scenario_id == "bank_impersonation_fraud":
        imp, data_source_note = _load_typology_pool(mon_df, "impersonation", simulations_dir)
        legit = mon_df[mon_df["is_fraud"] == 0].head(2000)
        scen_df = pd.concat([imp, legit], ignore_index=True)
    else:
        scen_df = construct_controlled_drift_scenario(
            val_df, mon_df, output_dir=simulations_dir
        )
        data_source_note = "controlled_emerging_fraud_shift_v1"

    scored_ref = predictor.predict_precomputed_df(val_df)
    scored_scen = predictor.predict_precomputed_df(scen_df)

    flagged = scored_scen["fraud_probability"].to_numpy() >= threshold
    delayed = apply_simulated_label_delays(scored_scen, flagged_mask=flagged)
    as_of = pd.to_datetime(delayed["timestamp"]).max() + pd.Timedelta(days=10)
    matured = materialize_labels_as_of(delayed, as_of_timestamp=as_of)

    perf = evaluate_monitoring_window(matured, threshold=threshold, min_mature_samples=50)
    ref_recall = float(
        (
            (scored_ref["is_fraud"].to_numpy() == 1)
            & (scored_ref["fraud_probability"].to_numpy() >= threshold)
        ).sum()
        / max(int((scored_ref["is_fraud"] == 1).sum()), 1)
    )
    baseline_tail_disagree = float(
        np.mean(
            (scored_ref["tabular_probability"].to_numpy(dtype=float) >= threshold)
            != (scored_ref["anomaly_score"].to_numpy(dtype=float) >= 0.99)
        )
    )

    overall = perf.get("overall_metrics") or {}
    pos_count = int(overall.get("positive_labels", 0))
    cur_recall = overall.get("recall")
    cur_fpr = overall.get("false_positive_rate")

    # Never diagnose recall degradation when there are insufficient/zero confirmed frauds
    recall_assessable = pos_count >= 10 and cur_recall is not None
    recall_degraded = bool(recall_assessable and (ref_recall - float(cur_recall)) >= 0.08)
    fpr_breach = bool(cur_fpr is not None and float(cur_fpr) > 0.02)

    drift = analyze_window_drift(
        scored_ref,
        matured,
        performance_degraded=recall_degraded or fpr_breach,
    )
    alert_engine = MonitoringAlertEngine()
    alerts = alert_engine.evaluate_window(
        window_id=scenario_id,
        window_idx=0,
        baseline_metrics={
            "recall": ref_recall,
            "operating_threshold": threshold,
            "baseline_tail_disagreement_rate": baseline_tail_disagree,
        },
        perf_report=perf,
        drift_report=drift,
        window_df=matured,
    )

    out_dir = Path("artifacts/phase5")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = {
        "scenario_id": scenario_id,
        "title": meta["title"],
        "is_controlled_simulation": meta["is_controlled_simulation"],
        "data_source": data_source_note,
        "transactions_evaluated": int(len(matured)),
        "confirmed_fraud_count": pos_count,
        "recall_degradation_assessable": recall_assessable,
        "recall_degraded": recall_degraded,
        "fpr_breach": fpr_breach,
        "performance_report": perf,
        "drift_summary": {
            "overall_diagnosis": drift["overall_diagnosis"],
            "data_drift_detected": drift["data_drift_detected"],
            "label_distribution_drift_detected": drift["label_distribution_drift_detected"],
        },
        "alerts_triggered": alerts,
    }
    (out_dir / f"scenario_{scenario_id}.json").write_text(
        json.dumps(result, indent=2), encoding="utf-8"
    )
    return result