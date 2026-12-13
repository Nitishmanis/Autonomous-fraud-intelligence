"""Tests for Phase 5: delayed labels, drift detection, monitoring alerts & scenarios."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from data_engineering.behavioural_features import compute_behavioural_features
from monitoring.alerts import AlertConfig, MonitoringAlertEngine
from monitoring.delayed_labels import (
    apply_simulated_label_delays,
    materialize_labels_as_of,
)
from monitoring.drift import analyze_window_drift, compute_js_divergence, compute_psi
from monitoring.performance import evaluate_monitoring_window
from simulation.scenarios import construct_controlled_drift_scenario
from tests.test_phase1 import _make_synthetic_synsepa


def test_delayed_label_maturity_never_treats_pending_as_genuine() -> None:
    df = pd.DataFrame(
        {
            "transaction_id": ["T1", "T2", "T3"],
            "timestamp": ["2024-09-01 10:00:00", "2024-09-01 12:00:00", "2024-09-10 12:00:00"],
            "is_fraud": [1, 1, 0],
            "fraud_type": ["invoice", "romance", "none"],
        }
    )
    flagged = np.array([True, False, False])
    delayed = apply_simulated_label_delays(
        df,
        flagged_mask=flagged,
        flagged_fraud_delay_hours=24,
        missed_fraud_delay_hours=168,
        genuine_confirmation_delay_hours=168,
    )
    # At 2024-09-03, T1 (+24h) is mature, while T2 (+168h) and T3 (+168h) are still pending
    mat = materialize_labels_as_of(delayed, pd.Timestamp("2024-09-03 00:00:00"))
    assert mat.loc[0, "label_maturity_status"] == "mature"
    assert mat.loc[0, "confirmed_label"] == 1
    assert mat.loc[1, "label_maturity_status"] == "pending"
    assert pd.isna(mat.loc[1, "confirmed_label"])
    assert mat.loc[2, "label_maturity_status"] == "pending"
    assert pd.isna(mat.loc[2, "confirmed_label"])


def test_statistical_drift_and_concept_drift_distinction() -> None:
    rng = np.random.default_rng(42)
    ref = pd.DataFrame(
        {
            "amount": rng.normal(200.0, 40.0, size=500),
            "acct_txn_count_7d": rng.integers(1, 5, size=500),
            "calc_is_new_beneficiary": rng.integers(0, 2, size=500),
            "amount_to_acct_mean_ratio": rng.normal(1.0, 0.2, size=500),
            "fraud_probability": rng.uniform(0.0, 0.1, size=500),
            "persona": ["employee"] * 400 + ["business"] * 100,
            "remittance_category": ["transfer"] * 500,
            "country_type": ["domestic"] * 500,
            "is_fraud": [0] * 490 + [1] * 10,
            "fraud_type": ["none"] * 490 + ["invoice"] * 10,
        }
    )
    # Strong covariate shift, but performance_degraded=False -> must NOT claim concept drift
    shifted = ref.copy()
    shifted["amount"] = rng.normal(1200.0, 100.0, size=500)
    shifted["label_maturity_status"] = "mature"
    shifted["confirmed_label"] = shifted["is_fraud"]
    shifted["confirmed_fraud_type"] = shifted["fraud_type"]

    psi_amt = compute_psi(ref["amount"].to_numpy(), shifted["amount"].to_numpy())
    assert psi_amt > 0.25
    assert compute_js_divergence(ref["persona"], shifted["persona"]) < 0.01

    drift_only = analyze_window_drift(ref, shifted, performance_degraded=False)
    assert drift_only["data_drift_detected"] is True
    assert drift_only["overall_diagnosis"] == "data_drift_only_no_confirmed_degradation"

    drift_and_deg = analyze_window_drift(ref, shifted, performance_degraded=True)
    assert (
        drift_and_deg["overall_diagnosis"]
        == "confirmed_performance_degradation_with_possible_concept_drift"
    )


def test_monitoring_window_alerts_cooldown_and_scenario5(tmp_path: Path) -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=20, txns_per_account=25)
    beh = compute_behavioural_features(txns)
    beh["fraud_probability"] = np.where(beh["is_fraud"] == 1, 0.05, 0.01)
    beh["tabular_probability"] = beh["fraud_probability"]
    beh["anomaly_score"] = 0.8

    delayed = apply_simulated_label_delays(beh, flagged_mask=np.zeros(len(beh), dtype=bool))
    matured = materialize_labels_as_of(
        delayed, pd.to_datetime(delayed["timestamp"]).max() + pd.Timedelta(days=10)
    )
    perf = evaluate_monitoring_window(matured, threshold=0.5, min_mature_samples=50)
    assert perf["sufficient_mature_labels"] is True
    assert perf["overall_metrics"]["recall"] == 0.0

    drift = analyze_window_drift(beh, matured, performance_degraded=True)
    engine = MonitoringAlertEngine(
        AlertConfig(min_mature_samples=50, min_mature_frauds=5, cooldown_windows=2)
    )
    alerts_w0 = engine.evaluate_window(
        "W0", 0, {"recall": 0.90}, perf, drift, matured
    )
    assert any(a["alert_type"] == "recall_degradation" for a in alerts_w0)

    # Cooldown suppresses duplicate recall_degradation alert in window 1
    alerts_w1 = engine.evaluate_window(
        "W1", 1, {"recall": 0.90}, perf, drift, matured
    )
    assert not any(a["alert_type"] == "recall_degradation" for a in alerts_w1)

    # Scenario 5 controlled drift artifact creation
    shifted = construct_controlled_drift_scenario(beh, beh, output_dir=tmp_path)
    assert shifted["is_controlled_simulation"].all()
    assert (tmp_path / "scenario5_emerging_fraud_shift.parquet").exists()
