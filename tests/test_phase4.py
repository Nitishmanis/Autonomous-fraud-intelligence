"""Tests for Phase 4: Ensemble, Calibration, Risk Engine, SQLite Schema & FastAPI."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient
from sqlalchemy import inspect

from backend import database as db_mod
from backend.app import app
from data_engineering.behavioural_features import (
    compute_behavioural_features,
    get_phase2_feature_columns,
)
from data_engineering.features import build_preprocessor
from data_engineering.splitting import create_chronological_splits
from fraud_engine.anomaly.isolation_forest import train_isolation_forest
from fraud_engine.calibration.calibrator import compute_ece, fit_and_evaluate_calibrator
from fraud_engine.ensemble.scorer import (
    EnsembleConfig,
    EnsembleScorer,
    select_best_ensemble_on_validation,
)
from fraud_engine.graph.features import (
    GRAPH_NUMERIC_FEATURES,
    compute_chronological_graph_features,
)
from fraud_engine.inference.decision_engine import (
    BankingRiskDecisionEngine,
    CostModelConfig,
    optimize_risk_thresholds,
)
from fraud_engine.inference.predictor import FraudPredictor
from fraud_engine.tabular.xgboost_model import train_xgboost_baseline
from tests.test_phase1 import _make_synthetic_synsepa


def test_ensemble_calibration_and_cost_decision_engine() -> None:
    rng = np.random.default_rng(42)
    y = rng.integers(0, 2, size=400)
    xgb_p = np.clip(0.15 + 0.7 * y + rng.normal(0, 0.12, size=400), 0.01, 0.99)
    anom = np.clip(0.2 + 0.3 * y + rng.normal(0, 0.15, size=400), 0.01, 0.99)
    amounts = rng.uniform(50.0, 2500.0, size=400)

    # Renormalization when GraphSAGE is absent
    cfg = EnsembleConfig(weights={"xgboost": 0.60, "graphsage": 0.25, "isolation_forest": 0.15})
    norm_w = cfg.normalized_weights(has_graphsage=False)
    assert np.isclose(sum(norm_w.values()), 1.0)
    assert np.isclose(norm_w["xgboost"], 0.80)

    scorer, summary = select_best_ensemble_on_validation(y, xgb_p, anom)
    raw = scorer.score(xgb_p, anom)
    assert raw.min() >= 0.0 and raw.max() <= 1.0
    assert summary["selected_strategy"] in summary["candidates"]

    calibrator, cal_rep = fit_and_evaluate_calibrator(y, raw, method="isotonic")
    cal_probs = calibrator.transform(raw)
    assert compute_ece(y, cal_probs) >= 0.0
    assert "brier_after_oof" in cal_rep

    thresholds, cost_rep = optimize_risk_thresholds(
        y,
        cal_probs,
        amounts,
        CostModelConfig(max_review_capacity_per_10k=6000, target_fpr=0.10),
    )
    engine = BankingRiskDecisionEngine(thresholds)
    low_cat, _ = engine.classify(0.0001)
    high_cat, _ = engine.classify(0.99)
    assert low_cat == "LOW_RISK"
    assert high_cat == "HIGH_RISK"
    assert "total_estimated_operational_cost_eur" in cost_rep


def test_sqlite_19_tables_and_fastapi_endpoints(tmp_path: Path, monkeypatch) -> None:
    db_file = tmp_path / "test_fraud.db"
    test_engine = db_mod.create_db_engine(f"sqlite:///{db_file}")
    test_session_local = db_mod.sessionmaker(autocommit=False, autoflush=False, bind=test_engine)
    db_mod.init_db(target_engine=test_engine)

    # Verify all 19 Section 44 tables exist
    tables = set(inspect(test_engine).get_table_names())
    expected_19 = {
        "accounts",
        "beneficiaries",
        "transactions",
        "predictions",
        "confirmed_labels",
        "monitoring_metrics",
        "drift_reports",
        "alerts",
        "investigations",
        "diagnostic_reports",
        "research_reports",
        "hypotheses",
        "experiments",
        "experiment_metrics",
        "model_versions",
        "agent_runs",
        "tool_calls",
        "approvals",
        "audit_logs",
    }
    assert expected_19.issubset(tables)

    # Build a small live FraudPredictor in memory
    txns, _ = _make_synthetic_synsepa(n_accounts=30, txns_per_account=30)
    beh = compute_behavioural_features(txns)
    graph_df = compute_chronological_graph_features(beh)
    splits = create_chronological_splits(graph_df, min_fraud_per_split=1)

    if_bundle = train_isolation_forest(
        splits.train, splits.validation, splits.monitoring, n_estimators=30, max_samples=128
    )
    for part in (splits.train, splits.validation, splits.monitoring):
        part["anomaly_score"] = if_bundle.score_normalized(part)

    num_beh, cat_cols = get_phase2_feature_columns()
    feat_cols = num_beh + ["anomaly_score"] + list(GRAPH_NUMERIC_FEATURES) + cat_cols
    xgb_res = train_xgboost_baseline(
        splits.train,
        splits.validation,
        splits.monitoring,
        build_preprocessor(num_beh + ["anomaly_score"] + list(GRAPH_NUMERIC_FEATURES), cat_cols),
        feat_cols,
        xgb_params={"n_estimators": 20, "max_depth": 3, "early_stopping_rounds": 5},
        target_fpr=0.05,
    )

    X_val = xgb_res.preprocessor.transform(splits.validation[feat_cols])
    val_xgb_p = xgb_res.model.predict_proba(X_val)[:, 1]
    val_anom = splits.validation["anomaly_score"].to_numpy()
    y_val = splits.validation["is_fraud"].to_numpy()

    scorer = EnsembleScorer(EnsembleConfig(strategy="weighted"))
    calibrator, _ = fit_and_evaluate_calibrator(y_val, scorer.score(val_xgb_p, val_anom))
    thresholds, _ = optimize_risk_thresholds(
        y_val, calibrator.transform(scorer.score(val_xgb_p, val_anom)), splits.validation["amount"].to_numpy()
    )
    predictor = FraudPredictor(
        xgb_model=xgb_res.model,
        preprocessor=xgb_res.preprocessor,
        feature_columns=feat_cols,
        iforest_bundle=if_bundle,
        ensemble_scorer=scorer,
        calibrator=calibrator,
        decision_engine=BankingRiskDecisionEngine(thresholds),
        history_df=splits.train,
    )

    def _override_get_db():
        db = test_session_local()
        try:
            yield db
        finally:
            db.close()

    monkeypatch.setattr(db_mod, "engine", test_engine)
    monkeypatch.setattr(db_mod, "SessionLocal", test_session_local)
    monkeypatch.setenv("API_SECRET_KEY", "test-secret")
    app.dependency_overrides[db_mod.get_db] = _override_get_db
    app.state.predictor = predictor

    try:
        with TestClient(app) as client:
            assert client.get("/health").status_code == 200
            status_res = client.get("/system/status")
            assert status_res.status_code == 200
            assert status_res.json()["predictor_loaded"] is True

            txn_payload = {
                "transaction_id": "TXN_LIVE_001",
                "account_id": str(splits.train["account_id"].iloc[0]),
                "persona": "employee",
                "timestamp": "2024-09-15T14:20:00",
                "sender_iban": str(splits.train["sender_iban"].iloc[0]),
                "beneficiary_iban": "GB99NEWBENE00001234",
                "beneficiary_country": "GB",
                "country_type": "non_eu",
                "amount": 4500.0,
                "remittance_category": "invoice",
                "remittance_text": "Urgent invoice settlement",
            }
            pred_res = client.post("/predict", json=txn_payload)
            assert pred_res.status_code == 200
            body = pred_res.json()
            assert body["transaction_id"] == "TXN_LIVE_001"
            assert 0.0 <= body["fraud_probability"] <= 1.0
            assert body["risk_category"] in {
                "LOW_RISK",
                "ADDITIONAL_VERIFICATION",
                "MANUAL_REVIEW",
                "HIGH_RISK",
            }
            assert len(body["explanations"]) > 0

            # Query account behaviour & explanation endpoints
            acct_id = txn_payload["account_id"]
            assert client.get(f"/accounts/{acct_id}/behaviour").status_code == 200
            assert client.get("/transactions/TXN_LIVE_001/explanation").status_code == 200

            # Protected endpoint rejects missing API key and accepts valid key
            unauth = client.post(
                "/transactions/TXN_LIVE_001/label",
                json={"confirmed_label": 1, "confirmed_fraud_type": "invoice"},
            )
            assert unauth.status_code == 401
            auth = client.post(
                "/transactions/TXN_LIVE_001/label",
                json={"confirmed_label": 1, "confirmed_fraud_type": "invoice"},
                headers={"X-API-Key": "test-secret"},
            )
            assert auth.status_code == 200
            assert auth.json()["status"] == "mature"
    finally:
        app.dependency_overrides.clear()
        app.state.predictor = None
