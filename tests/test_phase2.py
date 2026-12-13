"""Tests for Phase 2: chronological behavioural features, Isolation Forest, and SHAP."""

from __future__ import annotations

import numpy as np
import pandas as pd

from data_engineering.behavioural_features import (
    compute_behavioural_features,
    get_phase2_feature_columns,
)
from data_engineering.features import build_preprocessor
from data_engineering.splitting import create_chronological_splits
from fraud_engine.anomaly.isolation_forest import train_isolation_forest
from fraud_engine.tabular.explainability import (
    compute_shap_summary_and_explanations,
    explain_single_transaction,
)
from fraud_engine.tabular.xgboost_model import train_xgboost_baseline
from tests.test_phase1 import _make_synthetic_synsepa


def test_behavioural_features_strictly_prior_only_no_future_leakage() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=8, txns_per_account=15)
    feat_orig = compute_behavioural_features(txns)

    # First transaction of every account must reflect zero prior history
    first_rows = feat_orig.groupby("account_id", sort=False).first()
    assert (first_rows["acct_prev_txn_count"] == 0).all()
    assert (first_rows["missing_bene_history_flag"] == 1).all()
    assert (first_rows["acct_low_history_flag"] == 1).all()
    assert (first_rows["amount_to_acct_mean_ratio"] == 1.0).all()

    # Mutate the final transaction's amount and beneficiary: NO earlier row may change
    perturbed = txns.copy()
    sorted_idx = pd.to_datetime(perturbed["timestamp"]).sort_values().index
    last_txn_id = perturbed.loc[sorted_idx[-1], "transaction_id"]
    mask_last = perturbed["transaction_id"] == last_txn_id
    perturbed.loc[mask_last, "amount"] = 888888.0
    perturbed.loc[mask_last, "beneficiary_iban"] = "DE00000000000000999999"
    feat_pert = compute_behavioural_features(perturbed)

    num_cols, _ = get_phase2_feature_columns()
    check_cols = [c for c in num_cols if c in feat_orig.columns]
    pd.testing.assert_frame_equal(
        feat_orig.iloc[:-1][check_cols].reset_index(drop=True),
        feat_pert.iloc[:-1][check_cols].reset_index(drop=True),
    )


def test_same_timestamp_transactions_do_not_leak_into_each_other() -> None:
    rows = [
        {
            "transaction_id": "T1",
            "account_id": "ACC_1",
            "persona": "employee",
            "timestamp": "2024-03-01 10:00:00",
            "sender_iban": "DE1",
            "beneficiary_iban": "FR1",
            "beneficiary_country": "FR",
            "country_type": "eu_cross_border",
            "amount": 100.0,
            "remittance_category": "transfer",
            "remittance_text": "a",
            "hour_of_day": 10,
            "day_of_week": 4,
            "is_weekend": 0,
            "time_since_last_txn": 0.0,
            "is_new_beneficiary": 1,
            "is_fraud": 0,
            "fraud_type": "none",
        },
        {
            "transaction_id": "T2",
            "account_id": "ACC_1",
            "persona": "employee",
            "timestamp": "2024-03-01 10:00:00",
            "sender_iban": "DE1",
            "beneficiary_iban": "FR1",
            "beneficiary_country": "FR",
            "country_type": "eu_cross_border",
            "amount": 200.0,
            "remittance_category": "transfer",
            "remittance_text": "b",
            "hour_of_day": 10,
            "day_of_week": 4,
            "is_weekend": 0,
            "time_since_last_txn": 0.0,
            "is_new_beneficiary": 0,
            "is_fraud": 0,
            "fraud_type": "none",
        },
        {
            "transaction_id": "T3",
            "account_id": "ACC_1",
            "persona": "employee",
            "timestamp": "2024-03-01 11:00:00",
            "sender_iban": "DE1",
            "beneficiary_iban": "FR1",
            "beneficiary_country": "FR",
            "country_type": "eu_cross_border",
            "amount": 300.0,
            "remittance_category": "transfer",
            "remittance_text": "c",
            "hour_of_day": 11,
            "day_of_week": 4,
            "is_weekend": 0,
            "time_since_last_txn": 3600.0,
            "is_new_beneficiary": 0,
            "is_fraud": 0,
            "fraud_type": "none",
        },
    ]
    out = compute_behavioural_features(pd.DataFrame(rows))
    # T1 and T2 share timestamp, so T2 must NOT see T1's prior payment
    assert out.loc[0, "acct_prev_txn_count"] == 0
    assert out.loc[1, "acct_prev_txn_count"] == 0
    assert out.loc[1, "calc_is_new_beneficiary"] == 1
    # T3 at 11:00 must see BOTH T1 and T2
    assert out.loc[2, "acct_prev_txn_count"] == 2
    assert np.isclose(out.loc[2, "acct_hist_amount_mean"], 150.0)
    assert out.loc[2, "bene_prev_payments_from_acct"] == 2
    assert out.loc[2, "calc_is_new_beneficiary"] == 0


def test_isolation_forest_and_shap_explainability_end_to_end() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=40, txns_per_account=40)
    featured = compute_behavioural_features(txns)
    splits = create_chronological_splits(featured, min_fraud_per_split=2)

    if_bundle = train_isolation_forest(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        n_estimators=50,
        max_samples=256,
        target_fpr=0.05,
    )
    val_scores = if_bundle.score_normalized(splits.validation)
    assert val_scores.min() >= 0.0 and val_scores.max() <= 1.0
    assert if_bundle.validation_metrics["roc_auc"] is not None

    splits.train["anomaly_score"] = if_bundle.score_normalized(splits.train)
    splits.validation["anomaly_score"] = val_scores
    splits.monitoring["anomaly_score"] = if_bundle.score_normalized(splits.monitoring)

    num_cols, cat_cols = get_phase2_feature_columns()
    num_cols = num_cols + ["anomaly_score"]
    feature_cols = num_cols + cat_cols

    xgb_res = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols, cat_cols),
        feature_columns=feature_cols,
        xgb_params={"n_estimators": 25, "max_depth": 3, "early_stopping_rounds": 10},
        target_fpr=0.05,
    )

    shap_report = compute_shap_summary_and_explanations(
        model=xgb_res.model,
        preprocessor=xgb_res.preprocessor,
        df=splits.validation,
        feature_columns=feature_cols,
        sample_size=60,
        top_k_reasons=3,
        top_risk_cases_to_explain=3,
    )
    assert len(shap_report["global_shap_importance"]) > 0
    assert len(shap_report["top_risk_explanations"]) == 3
    assert len(shap_report["top_risk_explanations"][0]["explanations"]) == 3

    single_reasons = explain_single_transaction(
        model=xgb_res.model,
        preprocessor=xgb_res.preprocessor,
        row_df=splits.validation.iloc[[0]],
        feature_columns=feature_cols,
        top_k_reasons=3,
    )
    assert len(single_reasons) == 3
