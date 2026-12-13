"""Unit and integration tests for Phase 1: validation, leakage safety, splitting, and baselines."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from data_engineering.features import (
    build_preprocessor,
    compute_chronological_baseline_features,
    select_feature_columns,
)
from data_engineering.preprocessing import (
    clean_and_sort_transactions,
    select_account_based_subset,
)
from data_engineering.splitting import (
    assert_chronological_integrity,
    create_chronological_splits,
    split_account_group_holdout,
)
from data_engineering.validation import (
    FORBIDDEN_DIRECT_MODEL_COLUMNS,
    audit_leakage_and_shortcuts,
    validate_accounts_schema,
    validate_transaction_schema,
)
from fraud_engine.baseline.logistic_regression import train_logistic_regression_baseline
from fraud_engine.tabular.xgboost_model import train_xgboost_baseline


def _make_synthetic_synsepa(n_accounts: int = 40, txns_per_account: int = 30) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build a small deterministic SynSEPA-schema fixture spanning Jan-Dec 2024."""
    rng = np.random.default_rng(42)
    start = pd.Timestamp("2024-01-01 00:00:00")
    end = pd.Timestamp("2024-12-31 23:00:00")
    total_hours = int((end - start).total_seconds() // 3600)

    personas = ["employee", "student", "retiree", "business"]
    categories = ["invoice", "transfer", "salary", "grocery"]
    countries = ["DE", "FR", "NL", "GB"]
    country_types = ["domestic", "eu_cross_border", "non_eu"]
    fraud_types = ["invoice", "ceo", "impersonation", "romance"]

    acct_rows = []
    txn_rows = []
    txn_counter = 1

    for a_idx in range(n_accounts):
        acct_id = f"ACC_{a_idx:05d}"
        persona = personas[a_idx % len(personas)]
        sender_iban = f"DE8900000000{a_idx:08d}"
        acct_rows.append(
            {
                "account_id": acct_id,
                "persona": persona,
                "home_country": "DE",
                "sender_iban": sender_iban,
                "txn_per_month_min": 5,
                "txn_per_month_max": 20,
                "typical_amount": 300.0,
                "foreign_txn_prob": 0.1,
            }
        )

        hour_offsets = np.sort(rng.integers(0, total_hours, size=txns_per_account))
        benes = [f"FR7600000000{(a_idx * 5 + b):08d}" for b in range(5)]

        for step, h_off in enumerate(hour_offsets):
            ts = start + pd.Timedelta(hours=int(h_off))
            # Ensure both classes exist across all chronological windows
            is_fraud = int((a_idx % 4 == 0) and (step % 5 == 4))
            amount = float(rng.uniform(1500.0, 6000.0) if is_fraud else rng.uniform(20.0, 500.0))
            bene_iban = benes[-1] if is_fraud else benes[step % 3]
            f_type = fraud_types[a_idx % len(fraud_types)] if is_fraud else "none"
            c_type = "non_eu" if is_fraud else country_types[step % 2]
            c_code = "GB" if c_type == "non_eu" else countries[step % 3]

            txn_rows.append(
                {
                    "transaction_id": f"TXN_{txn_counter:08d}",
                    "account_id": acct_id,
                    "persona": persona,
                    "timestamp": ts.strftime("%Y-%m-%d %H:%M:%S"),
                    "sender_iban": sender_iban,
                    "beneficiary_iban": bene_iban,
                    "beneficiary_country": c_code,
                    "country_type": c_type,
                    "amount": round(amount, 2),
                    "remittance_category": "invoice" if is_fraud else categories[step % len(categories)],
                    "remittance_text": "Urgent wire" if is_fraud else "Monthly payment",
                    "hour_of_day": ts.hour,
                    "day_of_week": ts.dayofweek,
                    "is_weekend": int(ts.dayofweek >= 5),
                    "time_since_last_txn": 3600.0,
                    "is_new_beneficiary": int(step == 0),
                    "is_fraud": is_fraud,
                    "fraud_type": f_type,
                }
            )
            txn_counter += 1

    return pd.DataFrame(txn_rows), pd.DataFrame(acct_rows)


def test_schema_validation_and_leakage_audit() -> None:
    txns, accts = _make_synthetic_synsepa()
    schema_res = validate_transaction_schema(txns)
    assert schema_res["schema_valid"] is True
    assert schema_res["duplicate_transaction_ids"] == 0

    acct_res = validate_accounts_schema(accts, txns)
    assert acct_res["present"] is True
    assert acct_res["orphan_transaction_accounts"] == 0
    assert "typical_amount" in acct_res["generation_rule_columns_detected"]

    audit = audit_leakage_and_shortcuts(txns)
    for col in ("is_fraud", "fraud_type", "transaction_id", "account_id"):
        assert col in audit["forbidden_direct_columns"]


def test_account_based_subset_preserves_full_account_history() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=40, txns_per_account=30)
    cleaned = clean_and_sort_transactions(txns)
    subset = select_account_based_subset(cleaned, target_transactions=450, random_seed=42)

    subset_accounts = set(subset["account_id"].unique())
    expected_rows = cleaned[cleaned["account_id"].isin(subset_accounts)]
    assert len(subset) == len(expected_rows)


def test_chronological_features_have_no_future_leakage() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=6, txns_per_account=10)
    cleaned = clean_and_sort_transactions(txns)
    featured = compute_chronological_baseline_features(cleaned)

    # For each account, first transaction must have missing_prior_txn_flag == 1 and calc_is_new_beneficiary == 1
    first_per_acct = featured.groupby("account_id", sort=False).first()
    assert (first_per_acct["missing_prior_txn_flag"] == 1).all()
    assert (first_per_acct["calc_is_new_beneficiary"] == 1).all()

    # Modifying a future transaction must not alter earlier rows' computed features
    perturbed = cleaned.copy()
    last_idx = perturbed.index[-1]
    perturbed.loc[last_idx, "amount"] = 999999.0
    perturbed_feat = compute_chronological_baseline_features(perturbed)
    cols = ["calc_time_since_last_txn", "calc_is_new_beneficiary", "log_amount"]
    pd.testing.assert_frame_equal(featured.iloc[:-1][cols], perturbed_feat.iloc[:-1][cols])


def test_chronological_splitting_and_account_holdout() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=40, txns_per_account=40)
    cleaned = clean_and_sort_transactions(txns)
    splits = create_chronological_splits(cleaned, min_fraud_per_split=2)
    assert_chronological_integrity(splits)

    assert splits.train["timestamp"].max() < splits.validation["timestamp"].min()
    assert splits.validation["timestamp"].max() < splits.monitoring["timestamp"].min()
    assert splits.monitoring["timestamp"].max() < splits.holdout_test["timestamp"].min()

    seen, unseen = split_account_group_holdout(cleaned, holdout_frac=0.2, random_seed=42)
    assert set(seen["account_id"]).isdisjoint(set(unseen["account_id"]))


def test_robust_feature_selection_excludes_forbidden_and_shortcut_columns() -> None:
    num_cols, cat_cols = select_feature_columns("robust_baseline")
    selected = set(num_cols + cat_cols)
    assert selected.isdisjoint(set(FORBIDDEN_DIRECT_MODEL_COLUMNS))
    assert "remittance_text" not in selected
    assert "beneficiary_country" not in selected
    assert "country_type" not in selected


def test_phase1_baseline_models_train_and_score() -> None:
    txns, _ = _make_synthetic_synsepa(n_accounts=40, txns_per_account=40)
    cleaned = clean_and_sort_transactions(txns)
    featured = compute_chronological_baseline_features(cleaned)
    splits = create_chronological_splits(featured, min_fraud_per_split=2)

    num_cols, cat_cols = select_feature_columns("robust_baseline")
    feature_cols = num_cols + cat_cols

    lr_res = train_logistic_regression_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols, cat_cols),
        feature_columns=feature_cols,
        target_fpr=0.05,
    )
    assert lr_res.validation_metrics["roc_auc"] is not None
    assert 0.0 <= lr_res.validation_metrics["recall"] <= 1.0

    xgb_res = train_xgboost_baseline(
        train_df=splits.train,
        val_df=splits.validation,
        monitor_df=splits.monitoring,
        preprocessor=build_preprocessor(num_cols, cat_cols),
        feature_columns=feature_cols,
        xgb_params={"n_estimators": 25, "max_depth": 3, "early_stopping_rounds": 10},
        target_fpr=0.05,
    )
    assert xgb_res.validation_metrics["average_precision"] is not None
    assert "by_fraud_type" in xgb_res.validation_segments
    assert len(xgb_res.feature_importance) > 0
