"""Dataset schema validation, exploratory data analysis, and leakage/shortcut auditing."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

logger = logging.getLogger(__name__)

EXPECTED_TRANSACTION_COLUMNS: tuple[str, ...] = (
    "transaction_id",
    "account_id",
    "persona",
    "timestamp",
    "sender_iban",
    "beneficiary_iban",
    "beneficiary_country",
    "country_type",
    "amount",
    "remittance_category",
    "remittance_text",
    "hour_of_day",
    "day_of_week",
    "is_weekend",
    "time_since_last_txn",
    "is_new_beneficiary",
    "is_fraud",
    "fraud_type",
)

EXPECTED_ACCOUNT_COLUMNS: tuple[str, ...] = (
    "account_id",
    "persona",
    "home_country",
    "sender_iban",
)

# Columns that must NEVER enter model training or inference directly (Section 7)
FORBIDDEN_DIRECT_MODEL_COLUMNS: tuple[str, ...] = (
    "is_fraud",
    "fraud_type",
    "transaction_id",
    "account_id",
    "sender_iban",
    "beneficiary_iban",
    "timestamp",
)

# Synthetic account-generation parameters present in accounts metadata
ACCOUNT_GENERATION_RULE_COLUMNS: tuple[str, ...] = (
    "txn_per_month_min",
    "txn_per_month_max",
    "typical_amount",
    "foreign_txn_prob",
)

# Shortcut-prone transaction fields excluded from the primary robust benchmark (Section 7)
SHORTCUT_PRONE_COLUMNS: tuple[str, ...] = (
    "remittance_text",
    "beneficiary_country",
    "country_type",
)


def validate_transaction_schema(df: pd.DataFrame) -> dict[str, Any]:
    """Verify expected columns, data types, nulls, duplicates, and identifier integrity."""
    present_cols = set(df.columns)
    missing_cols = [col for col in EXPECTED_TRANSACTION_COLUMNS if col not in present_cols]
    extra_cols = sorted(present_cols - set(EXPECTED_TRANSACTION_COLUMNS))

    missing_values = {col: int(df[col].isna().sum()) for col in df.columns if df[col].isna().any()}
    duplicate_rows = int(df.duplicated().sum())
    duplicate_txn_ids = (
        int(df["transaction_id"].duplicated().sum()) if "transaction_id" in df.columns else -1
    )

    timestamps = pd.to_datetime(df["timestamp"], errors="coerce") if "timestamp" in df.columns else None
    invalid_timestamps = int(timestamps.isna().sum()) if timestamps is not None else len(df)

    valid_binary_target = False
    if "is_fraud" in df.columns:
        unique_targets = set(df["is_fraud"].dropna().unique().tolist())
        valid_binary_target = unique_targets.issubset({0, 1})

    negative_amounts = int((df["amount"] < 0).sum()) if "amount" in df.columns else -1

    return {
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_expected_columns": missing_cols,
        "extra_columns": extra_cols,
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": missing_values,
        "duplicate_rows": duplicate_rows,
        "duplicate_transaction_ids": duplicate_txn_ids,
        "invalid_timestamps": invalid_timestamps,
        "valid_binary_target": valid_binary_target,
        "negative_amounts": negative_amounts,
        "schema_valid": (
            len(missing_cols) == 0
            and duplicate_txn_ids == 0
            and invalid_timestamps == 0
            and valid_binary_target
            and negative_amounts == 0
        ),
    }


def validate_accounts_schema(
    accounts_df: pd.DataFrame | None,
    transactions_df: pd.DataFrame,
) -> dict[str, Any]:
    """Validate account metadata table and its referential overlap with transactions."""
    if accounts_df is None:
        return {"present": False, "note": "No account metadata file provided."}

    missing_core = [col for col in EXPECTED_ACCOUNT_COLUMNS if col not in accounts_df.columns]
    gen_params_present = [col for col in ACCOUNT_GENERATION_RULE_COLUMNS if col in accounts_df.columns]

    txn_accounts = set(transactions_df["account_id"].dropna().unique())
    meta_accounts = set(accounts_df["account_id"].dropna().unique())
    orphan_txn_accounts = len(txn_accounts - meta_accounts)

    persona_counts = (
        {str(k): int(v) for k, v in accounts_df["persona"].value_counts(dropna=False).items()}
        if "persona" in accounts_df.columns
        else {}
    )

    return {
        "present": True,
        "account_count": int(len(accounts_df)),
        "columns": list(accounts_df.columns),
        "missing_core_columns": missing_core,
        "duplicate_account_ids": int(accounts_df["account_id"].duplicated().sum()),
        "missing_values": {
            col: int(accounts_df[col].isna().sum())
            for col in accounts_df.columns
            if accounts_df[col].isna().any()
        },
        "transaction_unique_accounts": int(len(txn_accounts)),
        "orphan_transaction_accounts": int(orphan_txn_accounts),
        "generation_rule_columns_detected": gen_params_present,
        "persona_distribution": persona_counts,
    }


def analyze_fraud_and_chronology(df: pd.DataFrame) -> dict[str, Any]:
    """Analyze overall fraud prevalence, fraud subtypes, personas, and monthly chronology."""
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="coerce")
    work = work.dropna(subset=["timestamp"])

    total_txns = int(len(work))
    fraud_count = int(work["is_fraud"].sum())
    fraud_rate = float(fraud_count / total_txns) if total_txns else 0.0

    subtype_counts = {
        str(k): int(v) for k, v in work["fraud_type"].value_counts(dropna=False).items()
    }

    persona_summary: dict[str, dict[str, float | int]] = {}
    for persona, grp in work.groupby("persona", observed=True):
        cnt = int(len(grp))
        frd = int(grp["is_fraud"].sum())
        persona_summary[str(persona)] = {
            "transactions": cnt,
            "fraud_count": frd,
            "fraud_rate": round(float(frd / cnt), 6) if cnt else 0.0,
            "mean_amount": round(float(grp["amount"].mean()), 2),
        }

    work["year_month"] = work["timestamp"].dt.to_period("M").astype(str)
    monthly_rows: list[dict[str, Any]] = []
    for ym, grp in work.groupby("year_month", sort=True):
        cnt = int(len(grp))
        frd = int(grp["is_fraud"].sum())
        subtypes = {
            str(k): int(v)
            for k, v in grp.loc[grp["is_fraud"] == 1, "fraud_type"].value_counts().items()
        }
        monthly_rows.append(
            {
                "month": ym,
                "transactions": cnt,
                "fraud_count": frd,
                "fraud_rate": round(float(frd / cnt), 6) if cnt else 0.0,
                "fraud_subtypes": subtypes,
            }
        )

    return {
        "total_transactions": total_txns,
        "fraud_count": fraud_count,
        "legitimate_count": total_txns - fraud_count,
        "fraud_prevalence": round(fraud_rate, 6),
        "observation_start": work["timestamp"].min().isoformat() if total_txns else None,
        "observation_end": work["timestamp"].max().isoformat() if total_txns else None,
        "amount_summary": {
            "min": float(work["amount"].min()),
            "median": float(work["amount"].median()),
            "mean": round(float(work["amount"].mean()), 2),
            "p95": float(work["amount"].quantile(0.95)),
            "max": float(work["amount"].max()),
        },
        "fraud_subtype_distribution": subtype_counts,
        "persona_summary": persona_summary,
        "monthly_distribution": monthly_rows,
    }


def _target_encoded_auc(series: pd.Series, y: pd.Series) -> float | None:
    """Measure single-column separability on categorical/text fields via out-of-sample-like group rate."""
    if y.nunique() < 2 or series.nunique() <= 1:
        return None
    freq_rate = y.groupby(series.fillna("__MISSING__"), observed=True).transform("mean")
    try:
        return round(float(roc_auc_score(y, freq_rate)), 4)
    except ValueError:
        return None


def audit_leakage_and_shortcuts(
    df: pd.DataFrame,
    sample_size: int = 100_000,
    random_seed: int = 42,
) -> dict[str, Any]:
    """Audit columns for direct leakage, supplied engineered flags, and synthetic shortcuts.

    Computes univariate signal indicators so shortcut-prone features (such as raw
    ``remittance_text`` or direct geographic columns) are quantified and excluded from
    the primary robust benchmark.
    """
    if len(df) > sample_size:
        audit_df = df.sample(n=sample_size, random_state=random_seed)
    else:
        audit_df = df

    y = audit_df["is_fraud"].astype(int)
    univariate_signals: dict[str, dict[str, Any]] = {}

    candidate_cols = [
        "amount",
        "hour_of_day",
        "day_of_week",
        "is_weekend",
        "time_since_last_txn",
        "is_new_beneficiary",
        "remittance_category",
        "remittance_text",
        "beneficiary_country",
        "country_type",
        "persona",
    ]

    for col in candidate_cols:
        if col not in audit_df.columns:
            continue
        series = audit_df[col]
        if pd.api.types.is_numeric_dtype(series):
            valid = series.notna()
            auc = None
            if valid.sum() > 10 and y[valid].nunique() == 2:
                raw_auc = float(roc_auc_score(y[valid], series[valid]))
                auc = round(max(raw_auc, 1.0 - raw_auc), 4)
            univariate_signals[col] = {
                "kind": "numeric",
                "nunique": int(series.nunique()),
                "univariate_auc": auc,
                "risk_note": (
                    "supplied_engineered_field_recompute_chronologically"
                    if col in {"time_since_last_txn", "is_new_beneficiary"}
                    else "standard_numeric"
                ),
            }
        else:
            in_sample_rate_auc = _target_encoded_auc(series.astype(str), y)
            univariate_signals[col] = {
                "kind": "categorical_or_text",
                "nunique": int(series.nunique()),
                "in_sample_rate_auc": in_sample_rate_auc,
                "risk_note": (
                    "shortcut_prone_excluded_from_robust_benchmark"
                    if col in SHORTCUT_PRONE_COLUMNS
                    else "standard_categorical"
                ),
            }

    return {
        "audit_sample_size": int(len(audit_df)),
        "forbidden_direct_columns": list(FORBIDDEN_DIRECT_MODEL_COLUMNS),
        "forbidden_account_generation_columns": list(ACCOUNT_GENERATION_RULE_COLUMNS),
        "shortcut_prone_columns_excluded_by_default": list(SHORTCUT_PRONE_COLUMNS),
        "univariate_signals": univariate_signals,
        "policy": (
            "Primary robust benchmark excludes raw identifiers, target columns, "
            "account-generation rules, remittance_text, direct geographical identifiers "
            "(beneficiary_country, country_type), and recomputes historical features strictly "
            "from past transactions rather than relying blindly on supplied engineered fields."
        ),
    }


def generate_quality_and_leakage_report(
    transactions_df: pd.DataFrame,
    accounts_df: pd.DataFrame | None,
    output_dir: str | Path = "artifacts/phase1",
    manifest_info: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run validation, EDA, and leakage audits and save JSON + Markdown reports."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    report = {
        "dataset_provenance": manifest_info or {},
        "transaction_schema_validation": validate_transaction_schema(transactions_df),
        "account_metadata_validation": validate_accounts_schema(accounts_df, transactions_df),
        "eda_summary": analyze_fraud_and_chronology(transactions_df),
        "leakage_and_shortcut_audit": audit_leakage_and_shortcuts(transactions_df),
    }

    json_path = out_path / "dataset_quality_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = _format_quality_report_markdown(report)
    md_path = out_path / "dataset_quality_report.md"
    md_path.write_text("\n".join(md_lines), encoding="utf-8")

    logger.info("Saved dataset quality and leakage reports to %s", out_path)
    return report


def _format_quality_report_markdown(report: dict[str, Any]) -> list[str]:
    """Render a concise Markdown summary of the dataset quality and leakage report."""
    schema = report["transaction_schema_validation"]
    eda = report["eda_summary"]
    acct = report["account_metadata_validation"]
    leak = report["leakage_and_shortcut_audit"]

    lines = [
        "# SynSEPA Dataset Quality, EDA & Leakage Report",
        "",
        "## 1. Schema & Integrity Validation",
        f"- Schema valid: `{schema['schema_valid']}`",
        f"- Total transactions: `{schema['row_count']:,}`",
        f"- Duplicate transaction IDs: `{schema['duplicate_transaction_ids']}`",
        f"- Invalid timestamps: `{schema['invalid_timestamps']}`",
        f"- Negative amounts: `{schema['negative_amounts']}`",
        "",
        "## 2. Fraud Prevalence & Chronology",
        f"- Observation window: `{eda['observation_start']}` to `{eda['observation_end']}`",
        f"- Confirmed fraud count: `{eda['fraud_count']:,}` ({eda['fraud_prevalence'] * 100:.3f}%)",
        "",
        "### Fraud Subtypes",
    ]
    for k, v in eda["fraud_subtype_distribution"].items():
        lines.append(f"- `{k}`: {v:,}")

    lines.extend(["", "### Account Metadata Validation"])
    if acct.get("present"):
        lines.append(f"- Unique metadata accounts: `{acct['account_count']:,}`")
        lines.append(f"- Orphan transaction accounts: `{acct['orphan_transaction_accounts']}`")
        lines.append(
            f"- Generation rule columns excluded from modeling: `{acct['generation_rule_columns_detected']}`"
        )
    else:
        lines.append("- Account metadata not present.")

    lines.extend(["", "## 3. Leakage & Shortcut Audit", f"- Policy: {leak['policy']}", ""])
    lines.append("| Column | Kind | Unique | Signal | Note |")
    lines.append("|---|---:|---:|---:|---|")
    for col, info in leak["univariate_signals"].items():
        sig = info.get("univariate_auc", info.get("in_sample_rate_auc"))
        lines.append(f"| `{col}` | {info['kind']} | {info['nunique']:,} | {sig} | {info['risk_note']} |")

    return lines
