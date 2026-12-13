"""Dataset loading, chronological sorting, profile subsetting, and Parquet persistence."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Literal

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

ExecutionProfile = Literal["lightweight", "full"]


def load_raw_table(file_path: str | Path) -> pd.DataFrame:
    """Load a raw CSV or Parquet file from disk."""
    path = Path(file_path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path, low_memory=False)
    raise ValueError(f"Unsupported raw dataset format: {path.suffix}")


def clean_and_sort_transactions(df: pd.DataFrame) -> pd.DataFrame:
    """Parse timestamps, enforce canonical dtypes, and sort strictly chronologically."""
    cleaned = df.copy()
    cleaned["timestamp"] = pd.to_datetime(cleaned["timestamp"], errors="raise")
    cleaned["amount"] = pd.to_numeric(cleaned["amount"], errors="raise").astype("float64")
    cleaned["is_fraud"] = pd.to_numeric(cleaned["is_fraud"], errors="raise").astype("int8")

    for int_col in ("hour_of_day", "day_of_week", "is_weekend", "is_new_beneficiary"):
        if int_col in cleaned.columns:
            cleaned[int_col] = pd.to_numeric(cleaned[int_col], errors="coerce").fillna(0).astype("int16")

    if "time_since_last_txn" in cleaned.columns:
        cleaned["time_since_last_txn"] = pd.to_numeric(
            cleaned["time_since_last_txn"], errors="coerce"
        ).astype("float64")

    for str_col in (
        "transaction_id",
        "account_id",
        "persona",
        "sender_iban",
        "beneficiary_iban",
        "beneficiary_country",
        "country_type",
        "remittance_category",
        "remittance_text",
        "fraud_type",
    ):
        if str_col in cleaned.columns:
            cleaned[str_col] = cleaned[str_col].fillna("unknown").astype(str)

    cleaned = cleaned.drop_duplicates(subset=["transaction_id"], keep="first")
    cleaned = cleaned.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    return cleaned


def select_account_based_subset(
    transactions_df: pd.DataFrame,
    target_transactions: int = 250_000,
    random_seed: int = 42,
) -> pd.DataFrame:
    """Create a reproducible account-based subset preserving full account history.

    Samples complete accounts stratified by whether the account has any fraudulent
    transactions and by customer persona, rather than sampling independent rows.
    """
    if len(transactions_df) <= target_transactions:
        return transactions_df.copy()

    rng = np.random.default_rng(random_seed)
    acct_stats = (
        transactions_df.groupby("account_id", observed=True)
        .agg(
            txn_count=("transaction_id", "count"),
            fraud_count=("is_fraud", "sum"),
            persona=("persona", "first"),
        )
        .reset_index()
    )
    acct_stats["has_fraud"] = (acct_stats["fraud_count"] > 0).astype(int)

    overall_txns = len(transactions_df)
    target_fraction = min(1.0, target_transactions / overall_txns)

    selected_accounts: list[str] = []
    for (_, _), grp in acct_stats.groupby(["has_fraud", "persona"], observed=True):
        n_pick = max(1, int(round(len(grp) * target_fraction)))
        n_pick = min(n_pick, len(grp))
        picked_idx = rng.choice(grp.index.to_numpy(), size=n_pick, replace=False)
        selected_accounts.extend(grp.loc[picked_idx, "account_id"].tolist())

    subset = transactions_df[transactions_df["account_id"].isin(set(selected_accounts))].copy()
    subset = subset.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )

    logger.info(
        "Lightweight account-based subset selected %d/%d accounts (%d/%d transactions, %d fraud)",
        len(selected_accounts),
        len(acct_stats),
        len(subset),
        len(transactions_df),
        int(subset["is_fraud"].sum()),
    )
    return subset


def prepare_processed_datasets(
    raw_transactions_path: str | Path,
    raw_accounts_path: str | Path | None = None,
    processed_dir: str | Path = "data/processed",
    profile: ExecutionProfile = "lightweight",
    target_transactions: int = 250_000,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame | None, dict[str, Path]]:
    """Load raw SynSEPA files, clean/sort chronologically, apply profile, and save Parquet."""
    out_dir = Path(processed_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    raw_txns = load_raw_table(raw_transactions_path)
    full_txns = clean_and_sort_transactions(raw_txns)

    raw_accounts = load_raw_table(raw_accounts_path) if raw_accounts_path else None

    if profile == "lightweight":
        txns = select_account_based_subset(
            full_txns,
            target_transactions=target_transactions,
            random_seed=random_seed,
        )
    elif profile == "full":
        txns = full_txns
    else:
        raise ValueError(f"Unknown execution profile: {profile}")

    accounts = None
    if raw_accounts is not None:
        active_account_ids = set(txns["account_id"].unique())
        accounts = raw_accounts[raw_accounts["account_id"].isin(active_account_ids)].copy()

    txn_parquet = out_dir / f"transactions_{profile}.parquet"
    txns.to_parquet(txn_parquet, index=False, engine="pyarrow")

    paths: dict[str, Path] = {"transactions": txn_parquet}
    if accounts is not None:
        acct_parquet = out_dir / f"accounts_{profile}.parquet"
        accounts.to_parquet(acct_parquet, index=False, engine="pyarrow")
        paths["accounts"] = acct_parquet

    logger.info("Persisted processed %s dataset to %s", profile, out_dir)
    return txns, accounts, paths
