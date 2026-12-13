"""Strict chronological dataset splitting and account-group holdout utilities."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class ChronologicalSplits:
    """Container for strictly ordered chronological partitions."""

    train: pd.DataFrame
    validation: pd.DataFrame
    monitoring: pd.DataFrame
    holdout_test: pd.DataFrame
    adaptation_train: pd.DataFrame
    adaptation_val: pd.DataFrame
    metadata: dict[str, Any]


def assert_chronological_integrity(splits: ChronologicalSplits) -> None:
    """Verify no timestamp overlap or out-of-order leakage across chronological splits."""
    ordered = [
        ("train", splits.train),
        ("validation", splits.validation),
        ("monitoring", splits.monitoring),
        ("holdout_test", splits.holdout_test),
    ]
    for (name_a, df_a), (name_b, df_b) in zip(ordered, ordered[1:]):
        if df_a.empty or df_b.empty:
            raise ValueError(f"Split '{name_a}' or '{name_b}' is empty.")
        max_a = pd.to_datetime(df_a["timestamp"]).max()
        min_b = pd.to_datetime(df_b["timestamp"]).min()
        if max_a >= min_b:
            raise ValueError(
                f"Chronological leakage between '{name_a}' (max={max_a}) and '{name_b}' (min={min_b})."
            )

    train_ids = set(splits.train["transaction_id"])
    val_ids = set(splits.validation["transaction_id"])
    mon_ids = set(splits.monitoring["transaction_id"])
    test_ids = set(splits.holdout_test["transaction_id"])
    if (
        (train_ids & val_ids)
        or (train_ids & mon_ids)
        or (train_ids & test_ids)
        or (val_ids & mon_ids)
        or (val_ids & test_ids)
        or (mon_ids & test_ids)
    ):
        raise ValueError("Duplicate transaction_id found across chronological splits.")


def create_chronological_splits(
    df: pd.DataFrame,
    train_end: str = "2024-07-01T00:00:00",
    val_end: str = "2024-09-01T00:00:00",
    monitor_end: str = "2024-11-01T00:00:00",
    min_fraud_per_split: int = 20,
) -> ChronologicalSplits:
    """Split sorted transactions into chronological development and reserved holdout sets.

    Default boundaries correspond to SynSEPA 2024 observation windows:
    - Jan-Jun: Initial training
    - Jul-Aug: Initial validation & calibration
    - Sep-Oct: Monitoring & adaptation experiments (split internally into Sep / Oct)
    - Nov-Dec: Independent reserved final assessment
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="raise")
    work = work.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )

    t_train_end = pd.Timestamp(train_end)
    t_val_end = pd.Timestamp(val_end)
    t_mon_end = pd.Timestamp(monitor_end)

    min_ts = work["timestamp"].min()
    max_ts = work["timestamp"].max()

    # Fallback to quantile boundaries if timestamps lie outside configured 2024 calendar range
    if not (min_ts < t_train_end < t_val_end < t_mon_end < max_ts):
        logger.warning(
            "Configured boundaries (%s, %s, %s) do not fit data range [%s, %s]; "
            "computing proportional chronological cutoffs.",
            train_end,
            val_end,
            monitor_end,
            min_ts,
            max_ts,
        )
        n = len(work)
        t_train_end = work["timestamp"].iloc[int(0.50 * n)]
        t_val_end = work["timestamp"].iloc[int(0.67 * n)]
        t_mon_end = work["timestamp"].iloc[int(0.84 * n)]

    train_df = work[work["timestamp"] < t_train_end].copy()
    val_df = work[(work["timestamp"] >= t_train_end) & (work["timestamp"] < t_val_end)].copy()
    mon_df = work[(work["timestamp"] >= t_val_end) & (work["timestamp"] < t_mon_end)].copy()
    test_df = work[work["timestamp"] >= t_mon_end].copy()

    # Split monitoring period chronologically into adaptation_train and adaptation_val
    if not mon_df.empty:
        mid_ts = mon_df["timestamp"].iloc[len(mon_df) // 2]
        adapt_train = mon_df[mon_df["timestamp"] < mid_ts].copy()
        adapt_val = mon_df[mon_df["timestamp"] >= mid_ts].copy()
    else:
        adapt_train = mon_df.copy()
        adapt_val = mon_df.copy()

    summary: dict[str, dict[str, Any]] = {}
    for name, part in (
        ("train", train_df),
        ("validation", val_df),
        ("monitoring", mon_df),
        ("holdout_test", test_df),
        ("adaptation_train", adapt_train),
        ("adaptation_val", adapt_val),
    ):
        fraud_n = int(part["is_fraud"].sum()) if not part.empty else 0
        total_n = int(len(part))
        summary[name] = {
            "rows": total_n,
            "fraud_count": fraud_n,
            "fraud_rate": round(float(fraud_n / total_n), 6) if total_n else 0.0,
            "start": part["timestamp"].min().isoformat() if total_n else None,
            "end": part["timestamp"].max().isoformat() if total_n else None,
        }
        if name in {"train", "validation", "monitoring", "holdout_test"} and fraud_n < min_fraud_per_split:
            logger.warning(
                "Split '%s' has %d fraud cases (< min_fraud_per_split=%d).",
                name,
                fraud_n,
                min_fraud_per_split,
            )

    splits = ChronologicalSplits(
        train=train_df,
        validation=val_df,
        monitoring=mon_df,
        holdout_test=test_df,
        adaptation_train=adapt_train,
        adaptation_val=adapt_val,
        metadata={
            "cutoffs": {
                "train_end": t_train_end.isoformat(),
                "val_end": t_val_end.isoformat(),
                "monitor_end": t_mon_end.isoformat(),
            },
            "splits": summary,
        },
    )
    assert_chronological_integrity(splits)
    return splits


def split_account_group_holdout(
    df: pd.DataFrame,
    holdout_frac: float = 0.15,
    random_seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split transactions by disjoint sender account_id groups to test unseen-customer generalisation."""
    rng = np.random.default_rng(random_seed)
    unique_accounts = np.sort(df["account_id"].unique())
    n_holdout = max(1, int(round(len(unique_accounts) * holdout_frac)))
    holdout_accounts = set(rng.choice(unique_accounts, size=n_holdout, replace=False).tolist())

    in_holdout = df["account_id"].isin(holdout_accounts)
    seen_df = df[~in_holdout].copy()
    unseen_df = df[in_holdout].copy()
    return seen_df, unseen_df
