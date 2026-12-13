"""Simulated delayed fraud-label availability mechanism (Section 19).

Note: Label availability delays are simulated on top of the SynSEPA ground-truth labels
because SynSEPA does not provide operational investigation timestamps natively.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd


def apply_simulated_label_delays(
    df: pd.DataFrame,
    flagged_mask: np.ndarray | pd.Series,
    flagged_fraud_delay_hours: int = 24,
    missed_fraud_delay_hours: int = 168,
    genuine_confirmation_delay_hours: int = 168,
) -> pd.DataFrame:
    """Attach hidden ground truth and simulated label availability timestamps.

    Does not modify original dataset files; creates separate simulation fields:
    - hidden_ground_truth
    - hidden_fraud_type
    - label_availability_timestamp
    - is_simulated_label_delay
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="raise")
    flagged = np.asarray(flagged_mask, dtype=bool)
    is_fraud = work["is_fraud"].to_numpy(dtype=int)

    delay_hours = np.full(len(work), float(genuine_confirmation_delay_hours), dtype=np.float64)
    delay_hours[(is_fraud == 1) & flagged] = float(flagged_fraud_delay_hours)
    delay_hours[(is_fraud == 1) & (~flagged)] = float(missed_fraud_delay_hours)

    work["hidden_ground_truth"] = work["is_fraud"].astype("int8")
    work["hidden_fraud_type"] = work["fraud_type"].astype(str)
    work["label_availability_timestamp"] = work["timestamp"] + pd.to_timedelta(
        delay_hours, unit="h"
    )
    work["is_simulated_label_delay"] = True
    return work


def materialize_labels_as_of(
    df: pd.DataFrame,
    as_of_timestamp: pd.Timestamp,
) -> pd.DataFrame:
    """Reveal confirmed labels ONLY for transactions mature as of ``as_of_timestamp``.

    Pending (unconfirmed) transactions remain ``NaN`` in ``confirmed_label`` and
    ``"pending"`` in ``label_maturity_status`` and must never be treated as genuine.
    """
    work = df.copy()
    avail_ts = pd.to_datetime(work["label_availability_timestamp"], errors="raise")
    mature_mask = avail_ts <= pd.Timestamp(as_of_timestamp)

    work["confirmed_label"] = pd.Series(pd.NA, index=work.index, dtype="Int64")
    work.loc[mature_mask, "confirmed_label"] = work.loc[mature_mask, "hidden_ground_truth"].astype(
        "Int64"
    )

    work["confirmed_fraud_type"] = pd.Series(pd.NA, index=work.index, dtype="string")
    work.loc[mature_mask, "confirmed_fraud_type"] = work.loc[
        mature_mask, "hidden_fraud_type"
    ].astype("string")

    work["label_maturity_status"] = np.where(mature_mask, "mature", "pending")
    return work


def summarize_label_maturity(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize pending vs mature label counts for auditability."""
    total = int(len(df))
    mature = int((df["label_maturity_status"] == "mature").sum()) if total else 0
    pending = total - mature
    mature_fraud = (
        int((df.loc[df["label_maturity_status"] == "mature", "confirmed_label"] == 1).sum())
        if mature
        else 0
    )
    return {
        "total_transactions": total,
        "mature_count": mature,
        "pending_count": pending,
        "maturity_rate": round(float(mature / total), 4) if total else 0.0,
        "mature_confirmed_fraud_count": mature_fraud,
        "note": "Label delays are simulated for operational realism; pending rows are excluded from confirmed metrics.",
    }
