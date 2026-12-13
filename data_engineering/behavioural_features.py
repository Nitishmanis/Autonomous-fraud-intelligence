"""Chronological account and beneficiary behavioural profiling (Phase 2, no LSTM required)."""

from __future__ import annotations

import bisect
import logging
from collections import defaultdict
from dataclasses import asdict
from typing import Any

import numpy as np
import pandas as pd

from data_engineering.features import (
    FEATURE_REGISTRY,
    ROBUST_CATEGORICAL_FEATURES,
    ROBUST_NUMERIC_FEATURES,
    FeatureSpec,
    compute_chronological_baseline_features,
)

logger = logging.getLogger(__name__)

BEHAVIOURAL_PIPELINE_VERSION = "v2.0_phase2_behavioural"

BEHAVIOURAL_FEATURE_SPECS: dict[str, FeatureSpec] = {
    "acct_prev_txn_count": FeatureSpec(
        name="acct_prev_txn_count",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Count of strictly prior transactions by the sender account.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_txn_count_1h": FeatureSpec(
        name="acct_txn_count_1h",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Count of sender transactions in the strictly prior 1 hour.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_txn_count_24h": FeatureSpec(
        name="acct_txn_count_24h",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Count of sender transactions in the strictly prior 24 hours.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_txn_count_7d": FeatureSpec(
        name="acct_txn_count_7d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Count of sender transactions in the strictly prior 7 days.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_txn_count_30d": FeatureSpec(
        name="acct_txn_count_30d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Count of sender transactions in the strictly prior 30 days.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_amount_mean": FeatureSpec(
        name="acct_hist_amount_mean",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Historical mean amount across strictly prior sender transactions.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_amount_median": FeatureSpec(
        name="acct_hist_amount_median",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Historical median amount across strictly prior sender transactions.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_amount_std": FeatureSpec(
        name="acct_hist_amount_std",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Historical std dev of amount across strictly prior sender transactions.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "amount_to_acct_mean_ratio": FeatureSpec(
        name="amount_to_acct_mean_ratio",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Current amount divided by prior account mean (1.0 on cold-start).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "amount_to_acct_median_ratio": FeatureSpec(
        name="amount_to_acct_median_ratio",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Current amount divided by prior account median (1.0 on cold-start).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_amount_zscore": FeatureSpec(
        name="acct_amount_zscore",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Standardized amount deviation from prior account mean/std (0.0 on cold-start).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_interval_mean_sec": FeatureSpec(
        name="acct_hist_interval_mean_sec",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Mean inter-transaction interval (seconds) across strictly prior sender txns.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_interval_ratio": FeatureSpec(
        name="acct_interval_ratio",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Current inter-txn interval divided by prior mean interval (1.0 on cold-start).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_freq_change_7d_vs_30d": FeatureSpec(
        name="acct_freq_change_7d_vs_30d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Daily rate in prior 7d divided by daily rate in prior 30d.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_amount_sum_7d": FeatureSpec(
        name="acct_amount_sum_7d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Total EUR sent by the account in the strictly prior 7 days.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_amount_sum_30d": FeatureSpec(
        name="acct_amount_sum_30d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Total EUR sent by the account in the strictly prior 30 days.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_volume_change_7d_vs_30d": FeatureSpec(
        name="acct_volume_change_7d_vs_30d",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Daily EUR spend in prior 7d divided by daily EUR spend in prior 30d.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_weekend_ratio": FeatureSpec(
        name="acct_hist_weekend_ratio",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Fraction of strictly prior sender transactions occurring on weekends.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_hist_crossborder_ratio": FeatureSpec(
        name="acct_hist_crossborder_ratio",
        dtype="numeric",
        category="account_behaviour",
        calculation_method="Fraction of strictly prior sender transactions that were non-domestic.",
        available_at_prediction_time=True,
        shortcut_risk="medium",
    ),
    "bene_prev_payments_from_acct": FeatureSpec(
        name="bene_prev_payments_from_acct",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Prior transfers from this sender account to this beneficiary IBAN.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "bene_hist_total_amount_from_acct": FeatureSpec(
        name="bene_hist_total_amount_from_acct",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Cumulative prior EUR transferred from sender to this beneficiary.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "bene_hist_avg_amount_from_acct": FeatureSpec(
        name="bene_hist_avg_amount_from_acct",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Prior average EUR transferred from sender to this beneficiary.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "amount_to_bene_mean_ratio": FeatureSpec(
        name="amount_to_bene_mean_ratio",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Current amount divided by prior average to this beneficiary (1.0 if new).",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "bene_time_since_first_sec": FeatureSpec(
        name="bene_time_since_first_sec",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Seconds since first observed payment from sender to this beneficiary.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "bene_time_since_last_sec": FeatureSpec(
        name="bene_time_since_last_sec",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Seconds since previous payment from sender to this beneficiary.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_distinct_beneficiaries_30d": FeatureSpec(
        name="acct_distinct_beneficiaries_30d",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Distinct beneficiaries paid by sender in the strictly prior 30 days.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_new_bene_ratio_hist": FeatureSpec(
        name="acct_new_bene_ratio_hist",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Fraction of prior sender payments directed to first-time beneficiaries.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "bene_hist_distinct_senders": FeatureSpec(
        name="bene_hist_distinct_senders",
        dtype="numeric",
        category="beneficiary_behaviour",
        calculation_method="Distinct originating accounts connected to this beneficiary strictly prior.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "missing_bene_history_flag": FeatureSpec(
        name="missing_bene_history_flag",
        dtype="numeric",
        category="cold_start",
        calculation_method="1 if sender has zero prior payments to this beneficiary.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "acct_low_history_flag": FeatureSpec(
        name="acct_low_history_flag",
        dtype="numeric",
        category="cold_start",
        calculation_method="1 if sender has fewer than 3 strictly prior transactions.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
}

FEATURE_REGISTRY.update(BEHAVIOURAL_FEATURE_SPECS)

BEHAVIOURAL_NUMERIC_FEATURES: tuple[str, ...] = tuple(BEHAVIOURAL_FEATURE_SPECS.keys())


def get_phase2_feature_columns(
    include_historical_crossborder_ratio: bool = True,
) -> tuple[list[str], list[str]]:
    """Return (numeric_columns, categorical_columns) for Phase 2 behavioural models."""
    num_cols = list(ROBUST_NUMERIC_FEATURES) + list(BEHAVIOURAL_NUMERIC_FEATURES)
    if not include_historical_crossborder_ratio and "acct_hist_crossborder_ratio" in num_cols:
        num_cols.remove("acct_hist_crossborder_ratio")
    cat_cols = list(ROBUST_CATEGORICAL_FEATURES)
    return num_cols, cat_cols


def compute_behavioural_features(
    df: pd.DataFrame,
    low_history_min_txns: int = 3,
    cold_start_default_ratio: float = 1.0,
) -> pd.DataFrame:
    """Compute strictly prior-only account and beneficiary behavioural features.

    Uses exact chronological timestamp barriers: transactions sharing an identical
    timestamp do not leak into each other's historical statistics.
    """
    work = compute_chronological_baseline_features(df)
    n = len(work)
    if n == 0:
        return work

    # Resolution-safe conversion to Unix epoch seconds (handles datetime64[ns], [us], [ms], [s])
    ts_series = work["timestamp"]
    if getattr(ts_series.dt, "tz", None) is not None:
        ts_series = ts_series.dt.tz_convert("UTC").dt.tz_localize(None)
    ts_sec = (
        (ts_series - pd.Timestamp("1970-01-01")) // pd.Timedelta(seconds=1)
    ).to_numpy(dtype=np.int64)

    amounts = work["amount"].to_numpy(dtype=np.float64)
    is_weekend = work["calc_is_weekend"].to_numpy(dtype=np.int8)
    if "country_type" in work.columns:
        is_crossborder = (work["country_type"].astype(str) != "domestic").to_numpy(dtype=np.int8)
    else:
        is_crossborder = np.zeros(n, dtype=np.int8)

    acct_codes, _ = pd.factorize(work["account_id"], sort=False)
    bene_codes, _ = pd.factorize(work["beneficiary_iban"], sort=False)

    # Pre-allocate output arrays
    out: dict[str, np.ndarray] = {
        "acct_prev_txn_count": np.zeros(n, dtype=np.int32),
        "acct_txn_count_1h": np.zeros(n, dtype=np.int32),
        "acct_txn_count_24h": np.zeros(n, dtype=np.int32),
        "acct_txn_count_7d": np.zeros(n, dtype=np.int32),
        "acct_txn_count_30d": np.zeros(n, dtype=np.int32),
        "acct_hist_amount_mean": np.full(n, np.nan, dtype=np.float64),
        "acct_hist_amount_median": np.full(n, np.nan, dtype=np.float64),
        "acct_hist_amount_std": np.full(n, np.nan, dtype=np.float64),
        "amount_to_acct_mean_ratio": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "amount_to_acct_median_ratio": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "acct_amount_zscore": np.zeros(n, dtype=np.float64),
        "acct_hist_interval_mean_sec": np.full(n, np.nan, dtype=np.float64),
        "acct_interval_ratio": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "acct_freq_change_7d_vs_30d": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "acct_amount_sum_7d": np.zeros(n, dtype=np.float64),
        "acct_amount_sum_30d": np.zeros(n, dtype=np.float64),
        "acct_volume_change_7d_vs_30d": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "acct_hist_weekend_ratio": np.zeros(n, dtype=np.float64),
        "acct_hist_crossborder_ratio": np.zeros(n, dtype=np.float64),
        "bene_prev_payments_from_acct": np.zeros(n, dtype=np.int32),
        "bene_hist_total_amount_from_acct": np.zeros(n, dtype=np.float64),
        "bene_hist_avg_amount_from_acct": np.full(n, np.nan, dtype=np.float64),
        "amount_to_bene_mean_ratio": np.full(n, cold_start_default_ratio, dtype=np.float64),
        "bene_time_since_first_sec": np.full(n, np.nan, dtype=np.float64),
        "bene_time_since_last_sec": np.full(n, np.nan, dtype=np.float64),
        "acct_distinct_beneficiaries_30d": np.zeros(n, dtype=np.int32),
        "acct_new_bene_ratio_hist": np.zeros(n, dtype=np.float64),
        "bene_hist_distinct_senders": np.zeros(n, dtype=np.int32),
        "missing_bene_history_flag": np.ones(n, dtype=np.int8),
        "calc_is_new_beneficiary": work["calc_is_new_beneficiary"].to_numpy(copy=True),
        "acct_low_history_flag": np.ones(n, dtype=np.int8),
    }

    # 1. Global pass (chronological order) for beneficiary distinct prior senders
    bene_senders: dict[int, set[int]] = defaultdict(set)
    pending_global: list[tuple[int, int]] = []
    last_global_ts: int | None = None

    for idx in range(n):
        cur_ts = int(ts_sec[idx])
        if last_global_ts is not None and cur_ts > last_global_ts and pending_global:
            for p_bene, p_acct in pending_global:
                bene_senders[p_bene].add(p_acct)
            pending_global.clear()
        last_global_ts = cur_ts

        b_code = int(bene_codes[idx])
        a_code = int(acct_codes[idx])
        out["bene_hist_distinct_senders"][idx] = len(bene_senders[b_code])
        pending_global.append((b_code, a_code))

    # 2. Per-account chronological sliding window pass
    # Group row indices by account_id while preserving chronological order within each account
    acct_indices: dict[int, list[int]] = defaultdict(list)
    for idx in range(n):
        acct_indices[int(acct_codes[idx])].append(idx)

    sec_1h = 3600
    sec_24h = 86400
    sec_7d = 7 * 86400
    sec_30d = 30 * 86400

    for indices in acct_indices.values():
        m = len(indices)
        t_arr = [int(ts_sec[i]) for i in indices]
        a_arr = [float(amounts[i]) for i in indices]
        w_arr = [int(is_weekend[i]) for i in indices]
        cb_arr = [int(is_crossborder[i]) for i in indices]
        b_arr = [int(bene_codes[i]) for i in indices]

        # Pointers for strictly-prior sliding windows (end pointer `flush_ptr` tracks ts < cur_ts)
        flush_ptr = 0
        p1h = 0
        p24h = 0
        p7d = 0
        p30d = 0

        sum_7d = 0.0
        sum_30d = 0.0
        bene_30d_counts: dict[int, int] = defaultdict(int)

        # Expanding Welford stats + sorted amounts for exact median
        hist_count = 0
        welford_mean = 0.0
        welford_m2 = 0.0
        sorted_amounts: list[float] = []
        weekend_sum = 0
        crossborder_sum = 0
        interval_sum = 0.0
        interval_cnt = 0
        last_flushed_ts: int | None = None
        new_bene_events = 0

        # Per-(account, beneficiary) history
        bene_count: dict[int, int] = defaultdict(int)
        bene_sum: dict[int, float] = defaultdict(float)
        bene_first_ts: dict[int, int] = {}
        bene_last_ts: dict[int, int] = {}

        for j in range(m):
            orig_idx = indices[j]
            cur_ts = t_arr[j]
            cur_amt = a_arr[j]
            cur_bene = b_arr[j]

            # Flush all transactions strictly earlier than cur_ts
            while flush_ptr < j and t_arr[flush_ptr] < cur_ts:
                ft = t_arr[flush_ptr]
                fa = a_arr[flush_ptr]
                fw = w_arr[flush_ptr]
                fcb = cb_arr[flush_ptr]
                fb = b_arr[flush_ptr]

                hist_count += 1
                delta = fa - welford_mean
                welford_mean += delta / hist_count
                welford_m2 += delta * (fa - welford_mean)
                bisect.insort(sorted_amounts, fa)

                weekend_sum += fw
                crossborder_sum += fcb
                if last_flushed_ts is not None:
                    interval_sum += float(ft - last_flushed_ts)
                    interval_cnt += 1
                last_flushed_ts = ft

                sum_7d += fa
                sum_30d += fa
                bene_30d_counts[fb] += 1

                if bene_count[fb] == 0:
                    new_bene_events += 1
                    bene_first_ts[fb] = ft
                bene_count[fb] += 1
                bene_sum[fb] += fa
                bene_last_ts[fb] = ft

                flush_ptr += 1

            # Evict expired entries from rolling windows relative to cur_ts
            while p1h < flush_ptr and cur_ts - t_arr[p1h] > sec_1h:
                p1h += 1
            while p24h < flush_ptr and cur_ts - t_arr[p24h] > sec_24h:
                p24h += 1
            while p7d < flush_ptr and cur_ts - t_arr[p7d] > sec_7d:
                sum_7d -= a_arr[p7d]
                p7d += 1
            while p30d < flush_ptr and cur_ts - t_arr[p30d] > sec_30d:
                sum_30d -= a_arr[p30d]
                old_b = b_arr[p30d]
                bene_30d_counts[old_b] -= 1
                if bene_30d_counts[old_b] <= 0:
                    del bene_30d_counts[old_b]
                p30d += 1

            c_1h = flush_ptr - p1h
            c_24h = flush_ptr - p24h
            c_7d = flush_ptr - p7d
            c_30d = flush_ptr - p30d
            s_7d = max(0.0, sum_7d)
            s_30d = max(0.0, sum_30d)

            out["acct_prev_txn_count"][orig_idx] = hist_count
            out["acct_txn_count_1h"][orig_idx] = c_1h
            out["acct_txn_count_24h"][orig_idx] = c_24h
            out["acct_txn_count_7d"][orig_idx] = c_7d
            out["acct_txn_count_30d"][orig_idx] = c_30d
            out["acct_amount_sum_7d"][orig_idx] = s_7d
            out["acct_amount_sum_30d"][orig_idx] = s_30d
            out["acct_distinct_beneficiaries_30d"][orig_idx] = len(bene_30d_counts)
            out["acct_low_history_flag"][orig_idx] = int(hist_count < low_history_min_txns)

            if hist_count > 0:
                mid = hist_count // 2
                if hist_count % 2 == 1:
                    hist_median = sorted_amounts[mid]
                else:
                    hist_median = 0.5 * (sorted_amounts[mid - 1] + sorted_amounts[mid])

                hist_std = float(np.sqrt(welford_m2 / (hist_count - 1))) if hist_count >= 2 else 0.0

                out["acct_hist_amount_mean"][orig_idx] = welford_mean
                out["acct_hist_amount_median"][orig_idx] = hist_median
                out["acct_hist_amount_std"][orig_idx] = hist_std
                out["amount_to_acct_mean_ratio"][orig_idx] = cur_amt / max(welford_mean, 1.0)
                out["amount_to_acct_median_ratio"][orig_idx] = cur_amt / max(hist_median, 1.0)
                if hist_std > 1e-6:
                    out["acct_amount_zscore"][orig_idx] = (cur_amt - welford_mean) / hist_std
                out["acct_hist_weekend_ratio"][orig_idx] = weekend_sum / hist_count
                out["acct_hist_crossborder_ratio"][orig_idx] = crossborder_sum / hist_count
                out["acct_new_bene_ratio_hist"][orig_idx] = new_bene_events / hist_count

            if interval_cnt > 0 and last_flushed_ts is not None:
                mean_int = interval_sum / interval_cnt
                out["acct_hist_interval_mean_sec"][orig_idx] = mean_int
                cur_gap = float(cur_ts - last_flushed_ts)
                out["acct_interval_ratio"][orig_idx] = cur_gap / max(mean_int, 1.0)

            if c_30d > 0:
                rate_7d = c_7d / 7.0
                rate_30d = c_30d / 30.0
                out["acct_freq_change_7d_vs_30d"][orig_idx] = rate_7d / max(rate_30d, 1e-4)

            if s_30d > 1e-6:
                vol_7d = s_7d / 7.0
                vol_30d = s_30d / 30.0
                out["acct_volume_change_7d_vs_30d"][orig_idx] = vol_7d / max(vol_30d, 1.0)

            b_cnt = bene_count.get(cur_bene, 0)
            out["bene_prev_payments_from_acct"][orig_idx] = b_cnt
            if b_cnt > 0:
                b_total = bene_sum[cur_bene]
                b_avg = b_total / b_cnt
                out["bene_hist_total_amount_from_acct"][orig_idx] = b_total
                out["bene_hist_avg_amount_from_acct"][orig_idx] = b_avg
                out["amount_to_bene_mean_ratio"][orig_idx] = cur_amt / max(b_avg, 1.0)
                out["bene_time_since_first_sec"][orig_idx] = float(cur_ts - bene_first_ts[cur_bene])
                out["bene_time_since_last_sec"][orig_idx] = float(cur_ts - bene_last_ts[cur_bene])
                out["missing_bene_history_flag"][orig_idx] = 0
                out["calc_is_new_beneficiary"][orig_idx] = 0
            else:
                out["missing_bene_history_flag"][orig_idx] = 1
                out["calc_is_new_beneficiary"][orig_idx] = 1

    for col_name, values in out.items():
        work[col_name] = values

    logger.info("Computed %d strictly prior-only behavioural features on %d rows", len(out), n)
    return work


def get_behavioural_registry_payload() -> dict[str, Any]:
    """Export Phase 2 behavioural feature specs as a plain dictionary."""
    return {name: asdict(spec) for name, spec in FEATURE_REGISTRY.items()}