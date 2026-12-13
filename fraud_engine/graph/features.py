"""Strictly prior-only chronological graph features using incremental DSU & edge tracking."""

from __future__ import annotations

import logging
from collections import defaultdict

import numpy as np
import pandas as pd

from data_engineering.features import FEATURE_REGISTRY, FeatureSpec

logger = logging.getLogger(__name__)

GRAPH_FEATURE_SPECS: dict[str, FeatureSpec] = {
    "graph_sender_out_degree": FeatureSpec(
        name="graph_sender_out_degree",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Distinct beneficiaries paid by sender strictly prior to timestamp.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_beneficiary_in_degree": FeatureSpec(
        name="graph_beneficiary_in_degree",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Distinct senders connected to beneficiary strictly prior to timestamp.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_edge_tx_count": FeatureSpec(
        name="graph_edge_tx_count",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Prior transfer count on the directed (sender, beneficiary) edge.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_edge_hist_amount_sum": FeatureSpec(
        name="graph_edge_hist_amount_sum",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Cumulative prior EUR transferred along the (sender, beneficiary) edge.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_edge_hist_amount_avg": FeatureSpec(
        name="graph_edge_hist_amount_avg",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Historical mean EUR along the (sender, beneficiary) edge.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_sender_shared_bene_count": FeatureSpec(
        name="graph_sender_shared_bene_count",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Count of sender's prior beneficiaries also paid by >= 1 other sender before t.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_component_size": FeatureSpec(
        name="graph_component_size",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Connected component node count (senders + beneficiaries) prior to t.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
    "graph_component_tx_volume": FeatureSpec(
        name="graph_component_tx_volume",
        dtype="numeric",
        category="graph_historical",
        calculation_method="Historical EUR volume across sender/beneficiary connected components prior to t.",
        available_at_prediction_time=True,
        shortcut_risk="low",
    ),
}

FEATURE_REGISTRY.update(GRAPH_FEATURE_SPECS)

GRAPH_NUMERIC_FEATURES: tuple[str, ...] = tuple(GRAPH_FEATURE_SPECS.keys())


class _IncrementalGraphDSU:
    """Disjoint Set Union tracking component size and historical volume in O(alpha(N))."""

    def __init__(self, num_nodes: int) -> None:
        self.parent = list(range(num_nodes))
        self.size = [1] * num_nodes
        self.volume = [0.0] * num_nodes
        self.active = [False] * num_nodes

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union_and_add_volume(self, u: int, v: int, amount: float) -> None:
        self.active[u] = True
        self.active[v] = True
        ru = self.find(u)
        rv = self.find(v)
        if ru == rv:
            self.volume[ru] += amount
            return
        if self.size[ru] < self.size[rv]:
            ru, rv = rv, ru
        self.parent[rv] = ru
        self.size[ru] += self.size[rv]
        self.volume[ru] += self.volume[rv] + amount

    def component_stats(self, x: int) -> tuple[int, float]:
        if not self.active[x]:
            return 0, 0.0
        r = self.find(x)
        return self.size[r], self.volume[r]


def compute_chronological_graph_features(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly prior-only historical graph features in chronological order.

    Uses a strict timestamp barrier so transactions at identical timestamps do not
    observe each other's edges or component merges.
    """
    work = df.copy()
    work["timestamp"] = pd.to_datetime(work["timestamp"], errors="raise")
    work = work.sort_values(["timestamp", "transaction_id"], kind="mergesort").reset_index(
        drop=True
    )
    n = len(work)
    if n == 0:
        for col in GRAPH_NUMERIC_FEATURES:
            work[col] = np.array([], dtype=np.float64)
        return work

    ts_sec = (work["timestamp"].astype("int64") // 1_000_000_000).to_numpy()
    amounts = work["amount"].to_numpy(dtype=np.float64)

    sender_codes, unique_senders = pd.factorize(work["account_id"], sort=False)
    bene_codes, _ = pd.factorize(work["beneficiary_iban"], sort=False)
    n_senders = len(unique_senders)
    n_benes = int(bene_codes.max()) + 1 if n > 0 else 0

    # Node IDs in DSU: senders [0 .. n_senders-1], beneficiaries [n_senders .. n_senders+n_benes-1]
    dsu = _IncrementalGraphDSU(n_senders + n_benes)

    sender_benes: dict[int, set[int]] = defaultdict(set)
    bene_senders: dict[int, set[int]] = defaultdict(set)
    edge_count: dict[tuple[int, int], int] = defaultdict(int)
    edge_sum: dict[tuple[int, int], float] = defaultdict(float)

    out_deg = np.zeros(n, dtype=np.int32)
    in_deg = np.zeros(n, dtype=np.int32)
    e_cnt = np.zeros(n, dtype=np.int32)
    e_sum = np.zeros(n, dtype=np.float64)
    e_avg = np.zeros(n, dtype=np.float64)
    shared_cnt = np.zeros(n, dtype=np.int32)
    comp_size = np.zeros(n, dtype=np.int32)
    comp_vol = np.zeros(n, dtype=np.float64)

    pending: list[tuple[int, int, float]] = []
    last_ts = -1

    def _flush_pending() -> None:
        for s_c, b_c, amt in pending:
            sender_benes[s_c].add(b_c)
            bene_senders[b_c].add(s_c)
            edge_key = (s_c, b_c)
            edge_count[edge_key] += 1
            edge_sum[edge_key] += amt
            dsu.union_and_add_volume(s_c, n_senders + b_c, amt)
        pending.clear()

    for idx in range(n):
        cur_ts = int(ts_sec[idx])
        if cur_ts > last_ts and pending:
            _flush_pending()
        last_ts = cur_ts

        s_c = int(sender_codes[idx])
        b_c = int(bene_codes[idx])
        amt = float(amounts[idx])

        s_neighbors = sender_benes.get(s_c)
        b_neighbors = bene_senders.get(b_c)
        out_deg[idx] = len(s_neighbors) if s_neighbors is not None else 0
        in_deg[idx] = len(b_neighbors) if b_neighbors is not None else 0

        ek = (s_c, b_c)
        cnt = edge_count.get(ek, 0)
        tot = edge_sum.get(ek, 0.0)
        e_cnt[idx] = cnt
        e_sum[idx] = tot
        e_avg[idx] = (tot / cnt) if cnt > 0 else 0.0

        if s_neighbors:
            shared = 0
            for nb in s_neighbors:
                if len(bene_senders[nb]) >= 2:
                    shared += 1
            shared_cnt[idx] = shared

        s_comp_sz, s_comp_vol = dsu.component_stats(s_c)
        b_comp_sz, b_comp_vol = dsu.component_stats(n_senders + b_c)
        if s_comp_sz > 0 and b_comp_sz > 0:
            if dsu.find(s_c) == dsu.find(n_senders + b_c):
                comp_size[idx] = s_comp_sz
                comp_vol[idx] = s_comp_vol
            else:
                comp_size[idx] = s_comp_sz + b_comp_sz
                comp_vol[idx] = s_comp_vol + b_comp_vol
        elif s_comp_sz > 0:
            comp_size[idx] = s_comp_sz
            comp_vol[idx] = s_comp_vol
        elif b_comp_sz > 0:
            comp_size[idx] = b_comp_sz
            comp_vol[idx] = b_comp_vol

        pending.append((s_c, b_c, amt))

    work["graph_sender_out_degree"] = out_deg
    work["graph_beneficiary_in_degree"] = in_deg
    work["graph_edge_tx_count"] = e_cnt
    work["graph_edge_hist_amount_sum"] = e_sum
    work["graph_edge_hist_amount_avg"] = e_avg
    work["graph_sender_shared_bene_count"] = shared_cnt
    work["graph_component_size"] = comp_size
    work["graph_component_tx_volume"] = comp_vol

    logger.info("Computed %d strictly prior-only chronological graph features on %d rows", 8, n)
    return work
