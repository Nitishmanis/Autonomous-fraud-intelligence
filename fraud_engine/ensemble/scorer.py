"""Configurable weighted and stacking ensemble scorer for banking fraud detection."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

logger = logging.getLogger(__name__)

EnsembleStrategy = Literal["xgb_only", "weighted", "stacking"]


@dataclass
class EnsembleConfig:
    """Weights and strategy configuration for combining fraud detection models."""

    strategy: EnsembleStrategy = "weighted"
    weights: dict[str, float] = field(
        default_factory=lambda: {"xgboost": 0.85, "isolation_forest": 0.15, "graphsage": 0.0}
    )

    def normalized_weights(self, has_graphsage: bool = False) -> dict[str, float]:
        """Return active component weights normalized to sum to 1.0."""
        active = {
            "xgboost": max(0.0, float(self.weights.get("xgboost", 1.0))),
            "isolation_forest": max(0.0, float(self.weights.get("isolation_forest", 0.0))),
        }
        if has_graphsage:
            active["graphsage"] = max(0.0, float(self.weights.get("graphsage", 0.0)))

        total = sum(active.values())
        if total <= 0.0:
            return {"xgboost": 1.0, "isolation_forest": 0.0}
        return {k: v / total for k, v in active.items()}


class EnsembleScorer:
    """Combines tabular, anomaly, and optional graph probabilities into a raw ensemble score."""

    def __init__(
        self,
        config: EnsembleConfig | None = None,
        stacking_model: LogisticRegression | None = None,
        has_graphsage: bool = False,
    ) -> None:
        self.config = config or EnsembleConfig()
        self.stacking_model = stacking_model
        self.has_graphsage = has_graphsage

    def _build_component_matrix(
        self,
        xgb_probs: np.ndarray,
        anomaly_scores: np.ndarray,
        graph_probs: np.ndarray | None = None,
    ) -> np.ndarray:
        cols = [
            np.asarray(xgb_probs, dtype=np.float64),
            np.asarray(anomaly_scores, dtype=np.float64),
        ]
        if self.has_graphsage and graph_probs is not None:
            cols.append(np.asarray(graph_probs, dtype=np.float64))
        return np.column_stack(cols)

    def score(
        self,
        xgb_probs: np.ndarray,
        anomaly_scores: np.ndarray,
        graph_probs: np.ndarray | None = None,
    ) -> np.ndarray:
        """Compute uncalibrated ensemble fraud scores in [0, 1]."""
        xgb_arr = np.clip(np.asarray(xgb_probs, dtype=np.float64), 0.0, 1.0)
        anom_arr = np.clip(np.asarray(anomaly_scores, dtype=np.float64), 0.0, 1.0)

        if self.config.strategy == "xgb_only":
            return xgb_arr

        if self.config.strategy == "stacking" and self.stacking_model is not None:
            X_stack = self._build_component_matrix(xgb_arr, anom_arr, graph_probs)
            return np.clip(self.stacking_model.predict_proba(X_stack)[:, 1], 0.0, 1.0)

        use_graph = self.has_graphsage and graph_probs is not None
        w = self.config.normalized_weights(has_graphsage=use_graph)
        score = w["xgboost"] * xgb_arr + w["isolation_forest"] * anom_arr
        if use_graph and graph_probs is not None:
            score = score + w.get("graphsage", 0.0) * np.clip(
                np.asarray(graph_probs, dtype=np.float64), 0.0, 1.0
            )
        return np.clip(score, 0.0, 1.0)


def select_best_ensemble_on_validation(
    y_val: np.ndarray,
    xgb_val: np.ndarray,
    anomaly_val: np.ndarray,
    initial_weights: dict[str, float] | None = None,
    graph_val: np.ndarray | None = None,
    min_xgb_weight: float = 0.70,
    random_seed: int = 42,
) -> tuple[EnsembleScorer, dict[str, Any]]:
    """Compare xgb_only, initial weighted, grid-searched weighted, and chronological OOF stacking.

    Uses strictly chronological forward-chaining for stacking (zero future-row leakage)
    and evaluates all candidate strategies on the exact same forward-evaluated validation
    slice, selecting the highest PR-AUC (breaking ties by lowest Brier score).
    """
    y_arr = np.asarray(y_val, dtype=int)
    xgb_arr = np.asarray(xgb_val, dtype=np.float64)
    anom_arr = np.asarray(anomaly_val, dtype=np.float64)
    graph_arr = np.asarray(graph_val, dtype=np.float64) if graph_val is not None else None
    has_graph = graph_arr is not None
    n = len(y_arr)

    candidates: list[tuple[str, EnsembleScorer, np.ndarray]] = []

    # 1. XGBoost only
    xgb_scorer = EnsembleScorer(EnsembleConfig(strategy="xgb_only"), has_graphsage=has_graph)
    candidates.append(("xgb_only", xgb_scorer, xgb_scorer.score(xgb_arr, anom_arr, graph_arr)))

    # 2. Configured initial weights
    init_cfg = EnsembleConfig(
        strategy="weighted",
        weights=initial_weights or {"xgboost": 0.85, "isolation_forest": 0.15, "graphsage": 0.0},
    )
    init_scorer = EnsembleScorer(init_cfg, has_graphsage=has_graph)
    candidates.append(
        ("initial_weighted", init_scorer, init_scorer.score(xgb_arr, anom_arr, graph_arr))
    )

    # 3. Chronological forward-chaining OOF Logistic Stacking
    eval_mask = np.ones(n, dtype=bool)
    if n >= 10 and len(np.unique(y_arr)) == 2 and int((y_arr == 1).sum()) >= 4:
        X_stack = np.column_stack([xgb_arr, anom_arr] + ([graph_arr] if has_graph else []))
        oof_preds = np.full(n, np.nan, dtype=np.float64)
        stack_mask = np.zeros(n, dtype=bool)
        blocks = np.array_split(np.arange(n), 5)

        for k in range(1, len(blocks)):
            tr_idx = np.concatenate(blocks[:k])
            te_idx = blocks[k]
            if len(te_idx) == 0:
                continue
            y_tr = y_arr[tr_idx]
            if len(np.unique(y_tr)) < 2 or int((y_tr == 1).sum()) < 2:
                continue
            clf = LogisticRegression(C=1.0, max_iter=500, random_state=random_seed)
            clf.fit(X_stack[tr_idx], y_tr)
            oof_preds[te_idx] = clf.predict_proba(X_stack[te_idx])[:, 1]
            stack_mask[te_idx] = True

        if stack_mask.any() and len(np.unique(y_arr[stack_mask])) == 2:
            eval_mask = stack_mask
            final_stack = LogisticRegression(C=1.0, max_iter=500, random_state=random_seed)
            final_stack.fit(X_stack, y_arr)
            stack_scorer = EnsembleScorer(
                EnsembleConfig(strategy="stacking"),
                stacking_model=final_stack,
                has_graphsage=has_graph,
            )
            candidates.append(("logistic_stacking_oof", stack_scorer, oof_preds))

    # 4. Grid search over XGBoost vs Isolation Forest weights on the exact same eval_mask
    y_eval = y_arr[eval_mask]
    best_grid_w = 1.0
    best_grid_ap = -1.0
    for w_xgb in np.linspace(min_xgb_weight, 1.0, 7):
        w_anom = 1.0 - float(w_xgb)
        blended = float(w_xgb) * xgb_arr[eval_mask] + w_anom * anom_arr[eval_mask]
        ap = float(average_precision_score(y_eval, blended)) if len(np.unique(y_eval)) == 2 else 0.0
        if ap > best_grid_ap:
            best_grid_ap = ap
            best_grid_w = float(w_xgb)

    opt_cfg = EnsembleConfig(
        strategy="weighted",
        weights={
            "xgboost": round(best_grid_w, 4),
            "isolation_forest": round(1.0 - best_grid_w, 4),
            "graphsage": 0.0,
        },
    )
    opt_scorer = EnsembleScorer(opt_cfg, has_graphsage=has_graph)
    candidates.append(
        ("optimized_weighted", opt_scorer, opt_scorer.score(xgb_arr, anom_arr, graph_arr))
    )

    comparison: dict[str, dict[str, float | None]] = {}
    best_name = "xgb_only"
    best_scorer = xgb_scorer
    best_score_tuple = (-1.0, -1.0)

    has_both = len(np.unique(y_eval)) == 2
    for name, scorer, preds in candidates:
        p_eval = np.clip(preds[eval_mask], 0.0, 1.0)
        ap = float(average_precision_score(y_eval, p_eval)) if has_both else 0.0
        auc = float(roc_auc_score(y_eval, p_eval)) if has_both else None
        brier = float(brier_score_loss(y_eval, p_eval))
        comparison[name] = {
            "average_precision": round(ap, 6),
            "roc_auc": round(auc, 6) if auc is not None else None,
            "brier_score": round(brier, 6),
        }
        rank_tuple = (round(ap, 6), -round(brier, 6))
        if rank_tuple > best_score_tuple:
            best_score_tuple = rank_tuple
            best_name = name
            best_scorer = scorer

    summary = {
        "selected_strategy": best_name,
        "selected_weights": best_scorer.config.normalized_weights(has_graphsage=has_graph),
        "evaluation_protocol": "chronological_forward_chaining",
        "evaluated_samples": int(np.sum(eval_mask)),
        "candidates": comparison,
    }
    logger.info("Ensemble selection chose '%s': %s", best_name, comparison[best_name])
    return best_scorer, summary