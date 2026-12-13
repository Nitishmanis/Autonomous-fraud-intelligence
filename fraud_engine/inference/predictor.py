"""Real-time and batch fraud inference service using persisted Phase 3/4 artifacts."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from data_engineering.behavioural_features import compute_behavioural_features
from fraud_engine.calibration.calibrator import ProbabilityCalibrator
from fraud_engine.ensemble.scorer import EnsembleScorer
from fraud_engine.graph.features import compute_chronological_graph_features
from fraud_engine.inference.decision_engine import BankingRiskDecisionEngine
from fraud_engine.tabular.explainability import explain_single_transaction

logger = logging.getLogger(__name__)


class FraudPredictor:
    """Loads active model artifacts and scores incoming bank transfers without leakage."""

    def __init__(
        self,
        xgb_model: Any,
        preprocessor: Any,
        feature_columns: list[str],
        iforest_bundle: Any,
        ensemble_scorer: EnsembleScorer,
        calibrator: ProbabilityCalibrator,
        decision_engine: BankingRiskDecisionEngine,
        model_version: str = "v1.0_phase4",
        feature_pipeline_version: str = "v3.0_behavioural_graph",
        history_df: pd.DataFrame | None = None,
    ) -> None:
        self.xgb_model = xgb_model
        self.preprocessor = preprocessor
        self.feature_columns = feature_columns
        self.iforest_bundle = iforest_bundle
        self.ensemble_scorer = ensemble_scorer
        self.calibrator = calibrator
        self.decision_engine = decision_engine
        self.model_version = model_version
        self.feature_pipeline_version = feature_pipeline_version
        self._history_df = (
            history_df.copy() if history_df is not None else pd.DataFrame()
        )

    @classmethod
    def from_artifacts(
        cls,
        phase4_dir: str | Path = "artifacts/phase4",
        history_df: pd.DataFrame | None = None,
    ) -> "FraudPredictor":
        """Instantiate FraudPredictor from persisted Phase 4 bundle."""
        bundle_path = Path(phase4_dir) / "phase4_active_bundle.joblib"
        if not bundle_path.exists():
            raise FileNotFoundError(
                f"Active Phase 4 model bundle not found at {bundle_path}. Run Phase 4 first."
            )
        bundle = joblib.load(bundle_path)
        return cls(
            xgb_model=bundle["xgb_model"],
            preprocessor=bundle["preprocessor"],
            feature_columns=bundle["feature_columns"],
            iforest_bundle=bundle["iforest_bundle"],
            ensemble_scorer=bundle["ensemble_scorer"],
            calibrator=bundle["calibrator"],
            decision_engine=bundle["decision_engine"],
            model_version=bundle.get("model_version", "v1.0_phase4"),
            feature_pipeline_version=bundle.get(
                "feature_pipeline_version", "v3.0_behavioural_graph"
            ),
            history_df=history_df,
        )

    def _compute_features_for_row(self, txn_row: dict[str, Any]) -> pd.DataFrame:
        """Compute strictly prior-only behavioural and graph features using account/bene history."""
        incoming = pd.DataFrame([txn_row])
        incoming["timestamp"] = pd.to_datetime(incoming["timestamp"], errors="raise", utc=True).dt.tz_localize(None)
        txn_ts = incoming["timestamp"].iloc[0]
        acct_id = str(incoming["account_id"].iloc[0])
        bene_iban = str(incoming["beneficiary_iban"].iloc[0])

        if not self._history_df.empty:
            hist = self._history_df
            hist_ts = pd.to_datetime(hist["timestamp"], errors="raise")
            if getattr(hist_ts.dt, "tz", None) is not None:
                hist_ts = hist_ts.dt.tz_convert("UTC").dt.tz_localize(None)
            mask = (hist_ts < txn_ts) & (
                (hist["account_id"] == acct_id) | (hist["beneficiary_iban"] == bene_iban)
            )
            relevant_hist = hist.loc[mask].copy()
            relevant_hist["timestamp"] = hist_ts.loc[mask]
            combined = pd.concat([relevant_hist, incoming], ignore_index=True)
        else:
            combined = incoming

        beh_df = compute_behavioural_features(combined)
        graph_df = compute_chronological_graph_features(beh_df)
        target_row = graph_df[graph_df["transaction_id"] == str(txn_row["transaction_id"])].iloc[[-1]].copy()
        target_row["anomaly_score"] = self.iforest_bundle.score_normalized(target_row)
        return target_row

    def predict_transaction(
        self,
        txn_row: dict[str, Any],
        append_to_history: bool = False,
        include_shap: bool = True,
    ) -> dict[str, Any]:
        """Score a single initiated transfer and return structured decision support payload."""
        t0 = time.perf_counter()
        row_df = self._compute_features_for_row(txn_row)

        X_row = self.preprocessor.transform(row_df[self.feature_columns])
        xgb_prob = float(self.xgb_model.predict_proba(X_row)[0, 1])
        anom_score = float(row_df["anomaly_score"].iloc[0])

        raw_ens = float(
            self.ensemble_scorer.score(
                np.array([xgb_prob]),
                np.array([anom_score]),
            )[0]
        )
        cal_prob = float(self.calibrator.transform(np.array([raw_ens]))[0])
        risk_cat, action = self.decision_engine.classify(cal_prob)

        if include_shap:
            explanations = explain_single_transaction(
                model=self.xgb_model,
                preprocessor=self.preprocessor,
                row_df=row_df,
                feature_columns=self.feature_columns,
                top_k_reasons=4,
            )
        else:
            explanations = ["SHAP explanation disabled for batch fast scoring"]

        if append_to_history:
            new_hist = pd.DataFrame([txn_row])
            new_hist["timestamp"] = pd.to_datetime(new_hist["timestamp"], utc=True).dt.tz_localize(None)
            self._history_df = pd.concat([self._history_df, new_hist], ignore_index=True)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return {
            "transaction_id": str(txn_row["transaction_id"]),
            "account_id": str(txn_row["account_id"]),
            "beneficiary_iban": str(txn_row["beneficiary_iban"]),
            "timestamp": pd.Timestamp(txn_row["timestamp"]).isoformat(),
            "tabular_probability": round(xgb_prob, 6),
            "graph_probability": None,
            "anomaly_score": round(anom_score, 6),
            "raw_ensemble_score": round(raw_ens, 6),
            "fraud_probability": round(cal_prob, 6),
            "risk_category": risk_cat,
            "recommended_action": action,
            "explanations": explanations,
            "model_version": self.model_version,
            "feature_pipeline_version": self.feature_pipeline_version,
            "inference_latency_ms": latency_ms,
        }

    def predict_precomputed_df(self, feat_df: pd.DataFrame) -> pd.DataFrame:
        """Fast batch scoring for DataFrames that already contain Phase 2+3 features."""
        work = feat_df.copy()
        if "anomaly_score" not in work.columns:
            work["anomaly_score"] = self.iforest_bundle.score_normalized(work)

        X = self.preprocessor.transform(work[self.feature_columns])
        xgb_probs = self.xgb_model.predict_proba(X)[:, 1]
        anom_scores = work["anomaly_score"].to_numpy(dtype=float)
        raw_ens = self.ensemble_scorer.score(xgb_probs, anom_scores)
        cal_probs = self.calibrator.transform(raw_ens)

        categories = []
        actions = []
        for p in cal_probs:
            cat, act = self.decision_engine.classify(float(p))
            categories.append(cat)
            actions.append(act)

        work["tabular_probability"] = xgb_probs
        work["raw_ensemble_score"] = raw_ens
        work["fraud_probability"] = cal_probs
        work["risk_category"] = categories
        work["recommended_action"] = actions
        return work
