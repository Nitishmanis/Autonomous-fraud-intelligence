"""Isolated ML experimentation tools for Agent 3 (Experimentation Agent)."""

from __future__ import annotations

from typing import Any

import pandas as pd

from experimentation.configurations import HypothesisSpec
from experimentation.runner import load_development_partitions, run_controlled_experiment
from guardrails.validators import validate_experiment_config, validate_tool_access


class ExperimentationToolbox:
    """Exposes deterministic, isolated ML experimentation primitives to Agent 3."""

    def __init__(
        self,
        profile: str = "lightweight",
        phase4_dir: str = "artifacts/phase4",
        experiments_dir: str = "artifacts/experiments",
        acceptance_cfg: dict[str, Any] | None = None,
        partitions: dict[str, pd.DataFrame] | None = None,
    ) -> None:
        self.profile = profile
        self.phase4_dir = phase4_dir
        self.experiments_dir = experiments_dir
        self.acceptance_cfg = acceptance_cfg or {}
        self._partitions = partitions
        self.tool_trace: list[dict[str, Any]] = []

    def _record(self, tool_name: str, args: dict[str, Any], result: Any) -> Any:
        validate_tool_access("experimentation_agent", tool_name)
        self.tool_trace.append({"tool": tool_name, "args": args})
        return result

    def validate_experiment_config(self, config: dict[str, Any]) -> dict[str, Any]:
        ok, errs = validate_experiment_config(config)
        return self._record("validate_experiment_config", {"operation": config.get("operation")}, {"valid": ok, "errors": errs})

    def prepare_dataset(self) -> dict[str, Any]:
        if self._partitions is None:
            self._partitions = load_development_partitions(profile=self.profile)
        summary = {k: int(len(v)) for k, v in self._partitions.items()}
        return self._record("prepare_dataset", {"profile": self.profile}, summary)

    def execute_hypothesis_experiment(
        self,
        incident_id: str,
        hypothesis: HypothesisSpec,
        iteration: int,
    ) -> dict[str, Any]:
        """Dispatch approved ML training/tuning/threshold/calibration tool calls."""
        op = hypothesis.experimental_config.operation
        tool_map = {
            "retrain_recent_mature": "train_xgboost_model",
            "tune_xgboost": "tune_hyperparameters",
            "optuna_tune_xgboost": "tune_hyperparameters",
            "adjust_class_weight": "train_xgboost_model",
            "remove_unstable_features": "generate_approved_features",
            "adjust_threshold": "adjust_threshold",
            "calibrate_probabilities": "calibrate_probabilities",
            "modify_ensemble_weights": "update_ensemble_weights",
            "retrain_isolation_forest": "train_isolation_forest",
        }
        mapped_tool = tool_map.get(op, "train_xgboost_model")
        self._record(mapped_tool, {"hypothesis_id": hypothesis.hypothesis_id, "operation": op}, {"started": True})

        if self._partitions is None:
            self.prepare_dataset()

        result = run_controlled_experiment(
            incident_id=incident_id,
            hypothesis=hypothesis,
            iteration=iteration,
            profile=self.profile,
            phase4_dir=self.phase4_dir,
            experiments_dir=self.experiments_dir,
            acceptance_cfg=self.acceptance_cfg,
            partitions=self._partitions,
        )
        self._record("evaluate_candidate_model", {"experiment_id": result["experiment_id"]}, result.get("candidate_metrics"))
        self._record("compare_with_baseline", {"experiment_id": result["experiment_id"]}, result.get("metric_differences"))
        self._record("save_experiment_results", {"experiment_id": result["experiment_id"]}, {"status": result["status"]})
        if result.get("feasible") and result.get("status") == "completed_feasible_improved":
            self._record("register_candidate_model", {"model_id": result.get("candidate_model_id")}, {"registered": True})
        return result
