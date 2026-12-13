"""Agent 3: Experimentation Agent executing real ML experiments within budgets."""

from __future__ import annotations

import time
from typing import Any

import pandas as pd

from agents.diagnostic.agent import _log_agent_and_tools
from agents.tools.experimentation_tools import ExperimentationToolbox
from experimentation.configurations import HypothesisSpec
from knowledge_base.ingestion import ingest_dynamic_record


def run_experimentation_agent(
    incident_id: str,
    hypotheses: list[dict[str, Any]],
    iteration: int,
    remaining_experiments: int,
    profile: str = "lightweight",
    phase4_dir: str = "artifacts/phase4",
    experiments_dir: str = "artifacts/experiments",
    acceptance_cfg: dict[str, Any] | None = None,
    partitions: dict[str, pd.DataFrame] | None = None,
    chroma_dir: str = "artifacts/chroma_db",
) -> list[dict[str, Any]]:
    """Execute validated hypotheses sequentially within the remaining experiment budget."""
    t0 = time.perf_counter()
    toolbox = ExperimentationToolbox(
        profile=profile,
        phase4_dir=phase4_dir,
        experiments_dir=experiments_dir,
        acceptance_cfg=acceptance_cfg,
        partitions=partitions,
    )
    toolbox.prepare_dataset()

    results: list[dict[str, Any]] = []
    budget_left = remaining_experiments

    for h_dict in hypotheses:
        if budget_left <= 0:
            break
        hyp = HypothesisSpec.model_validate(h_dict)
        v_check = toolbox.validate_experiment_config(hyp.experimental_config.model_dump())
        if not v_check["valid"]:
            results.append(
                {
                    "experiment_id": "SKIPPED",
                    "incident_id": incident_id,
                    "hypothesis_id": hyp.hypothesis_id,
                    "iteration": iteration,
                    "status": "rejected_by_guardrail",
                    "feasible": False,
                    "constraint_violations": v_check["errors"],
                }
            )
            continue

        res = toolbox.execute_hypothesis_experiment(
            incident_id=incident_id,
            hypothesis=hyp,
            iteration=iteration,
        )
        results.append(res)
        budget_left -= 1

        try:
            ingest_dynamic_record(
                record_id=f"exp_{res['experiment_id']}",
                text=(
                    f"Experiment {res['experiment_id']} (op={res.get('operation')}, "
                    f"status={res['status']}): recall_delta={res.get('metric_differences', {}).get('recall_delta')}, "
                    f"fpr={res.get('candidate_metrics', {}).get('false_positive_rate')}."
                ),
                doc_type="experiment_summary",
                topic="historical_memory",
                chroma_dir=chroma_dir,
            )
        except Exception:
            pass

    duration = time.perf_counter() - t0
    _log_agent_and_tools(
        incident_id=incident_id,
        agent_name="experimentation_agent",
        node_name="experimentation_agent",
        tool_trace=toolbox.tool_trace,
        llm_meta={"prompt_tokens": 0, "completion_tokens": 0, "cost_usd": 0.0},
        duration_sec=duration,
        summary=f"Executed {len(results)} experiments in iteration {iteration}.",
    )
    return results
