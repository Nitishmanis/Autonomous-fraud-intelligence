"""CLI & programmatic runner for Phase 6-8 autonomous multi-agent workflow."""

from __future__ import annotations

import argparse
import json
import logging
import uuid
from pathlib import Path
from typing import Any

import yaml

from agents.llm_gateway import LLMGateway, LLMGatewayConfig
from backend import database as db_mod
from backend.models import Alert
from orchestration.graph import build_investigation_graph

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)


def run_autonomous_investigation(
    incident_id: str | None = None,
    alert_payload: dict[str, Any] | None = None,
    profile: str = "lightweight",
    auto_approve: bool = False,
    max_iterations: int | None = None,
    max_experiments: int | None = None,
    config_path: str | Path = "configs/phase6_8.yaml",
) -> dict[str, Any]:
    """Execute the 3-agent LangGraph investigation workflow on Scenario 5 / active alert."""
    cfg = yaml.safe_load(Path(config_path).read_text(encoding="utf-8"))
    orch_cfg = cfg["orchestration"]
    acc_cfg = cfg["acceptance_criteria"]
    llm_cfg = cfg["llm_gateway"]

    inc_id = incident_id or f"INC_{uuid.uuid4().hex[:10]}"
    db_mod.init_db()

    if alert_payload is None:
        with db_mod.SessionLocal() as db:
            open_alert = (
                db.query(Alert)
                .filter(Alert.status == "open")
                .order_by(Alert.created_at.desc())
                .first()
            )
            if open_alert is not None:
                alert_payload = {
                    "alert_id": open_alert.alert_id,
                    "alert_type": open_alert.alert_type,
                    "severity": open_alert.severity,
                    "affected_segment": open_alert.affected_segment,
                    "summary": open_alert.summary,
                }
            else:
                alert_payload = {
                    "alert_id": f"ALT_{uuid.uuid4().hex[:8]}",
                    "alert_type": "recall_degradation",
                    "severity": "high",
                    "affected_segment": "fraud_type:invoice",
                    "summary": "Simulated emerging APP fraud degradation incident.",
                }

    gateway = LLMGateway(
        LLMGatewayConfig(
            provider=llm_cfg["provider"],
            model=llm_cfg["model"],
            fallback_provider=llm_cfg["fallback_provider"],
            temperature=llm_cfg["temperature"],
            timeout_seconds=llm_cfg["timeout_seconds"],
            max_retries=llm_cfg["max_retries"],
            base_retry_delay_seconds=llm_cfg["base_retry_delay_seconds"],
            max_llm_calls=llm_cfg["max_llm_calls"],
            max_total_tokens=llm_cfg["max_total_tokens"],
            max_api_cost_usd=llm_cfg["max_api_cost_usd"],
        )
    )

    graph = build_investigation_graph(
        llm_gateway=gateway,
        phase4_dir=cfg["paths"]["phase4_artifacts_dir"],
        experiments_dir=cfg["paths"]["experiments_artifacts_dir"],
        chroma_dir=cfg["paths"]["chroma_dir"],
        checkpoints_db=cfg["paths"]["checkpoints_db"],
    )

    initial_state = {
        "incident_id": inc_id,
        "profile": profile,
        "monitoring_alert": alert_payload,
        "iteration_number": 0,
        "remaining_budget": {
            "iterations_left": int(max_iterations or orch_cfg["max_iterations"]),
            "experiments_left": int(max_experiments or orch_cfg["max_experiments"]),
        },
        "acceptance_criteria": acc_cfg,
        "auto_approve": auto_approve,
        "cancelled": False,
        "historical_hypotheses": [],
        "experimental_results": [],
        "events_log": [],
        "error_records": [],
    }

    thread_cfg = {"configurable": {"thread_id": inc_id}}
    final_state = graph.invoke(initial_state, config=thread_cfg)

    out_dir = Path(cfg["paths"]["phase6_8_artifacts_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)
    out_file = out_dir / f"investigation_{inc_id}.json"
    serializable = {
        k: v
        for k, v in final_state.items()
        if k
        in {
            "incident_id",
            "workflow_status",
            "current_node",
            "iteration_number",
            "remaining_budget",
            "diagnostic_report",
            "retrieved_evidence",
            "historical_hypotheses",
            "experimental_results",
            "best_candidate",
            "validation_status",
            "approval_status",
            "final_report",
            "events_log",
        }
    }
    out_file.write_text(json.dumps(serializable, indent=2), encoding="utf-8")
    logger.info("Investigation %s finished with status=%s", inc_id, final_state.get("workflow_status"))
    return serializable


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Phase 6-8 Autonomous Investigation")
    parser.add_argument("--profile", choices=["lightweight", "full"], default="lightweight")
    parser.add_argument("--auto-approve", action="store_true", help="Auto-approve validated candidate for demo")
    parser.add_argument("--max-iterations", type=int, default=2)
    parser.add_argument("--max-experiments", type=int, default=6)
    args = parser.parse_args()
    run_autonomous_investigation(
        profile=args.profile,
        auto_approve=args.auto_approve,
        max_iterations=args.max_iterations,
        max_experiments=args.max_experiments,
    )


if __name__ == "__main__":
    main()
