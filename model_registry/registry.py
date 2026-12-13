"""Model Registry: champion-challenger lifecycle, human approval, activation & rollback."""

from __future__ import annotations

import shutil
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend import database as db_mod
from backend.models import Approval, AuditLog, ModelVersion
from guardrails.validators import validate_deployment_gate


def _is_simulated_demo_reviewer(reviewer: str) -> bool:
    low = (reviewer or "").lower()
    return "automated" in low or "demo" in low


def register_human_approval(
    model_id: str,
    decision: str,
    reviewer: str = "authorized_reviewer",
    comments: str = "",
    incident_id: str | None = None,
    is_simulated_demo: bool | None = None,
) -> dict[str, Any]:
    """Record human-in-the-loop approve/reject decision in SQLite."""
    if decision not in {"approved", "rejected"}:
        raise ValueError("Decision must be 'approved' or 'rejected'.")

    simulated_demo = (
        is_simulated_demo
        if is_simulated_demo is not None
        else _is_simulated_demo_reviewer(reviewer)
    )
    approval_mode = "simulated_demo" if simulated_demo else "human_review"

    db_mod.init_db()
    with db_mod.SessionLocal() as db:
        mv = db.get(ModelVersion, model_id)
        if mv is None:
            raise KeyError(f"ModelVersion '{model_id}' not found.")

        prev_status = str(mv.status or "")
        was_validated = prev_status in {"validated", "approved", "active"}

        mv.status = "approved" if decision == "approved" else "rejected"
        approval = Approval(
            approval_id=f"APR_{uuid.uuid4().hex[:10]}",
            incident_id=incident_id,
            model_id=model_id,
            decision=decision,
            reviewer=reviewer,
            comments=comments,
            decided_at=datetime.now(timezone.utc),
        )
        db.add(approval)
        db.add(
            AuditLog(
                log_id=f"LOG_{uuid.uuid4().hex[:10]}",
                actor=reviewer,
                action=f"model_{decision}",
                entity_type="model_version",
                entity_id=model_id,
                details={
                    "incident_id": incident_id,
                    "comments": comments,
                    "previous_status": prev_status,
                    "was_validated": was_validated,
                    "approval_mode": approval_mode,
                    "simulated_demo_approval": simulated_demo,
                },
            )
        )
        db.commit()
        return {
            "approval_id": approval.approval_id,
            "model_id": model_id,
            "model_version": mv.model_version,
            "decision": decision,
            "reviewer": reviewer,
            "approval_mode": approval_mode,
            "was_validated": was_validated,
        }


def activate_validated_model(
    model_id: str,
    validation_report: dict[str, Any] | None = None,
    phase4_dir: str | Path = "artifacts/phase4",
    actor: str = "deployment_gate",
    require_human_reviewer: bool = False,
) -> dict[str, Any]:
    """Atomically activate an independently validated and human-approved candidate in simulation."""
    db_mod.init_db()
    p4_path = Path(phase4_dir)
    active_bundle_path = p4_path / "phase4_active_bundle.joblib"
    backups_dir = p4_path / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    with db_mod.SessionLocal() as db:
        cand = db.get(ModelVersion, model_id)
        if cand is None:
            raise KeyError(f"ModelVersion '{model_id}' not found.")

        approval = (
            db.query(Approval)
            .filter(Approval.model_id == model_id)
            .order_by(Approval.decided_at.desc())
            .first()
        )
        approval_dict = (
            {
                "model_id": approval.model_id,
                "decision": approval.decision,
                "reviewer": approval.reviewer,
            }
            if approval
            else None
        )

        if require_human_reviewer and approval is not None and _is_simulated_demo_reviewer(approval.reviewer):
            raise PermissionError(
                f"Deployment gate blocked activation: reviewer '{approval.reviewer}' is a simulated demo reviewer, "
                "not an authorized human reviewer."
            )

        if validation_report is not None:
            val_rep = validation_report
        else:
            # Verify actual independent validation provenance (never infer from 'approved' status alone)
            val_log = (
                db.query(AuditLog)
                .filter(AuditLog.entity_id == model_id, AuditLog.action == "validate_candidate")
                .order_by(AuditLog.created_at.desc())
                .first()
            )
            apr_log = (
                db.query(AuditLog)
                .filter(AuditLog.entity_id == model_id, AuditLog.action == "model_approved")
                .order_by(AuditLog.created_at.desc())
                .first()
            )
            has_val_audit = val_log is not None and bool((val_log.details or {}).get("passed", True))
            approved_after_val = apr_log is not None and bool((apr_log.details or {}).get("was_validated", False))
            passed_independent = has_val_audit or approved_after_val or (cand.status in {"validated", "active"})
            val_rep = {"passed": passed_independent}

        ok, errs = validate_deployment_gate(
            {"model_id": cand.model_id, "model_version": cand.model_version},
            val_rep,
            approval_dict,
        )
        if not ok:
            raise PermissionError(f"Deployment gate blocked activation: {errs}")

        cand_artifact = Path(cand.artifact_path)
        if not cand_artifact.exists():
            raise FileNotFoundError(f"Candidate artifact not found: {cand_artifact}")

        # Enforce strictly one active champion at all times
        active_models = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).all()
        prev_active = None
        for cur in active_models:
            if cur.model_id == cand.model_id:
                continue
            if prev_active is None:
                prev_active = cur
                if active_bundle_path.exists():
                    backup_file = backups_dir / f"{cur.model_version}.joblib"
                    shutil.copy2(active_bundle_path, backup_file)
                    cur.artifact_path = str(backup_file)
            cur.is_active = False
            cur.status = "archived"

        shutil.copy2(cand_artifact, active_bundle_path)
        cand.is_active = True
        cand.status = "active"

        approval_mode = (
            "simulated_demo"
            if (approval is not None and _is_simulated_demo_reviewer(approval.reviewer))
            else "human_review"
        )
        db.add(
            AuditLog(
                log_id=f"LOG_{uuid.uuid4().hex[:10]}",
                actor=actor,
                action="activate_model_simulated",
                entity_type="model_version",
                entity_id=cand.model_id,
                details={
                    "model_version": cand.model_version,
                    "previous_model_id": prev_active.model_id if prev_active else None,
                    "approval_mode": approval_mode,
                    "reviewer": approval.reviewer if approval else None,
                    "simulated": True,
                },
            )
        )
        db.commit()
        return {
            "activated_model_id": cand.model_id,
            "activated_model_version": cand.model_version,
            "previous_model_id": prev_active.model_id if prev_active else None,
            "active_bundle_path": str(active_bundle_path),
            "approval_mode": approval_mode,
            "simulated": True,
        }


def rollback_to_model(
    target_model_id: str,
    phase4_dir: str | Path = "artifacts/phase4",
    actor: str = "authorized_operator",
    reason: str = "Post-activation regression rollback",
) -> dict[str, Any]:
    """Rollback simulated active model to a prior archived/approved model version."""
    db_mod.init_db()
    p4_path = Path(phase4_dir)
    active_bundle_path = p4_path / "phase4_active_bundle.joblib"
    backups_dir = p4_path / "backups"
    backups_dir.mkdir(parents=True, exist_ok=True)

    with db_mod.SessionLocal() as db:
        target = db.get(ModelVersion, target_model_id)
        if target is None:
            raise KeyError(f"Target ModelVersion '{target_model_id}' not found.")

        if target.status in {"rejected", "experimental"}:
            raise PermissionError(
                f"Rollback blocked: target model '{target_model_id}' has status '{target.status}' "
                "(only archived, validated, approved, or active models can be restored)."
            )

        target_artifact = Path(target.artifact_path)
        if not target_artifact.exists():
            raise FileNotFoundError(f"Backup artifact not found for rollback: {target_artifact}")

        # Enforce strictly one active champion at all times
        active_models = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).all()
        current_active = None
        for cur in active_models:
            if cur.model_id == target.model_id:
                continue
            if current_active is None:
                current_active = cur
                if active_bundle_path.exists():
                    backup_file = backups_dir / f"{cur.model_version}.joblib"
                    shutil.copy2(active_bundle_path, backup_file)
                    cur.artifact_path = str(backup_file)
            cur.is_active = False
            cur.status = "archived"

        shutil.copy2(target_artifact, active_bundle_path)
        target.is_active = True
        target.status = "active"

        db.add(
            AuditLog(
                log_id=f"LOG_{uuid.uuid4().hex[:10]}",
                actor=actor,
                action="rollback_model_simulated",
                entity_type="model_version",
                entity_id=target.model_id,
                details={
                    "rolled_back_from": current_active.model_id if current_active else None,
                    "reason": reason,
                    "simulated": True,
                },
            )
        )
        db.commit()
        return {
            "active_model_id": target.model_id,
            "active_model_version": target.model_version,
            "rolled_back_from": current_active.model_id if current_active else None,
            "reason": reason,
            "simulated": True,
        }