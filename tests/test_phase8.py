"""Tests for Phase 8: Independent holdout validation, activation, rollback & FastAPI."""

from __future__ import annotations

import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend import database as db_mod
from backend.app import app
from backend.models import ModelVersion
from knowledge_base.ingestion import ingest_knowledge_directory
from model_registry.registry import (
    activate_validated_model,
    register_human_approval,
    rollback_to_model,
)
from model_registry.validation import run_independent_holdout_validation
from tests.test_phase6 import _build_test_environment


def test_independent_validation_activation_and_rollback(tmp_path: Path, monkeypatch) -> None:
    splits, _, p4_dir = _build_test_environment(tmp_path, monkeypatch)

    champ_id = f"MDL_{uuid.uuid4().hex[:8]}"
    cand_id = f"MDL_{uuid.uuid4().hex[:8]}"
    bundle_src = p4_dir / "phase4_active_bundle.joblib"
    cand_bundle_copy = tmp_path / "cand_bundle.joblib"
    cand_bundle_copy.write_bytes(bundle_src.read_bytes())

    with db_mod.SessionLocal() as db:
        db.add(
            ModelVersion(
                model_id=champ_id,
                model_version="v1.0_test",
                model_type="champion",
                status="active",
                training_dataset="SynSEPA_test",
                feature_pipeline_version="v3.0_test",
                artifact_path=str(bundle_src),
                is_active=True,
            )
        )
        db.add(
            ModelVersion(
                model_id=cand_id,
                model_version="v1.1_cand",
                model_type="candidate",
                status="candidate",
                training_dataset="SynSEPA_test",
                feature_pipeline_version="v3.0_test",
                artifact_path=str(cand_bundle_copy),
                is_active=False,
            )
        )
        db.commit()

    val_rep = run_independent_holdout_validation(
        candidate_model_id=cand_id,
        candidate_artifact_path=cand_bundle_copy,
        phase4_dir=str(p4_dir),
        acceptance_cfg={
            "max_permitted_fpr": 0.15,
            "max_review_workload_per_10k": 2500.0,
            "max_segment_recall_drop": 0.25,
        },
        holdout_df=splits.holdout_test,
    )
    assert val_rep["leakage_check_passed"] is True
    assert val_rep["reproducibility_check_passed"] is True
    assert val_rep["passed"] is True

    # Activation before approval must be blocked by deployment guardrail
    with pytest.raises(PermissionError):
        activate_validated_model(cand_id, validation_report=val_rep, phase4_dir=p4_dir)

    register_human_approval(cand_id, "approved", reviewer="lead_validator")
    act = activate_validated_model(cand_id, validation_report=val_rep, phase4_dir=p4_dir)
    assert act["activated_model_id"] == cand_id

    rb = rollback_to_model(champ_id, phase4_dir=p4_dir, reason="Unit test rollback check")
    assert rb["active_model_id"] == champ_id


def test_fastapi_knowledge_and_investigation_endpoints(tmp_path: Path, monkeypatch) -> None:
    _build_test_environment(tmp_path, monkeypatch)
    chroma_dir = tmp_path / "chroma_api"
    ingest_knowledge_directory(
        docs_dir="knowledge_base/documents",
        chroma_dir=chroma_dir,
        prefer_offline_hash=True,
    )

    monkeypatch.setenv("API_SECRET_KEY", "secret-key")
    with TestClient(app) as client:
        inv_res = client.get("/investigations")
        assert inv_res.status_code == 200

        models_res = client.get("/models")
        assert models_res.status_code == 200
