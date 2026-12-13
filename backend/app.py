"""FastAPI backend for banking fraud prediction, account intelligence, and monitoring."""

from __future__ import annotations

import json
import logging
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import BackgroundTasks, Depends, FastAPI, HTTPException, Query, status
from fastapi.responses import StreamingResponse
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.database import get_db, init_db
from backend.models import (
    Account,
    AgentRun,
    Alert,
    AuditLog,
    Beneficiary,
    ConfirmedLabel,
    DiagnosticReport,
    DriftReport,
    Experiment,
    ExperimentMetric,
    Hypothesis,
    Investigation,
    ModelVersion,
    MonitoringMetric,
    Prediction,
    ResearchReport,
    Transaction,
)
from backend.schemas import (
    ConfirmedLabelIn,
    DatasetImportIn,
    InvestigationStartIn,
    KnowledgeDocumentIn,
    KnowledgeSearchIn,
    ModelDecisionIn,
    MonitoringRunIn,
    PredictionOut,
    RollbackIn,
    TransactionBatchIn,
    TransactionIn,
)
from backend.security import require_api_key
from fraud_engine.inference.predictor import FraudPredictor

logger = logging.getLogger(__name__)


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def _load_predictor_if_available() -> FraudPredictor | None:
    bundle_path = Path("artifacts/phase4/phase4_active_bundle.joblib")
    if not bundle_path.exists():
        logger.warning("Phase 4 model bundle not found at %s; /predict disabled until trained.", bundle_path)
        return None
    try:
        return FraudPredictor.from_artifacts("artifacts/phase4")
    except Exception as exc:  # pragma: no cover
        logger.exception("Failed to load Phase 4 predictor: %s", exc)
        return None


@asynccontextmanager
async def lifespan(app: FastAPI):
    init_db()
    if getattr(app.state, "predictor", None) is None:
        app.state.predictor = _load_predictor_if_available()
    yield


app = FastAPI(
    title="Autonomous Adaptive Banking Fraud Detection API",
    version="0.4.0",
    description=(
        "Simulated banking fraud detection, account/beneficiary intelligence, "
        "and continuous monitoring API for SynSEPA APP fraud research."
    ),
    lifespan=lifespan,
)


def _get_predictor() -> FraudPredictor:
    pred = getattr(app.state, "predictor", None)
    if pred is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Active fraud prediction model is not loaded. Run Phase 4 pipeline first.",
        )
    return pred


def _upsert_account_and_beneficiary(db: Session, txn: TransactionIn) -> str:
    acct = db.get(Account, txn.account_id)
    if acct is None:
        acct = Account(
            account_id=txn.account_id,
            persona=txn.persona,
            home_country=None,
            sender_iban=txn.sender_iban,
        )
        db.add(acct)

    bene = db.query(Beneficiary).filter(Beneficiary.beneficiary_iban == txn.beneficiary_iban).first()
    if bene is None:
        bene_id = f"BENE_{uuid.uuid5(uuid.NAMESPACE_DNS, txn.beneficiary_iban).hex[:12]}"
        bene = Beneficiary(
            beneficiary_id=bene_id,
            beneficiary_iban=txn.beneficiary_iban,
            beneficiary_country=txn.beneficiary_country,
            country_type=txn.country_type,
            first_seen_at=txn.timestamp,
        )
        db.add(bene)
    return bene.beneficiary_id


def _persist_transaction_and_prediction(
    db: Session,
    txn_in: TransactionIn,
    predictor: FraudPredictor | None = None,
    score_now: bool = True,
) -> dict[str, Any] | None:
    existing = db.get(Transaction, txn_in.transaction_id)
    if existing is None:
        bene_id = _upsert_account_and_beneficiary(db, txn_in)
        ts = txn_in.timestamp
        db.add(
            Transaction(
                transaction_id=txn_in.transaction_id,
                account_id=txn_in.account_id,
                beneficiary_id=bene_id,
                persona=txn_in.persona,
                timestamp=ts,
                sender_iban=txn_in.sender_iban,
                beneficiary_iban=txn_in.beneficiary_iban,
                beneficiary_country=txn_in.beneficiary_country,
                country_type=txn_in.country_type,
                amount=txn_in.amount,
                remittance_category=txn_in.remittance_category,
                remittance_text=txn_in.remittance_text,
                hour_of_day=ts.hour,
                day_of_week=ts.weekday(),
                is_weekend=int(ts.weekday() >= 5),
            )
        )
        db.flush()

    if not score_now or predictor is None:
        return None

    payload = txn_in.model_dump()
    pred_out = predictor.predict_transaction(payload, append_to_history=True, include_shap=True)

    active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    db.add(
        Prediction(
            prediction_id=_new_id("PRED"),
            transaction_id=txn_in.transaction_id,
            model_id=active_mv.model_id if active_mv else None,
            model_version=pred_out["model_version"],
            feature_pipeline_version=pred_out["feature_pipeline_version"],
            tabular_probability=pred_out["tabular_probability"],
            graph_probability=pred_out["graph_probability"],
            anomaly_score=pred_out["anomaly_score"],
            fraud_probability=pred_out["fraud_probability"],
            risk_category=pred_out["risk_category"],
            recommended_action=pred_out["recommended_action"],
            explanations=pred_out["explanations"],
            inference_latency_ms=pred_out["inference_latency_ms"],
        )
    )
    return pred_out


# ---------------------------------------------------------------------------
# System Endpoints
# ---------------------------------------------------------------------------
@app.get("/health")
def health_check() -> dict[str, str]:
    return {"status": "ok", "service": "autonomous-banking-fraud", "mode": "simulation"}


@app.get("/system/status")
def system_status(db: Session = Depends(get_db)) -> dict[str, Any]:
    active_model = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    return {
        "predictor_loaded": getattr(app.state, "predictor", None) is not None,
        "active_model_version": active_model.model_version if active_model else None,
        "counts": {
            "accounts": db.query(func.count(Account.account_id)).scalar() or 0,
            "beneficiaries": db.query(func.count(Beneficiary.beneficiary_id)).scalar() or 0,
            "transactions": db.query(func.count(Transaction.transaction_id)).scalar() or 0,
            "predictions": db.query(func.count(Prediction.prediction_id)).scalar() or 0,
            "open_alerts": db.query(func.count(Alert.alert_id))
            .filter(Alert.status == "open")
            .scalar()
            or 0,
        },
    }


# ---------------------------------------------------------------------------
# Dataset Management Endpoints
# ---------------------------------------------------------------------------
@app.post("/datasets/import")
def import_dataset(
    body: DatasetImportIn,
    db: Session = Depends(get_db),
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    parquet_path = Path("data/processed") / f"transactions_{body.profile}.parquet"
    if not parquet_path.exists():
        raise HTTPException(status_code=404, detail=f"Processed file not found: {parquet_path}")

    df = pd.read_parquet(parquet_path).head(body.max_rows)
    imported = 0
    for row in df.itertuples(index=False):
        if db.get(Transaction, row.transaction_id) is not None:
            continue
        txn_in = TransactionIn(
            transaction_id=str(row.transaction_id),
            account_id=str(row.account_id),
            persona=str(row.persona),
            timestamp=pd.Timestamp(row.timestamp).to_pydatetime(),
            sender_iban=str(row.sender_iban),
            beneficiary_iban=str(row.beneficiary_iban),
            beneficiary_country=getattr(row, "beneficiary_country", None),
            country_type=getattr(row, "country_type", None),
            amount=float(row.amount),
            remittance_category=str(getattr(row, "remittance_category", "transfer")),
            remittance_text=str(getattr(row, "remittance_text", ""))[:500],
        )
        _persist_transaction_and_prediction(db, txn_in, predictor=None, score_now=False)
        imported += 1

    db.add(
        AuditLog(
            log_id=_new_id("LOG"),
            actor=actor,
            action="dataset_import",
            entity_type="dataset",
            entity_id=body.profile,
            details={"rows_imported": imported},
        )
    )
    db.commit()
    return {"dataset_id": body.profile, "rows_imported": imported}


@app.get("/datasets")
def list_datasets() -> dict[str, Any]:
    datasets = []
    proc_dir = Path("data/processed")
    if proc_dir.exists():
        for p in sorted(proc_dir.glob("transactions_*.parquet")):
            ds_id = p.stem.removeprefix("transactions_")
            datasets.append(
                {
                    "dataset_id": ds_id,
                    "path": str(p),
                    "size_bytes": p.stat().st_size,
                }
            )
    return {"datasets": datasets}


@app.get("/datasets/{dataset_id}/summary")
def get_dataset_summary(dataset_id: str) -> dict[str, Any]:
    path = Path("data/processed") / f"transactions_{dataset_id}.parquet"
    if not path.exists():
        raise HTTPException(status_code=404, detail=f"Dataset '{dataset_id}' not found.")
    df = pd.read_parquet(path, columns=["account_id", "is_fraud", "amount", "timestamp"])
    return {
        "dataset_id": dataset_id,
        "row_count": int(len(df)),
        "unique_accounts": int(df["account_id"].nunique()),
        "fraud_count": int(df["is_fraud"].sum()),
        "fraud_rate": round(float(df["is_fraud"].mean()), 6),
        "total_amount_eur": round(float(df["amount"].sum()), 2),
        "start": pd.to_datetime(df["timestamp"]).min().isoformat(),
        "end": pd.to_datetime(df["timestamp"]).max().isoformat(),
    }


@app.get("/datasets/{dataset_id}/quality-report")
def get_dataset_quality_report(dataset_id: str) -> dict[str, Any]:
    report_path = Path("artifacts/phase1/dataset_quality_report.json")
    if not report_path.exists():
        raise HTTPException(status_code=404, detail="Dataset quality report not generated yet.")
    payload = json.loads(report_path.read_text(encoding="utf-8"))
    payload["requested_dataset_id"] = dataset_id
    return payload


# ---------------------------------------------------------------------------
# Transactions & Predictions
# ---------------------------------------------------------------------------
@app.post("/transactions", status_code=status.HTTP_201_CREATED)
def ingest_transaction(
    txn: TransactionIn,
    score: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    predictor = _get_predictor() if score else getattr(app.state, "predictor", None)
    pred = _persist_transaction_and_prediction(db, txn, predictor=predictor, score_now=score)
    db.commit()
    return {"transaction_id": txn.transaction_id, "prediction": pred}


@app.post("/transactions/batch", status_code=status.HTTP_201_CREATED)
def ingest_transaction_batch(
    batch: TransactionBatchIn,
    score: bool = Query(default=True),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    predictor = _get_predictor() if score else getattr(app.state, "predictor", None)
    preds = []
    for txn in batch.transactions:
        pred = _persist_transaction_and_prediction(db, txn, predictor=predictor, score_now=score)
        if pred is not None:
            preds.append(pred)
    db.commit()
    return {"processed": len(batch.transactions), "predictions": preds}


@app.get("/transactions")
def list_transactions(
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    account_id: str | None = None,
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = db.query(Transaction)
    if account_id:
        q = q.filter(Transaction.account_id == account_id)
    total = q.count()
    rows = q.order_by(desc(Transaction.timestamp)).offset(offset).limit(limit).all()
    return {
        "total": total,
        "limit": limit,
        "offset": offset,
        "items": [
            {
                "transaction_id": r.transaction_id,
                "account_id": r.account_id,
                "beneficiary_iban": r.beneficiary_iban,
                "persona": r.persona,
                "timestamp": r.timestamp.isoformat(),
                "amount": r.amount,
                "remittance_category": r.remittance_category,
            }
            for r in rows
        ],
    }


@app.get("/transactions/{transaction_id}")
def get_transaction(transaction_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    txn = db.get(Transaction, transaction_id)
    if txn is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")
    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == transaction_id)
        .order_by(desc(Prediction.created_at))
        .first()
    )
    lbl = db.query(ConfirmedLabel).filter(ConfirmedLabel.transaction_id == transaction_id).first()
    return {
        "transaction": {
            "transaction_id": txn.transaction_id,
            "account_id": txn.account_id,
            "beneficiary_iban": txn.beneficiary_iban,
            "persona": txn.persona,
            "timestamp": txn.timestamp.isoformat(),
            "amount": txn.amount,
            "remittance_category": txn.remittance_category,
        },
        "latest_prediction": (
            {
                "fraud_probability": pred.fraud_probability,
                "risk_category": pred.risk_category,
                "recommended_action": pred.recommended_action,
                "explanations": pred.explanations,
                "model_version": pred.model_version,
            }
            if pred
            else None
        ),
        "label_status": (
            {
                "confirmed_label": lbl.confirmed_label,
                "confirmed_fraud_type": lbl.confirmed_fraud_type,
                "label_maturity_status": lbl.label_maturity_status,
            }
            if lbl
            else None
        ),
    }


@app.post("/transactions/{transaction_id}/label")
def label_transaction(
    transaction_id: str,
    body: ConfirmedLabelIn,
    db: Session = Depends(get_db),
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    txn = db.get(Transaction, transaction_id)
    if txn is None:
        raise HTTPException(status_code=404, detail=f"Transaction '{transaction_id}' not found.")

    lbl = db.query(ConfirmedLabel).filter(ConfirmedLabel.transaction_id == transaction_id).first()
    now = datetime.now(timezone.utc)
    if lbl is None:
        lbl = ConfirmedLabel(
            label_id=_new_id("LBL"),
            transaction_id=transaction_id,
            confirmed_label=body.confirmed_label,
            confirmed_fraud_type=body.confirmed_fraud_type,
            label_maturity_status="mature",
            label_availability_timestamp=now,
            is_simulated_delay=False,
        )
        db.add(lbl)
    else:
        lbl.confirmed_label = body.confirmed_label
        lbl.confirmed_fraud_type = body.confirmed_fraud_type
        lbl.label_maturity_status = "mature"
        lbl.updated_at = now

    db.add(
        AuditLog(
            log_id=_new_id("LOG"),
            actor=actor,
            action="confirm_label",
            entity_type="transaction",
            entity_id=transaction_id,
            details=body.model_dump(),
        )
    )
    db.commit()
    return {"transaction_id": transaction_id, "confirmed_label": body.confirmed_label, "status": "mature"}


@app.get("/transactions/{transaction_id}/explanation")
def get_transaction_explanation(transaction_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == transaction_id)
        .order_by(desc(Prediction.created_at))
        .first()
    )
    if pred is None:
        raise HTTPException(status_code=404, detail=f"No prediction found for '{transaction_id}'.")
    return {
        "transaction_id": transaction_id,
        "fraud_probability": pred.fraud_probability,
        "risk_category": pred.risk_category,
        "explanations": pred.explanations or [],
        "disclaimer": "Explanations describe model associations, not causal proof of fraud.",
    }


@app.post("/predict", response_model=PredictionOut)
def predict_fraud(
    txn: TransactionIn,
    db: Session = Depends(get_db),
    predictor: FraudPredictor = Depends(_get_predictor),
) -> dict[str, Any]:
    pred = _persist_transaction_and_prediction(db, txn, predictor=predictor, score_now=True)
    db.commit()
    assert pred is not None
    return pred


@app.get("/predictions/{transaction_id}")
def get_prediction(transaction_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    pred = (
        db.query(Prediction)
        .filter(Prediction.transaction_id == transaction_id)
        .order_by(desc(Prediction.created_at))
        .first()
    )
    if pred is None:
        raise HTTPException(status_code=404, detail=f"Prediction not found for '{transaction_id}'.")
    return {
        "prediction_id": pred.prediction_id,
        "transaction_id": pred.transaction_id,
        "tabular_probability": pred.tabular_probability,
        "graph_probability": pred.graph_probability,
        "anomaly_score": pred.anomaly_score,
        "fraud_probability": pred.fraud_probability,
        "risk_category": pred.risk_category,
        "recommended_action": pred.recommended_action,
        "explanations": pred.explanations,
        "model_version": pred.model_version,
        "feature_pipeline_version": pred.feature_pipeline_version,
        "inference_latency_ms": pred.inference_latency_ms,
    }


# ---------------------------------------------------------------------------
# Account & Beneficiary Intelligence
# ---------------------------------------------------------------------------
@app.get("/accounts/{account_id}")
def get_account(account_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    acct = db.get(Account, account_id)
    if acct is None:
        raise HTTPException(status_code=404, detail=f"Account '{account_id}' not found.")
    tx_count = db.query(func.count(Transaction.transaction_id)).filter(Transaction.account_id == account_id).scalar() or 0
    return {
        "account_id": acct.account_id,
        "persona": acct.persona,
        "sender_iban": acct.sender_iban,
        "recorded_transactions": int(tx_count),
    }


@app.get("/accounts/{account_id}/transactions")
def get_account_transactions(
    account_id: str,
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = (
        db.query(Transaction)
        .filter(Transaction.account_id == account_id)
        .order_by(desc(Transaction.timestamp))
        .offset(offset)
        .limit(limit)
        .all()
    )
    return {
        "account_id": account_id,
        "items": [
            {
                "transaction_id": r.transaction_id,
                "beneficiary_iban": r.beneficiary_iban,
                "amount": r.amount,
                "timestamp": r.timestamp.isoformat(),
                "remittance_category": r.remittance_category,
            }
            for r in rows
        ],
    }


@app.get("/accounts/{account_id}/behaviour")
def get_account_behaviour(account_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(Transaction)
        .filter(Transaction.account_id == account_id)
        .order_by(Transaction.timestamp)
        .all()
    )
    if not rows:
        raise HTTPException(status_code=404, detail=f"No transactions for account '{account_id}'.")
    amounts = [r.amount for r in rows]
    benes = {r.beneficiary_iban for r in rows}
    return {
        "account_id": account_id,
        "transaction_count": len(rows),
        "distinct_beneficiaries": len(benes),
        "mean_amount_eur": round(float(sum(amounts) / len(amounts)), 2),
        "max_amount_eur": round(float(max(amounts)), 2),
        "first_seen": rows[0].timestamp.isoformat(),
        "last_seen": rows[-1].timestamp.isoformat(),
    }


@app.get("/accounts/{account_id}/beneficiaries")
def get_account_beneficiaries(account_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(
            Transaction.beneficiary_iban,
            func.count(Transaction.transaction_id).label("tx_count"),
            func.sum(Transaction.amount).label("total_amount"),
            func.max(Transaction.timestamp).label("last_payment"),
        )
        .filter(Transaction.account_id == account_id)
        .group_by(Transaction.beneficiary_iban)
        .all()
    )
    return {
        "account_id": account_id,
        "beneficiaries": [
            {
                "beneficiary_iban": r.beneficiary_iban,
                "tx_count": int(r.tx_count),
                "total_amount_eur": round(float(r.total_amount or 0.0), 2),
                "last_payment": r.last_payment.isoformat() if r.last_payment else None,
            }
            for r in rows
        ],
    }


@app.get("/beneficiaries/{beneficiary_id}/relationships")
def get_beneficiary_relationships(beneficiary_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    bene = (
        db.query(Beneficiary)
        .filter(
            (Beneficiary.beneficiary_id == beneficiary_id)
            | (Beneficiary.beneficiary_iban == beneficiary_id)
        )
        .first()
    )
    if bene is None:
        raise HTTPException(status_code=404, detail=f"Beneficiary '{beneficiary_id}' not found.")

    rows = (
        db.query(
            Transaction.account_id,
            func.count(Transaction.transaction_id).label("tx_count"),
            func.sum(Transaction.amount).label("total_amount"),
        )
        .filter(Transaction.beneficiary_iban == bene.beneficiary_iban)
        .group_by(Transaction.account_id)
        .all()
    )
    return {
        "beneficiary_id": bene.beneficiary_id,
        "beneficiary_iban": bene.beneficiary_iban,
        "connected_senders": [
            {
                "account_id": r.account_id,
                "tx_count": int(r.tx_count),
                "total_amount_eur": round(float(r.total_amount or 0.0), 2),
            }
            for r in rows
        ],
    }


# ---------------------------------------------------------------------------
# Monitoring, Models & Simulation Endpoints (Phase 5 integration)
# ---------------------------------------------------------------------------
@app.get("/monitoring/metrics")
def get_monitoring_metrics(
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(MonitoringMetric).order_by(desc(MonitoringMetric.created_at)).limit(limit).all()
    return {
        "items": [
            {
                "metric_id": r.metric_id,
                "window_id": r.window_id,
                "model_version": r.model_version,
                "segment_name": r.segment_name,
                "transactions_processed": r.transactions_processed,
                "mature_sample_count": r.mature_sample_count,
                "precision": r.precision,
                "recall": r.recall,
                "f1_score": r.f1_score,
                "false_positive_rate": r.false_positive_rate,
                "average_precision": r.average_precision,
                "operational_metrics": r.operational_metrics,
            }
            for r in rows
        ]
    }


@app.get("/monitoring/drift")
def get_monitoring_drift(
    limit: int = Query(default=100, ge=1, le=500),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(DriftReport).order_by(desc(DriftReport.created_at)).limit(limit).all()
    return {
        "items": [
            {
                "drift_id": r.drift_id,
                "window_id": r.window_id,
                "feature_name": r.feature_name,
                "drift_category": r.drift_category,
                "psi": r.psi,
                "ks_pvalue": r.ks_pvalue,
                "wasserstein_distance": r.wasserstein_distance,
                "js_divergence": r.js_divergence,
                "severity": r.severity,
            }
            for r in rows
        ]
    }


@app.get("/monitoring/segments")
def get_monitoring_segments(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(MonitoringMetric)
        .filter(MonitoringMetric.segment_name != "overall")
        .order_by(desc(MonitoringMetric.created_at))
        .limit(100)
        .all()
    )
    return {
        "items": [
            {
                "window_id": r.window_id,
                "segment_name": r.segment_name,
                "mature_sample_count": r.mature_sample_count,
                "recall": r.recall,
                "precision": r.precision,
                "false_positive_rate": r.false_positive_rate,
            }
            for r in rows
        ]
    }


@app.get("/monitoring/fraud-types")
def get_monitoring_fraud_types() -> dict[str, Any]:
    path = Path("artifacts/phase5/phase5_monitoring_results.json")
    if not path.exists():
        return {"items": [], "note": "Run Phase 5 monitoring pipeline to populate."}
    payload = json.loads(path.read_text(encoding="utf-8"))
    return {"windows": payload.get("window_summaries", [])}


@app.get("/monitoring/review-workload")
def get_monitoring_review_workload(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(MonitoringMetric)
        .filter(MonitoringMetric.segment_name == "overall")
        .order_by(desc(MonitoringMetric.created_at))
        .limit(50)
        .all()
    )
    return {
        "items": [
            {
                "window_id": r.window_id,
                "transactions_processed": r.transactions_processed,
                "operational_metrics": r.operational_metrics,
            }
            for r in rows
        ]
    }


@app.get("/alerts")
def get_alerts(
    status_filter: str | None = Query(default=None, alias="status"),
    limit: int = Query(default=50, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    q = db.query(Alert)
    if status_filter:
        q = q.filter(Alert.status == status_filter)
    rows = q.order_by(desc(Alert.created_at)).limit(limit).all()
    return {
        "items": [
            {
                "alert_id": r.alert_id,
                "window_id": r.window_id,
                "alert_type": r.alert_type,
                "severity": r.severity,
                "affected_segment": r.affected_segment,
                "summary": r.summary,
                "evidence": r.evidence,
                "status": r.status,
            }
            for r in rows
        ]
    }


@app.post("/monitoring/run")
def trigger_monitoring_run(
    body: MonitoringRunIn,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from monitoring.phase5_pipeline import run_phase5

    results = run_phase5(profile=body.profile, window_size=body.window_size)
    return {"triggered_by": actor, "summary": results.get("overall_summary", {})}


@app.get("/simulation/scenarios")
def list_simulation_scenarios() -> dict[str, Any]:
    from simulation.scenarios import SCENARIO_CATALOG

    return {"scenarios": SCENARIO_CATALOG}


@app.post("/simulation/scenarios/{scenario_id}/run")
def run_simulation_scenario(
    scenario_id: str,
    profile: str = Query(default="lightweight"),
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from simulation.scenarios import execute_scenario

    try:
        result = execute_scenario(scenario_id=scenario_id, profile=profile)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"triggered_by": actor, "scenario_result": result}


@app.get("/models")
def list_models(db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = db.query(ModelVersion).order_by(desc(ModelVersion.created_at)).all()
    return {
        "items": [
            {
                "model_id": r.model_id,
                "model_version": r.model_version,
                "model_type": r.model_type,
                "status": r.status,
                "is_active": r.is_active,
                "validation_metrics": r.validation_metrics,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@app.get("/models/active")
def get_active_model(db: Session = Depends(get_db)) -> dict[str, Any]:
    mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
    if mv is None:
        raise HTTPException(status_code=404, detail="No active model registered in database.")
    return {
        "model_id": mv.model_id,
        "model_version": mv.model_version,
        "model_type": mv.model_type,
        "status": mv.status,
        "validation_metrics": mv.validation_metrics,
        "threshold_config": mv.threshold_config,
        "calibration_config": mv.calibration_config,
    }


@app.get("/models/{model_id}")
def get_model_by_id(model_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    mv = db.get(ModelVersion, model_id)
    if mv is None:
        raise HTTPException(status_code=404, detail=f"Model '{model_id}' not found.")
    return {
        "model_id": mv.model_id,
        "model_version": mv.model_version,
        "model_type": mv.model_type,
        "status": mv.status,
        "is_active": mv.is_active,
        "validation_metrics": mv.validation_metrics,
        "artifact_path": mv.artifact_path,
    }


@app.post("/models/{model_id}/approve")
def approve_model(
    model_id: str,
    body: ModelDecisionIn,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from model_registry.registry import register_human_approval

    try:
        return register_human_approval(
            model_id=model_id,
            decision="approved",
            reviewer=body.reviewer or actor,
            comments=body.comments,
            incident_id=body.incident_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/models/{model_id}/reject")
def reject_model(
    model_id: str,
    body: ModelDecisionIn,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from model_registry.registry import register_human_approval

    try:
        return register_human_approval(
            model_id=model_id,
            decision="rejected",
            reviewer=body.reviewer or actor,
            comments=body.comments,
            incident_id=body.incident_id,
        )
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@app.post("/models/{model_id}/activate")
def activate_model_endpoint(
    model_id: str,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from model_registry.registry import activate_validated_model

    try:
        res = activate_validated_model(model_id=model_id, actor=actor)
        app.state.predictor = _load_predictor_if_available()
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except PermissionError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@app.post("/models/{model_id}/rollback")
def rollback_model_endpoint(
    model_id: str,
    body: RollbackIn,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from model_registry.registry import rollback_to_model

    try:
        res = rollback_to_model(target_model_id=model_id, actor=actor, reason=body.reason)
        app.state.predictor = _load_predictor_if_available()
        return res
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


# ---------------------------------------------------------------------------
# Autonomous Investigations (Phases 6-8)
# ---------------------------------------------------------------------------
def _run_investigation_background(incident_id: str, body: InvestigationStartIn) -> None:
    from orchestration.phase6_8_runner import run_autonomous_investigation

    run_autonomous_investigation(
        incident_id=incident_id,
        alert_payload={
            "alert_id": body.alert_id or f"ALT_{uuid.uuid4().hex[:8]}",
            "alert_type": body.alert_type,
            "severity": body.severity,
            "affected_segment": body.affected_segment,
            "summary": body.summary,
        },
        profile=body.profile,
        auto_approve=body.auto_approve,
        max_iterations=body.max_iterations,
        max_experiments=body.max_experiments,
    )


@app.post("/investigations", status_code=status.HTTP_202_ACCEPTED)
def start_investigation(
    body: InvestigationStartIn,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    incident_id = f"INC_{uuid.uuid4().hex[:10]}"
    db.add(
        Investigation(
            incident_id=incident_id,
            alert_id=body.alert_id,
            status="queued",
            current_node="receive_alert",
            iteration_number=0,
            resource_budget={
                "iterations_left": body.max_iterations,
                "experiments_left": body.max_experiments,
            },
        )
    )
    db.add(
        AuditLog(
            log_id=_new_id("LOG"),
            actor=actor,
            action="start_investigation",
            entity_type="investigation",
            entity_id=incident_id,
            details=body.model_dump(),
        )
    )
    db.commit()
    background_tasks.add_task(_run_investigation_background, incident_id, body)
    return {"incident_id": incident_id, "status": "queued"}


@app.get("/investigations")
def list_investigations(
    limit: int = Query(default=25, ge=1, le=200),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    rows = db.query(Investigation).order_by(desc(Investigation.created_at)).limit(limit).all()
    return {
        "items": [
            {
                "incident_id": r.incident_id,
                "alert_id": r.alert_id,
                "status": r.status,
                "current_node": r.current_node,
                "iteration_number": r.iteration_number,
                "best_candidate_model_id": r.best_candidate_model_id,
                "resource_budget": r.resource_budget,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ]
    }


@app.get("/investigations/{incident_id}")
def get_investigation(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    inv = db.get(Investigation, incident_id)
    if inv is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{incident_id}' not found.")
    runs = (
        db.query(AgentRun)
        .filter(AgentRun.incident_id == incident_id)
        .order_by(AgentRun.created_at)
        .all()
    )
    return {
        "incident_id": inv.incident_id,
        "status": inv.status,
        "current_node": inv.current_node,
        "iteration_number": inv.iteration_number,
        "best_candidate_model_id": inv.best_candidate_model_id,
        "resource_budget": inv.resource_budget,
        "agent_runs": [
            {
                "run_id": ar.run_id,
                "agent_name": ar.agent_name,
                "status": ar.status,
                "prompt_tokens": ar.prompt_tokens,
                "completion_tokens": ar.completion_tokens,
                "duration_sec": ar.duration_sec,
                "summary": ar.summary,
            }
            for ar in runs
        ],
    }


@app.get("/investigations/{incident_id}/diagnosis")
def get_investigation_diagnosis(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    diag = (
        db.query(DiagnosticReport)
        .filter(DiagnosticReport.incident_id == incident_id)
        .order_by(desc(DiagnosticReport.created_at))
        .first()
    )
    if diag is None:
        raise HTTPException(status_code=404, detail="Diagnostic report not found.")
    return diag.full_payload or {
        "report_id": diag.report_id,
        "severity": diag.severity,
        "affected_segments": diag.affected_segments,
        "confirmed_findings": diag.confirmed_findings,
        "suspected_causes": diag.suspected_causes,
        "research_objective": diag.research_objective,
    }


@app.get("/investigations/{incident_id}/research")
def get_investigation_research(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(ResearchReport)
        .filter(ResearchReport.incident_id == incident_id)
        .order_by(ResearchReport.iteration)
        .all()
    )
    return {
        "incident_id": incident_id,
        "items": [
            {
                "research_id": r.research_id,
                "iteration": r.iteration,
                "retrieved_sources": r.retrieved_sources,
                "summary": r.summary,
            }
            for r in rows
        ],
    }


@app.get("/investigations/{incident_id}/hypotheses")
def get_investigation_hypotheses(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(Hypothesis)
        .filter(Hypothesis.incident_id == incident_id)
        .order_by(Hypothesis.iteration, Hypothesis.hypothesis_id)
        .all()
    )
    return {
        "incident_id": incident_id,
        "items": [
            {
                "hypothesis_id": h.hypothesis_id,
                "iteration": h.iteration,
                "proposed_strategy": h.proposed_strategy,
                "technical_rationale": h.technical_rationale,
                "affected_component": h.affected_component,
                "experimental_config": h.experimental_config,
                "status": h.status,
            }
            for h in rows
        ],
    }


@app.get("/investigations/{incident_id}/experiments")
def get_investigation_experiments(incident_id: str, db: Session = Depends(get_db)) -> dict[str, Any]:
    rows = (
        db.query(Experiment)
        .filter(Experiment.incident_id == incident_id)
        .order_by(Experiment.iteration, Experiment.created_at)
        .all()
    )
    items = []
    for e in rows:
        m = (
            db.query(ExperimentMetric)
            .filter(ExperimentMetric.experiment_id == e.experiment_id)
            .first()
        )
        items.append(
            {
                "experiment_id": e.experiment_id,
                "hypothesis_id": e.hypothesis_id,
                "iteration": e.iteration,
                "status": e.status,
                "candidate_model_id": e.candidate_model_id,
                "training_runtime_sec": e.training_runtime_sec,
                "metrics": (
                    {
                        "precision": m.precision,
                        "recall": m.recall,
                        "f1_score": m.f1_score,
                        "false_positive_rate": m.false_positive_rate,
                        "average_precision": m.average_precision,
                        "operational_cost_eur": m.operational_cost_eur,
                    }
                    if m
                    else None
                ),
            }
        )
    return {"incident_id": incident_id, "items": items}


@app.get("/investigations/{incident_id}/events")
def stream_investigation_events(incident_id: str, db: Session = Depends(get_db)) -> StreamingResponse:
    inv = db.get(Investigation, incident_id)
    if inv is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{incident_id}' not found.")

    def _event_stream():
        payload = {
            "incident_id": inv.incident_id,
            "status": inv.status,
            "current_node": inv.current_node,
            "iteration_number": inv.iteration_number,
        }
        yield f"data: {json.dumps(payload)}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


@app.post("/investigations/{incident_id}/cancel")
def cancel_investigation(
    incident_id: str,
    db: Session = Depends(get_db),
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    inv = db.get(Investigation, incident_id)
    if inv is None:
        raise HTTPException(status_code=404, detail=f"Investigation '{incident_id}' not found.")
    inv.status = "cancelled"
    inv.updated_at = datetime.now(timezone.utc)
    db.add(
        AuditLog(
            log_id=_new_id("LOG"),
            actor=actor,
            action="cancel_investigation",
            entity_type="investigation",
            entity_id=incident_id,
        )
    )
    db.commit()
    return {"incident_id": incident_id, "status": "cancelled"}


# ---------------------------------------------------------------------------
# Knowledge Base (RAG) Endpoints
# ---------------------------------------------------------------------------
@app.post("/knowledge/documents")
def add_knowledge_document(
    body: KnowledgeDocumentIn,
    actor: str = Depends(require_api_key),
) -> dict[str, Any]:
    from knowledge_base.ingestion import ingest_dynamic_record

    rec_id = ingest_dynamic_record(
        record_id=body.document_id,
        text=body.content,
        doc_type="custom_banking_doc",
        topic=body.topic,
    )
    return {"document_id": rec_id, "added_by": actor}


@app.get("/knowledge/documents")
def get_knowledge_documents() -> dict[str, Any]:
    from knowledge_base.retrieval import list_indexed_documents

    return {"documents": list_indexed_documents()}


@app.post("/knowledge/search")
def search_knowledge_endpoint(body: KnowledgeSearchIn) -> dict[str, Any]:
    from knowledge_base.retrieval import search_knowledge_base

    hits = search_knowledge_base(query=body.query, top_k=body.top_k, topic=body.topic)
    return {"query": body.query, "hits": hits}
