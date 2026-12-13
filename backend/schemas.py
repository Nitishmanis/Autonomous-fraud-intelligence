"""Pydantic request and response schemas with input validation guardrails."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator


class TransactionIn(BaseModel):
    """Schema for initiating or ingesting a SynSEPA-compatible bank transfer."""

    transaction_id: str = Field(..., min_length=1, max_length=64)
    account_id: str = Field(..., min_length=1, max_length=64)
    persona: str = Field(..., min_length=1, max_length=64)
    timestamp: datetime
    sender_iban: str = Field(..., min_length=4, max_length=64)
    beneficiary_iban: str = Field(..., min_length=4, max_length=64)
    beneficiary_country: str | None = Field(default=None, max_length=16)
    country_type: str | None = Field(default=None, max_length=32)
    amount: float = Field(..., ge=0.0, le=100_000_000.0)
    remittance_category: str = Field(default="transfer", max_length=64)
    remittance_text: str | None = Field(default=None, max_length=500)

    @field_validator("remittance_text")
    @classmethod
    def sanitize_remittance_text(cls, v: str | None) -> str | None:
        if v is None:
            return None
        return v.strip()[:500]


class TransactionBatchIn(BaseModel):
    """Batch ingestion schema bounded for input size guardrail."""

    transactions: list[TransactionIn] = Field(..., min_length=1, max_length=1000)


class ConfirmedLabelIn(BaseModel):
    """Simulated or investigator-confirmed fraud label update."""

    confirmed_label: int = Field(..., ge=0, le=1)
    confirmed_fraud_type: str = Field(default="none", max_length=64)


class PredictionOut(BaseModel):
    """Structured banking fraud prediction & risk recommendation output."""

    transaction_id: str
    account_id: str
    beneficiary_iban: str
    timestamp: str
    tabular_probability: float
    graph_probability: float | None = None
    anomaly_score: float
    raw_ensemble_score: float | None = None
    fraud_probability: float
    risk_category: str
    recommended_action: str
    explanations: list[str]
    model_version: str
    feature_pipeline_version: str
    inference_latency_ms: float


class DatasetImportIn(BaseModel):
    """Request body to register/import a processed Parquet dataset into SQLite."""

    profile: str = Field(default="lightweight", pattern="^(lightweight|full)$")
    max_rows: int = Field(default=5000, ge=100, le=250_000)


class MonitoringRunIn(BaseModel):
    """Request body to execute deterministic monitoring on a dataset split or window."""

    profile: str = Field(default="lightweight", pattern="^(lightweight|full)$")
    split_name: str = Field(default="monitoring", pattern="^(validation|monitoring)$")
    window_size: int = Field(default=10000, ge=200, le=100_000)
    sim_hours_offset: int = Field(default=240, ge=0, le=8760)


class InvestigationStartIn(BaseModel):
    """Request body to trigger an autonomous three-agent LangGraph investigation."""

    alert_id: str | None = None
    alert_type: str = Field(default="recall_degradation", max_length=64)
    severity: str = Field(default="high", max_length=32)
    affected_segment: str = Field(default="fraud_type:invoice", max_length=64)
    summary: str = Field(
        default="Confirmed recall drop detected on emerging APP fraud patterns.",
        max_length=500,
    )
    profile: str = Field(default="lightweight", pattern="^(lightweight|full)$")
    max_iterations: int = Field(default=2, ge=1, le=5)
    max_experiments: int = Field(default=6, ge=1, le=25)
    auto_approve: bool = False


class ModelDecisionIn(BaseModel):
    """Human-in-the-loop approval or rejection payload."""

    reviewer: str = Field(default="authorized_reviewer", min_length=1, max_length=64)
    comments: str = Field(default="", max_length=500)
    incident_id: str | None = None


class RollbackIn(BaseModel):
    """Rollback request payload."""

    reason: str = Field(default="Post-activation monitoring regression", max_length=500)


class KnowledgeDocumentIn(BaseModel):
    """Add a document into ChromaDB knowledge base."""

    document_id: str = Field(..., min_length=1, max_length=64)
    topic: str = Field(default="banking_research", max_length=64)
    content: str = Field(..., min_length=10, max_length=20000)


class KnowledgeSearchIn(BaseModel):
    """Semantic search query against ChromaDB."""

    query: str = Field(..., min_length=2, max_length=500)
    top_k: int = Field(default=4, ge=1, le=15)
    topic: str | None = None

