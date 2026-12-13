"""Complete 19-table SQLAlchemy ORM schema for end-to-end banking fraud traceability."""

from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column

from backend.database import Base


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Account(Base):
    __tablename__ = "accounts"

    account_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    persona: Mapped[str] = mapped_column(String(64), index=True)
    home_country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    sender_iban: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Beneficiary(Base):
    __tablename__ = "beneficiaries"

    beneficiary_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    beneficiary_iban: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    beneficiary_country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    country_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    first_seen_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class Transaction(Base):
    __tablename__ = "transactions"

    transaction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    account_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("accounts.account_id"), index=True
    )
    beneficiary_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("beneficiaries.beneficiary_id"), index=True
    )
    persona: Mapped[str] = mapped_column(String(64), index=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime, index=True)
    sender_iban: Mapped[str] = mapped_column(String(64))
    beneficiary_iban: Mapped[str] = mapped_column(String(64), index=True)
    beneficiary_country: Mapped[str | None] = mapped_column(String(16), nullable=True)
    country_type: Mapped[str | None] = mapped_column(String(32), nullable=True)
    amount: Mapped[float] = mapped_column(Float)
    remittance_category: Mapped[str | None] = mapped_column(String(64), nullable=True)
    remittance_text: Mapped[str | None] = mapped_column(String(512), nullable=True)
    hour_of_day: Mapped[int | None] = mapped_column(Integer, nullable=True)
    day_of_week: Mapped[int | None] = mapped_column(Integer, nullable=True)
    is_weekend: Mapped[int | None] = mapped_column(Integer, nullable=True)
    dataset_source: Mapped[str] = mapped_column(String(64), default="synsepa")

    __table_args__ = (
        Index("ix_transactions_acct_ts", "account_id", "timestamp"),
        Index("ix_transactions_bene_ts", "beneficiary_iban", "timestamp"),
    )


class ModelVersion(Base):
    __tablename__ = "model_versions"

    model_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    model_version: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    model_type: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32), index=True, default="experimental")
    training_dataset: Mapped[str] = mapped_column(String(128))
    feature_pipeline_version: Mapped[str] = mapped_column(String(64))
    hyperparameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    validation_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    calibration_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    threshold_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    artifact_path: Mapped[str] = mapped_column(String(256))
    is_active: Mapped[bool] = mapped_column(Boolean, default=False, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Prediction(Base):
    __tablename__ = "predictions"

    prediction_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transactions.transaction_id"), index=True
    )
    model_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("model_versions.model_id"), nullable=True
    )
    model_version: Mapped[str] = mapped_column(String(64), index=True)
    feature_pipeline_version: Mapped[str] = mapped_column(String(64))
    tabular_probability: Mapped[float] = mapped_column(Float)
    graph_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    anomaly_score: Mapped[float] = mapped_column(Float)
    fraud_probability: Mapped[float] = mapped_column(Float, index=True)
    risk_category: Mapped[str] = mapped_column(String(32), index=True)
    recommended_action: Mapped[str] = mapped_column(String(256))
    explanations: Mapped[list | None] = mapped_column(JSON, nullable=True)
    inference_latency_ms: Mapped[float] = mapped_column(Float)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ConfirmedLabel(Base):
    __tablename__ = "confirmed_labels"

    label_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    transaction_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("transactions.transaction_id"), unique=True, index=True
    )
    hidden_ground_truth: Mapped[int | None] = mapped_column(Integer, nullable=True)
    hidden_fraud_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    label_availability_timestamp: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    confirmed_label: Mapped[int | None] = mapped_column(Integer, nullable=True, index=True)
    confirmed_fraud_type: Mapped[str | None] = mapped_column(String(64), nullable=True)
    label_maturity_status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    is_simulated_delay: Mapped[bool] = mapped_column(Boolean, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class MonitoringMetric(Base):
    __tablename__ = "monitoring_metrics"

    metric_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_id: Mapped[str] = mapped_column(String(64), index=True)
    model_version: Mapped[str] = mapped_column(String(64), index=True)
    window_start: Mapped[datetime] = mapped_column(DateTime)
    window_end: Mapped[datetime] = mapped_column(DateTime)
    segment_name: Mapped[str] = mapped_column(String(64), default="overall", index=True)
    transactions_processed: Mapped[int] = mapped_column(Integer)
    mature_sample_count: Mapped[int] = mapped_column(Integer)
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    false_positive_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    brier_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    operational_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class DriftReport(Base):
    __tablename__ = "drift_reports"

    drift_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_id: Mapped[str] = mapped_column(String(64), index=True)
    feature_name: Mapped[str] = mapped_column(String(64), index=True)
    drift_category: Mapped[str] = mapped_column(String(32), index=True)
    psi: Mapped[float | None] = mapped_column(Float, nullable=True)
    ks_statistic: Mapped[float | None] = mapped_column(Float, nullable=True)
    ks_pvalue: Mapped[float | None] = mapped_column(Float, nullable=True)
    wasserstein_distance: Mapped[float | None] = mapped_column(Float, nullable=True)
    js_divergence: Mapped[float | None] = mapped_column(Float, nullable=True)
    severity: Mapped[str] = mapped_column(String(32), default="normal")
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Alert(Base):
    __tablename__ = "alerts"

    alert_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_id: Mapped[str] = mapped_column(String(64), index=True)
    alert_type: Mapped[str] = mapped_column(String(64), index=True)
    severity: Mapped[str] = mapped_column(String(32), index=True)
    affected_segment: Mapped[str] = mapped_column(String(64), default="overall")
    summary: Mapped[str] = mapped_column(Text)
    evidence: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="open", index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Investigation(Base):
    __tablename__ = "investigations"

    incident_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    alert_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("alerts.alert_id"), nullable=True, index=True
    )
    status: Mapped[str] = mapped_column(String(32), default="pending", index=True)
    current_node: Mapped[str | None] = mapped_column(String(64), nullable=True)
    iteration_number: Mapped[int] = mapped_column(Integer, default=0)
    best_candidate_model_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("model_versions.model_id"), nullable=True
    )
    resource_budget: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class DiagnosticReport(Base):
    __tablename__ = "diagnostic_reports"

    report_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), index=True
    )
    severity: Mapped[str] = mapped_column(String(32))
    affected_segments: Mapped[list | None] = mapped_column(JSON, nullable=True)
    confirmed_findings: Mapped[list | None] = mapped_column(JSON, nullable=True)
    suspected_causes: Mapped[list | None] = mapped_column(JSON, nullable=True)
    research_objective: Mapped[str] = mapped_column(Text)
    full_payload: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ResearchReport(Base):
    __tablename__ = "research_reports"

    research_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), index=True
    )
    iteration: Mapped[int] = mapped_column(Integer, default=1)
    retrieved_sources: Mapped[list | None] = mapped_column(JSON, nullable=True)
    summary: Mapped[str] = mapped_column(Text)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Hypothesis(Base):
    __tablename__ = "hypotheses"

    hypothesis_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), index=True
    )
    iteration: Mapped[int] = mapped_column(Integer, default=1)
    proposed_strategy: Mapped[str] = mapped_column(String(128))
    technical_rationale: Mapped[str] = mapped_column(Text)
    affected_component: Mapped[str] = mapped_column(String(64))
    experimental_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), default="proposed")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Experiment(Base):
    __tablename__ = "experiments"

    experiment_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), index=True
    )
    hypothesis_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("hypotheses.hypothesis_id"), index=True
    )
    iteration: Mapped[int] = mapped_column(Integer, default=1)
    dataset_version: Mapped[str] = mapped_column(String(64))
    feature_version: Mapped[str] = mapped_column(String(64))
    model_config: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    hyperparameters: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32), index=True)
    training_runtime_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    artifact_path: Mapped[str | None] = mapped_column(String(256), nullable=True)
    candidate_model_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("model_versions.model_id"), nullable=True
    )
    error_details: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ExperimentMetric(Base):
    __tablename__ = "experiment_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    experiment_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("experiments.experiment_id"), index=True
    )
    split_name: Mapped[str] = mapped_column(String(32))
    precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    f1_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    false_positive_rate: Mapped[float | None] = mapped_column(Float, nullable=True)
    average_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    roc_auc: Mapped[float | None] = mapped_column(Float, nullable=True)
    operational_cost_eur: Mapped[float | None] = mapped_column(Float, nullable=True)
    constraint_violations: Mapped[list | None] = mapped_column(JSON, nullable=True)


class AgentRun(Base):
    __tablename__ = "agent_runs"

    run_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), index=True
    )
    agent_name: Mapped[str] = mapped_column(String(64), index=True)
    node_name: Mapped[str] = mapped_column(String(64))
    status: Mapped[str] = mapped_column(String(32))
    prompt_tokens: Mapped[int] = mapped_column(Integer, default=0)
    completion_tokens: Mapped[int] = mapped_column(Integer, default=0)
    estimated_cost_usd: Mapped[float] = mapped_column(Float, default=0.0)
    duration_sec: Mapped[float | None] = mapped_column(Float, nullable=True)
    summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class ToolCall(Base):
    __tablename__ = "tool_calls"

    call_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    run_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("agent_runs.run_id"), index=True
    )
    tool_name: Mapped[str] = mapped_column(String(64), index=True)
    arguments: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    status: Mapped[str] = mapped_column(String(32))
    output_summary: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class Approval(Base):
    __tablename__ = "approvals"

    approval_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    incident_id: Mapped[str | None] = mapped_column(
        String(64), ForeignKey("investigations.incident_id"), nullable=True
    )
    model_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("model_versions.model_id"), index=True
    )
    decision: Mapped[str] = mapped_column(String(32), index=True)
    reviewer: Mapped[str] = mapped_column(String(64))
    comments: Mapped[str | None] = mapped_column(Text, nullable=True)
    decided_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)


class AuditLog(Base):
    __tablename__ = "audit_logs"

    log_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    actor: Mapped[str] = mapped_column(String(64), index=True)
    action: Mapped[str] = mapped_column(String(64), index=True)
    entity_type: Mapped[str] = mapped_column(String(64))
    entity_id: Mapped[str] = mapped_column(String(64), index=True)
    details: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=_utcnow)
