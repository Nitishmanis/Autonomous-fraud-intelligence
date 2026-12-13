"""Phase 9: Interactive Streamlit Dashboard for Autonomous Banking Fraud Detection (INR Display)."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.database import SessionLocal, init_db
from backend.models import (
    AgentRun,
    Alert,
    AuditLog,
    DiagnosticReport,
    DriftReport,
    Experiment,
    ExperimentMetric,
    Hypothesis,
    Investigation,
    ModelVersion,
    MonitoringMetric,
    ResearchReport,
)
from fraud_engine.graph.visualization import extract_transaction_neighborhood
from fraud_engine.inference.predictor import FraudPredictor
from model_registry.registry import (
    activate_validated_model,
    register_human_approval,
    rollback_to_model,
)
from orchestration.phase6_8_runner import run_autonomous_investigation
from simulation.scenarios import SCENARIO_CATALOG, execute_scenario

EUR_TO_INR: float = 99.65

st.set_page_config(
    page_title="Autonomous Banking APP Fraud Platform",
    page_icon="🛡️",
    layout="wide",
)

init_db()

st.markdown(
    f"""
    <style>
    html, body, [class*="css"] {{ font-size: 16px; }}
    h1 {{ font-size: 2.1rem !important; font-weight: 700 !important; margin-bottom: 0.25rem !important; }}
    h2 {{ font-size: 1.55rem !important; font-weight: 700 !important; margin-top: 0.5rem !important; margin-bottom: 0.6rem !important; }}
    h3, .stSubheader {{ font-size: 1.2rem !important; font-weight: 600 !important; }}
    .hero-banner {{
        background: linear-gradient(135deg, #0284C7 0%, #4F46E5 55%, #059669 100%);
        padding: 1.25rem 1.6rem;
        border-radius: 14px;
        color: #F8FAFC;
        margin-bottom: 1.25rem;
        border: 1px solid rgba(125, 211, 252, 0.3);
    }}
    .hero-title {{ font-size: 1.65rem; font-weight: 700; margin: 0 0 0.3rem 0; }}
    .hero-sub {{ font-size: 1rem; color: #E0F2FE; margin: 0; }}
    [data-testid="stMetric"] {{
        background: rgba(15, 23, 42, 0.92);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-top: 3px solid #38BDF8;
        border-radius: 12px;
        padding: 0.85rem 1.05rem;
    }}
    [data-testid="stMetricLabel"] p {{ font-size: 0.92rem !important; color: #CBD5E1 !important; font-weight: 600 !important; }}
    [data-testid="stMetricValue"] {{ font-size: 1.55rem !important; color: #38BDF8 !important; font-weight: 700 !important; }}
    .badge {{
        display: inline-block;
        padding: 0.24rem 0.65rem;
        border-radius: 999px;
        font-size: 0.85rem;
        font-weight: 700;
        margin-right: 0.4rem;
        margin-bottom: 0.4rem;
    }}
    .badge-crit {{ background: rgba(239, 68, 68, 0.22); color: #FCA5A5; border: 1px solid rgba(239, 68, 68, 0.5); }}
    .badge-high {{ background: rgba(245, 158, 11, 0.22); color: #FCD34D; border: 1px solid rgba(245, 158, 11, 0.5); }}
    .badge-med {{ background: rgba(56, 189, 248, 0.22); color: #7DD3FC; border: 1px solid rgba(56, 189, 248, 0.5); }}
    .badge-ok {{ background: rgba(16, 185, 129, 0.22); color: #6EE7B7; border: 1px solid rgba(16, 185, 129, 0.5); }}
    .info-card {{
        background: rgba(15, 23, 42, 0.85);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-left: 4px solid #38BDF8;
        border-radius: 10px;
        padding: 1rem 1.2rem;
        margin: 0.6rem 0 1rem 0;
        font-size: 1rem;
        line-height: 1.55;
    }}
    [data-testid="stSidebar"] {{ background: linear-gradient(180deg, #0F172A 0%, #172554 100%); }}
    [data-testid="stSidebar"] label p {{ font-size: 0.98rem !important; }}
    </style>
    <div class="hero-banner">
        <div class="hero-title">Autonomous Banking Fraud Intelligence</div>
        <div class="hero-sub">SynSEPA Risk Scoring &bull; Statistical Drift &bull; 3-Agent LangGraph &bull; Governed Lifecycle &bull; Display Currency: INR (fixed illustrative rate: 1 EUR = ₹{EUR_TO_INR:.2f})</div>
    </div>
    """,
    unsafe_allow_html=True,
)


def _format_inr_exact(inr_value: float | None, decimals: int = 2) -> str:
    if inr_value is None or (isinstance(inr_value, float) and math.isnan(inr_value)):
        return "N/A"
    sign = "-" if float(inr_value) < 0 else ""
    val = abs(float(inr_value))
    if decimals > 0:
        int_part, dec_part = f"{val:.{decimals}f}".split(".")
    else:
        int_part, dec_part = f"{val:.0f}", ""
    if len(int_part) > 3:
        last3 = int_part[-3:]
        rest = int_part[:-3]
        groups: list[str] = []
        while len(rest) > 2:
            groups.append(rest[-2:])
            rest = rest[:-2]
        if rest:
            groups.append(rest)
        formatted_int = ",".join(reversed(groups)) + "," + last3
    else:
        formatted_int = int_part
    return f"{sign}₹{formatted_int}.{dec_part}" if decimals > 0 else f"{sign}₹{formatted_int}"


def _eur_to_inr(eur_value: float | None) -> float | None:
    if eur_value is None or (isinstance(eur_value, float) and math.isnan(eur_value)):
        return None
    return float(eur_value) * EUR_TO_INR


def _fmt_inr_from_eur(eur_value: float | None, decimals: int = 2) -> str:
    return _format_inr_exact(_eur_to_inr(eur_value), decimals=decimals)


def _fmt_inr_compact_from_eur(eur_value: float | None) -> str:
    inr = _eur_to_inr(eur_value)
    if inr is None:
        return "N/A"
    sign = "-" if inr < 0 else ""
    abs_inr = abs(inr)
    if abs_inr >= 1e7:
        return f"{sign}₹{abs_inr / 1e7:.2f} Cr"
    if abs_inr >= 1e5:
        return f"{sign}₹{abs_inr / 1e5:.2f} L"
    return _format_inr_exact(inr, decimals=0)


def _convert_eur_text_to_inr(text: str | None) -> str:
    if not text:
        return ""

    def _repl(match: re.Match[str]) -> str:
        raw_num = match.group(1).replace(",", "")
        try:
            eur_val = float(raw_num)
        except ValueError:
            return match.group(0)
        return _fmt_inr_compact_from_eur(eur_val)

    return re.sub(r"€([0-9,]+(?:\.[0-9]+)?)", _repl, str(text))


def _style_fig(fig: go.Figure, height: int = 380) -> go.Figure:
    fig.update_layout(
        template="plotly_dark",
        height=height,
        paper_bgcolor="rgba(15, 23, 42, 0.5)",
        plot_bgcolor="rgba(15, 23, 42, 0.5)",
        font=dict(color="#E2E8F0", size=13),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        margin=dict(l=32, r=24, t=56, b=36),
    )
    return fig


def _severity_badge(label: str) -> str:
    low = (label or "").lower()
    if any(k in low for k in ("crit", "fraud", "recall_degrad", "reject", "collapse", "breach")):
        cls = "badge-crit"
    elif any(k in low for k in ("high", "warn", "drift", "pending", "demo", "await")):
        cls = "badge-high"
    elif any(k in low for k in ("med", "disagree", "cand", "shadow", "superseded")):
        cls = "badge-med"
    else:
        cls = "badge-ok"
    return f'<span class="badge {cls}">{label}</span>'


def _load_json_if_exists(path: str | Path) -> dict[str, Any] | None:
    p = Path(path)
    if p.exists():
        return json.loads(p.read_text(encoding="utf-8"))
    return None


@st.cache_resource
def _get_predictor() -> FraudPredictor | None:
    bundle = Path("artifacts/phase4/phase4_active_bundle.joblib")
    if not bundle.exists():
        return None
    return FraudPredictor.from_artifacts("artifacts/phase4")


@st.cache_data
def _load_monitoring_sample(profile: str = "lightweight") -> pd.DataFrame | None:
    p = Path("data/features") / f"graph_{profile}" / "monitoring.parquet"
    if not p.exists():
        return None
    return pd.read_parquet(p)


def _render_overview() -> None:
    st.header("1. Banking Risk Overview")
    st.caption(
        f"SynSEPA is a European synthetic payment dataset; monetary figures are displayed in INR (₹) "
        f"using a fixed illustrative research conversion rate (1 EUR = ₹{EUR_TO_INR:.2f}). Underlying ML models remain natively scaled in EUR."
    )

    with SessionLocal() as db:
        active_mv = db.query(ModelVersion).filter(ModelVersion.is_active.is_(True)).first()
        open_alerts = db.query(Alert).filter(Alert.status == "open").count()
        active_invs = db.query(Investigation).filter(
            Investigation.status.notin_(["completed_model_activated", "completed_retained_champion", "cancelled"])
        ).count()
        latest_met = (
            db.query(MonitoringMetric)
            .filter(MonitoringMetric.segment_name == "overall", MonitoringMetric.recall.is_not(None))
            .order_by(MonitoringMetric.window_id.desc(), MonitoringMetric.created_at.desc())
            .first()
        )

    model_label = active_mv.model_version if active_mv else "Not Trained"
    if len(model_label) > 22:
        model_label = f"{model_label[:19]}..."

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Active Model", model_label)
    c2.metric("Active Open Alerts", open_alerts)
    c3.metric("Active Investigations", active_invs)
    c4.metric(
        f"Latest Scored Window ({latest_met.window_id})" if latest_met else "Latest Window Recall",
        f"{latest_met.recall:.3f}" if (latest_met and latest_met.recall is not None) else "N/A",
    )

    if active_mv:
        op_thresh = (active_mv.threshold_config or {}).get("operating_alert_threshold")
        thresh_txt = f" | Threshold: {op_thresh:.4f}" if op_thresh is not None else ""
        st.markdown(
            _severity_badge(f"Status: {active_mv.status}")
            + _severity_badge(f"Type: {active_mv.model_type}{thresh_txt}"),
            unsafe_allow_html=True,
        )

    if latest_met and latest_met.operational_metrics:
        op = latest_met.operational_metrics
        mature_n = op.get("mature_txns_evaluated", latest_met.mature_sample_count)
        conf_f = op.get("confirmed_frauds", op.get("confirmed_fraud_detected", 0))
        st.caption(
            f"Latest completed monitoring window: `{latest_met.window_id}` "
            f"(model: `{latest_met.model_version}`, mature txns={mature_n:,} of {latest_met.transactions_processed:,}; "
            "MON_W05 excluded from confirmed recall due to pending label maturity)."
        )
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Mature Transfers", f"{mature_n:,}")
        k2.metric("Confirmed Frauds (TP+FN)", f"{conf_f:,}")
        k3.metric("Fraud Detected (INR)", _fmt_inr_compact_from_eur(op.get("fraudulent_value_detected_eur", 0)))
        k4.metric("Fraud Missed (INR)", _fmt_inr_compact_from_eur(op.get("fraudulent_value_missed_eur", 0)))

    p10 = _load_json_if_exists("artifacts/phase10/phase10_evaluation_report.json")
    if p10:
        ft = p10.get("untouched_final_test_evaluation") or {}
        exp_b = p10.get("experiment_b_emerging_typology_adaptation") or {}
        if ft.get("status") == "completed":
            st.subheader("Generalisation vs. Autonomous Adaptation Summary")
            tm = ft["operating_threshold_metrics"]
            g1, g2, g3, g4 = st.columns(4)
            g1.metric("Holdout Test Recall (Static)", f"{tm.get('recall', 0):.2%}")
            g2.metric("Holdout Test PR-AUC (Static)", f"{tm.get('average_precision', 0):.4f}")
            if exp_b.get("status") == "completed":
                b_fixed = exp_b["1_fixed_champion"]["future_test_metrics"]
                b_agent = exp_b["4_three_agent_langgraph_workflow"]["future_test_metrics"]
                b_single = exp_b["3_single_agent_adaptation"]["future_test_metrics"]
                g3.metric("Exp B Future Recall (3-Agent)", f"{b_agent['recall']:.2%}")
                g4.metric("Exp B Future Recall (Single-Agent)", f"{b_single['recall']:.2%}")
                st.markdown(
                    f'<div class="info-card"><strong>Key Scientific Finding:</strong> '
                    f'Jan–Oct SynSEPA contains 100% <code>romance</code> fraud; unseen <code>CEO</code>, <code>invoice</code>, '
                    f'and <code>impersonation</code> typologies emerge on Dec 10. Static recall drops to '
                    f'<strong>{tm.get("recall", 0):.2%}</strong> on original holdout (<strong>{b_fixed["recall"]:.2%}</strong> '
                    f'on disjoint Dec 22–31 test, {_fmt_inr_compact_from_eur(b_fixed["operational_cost_eur"])} simulated cost). '
                    f'Probability recalibration + threshold adjustment recovers 24.64% while remaining within both FPR (&le;1%) '
                    f'and capacity (120/10k) limits; full retraining recovers <strong>{b_agent["recall"]:.2%}</strong> '
                    f'(3-Agent, {_fmt_inr_compact_from_eur(b_agent["operational_cost_eur"])}) to '
                    f'<strong>{b_single["recall"]:.2%}</strong> '
                    f'(Single-Agent, {_fmt_inr_compact_from_eur(b_single["operational_cost_eur"])}) but breaches FPR/capacity limits '
                    f'and is flagged for human governance review.</div>',
                    unsafe_allow_html=True,
                )

    p4 = _load_json_if_exists("artifacts/phase4/phase4_results.json")
    if p4:
        st.subheader("Phase 4 Base Selection, Validation Baseline & Calibration")
        cal = p4.get("calibration_report", {})
        vm = p4.get("validation_metrics", {})
        vm1 = p4.get("validation_metrics_at_1pct_fpr", {})
        base_sel = p4.get("base_model_selection") or {}
        b_op = vm.get("banking_operational", {})
        cal_n = cal.get("evaluated_samples") or cal.get("oof_evaluated_samples")

        summary = {
            "selected_base_model": base_sel.get("selected_base_model", "phase2_behavioural_anomaly"),
            "selection_rationale": base_sel.get("rationale"),
            "selected_strategy": p4.get("ensemble_selection", {}).get("selected_strategy", "xgb_only"),
            "validation_transactions": vm.get("transactions_processed"),
            "validation_frauds": vm.get("positive_labels"),
            "operating_threshold": p4.get("risk_thresholds", {}).get("operating_alert_threshold"),
            "operating_recall": vm.get("recall"),
            "operating_precision": vm.get("precision"),
            "operating_fpr": vm.get("false_positive_rate"),
            "pr_auc_average_precision": vm.get("average_precision"),
            "strict_recall_at_le_1pct_fpr": vm1.get("recall") if vm1 else None,
            "strict_actual_fpr": vm1.get("false_positive_rate") if vm1 else None,
            "calibration_protocol": cal.get("evaluation_protocol", "chronological_forward_chaining"),
            "calibration_oof_samples": cal_n,
            "brier_before_vs_after": f"{cal.get('brier_before')} -> {cal.get('brier_after_oof')}",
            "constant_prevalence_brier_oof": cal.get("constant_prevalence_baseline_brier"),
            "ece_before_vs_after": f"{cal.get('ece_before')} -> {cal.get('ece_after_oof')}",
            "fraud_detected_inr": _fmt_inr_from_eur(b_op.get("fraud_amount_detected_eur", 0.0)),
            "fraud_missed_inr": _fmt_inr_from_eur(b_op.get("fraud_amount_missed_eur", 0.0)),
        }
        st.json(summary)

        rel_bins = cal.get("reliability_bins") or []
        if rel_bins:
            rel_df = pd.DataFrame(rel_bins)
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=[0, 1],
                    y=[0, 1],
                    mode="lines",
                    name="Perfect Calibration",
                    line=dict(dash="dash", color="#64748B"),
                )
            )
            fig.add_trace(
                go.Scatter(
                    x=rel_df["mean_predicted_prob"],
                    y=rel_df["observed_fraud_rate"],
                    mode="lines+markers",
                    name="Calibrated Model",
                    text=[f"n={int(c)}" for c in rel_df.get("count", [])],
                    hovertemplate="Pred=%{x:.4f}<br>Obs=%{y:.4f}<br>%{text}<extra></extra>",
                    line=dict(color="#38BDF8", width=2.5),
                    marker=dict(size=9),
                )
            )
            fig.update_layout(
                title=f"Chronological OOF Reliability Diagram (n={cal_n:,})" if cal_n else "Chronological OOF Reliability Diagram",
                xaxis_title="Mean Predicted Probability",
                yaxis_title="Observed Fraud Rate",
            )
            st.plotly_chart(_style_fig(fig, height=340), width="stretch")
            st.dataframe(rel_df, width="stretch")


def _render_live_monitor() -> None:
    st.header("2. Live Transaction Monitor")
    st.caption(
        f"Interactive Transaction Risk Scoring Simulator (prior-only history lookup at selected timestamp; "
        f"INR inputs converted internally to native SynSEPA EUR at fixed illustrative rate 1 EUR = ₹{EUR_TO_INR:.2f})."
    )
    predictor = _get_predictor()
    if predictor is None:
        st.warning("Active Phase 4 bundle not found.")
        return

    mon_df = _load_monitoring_sample()
    col_a, col_b = st.columns(2)
    with col_a:
        default_acct = str(mon_df["account_id"].iloc[0]) if mon_df is not None else "ACC_00001"
        acct_id = st.text_input("Originating Account ID", value=default_acct)
        persona = st.selectbox("Persona (Simulation Override)", ["employee", "business", "student", "retiree"])
        amount_inr = st.number_input(
            "Transfer Amount (INR ₹)",
            min_value=100.0,
            max_value=100_000_000.0,
            value=245_000.0,
            step=1_000.0,
        )
    with col_b:
        bene_iban = st.text_input("Beneficiary IBAN", value="GB99NEWBENE00012345")
        remit_cat = st.selectbox("Payment Category", ["invoice", "transfer", "salary", "grocery"])
        ts_str = st.text_input("Timestamp (ISO)", value="2024-10-15T14:30:00")

    if st.button("Score Initiated Transfer", type="primary"):
        amount_eur = float(amount_inr) / EUR_TO_INR
        hist_summary = ""
        if mon_df is not None:
            ts_cutoff = pd.to_datetime(ts_str)
            acct_hist = mon_df[mon_df["account_id"] == acct_id].copy()
            acct_hist["timestamp"] = pd.to_datetime(acct_hist["timestamp"])
            prior_hist = acct_hist[acct_hist["timestamp"] < ts_cutoff].tail(200).copy()
            predictor._history_df = prior_hist
            mean_hist_eur = float(prior_hist["amount"].mean()) if len(prior_hist) else 0.0
            mean_hist_inr = mean_hist_eur * EUR_TO_INR
            hist_summary = (
                f"Prior-only history used: {len(prior_hist)} transactions strictly before {ts_str} "
                f"(historical mean amount: {_format_inr_exact(mean_hist_inr)}, current transfer: "
                f"{_format_inr_exact(amount_inr)}, ratio: {(amount_inr / mean_hist_inr):.2f}x)"
                if mean_hist_inr > 0
                else f"Prior-only history used: {len(prior_hist)} transactions strictly before {ts_str}."
            )

        res = predictor.predict_transaction(
            {
                "transaction_id": "TXN_UI_PREVIEW",
                "account_id": acct_id,
                "persona": persona,
                "timestamp": ts_str,
                "sender_iban": f"DE89{acct_id}",
                "beneficiary_iban": bene_iban,
                "amount": amount_eur,
                "remittance_category": remit_cat,
            }
        )
        op_thresh = predictor.decision_engine.thresholds.operating_alert_threshold
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Calibrated Fraud Prob", f"{res['fraud_probability']:.4f}")
        m2.metric("Tabular Prob", f"{res['tabular_probability']:.4f}")
        m3.metric("Anomaly Score", f"{res['anomaly_score']:.4f}")
        m4.metric("Risk Category", res["risk_category"])
        st.markdown(
            _severity_badge(res["risk_category"])
            + _severity_badge(f"Model: {predictor.model_version}")
            + _severity_badge(f"Threshold: {op_thresh:.4f}"),
            unsafe_allow_html=True,
        )
        if hist_summary:
            st.caption(hist_summary)
        st.info(f"**Simulated Action:** {res['recommended_action']} (Latency: {res['inference_latency_ms']} ms)")
        st.write("**Top SHAP Feature Associations:**")
        for exp in res["explanations"]:
            st.write(f"- {exp}")


def _render_account_intelligence() -> None:
    st.header("3. Account & Beneficiary Intelligence")
    mon_df = _load_monitoring_sample()
    if mon_df is None:
        st.info("Monitoring feature data not found.")
        return

    tab_acct, tab_bene = st.tabs(["Originating Account View", "Beneficiary Intelligence"])
    with tab_acct:
        accts = sorted(mon_df["account_id"].unique().tolist())[:200]
        selected_acct = st.selectbox("Select Account ID", accts)
        acct_df = mon_df[mon_df["account_id"] == selected_acct].copy()
        acct_df["ts_dt"] = pd.to_datetime(acct_df["timestamp"])
        acct_df = acct_df.sort_values("ts_dt")
        acct_df["amount_inr"] = (acct_df["amount"] * EUR_TO_INR).round(2)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Transactions", f"{len(acct_df):,}")
        c2.metric("Beneficiaries", f"{acct_df['beneficiary_iban'].nunique():,}")
        c3.metric("Mean Amount (INR)", _fmt_inr_from_eur(float(acct_df["amount"].mean()), decimals=0) if len(acct_df) else "N/A")
        c4.metric("Max 7d Velocity", int(acct_df["acct_txn_count_7d"].max()) if len(acct_df) else 0)

        fig = px.line(
            acct_df,
            x="ts_dt",
            y="amount_inr",
            color="is_fraud",
            color_discrete_sequence=["#38BDF8", "#F43F5E"],
            title=f"Transfer Amounts (INR) — {selected_acct}",
            labels={"ts_dt": "Date", "amount_inr": "Amount (INR ₹)"},
        )
        fig.update_xaxes(tickformat="%b %d")
        st.plotly_chart(_style_fig(fig), width="stretch")

        st.caption(
            "Note: `calc_is_new_beneficiary` indicates first observed transfer in the dataset history "
            "(distinct from pre-dataset bank relationships)."
        )
        disp_df = acct_df.head(50).copy()
        disp_df["amount_inr"] = disp_df["amount"].apply(lambda x: _fmt_inr_from_eur(float(x)))
        cols = [
            c
            for c in [
                "transaction_id",
                "timestamp",
                "beneficiary_iban",
                "amount_inr",
                "remittance_category",
                "calc_is_new_beneficiary",
                "acct_txn_count_7d",
                "bene_prev_payments_from_acct",
                "amount_to_acct_mean_ratio",
            ]
            if c in disp_df.columns
        ]
        st.dataframe(disp_df[cols], width="stretch")

    with tab_bene:
        top_benes = mon_df["beneficiary_iban"].value_counts().head(150).index.tolist()
        sel_bene = st.selectbox("Select Beneficiary IBAN", top_benes)
        bdf = mon_df[mon_df["beneficiary_iban"] == sel_bene].copy()
        bdf["ts_dt"] = pd.to_datetime(bdf["timestamp"])
        bdf = bdf.sort_values("ts_dt")
        span_days = int((bdf["ts_dt"].max() - bdf["ts_dt"].min()).days) if len(bdf) > 1 else 0
        b1, b2, b3, b4 = st.columns(4)
        b1.metric("Incoming Transfers", f"{len(bdf):,}")
        b2.metric("Unique Senders", f"{bdf['account_id'].nunique():,}")
        b3.metric("Total Incoming (INR)", _fmt_inr_compact_from_eur(float(bdf["amount"].sum())))
        b4.metric("Observed Span (Days)", f"{span_days}")

        bdisp = bdf.head(50).copy()
        bdisp["amount_inr"] = bdisp["amount"].apply(lambda x: _fmt_inr_from_eur(float(x)))
        st.dataframe(
            bdisp[["transaction_id", "timestamp", "account_id", "amount_inr", "remittance_category", "is_fraud"]],
            width="stretch",
        )


def _render_relationship_graph() -> None:
    st.header("4. Relationship Graph")
    st.caption(
        "Chronological prior-only NetworkX graph exploration (no GNN claimed; graph features were "
        "evaluated in Phase 3 ablation and excluded from the Phase 4 classifier where Phase 2 scored higher PR-AUC)."
    )
    mon_df = _load_monitoring_sample()
    if mon_df is None:
        st.info("Graph data not found.")
        return

    sample_slice = mon_df.head(15000)
    candidates = sample_slice[sample_slice["is_fraud"] == 1]
    if "graph_component_size" in candidates.columns and not candidates.empty:
        candidates = candidates.sort_values("graph_component_size", ascending=False)
    choices = candidates["transaction_id"].head(25).tolist() or sample_slice["transaction_id"].head(25).tolist()
    sel_txn = st.selectbox("Inspect Transaction Neighborhood", choices)

    sub = extract_transaction_neighborhood(sample_slice, transaction_id=sel_txn, hops=2, max_nodes=40)
    st.caption(sub["disclaimer"])

    nodes = sub["nodes"]
    if not nodes:
        st.info("No prior neighborhood nodes found for this transaction.")
        return

    node_map = {n["id"]: n for n in nodes}
    edge_x, edge_y = [], []
    for e in sub["edges"]:
        u, v = node_map.get(e["source"]), node_map.get(e["target"])
        if u and v:
            edge_x.extend([u["x"], v["x"], None])
            edge_y.extend([u["y"], v["y"], None])

    xs = [n["x"] for n in nodes]
    ys = [n["y"] for n in nodes]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            name="Historical Transfer",
            line=dict(width=1.5, color="#64748B"),
            hoverinfo="none",
        )
    )
    for group_name, color, pred in [
        ("Target Transaction Endpoint", "#F43F5E", lambda n: n["is_target_sender"] or n["is_target_beneficiary"]),
        ("Connected Sender", "#38BDF8", lambda n: not (n["is_target_sender"] or n["is_target_beneficiary"]) and n["node_type"] == "sender"),
        ("Connected Beneficiary", "#10B981", lambda n: not (n["is_target_sender"] or n["is_target_beneficiary"]) and n["node_type"] != "sender"),
    ]:
        grp = [n for n in nodes if pred(n)]
        if grp:
            fig.add_trace(
                go.Scatter(
                    x=[n["x"] for n in grp],
                    y=[n["y"] for n in grp],
                    mode="markers+text",
                    name=group_name,
                    text=[n["raw_id"][:10] for n in grp],
                    textposition="top center",
                    hovertext=[f"{n['node_type']}: {n['raw_id']}" for n in grp],
                    hoverinfo="text",
                    marker=dict(size=15, color=color, line=dict(width=1.5, color="#F8FAFC")),
                )
            )

    pad_x = max(0.65, (max(xs) - min(xs)) * 0.35)
    pad_y = max(0.65, (max(ys) - min(ys)) * 0.35)
    fig.update_layout(
        title=f"2-Hop Prior History Around {sel_txn} ({len(nodes)} nodes, {len(sub['edges'])} edges)",
        xaxis=dict(range=[min(xs) - pad_x, max(xs) + pad_x], zeroline=False, showgrid=False),
        yaxis=dict(range=[min(ys) - pad_y, max(ys) + pad_y], zeroline=False, showgrid=False),
    )
    st.plotly_chart(_style_fig(fig, height=440), width="stretch")


def _render_monitoring() -> None:
    st.header("5. Model Monitoring & Statistical Drift")
    st.caption(
        "Every monitoring metric below (Recall, Precision, FPR) is derived from the exact mature-label "
        "confusion matrix (TP, FN, FP, TN) for that scoring window. All windows use the same static model version."
    )
    c_opt1, c_opt2 = st.columns(2)
    show_history = c_opt1.checkbox("Include superseded historical scoring runs", value=False)
    show_superseded_alerts = c_opt2.checkbox("Include superseded historical alerts", value=False)

    with SessionLocal() as db:
        metrics = (
            db.query(MonitoringMetric)
            .filter(MonitoringMetric.segment_name == "overall")
            .order_by(MonitoringMetric.window_id.asc(), MonitoringMetric.created_at.desc())
            .all()
        )
        drifts = db.query(DriftReport).order_by(DriftReport.created_at.desc()).limit(50).all()
        alerts_q = db.query(Alert)
        if not show_superseded_alerts:
            alerts_q = alerts_q.filter(Alert.status == "open")
        alerts = alerts_q.order_by(Alert.created_at.desc()).limit(30).all()

    if metrics:
        if not show_history:
            dedup: dict[str, MonitoringMetric] = {}
            for m in metrics:
                if m.window_id not in dedup:
                    dedup[m.window_id] = m
            display_metrics = [dedup[k] for k in sorted(dedup.keys())]
        else:
            display_metrics = metrics

        m_rows = []
        for m in display_metrics:
            op = m.operational_metrics or {}
            cm = op.get("confusion_matrix") or {}
            tp = cm.get("tp")
            fn = cm.get("fn")
            fp = cm.get("fp")
            tn = cm.get("tn")
            conf_frauds = (tp + fn) if (tp is not None and fn is not None) else op.get("confirmed_frauds")
            mature_eval = (tp + fp + fn + tn) if all(v is not None for v in (tp, fp, fn, tn)) else m.mature_sample_count
            m_rows.append(
                {
                    "window_id": m.window_id,
                    "model_version": m.model_version,
                    "total_txns": m.transactions_processed,
                    "mature_txns": mature_eval,
                    "confirmed_frauds": conf_frauds,
                    "TP": tp,
                    "FN": fn,
                    "FP": fp,
                    "TN": tn,
                    "recall": m.recall,
                    "precision": m.precision,
                    "fpr": m.false_positive_rate,
                    "label_status": "Confirmed mature labels" if m.recall is not None else "Pending label maturity (excluded)",
                }
            )
        m_df = pd.DataFrame(m_rows)
        plot_df = m_df.dropna(subset=["recall"])
        if not plot_df.empty:
            fig = px.line(
                plot_df,
                x="window_id",
                y=["recall", "precision", "fpr"],
                markers=True,
                color_discrete_sequence=["#10B981", "#38BDF8", "#F43F5E"],
                title="Confirmed Mature-Label Performance Over Time (Recall, Precision & FPR)",
                labels={"value": "Score", "window_id": "Window", "variable": "Metric"},
            )
            st.plotly_chart(_style_fig(fig), width="stretch")
        st.dataframe(m_df, width="stretch")

    if drifts:
        st.subheader("Drift Diagnostics")
        crit_cnt = sum(1 for d in drifts if (d.severity or "").lower() in ("critical", "high"))
        st.markdown(
            _severity_badge(f"Records: {len(drifts)}")
            + _severity_badge(f"Elevated / Critical: {crit_cnt}"),
            unsafe_allow_html=True,
        )
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "window_id": d.window_id,
                        "feature": d.feature_name,
                        "category": d.drift_category,
                        "psi": d.psi,
                        "js": d.js_divergence,
                        "severity": d.severity,
                    }
                    for d in drifts
                ]
            ),
            width="stretch",
        )

    st.subheader("Monitoring Alerts")
    if alerts:
        alert_rows = [
            {
                "alert_id": a.alert_id,
                "status": a.status,
                "window": a.window_id,
                "type": a.alert_type,
                "severity": a.severity,
                "segment": a.affected_segment,
                "summary": _convert_eur_text_to_inr(a.summary),
            }
            for a in alerts
        ]
        st.dataframe(pd.DataFrame(alert_rows), width="stretch")
        selected_alert_id = st.selectbox("Inspect Full Alert Details", [r["alert_id"] for r in alert_rows])
        chosen = next((r for r in alert_rows if r["alert_id"] == selected_alert_id), None)
        if chosen:
            st.markdown(
                f'<div class="info-card">{_severity_badge(chosen["severity"])} '
                f'{_severity_badge(f"Status: {chosen["status"]}")} '
                f'<strong>{chosen["type"]}</strong> ({chosen["window"]})<br/>{chosen["summary"]}</div>',
                unsafe_allow_html=True,
            )
    else:
        st.info("No active open monitoring alerts.")


def _render_agent_control_centre() -> None:
    st.header("6. Autonomous Agent Control Centre")
    c1, c2 = st.columns([2, 1])
    with c1:
        max_iter = st.slider("Max Research Iterations", 1, 5, 2)
        max_exp = st.slider("Max Experiments Budget", 1, 15, 6)
    with c2:
        auto_app = st.checkbox("Demo Mode Auto-Approve (Simulated)", value=False)
        if st.button("Run 3-Agent Investigation", type="primary"):
            with st.spinner("Running Diagnostic -> Research -> Experimentation..."):
                res = run_autonomous_investigation(
                    auto_approve=auto_app,
                    max_iterations=max_iter,
                    max_experiments=max_exp,
                )
            st.success(f"{res['incident_id']} — {res['workflow_status']}")

    with SessionLocal() as db:
        invs = db.query(Investigation).order_by(Investigation.created_at.desc()).limit(10).all()
        if invs:
            sel = st.selectbox("Select Investigation", [i.incident_id for i in invs])
            inv = db.get(Investigation, sel)
            runs = db.query(AgentRun).filter(AgentRun.incident_id == sel).all()
            diag = db.query(DiagnosticReport).filter(DiagnosticReport.incident_id == sel).first()
            status_display = (
                "Awaiting Human Governance Approval"
                if (inv.status == "running" and inv.current_node == "human_approval")
                else inv.status
            )
            st.markdown(
                _severity_badge(f"Status: {status_display}")
                + _severity_badge(f"Node: {inv.current_node}")
                + _severity_badge(f"Iter: {inv.iteration_number}"),
                unsafe_allow_html=True,
            )
            if runs:
                st.dataframe(
                    pd.DataFrame(
                        [
                            {
                                "agent": r.agent_name,
                                "status": r.status,
                                "tokens": r.prompt_tokens + r.completion_tokens,
                                "duration_s": r.duration_sec,
                                "summary": _convert_eur_text_to_inr(r.summary),
                            }
                            for r in runs
                        ]
                    ),
                    width="stretch",
                )
                st.caption("Note: Experimentation Agent uses 0 LLM tokens because model training and evaluation run via deterministic ML tools.")
            if diag:
                st.subheader("Diagnostic Findings")
                st.markdown(
                    f'<div class="info-card"><strong>Research Objective:</strong><br/>{diag.research_objective}</div>',
                    unsafe_allow_html=True,
                )
                st.json(diag.full_payload)


def _render_research_and_experiments() -> None:
    st.header("7. Research & Controlled Experiments")
    with SessionLocal() as db:
        res_reports = db.query(ResearchReport).order_by(ResearchReport.created_at.desc()).limit(10).all()
        hyps = db.query(Hypothesis).order_by(Hypothesis.created_at.desc()).limit(25).all()
        exps = db.query(Experiment).order_by(Experiment.created_at.desc()).limit(25).all()
        metrics_map = {m.experiment_id: m for m in db.query(ExperimentMetric).all()}

    p4 = _load_json_if_exists("artifacts/phase4/phase4_results.json")
    cost_doc = (p4 or {}).get("cost_formula_documentation")
    if cost_doc:
        inv_cost_inr = _fmt_inr_from_eur(cost_doc["investigation_cost_eur"], decimals=2)
        fp_cost_inr = _fmt_inr_from_eur(cost_doc["genuine_disruption_cost_eur"], decimals=2)
        st.markdown(
            f'<div class="info-card"><strong>Operational Cost Formula (Assumed Research Parameters; fixed illustrative rate 1 EUR = ₹{EUR_TO_INR:.2f}):</strong><br/>'
            f'<code>Total Cost (INR) = {cost_doc["missed_fraud_cost_multiplier"]} × sum(missed_fraud_INR) '
            f'+ {inv_cost_inr} × (TP + FP) + {fp_cost_inr} × FP</code><br/>'
            f'FN multiplier = {cost_doc["missed_fraud_cost_multiplier"]}x, '
            f'investigation = {inv_cost_inr}/alert, '
            f'FP disruption = {fp_cost_inr}/FP, '
            f'target FPR = {cost_doc["target_fpr_policy"]:.1%}</div>',
            unsafe_allow_html=True,
        )

    if res_reports:
        st.subheader("RAG Retrieval & Research Reports")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "incident_id": r.incident_id,
                        "iter": r.iteration,
                        "retrieved_sources": ", ".join(r.retrieved_sources or []),
                        "summary": r.summary,
                    }
                    for r in res_reports
                ]
            ),
            width="stretch",
        )

    if hyps:
        st.subheader("Generated Hypotheses & Evidence")
        hyp_rows = [
            {
                "hypothesis_id": h.hypothesis_id,
                "incident_id": h.incident_id,
                "iter": h.iteration,
                "strategy": h.proposed_strategy,
                "component": h.affected_component,
                "status": h.status,
            }
            for h in hyps
        ]
        st.dataframe(pd.DataFrame(hyp_rows), width="stretch")
        sel_hyp_id = st.selectbox("Inspect Full Hypothesis Rationale & Evidence", [h.hypothesis_id for h in hyps])
        sel_hyp = next((h for h in hyps if h.hypothesis_id == sel_hyp_id), None)
        if sel_hyp:
            st.markdown(
                f'<div class="info-card"><strong>{sel_hyp.hypothesis_id} ({sel_hyp.incident_id} — {sel_hyp.proposed_strategy})</strong><br/>'
                f'{sel_hyp.technical_rationale}</div>',
                unsafe_allow_html=True,
            )

    if exps:
        st.subheader("Executed ML Experiments (Scenario 5 Romance-Shift Adaptation Split)")
        st.caption("These controlled experiments evaluate Scenario 5 adaptation_val; see Page 9 Part B for the harder December emerging-typology Experiment B.")
        rows = []
        for e in exps:
            m = metrics_map.get(e.experiment_id)
            rows.append(
                {
                    "experiment_id": e.experiment_id,
                    "incident_id": e.incident_id,
                    "hypothesis_id": e.hypothesis_id,
                    "eval_split": m.split_name if m else "adaptation_val",
                    "status": e.status,
                    "recall": m.recall if m else None,
                    "fpr": m.false_positive_rate if m else None,
                    "pr_auc": m.average_precision if m else None,
                    "cost_inr": _fmt_inr_from_eur(m.operational_cost_eur, decimals=0) if (m and m.operational_cost_eur is not None) else None,
                    "runtime_s": e.training_runtime_sec,
                }
            )
        st.dataframe(pd.DataFrame(rows), width="stretch")


def _render_model_governance() -> None:
    st.header("8. Model Governance & Human-in-the-Loop")
    st.caption(
        "Backend enforces independent validation provenance, explicit human approval (separate from validation), "
        "single active champion, and audited rollback."
    )
    with SessionLocal() as db:
        models = db.query(ModelVersion).order_by(ModelVersion.created_at.desc()).all()
        audits = db.query(AuditLog).order_by(AuditLog.created_at.desc()).limit(25).all()

    if models:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "model_id": m.model_id,
                        "version": m.model_version,
                        "type": m.model_type,
                        "governance_status": m.status,
                        "active": "Active" if m.is_active else "Inactive",
                    }
                    for m in models
                ]
            ),
            width="stretch",
        )
        sel_id = st.selectbox("Select Model ID", [m.model_id for m in models])
        c1, c2, c3, c4 = st.columns(4)
        if c1.button("Approve (Human)"):
            st.success(register_human_approval(sel_id, "approved", reviewer="authorized_human_reviewer"))
        if c2.button("Reject (Human)"):
            st.warning(register_human_approval(sel_id, "rejected", reviewer="authorized_human_reviewer"))
        if c3.button("Activate (Simulated)"):
            try:
                st.success(activate_validated_model(sel_id, actor="authorized_human_operator"))
            except Exception as exc:
                st.error(str(exc))
        if c4.button("Rollback to Selected"):
            try:
                st.info(rollback_to_model(sel_id, actor="authorized_human_operator"))
            except Exception as exc:
                st.error(str(exc))

    if audits:
        st.subheader("Governance Audit Log")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "time": a.created_at.isoformat(),
                        "actor": a.actor,
                        "action": a.action,
                        "mode": (a.details or {}).get("approval_mode", "-"),
                        "entity_id": a.entity_id or "-",
                    }
                    for a in audits
                ]
            ),
            width="stretch",
        )


def _render_evaluation_dashboard() -> None:
    st.header("9. Evaluation Dashboard")
    st.caption(
        f"Monetary figures displayed in INR (₹) using a fixed illustrative research conversion rate "
        f"(1 EUR = ₹{EUR_TO_INR:.2f}; SynSEPA remains a European synthetic dataset)."
    )
    p1 = _load_json_if_exists("artifacts/phase1/phase1_baseline_results.json")
    p2 = _load_json_if_exists("artifacts/phase2/phase2_results.json")
    p3 = _load_json_if_exists("artifacts/phase3/phase3_results.json")
    p4 = _load_json_if_exists("artifacts/phase4/phase4_results.json")
    p10 = _load_json_if_exists("artifacts/phase10/phase10_evaluation_report.json")

    if p10 and (p10.get("dataset_distribution_audit") or {}).get("splits"):
        st.subheader("Part 0: Chronological Dataset Split & Fraud-Category Audit")
        audit = p10["dataset_distribution_audit"]
        st.dataframe(pd.DataFrame(audit["splits"]), width="stretch")
        st.caption(audit.get("scientific_finding", ""))

    st.subheader("Part A: Fraud Model Progression (Validation Split, Strict FPR <= 1%)")
    rows = []
    if p1:
        lr = p1["models"]["logistic_regression"]["validation_metrics"]
        xg1 = p1["models"]["xgboost_phase1"]["validation_metrics"]
        rows.append({"stage": "P1: LogReg", "pr_auc": lr["average_precision"], "recall_at_le_1pct_fpr": lr["recall"], "actual_fpr": lr["false_positive_rate"]})
        rows.append({"stage": "P1: XGBoost", "pr_auc": xg1["average_precision"], "recall_at_le_1pct_fpr": xg1["recall"], "actual_fpr": xg1["false_positive_rate"]})
    if p2:
        xg2 = p2["xgboost_behavioural_plus_anomaly"]["validation_metrics"]
        rows.append({"stage": "P2: +Behav/IForest", "pr_auc": xg2["average_precision"], "recall_at_le_1pct_fpr": xg2["recall"], "actual_fpr": xg2["false_positive_rate"]})
    if p3:
        xg3 = p3["ablation_comparison"]["xgboost_with_graph"]["validation_metrics"]
        rows.append({"stage": "P3: +Graph", "pr_auc": xg3["average_precision"], "recall_at_le_1pct_fpr": xg3["recall"], "actual_fpr": xg3["false_positive_rate"]})
    if p4:
        vm1 = p4.get("validation_metrics_at_1pct_fpr") or p4["validation_metrics"]
        rows.append({"stage": "P4: Calibrated (Selected)", "pr_auc": vm1["average_precision"], "recall_at_le_1pct_fpr": vm1["recall"], "actual_fpr": vm1["false_positive_rate"]})

    if rows:
        df = pd.DataFrame(rows)
        fig = px.bar(
            df,
            x="stage",
            y=["pr_auc", "recall_at_le_1pct_fpr"],
            barmode="group",
            color_discrete_sequence=["#38BDF8", "#10B981"],
            title="Validation Progression Across Phases (PR-AUC & Strict Recall @ FPR <= 1%)",
            labels={"value": "Score", "stage": "Pipeline Stage", "variable": "Metric"},
        )
        st.plotly_chart(_style_fig(fig, height=380), width="stretch")
        st.dataframe(df, width="stretch")

    if p10:
        exp_b = p10.get("experiment_b_emerging_typology_adaptation") or {}
        if exp_b.get("status") == "completed":
            st.subheader("Part B: Experiment B — Emerging December Typology Adaptation & Operational Feasibility")
            w = exp_b["window_design"]
            st.caption(
                f"Disjoint accounts: {exp_b['provenance']['disjoint_accounts']} (0 overlap with original holdout) | "
                f"Adapt Train: {w['adapt_train_window']} ({w['adapt_train_frauds']} frauds) | "
                f"Future Test: {w['future_test_window']} ({w['future_test_rows']:,} txns, {w['future_test_frauds']} frauds, "
                f"prevalence={w.get('future_test_fraud_prevalence', 0):.2%})"
            )
            b_rows = []
            for label, key in [
                ("1. Fixed Champion (Static)", "1_fixed_champion"),
                ("1b. Prob Recalibration & Threshold (No Retrain)", "1b_threshold_only_recalibration"),
                ("2. Conventional Retrain", "2_conventional_automatic_retraining"),
                ("3. Single-Agent Adaptation", "3_single_agent_adaptation"),
                ("4. 3-Agent LangGraph", "4_three_agent_langgraph_workflow"),
            ]:
                entry = exp_b.get(key)
                if not entry:
                    continue
                m = entry["future_test_metrics"]
                feas = m.get("operational_feasibility") or {}
                cap = feas.get("capacity_capped_evaluation") or {}
                retro = m.get("strict_recall_at_1pct_fpr") or {}
                b_rows.append(
                    {
                        "baseline": label,
                        "recall": m["recall"],
                        "precision": m["precision"],
                        "fpr": m["false_positive_rate"],
                        "alerts_per_10k": feas.get("alerts_per_10k_txns"),
                        "pr_auc": m["average_precision"],
                        "recall_at_120_10k": cap.get("recall_at_capacity"),
                        "retro_rec_le_1pct_fpr": retro.get("recall_at_target_fpr"),
                        "cost_scale": _fmt_inr_compact_from_eur(m["operational_cost_eur"]),
                        "feasible": feas.get("operationally_feasible"),
                        "governance_flag": feas.get("governance_flag"),
                        "runtime_s": entry.get("runtime_sec"),
                    }
                )
            st.dataframe(pd.DataFrame(b_rows), width="stretch")
            st.caption(
                "Note on 1b PR-AUC: Baseline 1b refits an isotonic probability calibrator on val + Dec 19–21 before "
                "re-optimizing the threshold (no tree retraining); isotonic step-function ties alter average precision "
                "(0.5268 -> 0.6612) while fixed-capacity recall (34.06%) and retrospective recall @ <=1% FPR (58.70%) remain identical."
            )
            st.info(exp_b.get("sample_size_and_capacity_note", ""))

            ft_fixed = exp_b["1_fixed_champion"]["future_test_metrics"].get("per_fraud_type") or {}
            ft_agent = exp_b["4_three_agent_langgraph_workflow"]["future_test_metrics"].get("per_fraud_type") or {}
            ft_single = exp_b["3_single_agent_adaptation"]["future_test_metrics"].get("per_fraud_type") or {}
            if ft_agent:
                rec_rows = []
                for ft_name in sorted(ft_agent.keys()):
                    rec_rows.append(
                        {
                            "fraud_type": ft_name,
                            "future_test_count": ft_agent[ft_name]["count"],
                            "fixed_champion_recall": ft_fixed.get(ft_name, {}).get("recall", 0.0),
                            "single_agent_recall": ft_single.get(ft_name, {}).get("recall", 0.0),
                            "three_agent_recall": ft_agent[ft_name]["recall"],
                            "three_agent_detected_inr": _fmt_inr_from_eur(ft_agent[ft_name]["detected_eur"], decimals=0),
                            "three_agent_missed_inr": _fmt_inr_from_eur(ft_agent[ft_name]["missed_eur"], decimals=0),
                        }
                    )
                st.write("**Per-Typology Recovery on Future Dec 22–31 Transfers (strongest evidence is impersonation, n=134):**")
                st.dataframe(pd.DataFrame(rec_rows), width="stretch")

        multi_s = p10.get("multi_scenario_benchmark") or {}
        if multi_s.get("scenarios"):
            st.subheader("Part C: Measured Multi-Scenario Comparative Matrix (4 Fair Governed Baselines × 4 Regimes)")
            # Long-format 3-column table so zero columns clip horizontally in PDF exports
            long_rows = []
            for s in multi_s["scenarios"]:
                for b_label, b_key in [
                    ("1. Fixed Champion", "1_fixed_champion"),
                    ("2. Conventional Retrain (Governed)", "2_conventional_retraining"),
                    ("3. Single-Agent", "3_single_agent"),
                    ("4. 3-Agent LangGraph", "4_three_agent_langgraph"),
                ]:
                    entry = s[b_key]
                    long_rows.append(
                        {
                            "operational_regime": s["regime"],
                            "baseline": b_label,
                            "measured_outcome": _convert_eur_text_to_inr(entry.get("summary", entry.get("action"))),
                        }
                    )
            st.dataframe(pd.DataFrame(long_rows), width="stretch", height=600)
            st.caption(multi_s.get("key_takeaway", ""))

        rag = p10.get("rag_evaluation")
        if rag:
            st.subheader("Part D: RAG Retrieval Benchmark & Methodology")
            r1, r2, r3 = st.columns(3)
            r1.metric("RAG Precision@K", f"{rag.get('mean_precision_at_k', 0):.3f}")
            r2.metric("RAG Recall@K", f"{rag.get('mean_recall_at_k', 0):.3f}")
            r3.metric("RAG MRR", f"{rag.get('mean_reciprocal_rank', 0):.3f}")
            meth = rag.get("methodology") or {}
            if meth:
                st.caption(
                    f"Queries: {meth.get('num_benchmark_queries')} | Top-K: {meth.get('top_k')} | "
                    f"Corpus: {meth.get('corpus')}"
                )

        final_test = p10.get("untouched_final_test_evaluation") or {}
        if final_test.get("status") == "completed":
            st.subheader("Part E: Original Holdout Test Evaluation (Static Champion, Frozen Validation Thresholds)")
            tm = final_test["operating_threshold_metrics"]
            rs = final_test.get("retrospective_strict_recall_at_1pct_fpr") or {}
            tc = final_test["calibration_on_test"]
            t_c1, t_c2, t_c3, t_c4 = st.columns(4)
            t_c1.metric("Test PR-AUC", f"{tm.get('average_precision', 0):.4f}")
            t_c2.metric("Test Recall (Frozen Op)", f"{tm.get('recall', 0):.4f}")
            t_c3.metric("Retro Recall @ <=1% FPR", f"{rs.get('recall_at_target_fpr', 0):.4f}")
            t_c4.metric("Test Brier (vs Hist Prev)", f"{tc.get('brier_score', 0):.5f}")
            st.caption(
                f"Split: `{final_test['test_split_path']}` | Model: `{final_test['model_version']}` "
                f"(`{final_test.get('selected_base_model')}`) | Frozen Op Threshold: `{final_test.get('operating_threshold_frozen_from_val')}` | "
                f"Deployable Historical-Prevalence Brier Baseline: `{tc.get('deployable_historical_prevalence_brier')}` "
                f"(Oracle Test-Prevalence Ref: `{tc.get('oracle_test_prevalence_brier_reference')}`)"
            )
            if final_test.get("per_fraud_type"):
                ft_rows = []
                for k, v in final_test["per_fraud_type"].items():
                    ft_rows.append(
                        {
                            "fraud_type": k,
                            "count": v.get("count"),
                            "detected": v.get("detected"),
                            "missed": v.get("missed"),
                            "recall": v.get("recall"),
                            "detected_inr": _fmt_inr_from_eur(v.get("detected_eur"), decimals=0),
                            "missed_inr": _fmt_inr_from_eur(v.get("missed_eur"), decimals=0),
                        }
                    )
                st.dataframe(pd.DataFrame(ft_rows), width="stretch")


def _render_simulation_playground() -> None:
    st.header("10. Simulation Playground")
    st.caption("SynSEPA replay (Scenarios 1–4) vs. Scenario 5 controlled distribution shift.")
    scen_map = {s["scenario_id"]: s for s in SCENARIO_CATALOG}
    sel_scen = st.selectbox("Choose Banking Scenario", list(scen_map.keys()))
    scen = scen_map[sel_scen]

    mode_badge = _severity_badge("Controlled Shift" if scen.get("is_controlled_simulation") else "SynSEPA Replay")
    st.markdown(
        f'<div class="info-card">{mode_badge}<strong>{scen.get("title", sel_scen)}</strong><br/>'
        f'{scen.get("description", "")}</div>',
        unsafe_allow_html=True,
    )

    if st.button("Execute Scenario", type="primary"):
        with st.spinner(f"Running {sel_scen}..."):
            res = execute_scenario(sel_scen)

        perf = res.get("performance_report") or {}
        overall = perf.get("overall_metrics") or {}
        banking = perf.get("banking_metrics") or {}
        drift_sum = res.get("drift_summary") or {}

        pos_cnt = overall.get("positive_labels", res.get("confirmed_fraud_count", 0))
        rec_val = overall.get("recall")
        rec_display = (
            f"{rec_val:.4f}"
            if rec_val is not None
            else "N/A — no confirmed fraud cases in window"
        )
        fnr_val = overall.get("false_negative_rate")
        fnr_display = f"{fnr_val:.4f}" if fnr_val is not None else "N/A"
        fpr_val = overall.get("false_positive_rate")
        fpr_display = f"{fpr_val:.4%}" if fpr_val is not None else "N/A"

        st.subheader("Scenario Execution Summary")
        summary_rows = [
            {"field": "Scenario ID", "value": str(res.get("scenario_id", sel_scen))},
            {"field": "Data Source", "value": str(res.get("data_source", "monitoring_split"))},
            {"field": "Transactions Evaluated", "value": f"{int(res.get('transactions_evaluated', 0)):,}"},
            {"field": "Confirmed Fraud Cases", "value": str(pos_cnt)},
            {"field": "Recall", "value": rec_display},
            {"field": "False Negative Rate", "value": fnr_display},
            {"field": "False Positive Rate", "value": fpr_display},
            {"field": "Fraud Value Detected (INR)", "value": _fmt_inr_from_eur(banking.get("fraudulent_value_detected_eur"), decimals=0)},
            {"field": "Fraud Value Missed (INR)", "value": _fmt_inr_from_eur(banking.get("fraudulent_value_missed_eur"), decimals=0)},
            {"field": "Review Workload (per 10k)", "value": str(banking.get("manual_verification_workload_per_10k", "N/A"))},
            {"field": "Recall Degradation Assessable?", "value": "Yes" if res.get("recall_degradation_assessable") else "No (insufficient fraud cases)"},
            {"field": "FPR Breach (>2%)?", "value": "Yes" if res.get("fpr_breach") else "No"},
            {"field": "Drift Diagnosis", "value": str(drift_sum.get("overall_diagnosis", "N/A"))},
            {"field": "Alerts Triggered", "value": str(len(res.get("alerts_triggered") or []))},
        ]
        st.dataframe(pd.DataFrame(summary_rows), width="stretch")
        with st.expander("Full Scenario Payload (Raw JSON — Native SynSEPA EUR)", expanded=False):
            st.json(res)


PAGES = {
    "1. Banking Risk Overview": _render_overview,
    "2. Live Transaction Monitor": _render_live_monitor,
    "3. Account & Beneficiary Intelligence": _render_account_intelligence,
    "4. Relationship Graph": _render_relationship_graph,
    "5. Model Monitoring & Drift": _render_monitoring,
    "6. Autonomous Agent Control Centre": _render_agent_control_centre,
    "7. Research & Experiments": _render_research_and_experiments,
    "8. Model Governance": _render_model_governance,
    "9. Evaluation Dashboard": _render_evaluation_dashboard,
    "10. Simulation Playground": _render_simulation_playground,
}

st.sidebar.title("Navigation")
choice = st.sidebar.radio("View", list(PAGES.keys()))
PAGES[choice]()