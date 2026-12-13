# Autonomous Adaptive Banking Fraud Detection System

Research prototype for **Authorised Push Payment (APP) fraud detection** and **autonomous model improvement** on SEPA Instant bank transfers using the public [SynSEPA](https://huggingface.co/datasets/EpiphanyTech/SynSEPA) dataset (`CC-BY-4.0`).

> **Scope Notice:** This is an independent banking research prototype. It does not use proprietary Standard Chartered systems, data, or policies, and all payment verification actions and model activations are local simulations.

---

## Repository Structure

```text
.
├── data/
│   ├── raw/            # Cached Hugging Face SynSEPA files + dataset_manifest.json
│   ├── processed/      # Cleaned Parquet datasets & chronological splits
│   ├── features/       # Fitted preprocessing pipelines & feature registry JSON
│   ├── experiments/    # Experimental datasets (Phase 6+)
│   └── simulations/    # Controlled drift simulation datasets (Phase 5+)
├── data_engineering/   # Download, schema validation, leakage audit, splitting, features
├── fraud_engine/       # Baseline LR, XGBoost, Isolation Forest, Graph, Ensemble, Inference
├── evaluation/         # Classification, banking operational, and agent/RAG metrics
├── monitoring/         # Drift detection, delayed labels, alerts (Phase 5)
├── agents/             # Diagnostic, Research, Experimentation agents (Phase 6)
├── orchestration/      # LangGraph state, routing, checkpoints (Phase 7)
├── knowledge_base/     # ChromaDB RAG knowledge base (Phase 6)
├── guardrails/         # Deterministic input, tool, experiment & deployment guardrails
├── model_registry/     # Versioned registry, validation, approval, rollback (Phase 8)
├── simulation/         # Chronological replay & drift scenarios (Phase 5)
├── backend/            # FastAPI REST & SSE service (Phase 4+)
├── frontend/           # Streamlit interactive dashboard (Phase 9)
├── configs/            # YAML experiment & pipeline configurations
├── artifacts/          # Generated reports, metrics JSON, and saved model bundles
└── tests/              # Pytest unit, integration, and scenario tests
```

---

## Phase 1: Data & Working Baselines

Phase 1 implements:
1. **Reproducible SynSEPA Acquisition** (`data_engineering/download.py`): Downloads transactions and account metadata from `EpiphanyTech/SynSEPA` with local caching, commit revision tracking, and SHA-256 checksums.
2. **Schema Validation, EDA & Leakage Audit** (`data_engineering/validation.py`): Verifies types, identifiers, missingness, fraud subtype & chronological distributions, and quantifies shortcut-prone fields (`remittance_text`, `beneficiary_country`, `country_type`, account-generation rules).
3. **Chronological Splitting & Profile Subsetting** (`data_engineering/preprocessing.py`, `data_engineering/splitting.py`):
   - `lightweight` mode (~250k transactions via account-based stratified sampling preserving full account history) and `full` mode (~1.84M transactions).
   - Strict chronological splits (`train`: Jan–Jun, `validation`: Jul–Aug, `monitoring`: Sep–Oct, `holdout_test`: Nov–Dec) with automated leakage checks.
4. **Leakage-Safe Baseline Features & Models** (`data_engineering/features.py`, `fraud_engine/baseline/logistic_regression.py`, `fraud_engine/tabular/xgboost_model.py`, `evaluation/metrics.py`):
   - Chronologically recomputed prior-only deltas (`calc_time_since_last_txn`, `calc_is_new_beneficiary`, cold-start flags).
   - Balanced Logistic Regression baseline and XGBoost classifier evaluated by Precision, Recall, F1, PR-AUC, ROC-AUC, FPR, Brier score, inference latency, persona breakdown, and `fraud_type` recall.

### Setup & Running Phase 1

```powershell
# 1. Install dependencies with uv
uv sync --extra dev

# 2. Run unit & integration tests (offline synthetic SynSEPA-schema fixture)
uv run pytest tests/test_phase1.py -v

# 3. Run Phase 1 end-to-end on real SynSEPA (lightweight ~250k account-based subset)
uv run python -m data_engineering.phase1_pipeline --profile lightweight --run-ablation

# 4. (Optional) Run Phase 1 on full 1.84M dataset
uv run python -m data_engineering.phase1_pipeline --profile full
```

Generated Phase 1 artifacts:
- `data/raw/dataset_manifest.json`
- `data/processed/transactions_<profile>.parquet` and `splits_<profile>/`
- `artifacts/phase1/dataset_quality_report.json` & `.md`
- `artifacts/phase1/phase1_baseline_results.json`
- `artifacts/phase1/logistic_regression_baseline.joblib` & `xgboost_phase1_baseline.joblib`

---

## Phase 2: Behavioural Features, Isolation Forest & SHAP

Phase 2 implements:
- **Strictly Prior-Only Behavioural Features** (`data_engineering/behavioural_features.py`): Rolling 1h/24h/7d/30d velocities and volumes, expanding mean/median/std/ratios/z-scores, frequency & volume shifts, weekend/cross-border ratios, beneficiary novelty/recurrence/distinct-senders, and cold-start flags with timestamp-barrier protection.
- **Isolation Forest Anomaly Detection** (`fraud_engine/anomaly/isolation_forest.py`): Trained on normal-only (`is_fraud == 0`) historical transfers, normalized to `[0, 1]` against training reference scores, and evaluated standalone + inside XGBoost.
- **SHAP & Feature Importance** (`fraud_engine/tabular/explainability.py`): Global mean `|SHAP|` rankings and transaction-level banking risk explanations.

```powershell
uv sync --extra dev
uv run pytest tests/test_phase2.py -v
uv run python -m data_engineering.phase2_pipeline --profile lightweight
```

---

## Phase 3: Graph Analysis & Historical Graph Features

Phase 3 implements:
- **Graph Feasibility Analysis** (`fraud_engine/graph/feasibility.py`): Evaluates sender/beneficiary connectivity, repeated edges, shared beneficiaries, connected components, and fraud distribution across components to determine whether GraphSAGE is justified.
- **Chronological Graph Features** (`fraud_engine/graph/features.py`): Strictly prior-only sender out-degree, beneficiary in-degree, edge count/amount/average, shared beneficiary counts, and incremental DSU connected-component size and volume.
- **Neighborhood Visualization & Conditional GraphSAGE** (`fraud_engine/graph/visualization.py`, `fraud_engine/graph/graphsage_model.py`): Exports prior-only 2-hop NetworkX neighborhoods and either runs GraphSAGE (if feasible and `torch-geometric` is installed) or documents the fallback to XGBoost + graph statistics.

```powershell
uv run pytest tests/test_phase3.py -v
uv run python -m data_engineering.phase3_pipeline --profile lightweight
```

---

## Phase 4: Ensemble, Calibration, Decision Engine & FastAPI Backend

Phase 4 implements:
- **Ensemble & Calibration** (`fraud_engine/ensemble/scorer.py`, `fraud_engine/calibration/calibrator.py`): Validation-driven ensemble selection (renormalizing when GraphSAGE is deferred) and isotonic probability calibration evaluated via 5-fold OOF Brier score & ECE.
- **Cost-Sensitive Risk Decision Engine & Predictor** (`fraud_engine/inference/decision_engine.py`, `fraud_engine/inference/predictor.py`): Operational cost optimization (`missed_fraud + investigation + genuine_disruption`) mapping probabilities to `LOW_RISK`, `ADDITIONAL_VERIFICATION`, `MANUAL_REVIEW`, and `HIGH_RISK`.
- **19-Table SQLite Schema & FastAPI API** (`backend/models.py`, `backend/app.py`): Full traceability schema and REST endpoints for predictions, transactions, account/beneficiary intelligence, monitoring, and models.

```powershell
uv sync --extra dev
uv run pytest tests/test_phase4.py -v
uv run python -m fraud_engine.phase4_pipeline --profile lightweight
```

To launch the FastAPI backend locally:
```powershell
uv run uvicorn backend.app:app --reload --port 8000
```

---

## Phase 5: Continuous Monitoring, Drift Detection & Delayed Labels

Phase 5 implements:
- **Simulated Delayed Fraud Labels** (`monitoring/delayed_labels.py`): Enforces maturity timestamps (`pending` vs `mature`) so unconfirmed transfers are never treated as genuine.
- **Performance & Banking Monitoring** (`monitoring/performance.py`, `monitoring/banking_metrics.py`): Segment-level (`small_business`, `individual_personas`, `new_beneficiary`, `domestic`/`cross_border`, amount buckets, and `fraud_type`) and workload metrics.
- **Statistical Drift & Alerting** (`monitoring/drift.py`, `monitoring/alerts.py`): PSI, KS test, Wasserstein distance, JS divergence, concept-drift separation, and cooldown-protected alerts.
- **Banking Demonstration Scenarios** (`simulation/scenarios.py`): Replay scenarios 1–4 and Scenario 5 controlled emerging-fraud distribution shift.

```powershell
uv run pytest tests/test_phase5.py -v
uv run python -m monitoring.phase5_pipeline --profile lightweight
```

---

## Phases 6–8: RAG, Autonomous Agents, LangGraph & Model Governance

- **ChromaDB RAG Knowledge Base** (`knowledge_base/`): 8 curated APP fraud, BEC, XGBoost, calibration, drift, and governance documents indexed in ChromaDB (`all-MiniLM-L6-v2` with offline hash fallback).
- **LLM Gateway & Guardrails** (`agents/llm_gateway.py`, `guardrails/validators.py`): Supports `gemini`, `groq`, `openai`, `ollama`, and deterministic `mock` mode (default when no API key is set), with retries, budgets, tool allowlists, and holdout isolation.
- **Three Principal Agents & LangGraph** (`agents/`, `orchestration/`): 13-node LangGraph workflow (`receive_alert` -> `diagnostic_agent` -> `research_agent` <-> `experimentation_agent` -> `independent_validation` -> `human_approval` -> `activate_model` -> `generate_final_report`) with SQLite checkpointing.
- **Model Registry & Rollback** (`model_registry/`): Independent holdout validation, champion-challenger comparison, human approval, simulated activation, and atomic rollback.

```powershell
uv sync --extra dev
uv run pytest tests/ -v
uv run python -m orchestration.phase6_8_runner --profile lightweight --auto-approve
```

---

## Phase 9: Interactive Streamlit Dashboard

Launch the FastAPI backend and Streamlit dashboard in two PowerShell terminals:

```powershell
# Terminal 1: FastAPI Backend
uv run uvicorn backend.app:app --reload --port 8000

# Launch the Streamlit dashboard (Terminal 2)
uv run streamlit run frontend/app.py
```

---

## Phase 10: Evaluation Framework & Architecture Documentation

Phase 10 provides deterministic evaluators for:
- **Traditional ML & Shortcut Ablations** (`evaluation/ablation_and_e2e.py`)
- **RAG Retrieval Precision@K, Recall@K & MRR** (`evaluation/rag_eval.py`)
- **Diagnostic, Research & Experimentation Agent Evaluators** (`evaluation/agent_eval.py`)
- **End-to-End Baseline Comparisons** (Fixed Champion vs. Automatic Retraining vs. 3-Agent LangGraph Workflow)
- **System Architecture & Mermaid Workflow Diagrams**: [docs/architecture.md](docs/architecture.md)

```powershell
# Run Phase 10 benchmarks & generate artifacts/phase10/phase10_evaluation_report.json & .md
uv run python -m evaluation.phase10_runner --profile lightweight
```
