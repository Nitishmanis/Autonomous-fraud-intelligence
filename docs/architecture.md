# System Architecture — Autonomous Adaptive Banking Fraud Detection

> **Prototype Disclaimer:** Independent research prototype using the public synthetic [SynSEPA](https://huggingface.co/datasets/EpiphanyTech/SynSEPA) dataset (`CC-BY-4.0`). All payment verification recommendations and model activations are local simulations.

## 1. High-Level Platform Architecture

```mermaid
flowchart TB
    Data["SynSEPA Dataset (Parquet)"] --> FE["Chronological Feature Pipeline (Behavioural + DSU Graph)"]
    FE --> Engine["Fraud Detection Engine (XGBoost + Isolation Forest + Isotonic Calibration)"]
    Engine --> Decision["Cost-Sensitive Risk Decision Engine"]
    Decision --> API["FastAPI Backend + 19-Table SQLite"]
    API --> UI["Streamlit 10-View Dashboard"]

    API --> Mon["Deterministic Monitoring & Drift Engine (PSI / KS / JS + Delayed Labels)"]
    Mon -->|"Confirmed Degradation Alert"| LG["LangGraph 13-Node Orchestrator (SQLite Checkpointer)"]

    subgraph Agents["Three Principal Agents"]
        D["Agent 1: Diagnostic Agent (14 Analytical Tools)"]
        R["Agent 2: Research Agent (ChromaDB RAG + SQL Memory)"]
        E["Agent 3: Experimentation Agent (Isolated ML Runner)"]
        D --> R
        R <-->|"Iterative Feedback Loop"| E
    end

    LG --> Agents
    E -->|"Best Feasible Candidate"| Val["Independent Holdout Validation (Reserved Nov-Dec)"]
    Val -->|"Passed"| HITL["Human-in-the-Loop Approval"]
    HITL -->|"Approved"| Act["Simulated Model Activation & Atomic Rollback"]
```

## 2. LangGraph 13-Node Autonomous Improvement Workflow

```mermaid
flowchart LR
    S(["START"]) --> A["receive_alert"]
    A --> B["validate_alert"]
    B --> C["diagnostic_agent"]
    C --> D["validate_diagnosis"]
    D -->|"sufficient"| E["research_agent"]
    D -->|"insufficient"| M["generate_final_report"]
    E --> F["validate_hypotheses"]
    F -->|"valid"| G["experimentation_agent"]
    F -->|"retry"| E
    F -->|"budget_exhausted"| M
    G --> H["aggregate_experiment_results"]
    H --> I["evaluate_candidates"]
    I -->|"meets_criteria"| J["independent_validation"]
    I -->|"iterate"| E
    I -->|"no_candidate"| M
    J -->|"passed"| K["human_approval (interrupt)"]
    J -->|"failed"| M
    K -->|"approved"| L["activate_model"]
    K -->|"rejected"| M
    L --> M --> Z(["END"])
```

## 3. Data & Governance Guarantees
- **Zero Chronological Leakage:** Behavioural and graph statistics use strict timestamp barriers (`t_prior < t_current`).
- **Shortcut Control:** Raw `remittance_text`, direct geographic identifiers, and `accounts.csv` generation rules are excluded from the primary robust benchmark.
- **Holdout Isolation:** `holdout_test` (Nov–Dec) is inaccessible to the Research and Experimentation agents and is evaluated once per candidate during deterministic Independent Validation.
- **Layered Guardrails:** Tool allowlists, hyperparameter bounds, prompt-injection sanitization, and deployment approval gates are enforced in deterministic Python code.
