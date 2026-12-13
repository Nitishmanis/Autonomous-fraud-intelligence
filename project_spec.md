Project: Autonomous Adaptive Banking Fraud Detection System
Agentic AI for Authorised Push Payment Fraud Detection and Continuous Model Improvement
1. Project Overview
Build a fully functional, end-to-end autonomous banking fraud detection and model improvement platform.
The project must focus on Authorised Push Payment (APP) fraud in bank transfers, particularly instant payments, fraudulent beneficiary activity, invoice fraud and business email compromise.
The project should be relevant to international banking institutions such as Standard Chartered, particularly their transaction banking, digital banking and financial crime risk management activities.
APP fraud occurs when a legitimate bank customer is deceived into authorising a payment to a fraudulent beneficiary. Conventional fraud detection models may gradually lose effectiveness as fraud patterns, customer behaviour and transaction distributions change.
The central objective is to automate the investigative, research and experimental responsibilities of a banking data scientist using three specialised AI agents:
1. Diagnostic Agent.
2. Research Agent.
3. Experimentation Agent.
The system must detect fraudulent bank transfers, monitor its detection models, identify model degradation, investigate potential causes, research improvement strategies, execute actual ML experiments and independently validate candidate improvements.
This project is an independent banking research prototype. It must not claim to use proprietary Standard Chartered systems, data or policies.

2. Primary Project Objectives
The system must support:
- Transaction-level bank transfer fraud prediction.
- Account behavioural risk analysis.
- Beneficiary relationship analysis.
- Transaction anomaly detection.
- Fraud risk scoring.
- Simulated payment verification recommendations.
- Continuous model performance monitoring.
- Data drift detection.
- Segment-level performance analysis.
- Autonomous model degradation investigation.
- Evidence-based research.
- Automated hypothesis generation.
- Controlled machine learning experimentation.
- Iterative hypothesis refinement.
- Independent model validation.
- Model versioning and simulated deployment.
- Continuous post-deployment monitoring.
The main contribution is autonomous fraud model improvement, not merely building another fraud classification model.

3. Selected Dataset
Use the existing publicly available SynSEPA dataset as the primary dataset.
Dataset:
SynSEPA: A Synthetic SEPA Instant Payment Dataset for APP Fraud Detection Research.
Official download:
https://huggingface.co/datasets/EpiphanyTech/SynSEPA
Supporting repository:
https://github.com/epiphanytech/SynSEPA
Licence: Creative Commons Attribution 4.0.
Published dataset statistics:
- 1,839,560 transaction records.
- 10,000 sender accounts.
- 7,112 labelled fraudulent transactions.
- Approximately 0.39% fraud prevalence.
- Transaction observation period: January to December 2024.
- Domestic and international destination categories.
- Multiple customer personas, including small businesses.
- Four labelled APP fraud categories.
The dataset is synthetic but publicly available and specifically designed for bank-transfer fraud research.
Do not create an entirely new artificial dataset as the primary data source.
Download the published dataset and verify its schema, record counts, data types, missing values and label distributions before implementing the models.
Record the dataset revision, licence, source URL and file checksum.
Any generated drift scenarios or modifications must be stored separately from the original dataset.
Banking Relevance
The dataset models instant bank transfers rather than card purchases or merchant payment processing.
Relevant banking business problems include:
- Fraudulent beneficiary payments.
- Corporate invoice fraud.
- Executive impersonation.
- Bank impersonation.
- Domestic and cross-border transfer monitoring.
- Payment verification.
- Financial crime investigation.
The dataset includes retail and small-business personas. It must not be misrepresented as an exclusively corporate banking dataset.
Standard Chartered Business References
Use the following public resources for banking context and knowledge-base ingestion where permitted:
https://www.sc.com/en/corporate-investment-banking/transaction-banking/
https://www.sc.com/en/about/fighting-financial-crime/fighting-fraud/corporate-account/
https://www.sc.com/en/about/fighting-financial-crime/fighting-fraud/
https://www.sc.com/EN/news/corporate-investment-banking/real-time-treasury-eu-accelerating-sepa-instant-adoption/
These resources establish domain relevance, not access to Standard Chartered's internal operations.

4. Fraud Prediction Problem
Implement supervised binary classification.
Input
Information available when a bank transfer is initiated, together with historical account and beneficiary behaviour.
Target Variable
Use the dataset's is_fraud column.
- 0: Legitimate bank transfer.
- 1: APP fraudulent bank transfer.
Primary Output
A calibrated probability or explicitly labelled risk score representing the likelihood that the transaction is fraudulent.
Secondary Outputs
- Tabular ML fraud score.
- Graph-based fraud score, if enabled.
- Anomaly score.
- Account behavioural risk indicators.
- Beneficiary relationship indicators.
- Relevant risk explanations.
- Recommended verification action.
Fraud Categories
Use the dataset's fraud_type field to evaluate detection performance across:
- Bank impersonation fraud.
- Invoice or mandate fraud.
- Romance scams.
- CEO impersonation and business email compromise.
The fraud_type field must never be used as an inference feature.
Fraud subtype classification may be considered a future extension but is not required.
Scope Exclusions
Do not include:
- Loan default prediction.
- Credit scoring.
- Stock market prediction.
- Full AML detection.
- Sanctions screening.
- Intelligent payment routing.
- Digital twin architecture.
- Real banking payment execution.
- LSTM or GRU in the compulsory implementation.
- Transformer-based sequence modelling in the compulsory implementation.
Keep the problem focused on bank transfer fraud and autonomous model adaptation.

SECTION A: DATA ENGINEERING
5. Dataset Schema
The primary transaction dataset contains the following documented columns.
ColumnDescriptiontransaction_idUnique transaction identifieraccount_idOriginating account identifierpersonaCustomer or account personatimestampTransaction timesender_ibanSynthetic originating bank account identifierbeneficiary_ibanSynthetic beneficiary account identifierbeneficiary_countryBeneficiary countrycountry_typeDestination categoryamountTransaction amount in eurosremittance_categoryPayment purpose categoryremittance_textPayment referencehour_of_dayTransaction hourday_of_weekDay of the weekis_weekendWeekend indicatortime_since_last_txnTime since previous transactionis_new_beneficiaryNew beneficiary indicatoris_fraudBinary target labelfraud_typeFraud subtype label
The dataset also contains a separate account metadata table.
Inspect its contents before use.
Do not invent unavailable information such as:
- Actual account balance.
- Authentication failures.
- Device fingerprints.
- IP address information.
- Credit score.
- Corporate employee authorisation details.
- Verified beneficiary ownership.
- Real bank account credentials.
These fields may be supported by future dataset adapters but must not be fabricated for the primary dataset.

6. Data Acquisition and Processing
Implement a reproducible data acquisition script.
Required functionality:
- Download the transactions and account metadata subsets.
- Cache original files locally.
- Verify expected columns and types.
- Validate transaction identifiers.
- Check missing values and duplicate records.
- Parse timestamps.
- Analyse fraud prevalence.
- Analyse fraud subtype distribution.
- Analyse chronological fraud distribution.
- Validate account-to-transaction relationships.
- Produce an initial dataset quality report.
Use Parquet for efficient processed dataset storage.
Maintain separate directories for:
- Raw dataset.
- Processed dataset.
- Feature datasets.
- Experiment datasets.
- Simulated drift datasets.
Provide two execution profiles.
Lightweight Development Mode
Use a reproducible account-based subset or chronological subset that retains sufficient legitimate and fraudulent examples.
Recommended starting size: approximately 100,000–300,000 transactions, subject to hardware and class representation.
Do not independently sample random rows in a way that destroys account history or relationship structure.
Full Evaluation Mode
Use the complete published dataset wherever hardware permits.
Clearly label results obtained from subset evaluations.

7. Preventing Data Leakage and Synthetic Shortcuts
This is a mandatory requirement.
Do not use the following as direct model inputs:
- is_fraud.
- fraud_type.
- Transaction IDs.
- Raw account identifiers.
- Raw beneficiary identifiers.
- Fraud targeting metadata.
- Any information derived from future transactions.
Account and beneficiary identifiers may be used as keys for calculating historical features and constructing graphs.
Do not use account-generation parameters that reveal simulated behavioural or fraud-generation rules unless explicitly justified in a separately labelled experiment.
The dataset contains synthetic payment descriptions and generated fraud patterns.
Some text phrases, destination categories or engineered flags may make classification artificially easy.
Implement a leakage and shortcut audit.
The primary robust benchmark should exclude raw remittance text and direct geographical identifiers.
Compare additional feature groups through controlled experiments.
Recalculate historical transaction features chronologically instead of blindly trusting supplied engineered fields.
Investigate the effect of synthetic generation artifacts, and report performance with and without potentially shortcut-prone fields.
Treat non-EU destination categories as dataset-specific simulation categories, not proof that the corresponding transactions are valid SEPA Instant payments.

8. Chronological Dataset Splitting
Sort all transactions by timestamp.
Use strictly chronological dataset splits.
Illustrative initial configuration:
- January–June: Initial training.
- July–August: Initial validation and calibration.
- September–October: Monitoring and adaptation experiments.
- November–December: Independent final assessment.
Inspect the actual fraud distribution before finalising these periods.
Each split must contain sufficient fraud examples for meaningful evaluation.
Maintain separate adaptation training and validation partitions inside the development periods.
Reserve independent evaluation data that the Research and Experimentation Agents cannot repeatedly inspect.
Prevent future labels, features and graph edges from influencing past predictions.
Support additional account-group holdout evaluation to test generalisation beyond previously observed customers.

9. Feature Engineering
Implement reusable, versioned historical feature generation using Pandas, NumPy and appropriate efficient aggregation methods.
LSTM is not required for behavioural modelling.
Instead, calculate account and beneficiary behaviour through historical statistical features.
Transaction-Level Features
- Transaction amount.
- Log-transformed amount.
- Hour of day.
- Day of week.
- Weekend indicator.
- Payment category, subject to shortcut auditing.
- Destination category, subject to feature evaluation.
- Time since previous transaction.
- New beneficiary indicator.
Account Behaviour Features
Calculate using transactions occurring strictly before the current transaction.
- Number of previous transactions.
- Number of transactions within the previous hour.
- Number of transactions within the previous day.
- Number of transactions within the previous seven days.
- Number of transactions within the previous thirty days.
- Historical average transaction amount.
- Historical median transaction amount.
- Historical standard deviation.
- Current amount relative to historical mean.
- Current amount relative to historical median.
- Amount deviation from historical account behaviour.
- Typical transaction interval.
- Recent transaction frequency change.
- Recent payment volume change.
- Historical weekend transaction ratio.
- Historical cross-border transaction ratio.
Beneficiary Behaviour Features
- Previous payments to the beneficiary.
- Total historical amount transferred to the beneficiary.
- Historical average amount transferred to the beneficiary.
- Time since first observed payment.
- Time since previous payment.
- Whether the beneficiary is new within observed history.
- Number of distinct recent beneficiaries.
- Ratio of payments made to previously unseen beneficiaries.
- Historical number of observed originating accounts connected to the beneficiary.
Graph-Derived Features
Where meaningful graph connectivity exists:
- Sender out-degree.
- Beneficiary in-degree.
- Number of distinct connected accounts.
- Historical edge frequency.
- Shared beneficiary count.
- Connected component characteristics.
- Historical neighbourhood transaction volume.
Cold-Start Handling
For accounts with insufficient history:
- Use missing-history indicators.
- Apply appropriate global or segment-level fallback statistics.
- Avoid interpreting missing history as automatically fraudulent.
Feature Consistency
Persist the preprocessing pipeline.
Use identical transformations during training and inference.
Every feature must be registered with its data requirements, calculation method and availability at prediction time.

SECTION B: MACHINE LEARNING DETECTION ENGINE
10. Baseline Model: Logistic Regression
Implement Logistic Regression as a simple interpretable classification baseline.
Include:
- Appropriate numerical preprocessing.
- Categorical encoding where required.
- Class weighting.
- Probability prediction.
- Threshold selection.
- Evaluation metrics.
The baseline should establish whether more complex models provide meaningful improvements.

11. Primary Model: XGBoost
Implement XGBoost as the primary banking fraud detection model.
Inputs
- Transaction features.
- Account behavioural features.
- Beneficiary relationship features.
- Historical statistical features.
- Approved graph-derived features.
Output
Transaction-level fraud probability.
Responsibilities
- Detect known APP fraud patterns.
- Capture nonlinear relationships between banking features.
- Identify unusual combinations of transaction behaviour.
- Provide strong tabular classification performance.
- Support explainable predictions.
Class Imbalance
Use appropriate techniques such as:
- Class weights.
- scale_pos_weight.
- Cost-sensitive threshold optimisation.
- Training-only sampling experiments where appropriate.
Never oversample validation or test datasets.
Explainability
Use feature importance and SHAP where compatible.
Provide transaction-level explanations describing which features contributed to elevated or reduced risk.
Explanations are model associations, not proof of the actual cause of fraud.
Experimental Parameters
Allow the Experimentation Agent to modify approved parameters:
- Number of estimators.
- Learning rate.
- Maximum tree depth.
- Minimum child weight.
- Subsample ratio.
- Column sampling ratio.
- Regularisation parameters.
- Class weights.
Use Optuna as an optional hyperparameter optimisation tool.

12. Graph-Based Banking Fraud Detection
Implement a graph-based component using account and beneficiary relationships.
Before training a GNN, perform a graph feasibility analysis.
Measure:
- Number of unique sender accounts.
- Number of unique beneficiary accounts.
- Number of repeated sender-beneficiary relationships.
- Number of beneficiaries shared by multiple senders.
- Connected component sizes.
- Percentage of isolated or sparsely connected entities.
- Fraud distribution across graph components.
Do not assume that meaningful fraud rings exist merely because account identifiers are available.
Graph Construction
Construct a directed or bipartite financial transaction graph.
Nodes:
- Originating bank accounts.
- Beneficiary bank accounts.
Edges:
- Historical bank transfers from sender to beneficiary.
Edge attributes may include:
- Transaction count.
- Historical transferred amount.
- Last transaction timestamp.
- Historical average transaction amount.
Use transaction labels for supervised training targets where appropriate, never as future neighbourhood features.
Recommended GNN
GraphSAGE using PyTorch Geometric.
The transaction classification workflow should:
1. Generate embeddings for sender and beneficiary nodes.
2. Combine node embeddings with current transaction features.
3. Pass the combined representation into a classification layer.
4. Generate a transaction-level graph-based fraud score.
Construct graph snapshots using only historical information available before prediction.
Use chronological or appropriately controlled neighbourhood sampling.
Graph Fallback
If the available graph is too sparse or synthetic relationship artifacts make the GNN evaluation unreliable:
- Implement useful graph statistics using NetworkX or efficient aggregated tables.
- Feed those features into XGBoost.
- Retain graph visualisation.
- Report why the GNN was deferred or excluded from the final ensemble.
Do not force an ineffective GNN into the system merely to increase the number of technologies used.
The application must remain functional without the GNN.

13. Anomaly Detection Model
Implement Isolation Forest as the required anomaly detection component.
Inputs
- Transaction amount deviation.
- Historical transaction velocity.
- Payment frequency.
- Beneficiary novelty.
- Account behavioural statistics.
- Historical graph features, where available.
Responsibilities
- Detect unusual account activity.
- Identify atypical bank transfers.
- Identify transactions that differ from established historical behaviour.
- Provide additional signals for unfamiliar patterns.
Train and evaluate the anomaly detector using an appropriate reference population.
For a normal-only training experiment, use legitimate labels only when available in the historical development period.
Isolation Forest outputs anomaly scores, not fraud probabilities.
Normalise or calibrate these scores before ensemble integration.
Evaluate whether anomaly detection actually improves fraud recall or alert prioritisation.

14. Behavioural Modelling Without LSTM
Implement account behavioural profiling using rolling statistics and historical aggregations.
This module replaces the previously proposed LSTM or GRU component.
For example, assess:
- Whether a transfer amount is consistent with previous account activity.
- Whether the account is interacting with an unfamiliar beneficiary.
- Whether transaction frequency has changed.
- Whether payment timing is unusual.
- Whether the account's recent transfer characteristics differ from its historical behaviour.
Feed these engineered features into XGBoost and Isolation Forest.
Do not introduce a separate neural sequence model in the initial project.
Structure the feature pipeline so that LSTM, GRU or transformer-based sequence embeddings can be added later without changing the main agent architecture.

15. Ensemble Fraud Scoring
Combine useful detection components.
Potential inputs:
- XGBoost fraud probability.
- GraphSAGE fraud probability, when available.
- Isolation Forest anomaly score.
Support a configurable weighted ensemble.
Illustrative initial weights:
- XGBoost: 60%.
- GraphSAGE: 25%.
- Isolation Forest: 15%.
These weights are initial configuration values, not measured optimal weights.
If GraphSAGE is unavailable, renormalise enabled component weights.
Allow the Experimentation Agent to optimise ensemble configurations using development data.
Alternatively, implement a stacking model trained on out-of-fold predictions.
Calibrate the final ensemble output on separate calibration data if it is presented as a fraud probability.
Only retain components that demonstrate useful contributions under controlled evaluation.

16. Banking Risk Decision Engine
The system must return simulated transaction risk recommendations.
Recommended categories:
- LOW_RISK.
- ADDITIONAL_VERIFICATION.
- MANUAL_REVIEW.
- HIGH_RISK.
Thresholds must be configurable and selected using validation data.
Risk recommendations should account for:
- Predicted fraud probability.
- Alert precision.
- Manual review capacity.
- Fraudulent transaction value.
- False positive cost.
The model must not execute or block actual bank transfers.
All outputs are decision-support recommendations within the local simulation.
Prediction Output
Return:
- Transaction ID.
- Account ID.
- Beneficiary identifier.
- Transaction timestamp.
- Individual model scores.
- Ensemble fraud score.
- Risk category.
- Recommended action.
- Risk explanations.
- Model version.
- Feature pipeline version.
- Inference latency.
An illustrative response structure:
{
  "transaction_id": "TXN_EXAMPLE",
  "tabular_probability": 0.72,
  "graph_probability": 0.84,
  "anomaly_score": 0.65,
  "fraud_probability": 0.76,
  "risk_category": "MANUAL_REVIEW",
  "recommended_action": "Verify beneficiary details",
  "model_version": "v1.0",
  "explanations": [
    "Unfamiliar beneficiary",
    "Unusual payment amount relative to account history"
  ]
}
These values illustrate the output schema and must not be hard-coded into the application.

SECTION C: CONTINUOUS MODEL MONITORING
17. Monitoring Engine
Implement deterministic monitoring independent of the AI agents.
Model Performance Metrics
Track:
- Precision.
- Recall.
- F1-score.
- False positive rate.
- False negative rate.
- Average precision.
- ROC-AUC.
- Probability calibration.
- Brier score.
- Inference latency.
Banking Operational Metrics
Track:
- Number of transactions processed.
- Number of fraud alerts.
- Number of confirmed fraudulent transfers detected.
- Fraudulent transaction value detected.
- Fraudulent transaction value missed.
- Manual verification workload.
- Alert precision.
- Recall at fixed review capacity.
- Value of genuine transfers unnecessarily flagged.
Do not equate detected fraudulent payment value with actual prevented financial loss.
Segment-Level Monitoring
Evaluate performance across:
- Small-business accounts.
- Individual account personas.
- New beneficiaries.
- Existing beneficiaries.
- Domestic payment categories.
- Cross-border payment categories.
- Transaction amount ranges.
- Invoice fraud.
- CEO impersonation fraud.
- Bank impersonation fraud.
- Romance scams.
Fraud subtype metrics should be calculated only after relevant labels are available.

18. Drift Detection
Implement suitable statistical techniques:
- Population Stability Index.
- Kolmogorov-Smirnov test.
- Wasserstein distance.
- Jensen-Shannon divergence for suitable categorical distributions.
Monitor changes in:
- Transaction amount distributions.
- Transaction frequency.
- Beneficiary novelty.
- Historical account behaviour.
- Payment category distributions.
- Destination category distributions.
- Fraud prediction score distributions.
Distinguish between:
- Data drift.
- Label distribution drift.
- Possible concept drift.
- Confirmed performance degradation.
Do not diagnose concept drift solely from changing input distributions.
Alert Generation
Trigger monitoring alerts when configurable conditions are satisfied.
Examples:
- Recall falls relative to the reference model.
- False positive rate exceeds a permitted limit.
- Invoice fraud recall deteriorates.
- Small-business account performance declines.
- Manual review workload increases.
- Significant feature drift is detected.
- Individual detection components disagree substantially.
Use:
- Minimum sample sizes.
- Configurable monitoring windows.
- Cooldown periods.
- Duplicate alert prevention.
- Delayed-label handling.
- Severity classification.

19. Delayed Fraud Labels
Implement a simulated label availability mechanism.
The dataset provides fraud ground truth, but in operational banking environments confirmed outcomes may become available later.
Maintain separate fields for:
- Hidden simulation ground truth.
- Label availability timestamp.
- Currently available confirmed label.
- Label maturity status.
The monitoring and adaptation workflows must not access hidden labels prematurely.
Evaluate mature cohorts when calculating confirmed fraud performance.
Unconfirmed transactions must not automatically be treated as genuine.
Clearly document that label delays are simulated rather than provided by the original dataset.

SECTION D: AUTONOMOUS MULTI-AGENT ARCHITECTURE
20. Three Principal Agents
Implement exactly three principal agents:
1. Diagnostic Agent.
2. Research Agent.
3. Experimentation Agent.
Use LangChain for:
- LLM integration.
- Tool calling.
- Structured outputs.
- Agent-specific instructions.
- Middleware.
Use LangGraph for:
- State management.
- Conditional routing.
- Agent coordination.
- Iterative feedback.
- Checkpointing.
- Failure recovery.
- Human-in-the-loop approval.
The agents may use the same LLM with different system prompts, tools and permissions.
Monitoring, independent validation and model activation must be deterministic software components rather than additional autonomous agents.

21. Agent 1: Diagnostic Agent
Objective
Investigate model degradation and identify affected banking transaction segments, model components and plausible causes.
Inputs
- Monitoring alert.
- Active model metrics.
- Historical model metrics.
- Drift statistics.
- Account behaviour summaries.
- Beneficiary relationship statistics.
- Confirmed fraud subtype labels.
- Feature importance.
- Previous incident reports.
Tools
Implement:
- get_model_metrics()
- get_historical_metrics()
- calculate_feature_drift()
- analyse_account_behaviour()
- analyse_beneficiary_patterns()
- analyse_fraud_subtypes()
- analyse_customer_segments()
- analyse_false_positives()
- analyse_false_negatives()
- get_confusion_matrix()
- compare_model_components()
- get_feature_importance()
- check_label_availability()
- retrieve_previous_incidents()
The tools must perform real calculations on actual dataset records.
The LLM must not invent numerical findings.
Workflow
1. Receive the monitoring alert.
2. Validate available evidence.
3. Identify the affected model or transaction segment.
4. Investigate relevant statistical changes.
5. Compare historical and current performance.
6. Analyse false positives and false negatives.
7. Identify plausible causes.
8. Separate confirmed observations from suspected explanations.
9. Generate a structured diagnostic report.
10. Pass the report to the Research Agent.
Output
Include:
- Incident ID.
- Alert type.
- Severity.
- Baseline performance.
- Current performance.
- Affected segments.
- Relevant fraud categories.
- Detected drift.
- Confirmed findings.
- Suspected causes.
- Evidence references.
- Label availability.
- Uncertainty.
- Research objective.
For example, the agent may identify that fraud detection recall has deteriorated for invoice payments involving small-business accounts.
The diagnostic report must not claim a confirmed cause unless supported by evidence.

22. Agent 2: Research Agent
Objective
Generate technically sound, evidence-based and experimentally testable strategies for improving the fraud detection system.
Inputs
- Diagnostic report.
- Current model architecture.
- Available features.
- Historical experiment results.
- Previous hypotheses.
- Research literature.
- Resource constraints.
- Acceptance criteria.
RAG Knowledge Base
Implement persistent Retrieval-Augmented Generation.
Use:
- Document loaders.
- Recursive text chunking.
- Sentence Transformer embeddings.
- ChromaDB.
- Semantic retrieval.
- Metadata filtering.
- Source attribution.
Include approved public research and documentation covering:
- APP fraud detection.
- Banking transaction fraud.
- Invoice fraud.
- Business email compromise.
- Beneficiary risk.
- Graph-based fraud detection.
- XGBoost.
- Imbalanced classification.
- Isolation Forest.
- Account behavioural profiling.
- Model drift.
- Threshold optimisation.
- Probability calibration.
- Model governance.
- Historical diagnostic reports.
- Historical experiment findings.
Use structured SQL records as the authoritative source for numerical experimental results.
Use RAG to retrieve textual findings and supporting research.
Tools
Implement:
- retrieve_research_documents()
- retrieve_experiment_history()
- search_research_literature()
- get_available_features()
- get_current_model_configuration()
- get_experiment_constraints()
- retrieve_banking_context()
- compare_previous_hypotheses()
- validate_hypothesis_feasibility()
External research through Tavily or another provider may be optional.
The system should function using a local knowledge base without paid web-search services.
Research Workflow
1. Receive the diagnosis.
2. Define a research objective.
3. Retrieve relevant evidence.
4. Review previous successful and unsuccessful experiments.
5. Identify suitable improvement approaches.
6. Generate up to five distinct hypotheses.
7. Validate required feature availability.
8. Eliminate invalid or duplicate proposals.
9. Create structured experiment configurations.
10. Pass the approved hypotheses to the Experimentation Agent.
Possible Improvement Strategies
- Add beneficiary history features.
- Improve rolling account behaviour statistics.
- Retrain XGBoost using more recent mature labels.
- Adjust classification thresholds.
- Improve class weighting.
- Tune XGBoost hyperparameters.
- Adjust Isolation Forest configuration.
- Improve graph features.
- Modify GraphSAGE parameters where supported.
- Modify ensemble weights.
- Apply probability calibration.
- Optimise alert prioritisation.
- Introduce segment-specific models or thresholds where justified.
- Remove unstable or shortcut-prone features.
Hypothesis Schema
Each hypothesis must contain:
- Hypothesis ID.
- Proposed strategy.
- Technical rationale.
- Supporting evidence.
- Required features.
- Required data.
- Affected model component.
- Experimental configuration.
- Expected outcome.
- Potential limitations.
- Resource requirements.
- Evaluation criteria.
Expected performance improvements must be explicitly labelled as hypotheses.
Deep Agents
Deep Agents may be optionally used inside the Research Agent for task decomposition, multi-step research and context management.
Do not introduce additional principal agents.

23. Agent 3: Experimentation Agent
Objective
Execute real machine learning experiments corresponding to approved research hypotheses.
Inputs
- Hypothesis configurations.
- Development datasets.
- Current model configuration.
- Baseline metrics.
- Available computation budget.
- Acceptance criteria.
Tools
Implement:
- validate_experiment_config()
- prepare_dataset()
- generate_approved_features()
- train_xgboost_model()
- train_logistic_regression()
- train_isolation_forest()
- train_graph_model()
- tune_hyperparameters()
- adjust_threshold()
- update_ensemble_weights()
- calibrate_probabilities()
- evaluate_candidate_model()
- compare_with_baseline()
- calculate_banking_metrics()
- save_experiment_results()
- register_candidate_model()
Workflow
1. Receive approved hypotheses.
2. Validate experimental configurations.
3. Reject unsupported operations.
4. Prepare reproducible datasets.
5. Execute approved training or configuration changes.
6. Calculate actual model performance.
7. Compare candidates against the baseline.
8. Check operational constraints.
9. Record successful and unsuccessful experiments.
10. Generate structured experimental feedback.
11. Return feedback to the Research Agent when needed.
12. Register the best feasible candidate for independent validation.
Execution Requirements
The agent must execute approved training functions through tools.
It must not fabricate results or rely on an LLM to calculate ML performance.
Use isolated execution with:
- Approved datasets.
- Approved configurations.
- Resource limits.
- Training timeouts.
- Controlled filesystem access.
- Reproducible random seeds.
- Versioned model artifacts.
Do not allow arbitrary LLM-generated shell commands or unrestricted model deployment.
Experimental Output
Include:
- Experiment ID.
- Incident ID.
- Hypothesis ID.
- Iteration.
- Dataset version.
- Feature version.
- Model configuration.
- Hyperparameters.
- Baseline metrics.
- Candidate metrics.
- Metric differences.
- Constraint violations.
- Training runtime.
- Resource consumption.
- Artifact path.
- Status.
- Recommendation.
- Error details where applicable.

SECTION E: ITERATIVE RESEARCH AND EXPERIMENTATION
24. Feedback Loop
Implement the following autonomous improvement loop.
Diagnostic Agent identifies a model weakness.
Research Agent generates up to five candidate strategies.
Experimentation Agent executes the approved strategies.
Actual results are returned to the Research Agent.
The Research Agent revises its hypotheses using the new evidence.
The Experimentation Agent tests the revised strategies.
Continue within the configured budget until a suitable candidate is identified or further experimentation is not permitted.
The system must retain the best feasible candidate across all iterations.
It must not assume the last iteration is necessarily the best.
Example Research Iterations
Iteration 1:
- Improve beneficiary novelty features.
- Adjust XGBoost class weights.
- Retrain using recent mature labels.
- Modify the anomaly detector.
- Adjust classification thresholds.
Iteration 2:
- Refine the most promising feature configuration.
- Combine compatible strategies.
- Modify unsuccessful approaches.
- Explore alternative thresholds.
- Evaluate additional features.
Every proposed combination must be tested.
Improvement must not be assumed or hard-coded.
Resource Limits
Recommended configurable defaults:
- Maximum iterations: 5.
- Maximum hypotheses per iteration: 5.
- Maximum experiments: 25.
- Maximum training duration.
- Maximum LLM calls.
- Maximum token consumption.
- Maximum API expenditure.
The default lightweight demonstration may use smaller limits.
Resource constraints must be enforced programmatically.
Stopping Conditions
Terminate when:
- A candidate satisfies development acceptance criteria.
- The experiment budget is exhausted.
- The maximum iteration count is reached.
- No valid strategies remain.
- An unrecoverable error occurs.
- An authorised user cancels the investigation.
Preserve the current model when no acceptable improvement is found.

25. LangGraph Workflow
Implement nodes:
- receive_alert
- validate_alert
- diagnostic_agent
- validate_diagnosis
- research_agent
- validate_hypotheses
- experimentation_agent
- aggregate_experiment_results
- evaluate_candidates
- independent_validation
- human_approval
- activate_model
- generate_final_report
Conditional Routing
After diagnosis:
- Sufficient evidence: Proceed to Research Agent.
- Insufficient evidence: Request additional data or terminate safely.
After hypothesis validation:
- Valid hypotheses: Proceed to Experimentation Agent.
- Invalid hypotheses: Request correction within the available budget.
After experimentation:
- Suitable candidate: Proceed to independent validation.
- Insufficient improvement: Return to Research Agent.
- Budget exhausted: Generate final report.
After independent validation:
- Passed: Request authorised approval.
- Failed: Reject the candidate.
After approval:
- Approved: Activate the exact validated model version.
- Rejected: Retain the existing model.
Shared State
Include:
- Incident ID.
- Monitoring alert.
- Diagnostic report.
- Research objective.
- Retrieved evidence.
- Current hypotheses.
- Historical hypotheses.
- Experimental results.
- Best candidate.
- Iteration number.
- Remaining resource budgets.
- Validation status.
- Approval status.
- Workflow status.
- Error records.
Use appropriate LangGraph reducers.
Implement persistent checkpointing.
Use unique experiment identifiers and idempotent execution to prevent duplicate work after recovery.

SECTION F: MODEL VALIDATION AND GOVERNANCE
26. Independent Validation
Candidate selection and final validation must be separate.
Evaluate selected models using reserved chronological holdout data.
Do not provide final test results to the agents for repeated optimisation.
Validate:
- Fraud recall.
- Fraud precision.
- False positive rate.
- Average precision.
- Probability calibration.
- Review workload.
- Segment-level performance.
- Fraud subtype performance.
- Inference latency.
- Data leakage.
- Reproducibility.
Acceptance Criteria
Use configurable criteria based on initial baseline measurements.
Examples:
- Improved recall relative to the active model.
- No unacceptable increase in false positives.
- Acceptable manual review capacity.
- No unacceptable decline in critical banking segments.
- Acceptable inference latency.
- Successful leakage and reproducibility checks.
Do not force arbitrary performance targets when the dataset or baseline does not support them.
Support illustrative operational targets such as a maximum 1% false positive rate or a fixed number of reviews per 10,000 transactions.
These are prototype settings, not real bank requirements.

27. Cost-Sensitive Banking Evaluation
Banking fraud detection requires balancing financial risk and the inconvenience caused by unnecessary payment verification.
Implement configurable cost evaluation.
Illustrative cost function:
Total estimated operational cost = estimated missed fraud cost + investigation cost + genuine payment disruption cost.
Make all cost assumptions explicit.
Allow model selection based on:
- Fraud recall at fixed alert volume.
- Fraudulent value detected.
- False positive rate.
- Precision.
- Estimated operational cost.
Do not use accuracy as the primary model-selection criterion.

28. Model Registry
Implement MLflow or a documented equivalent.
For each version, store:
- Model ID.
- Model version.
- Training dataset.
- Feature pipeline.
- Hyperparameters.
- Validation metrics.
- Calibration configuration.
- Threshold configuration.
- Model artifacts.
- Approval information.
- Activation status.
- Creation time.
Support statuses:
- Experimental.
- Candidate.
- Validated.
- Rejected.
- Approved.
- Active.
- Archived.
Implement:
- Champion-challenger comparison.
- Candidate registration.
- Independent validation.
- Human approval.
- Simulated activation.
- Rollback.
- Post-activation monitoring.
The existing model must continue serving predictions during experimental training.

SECTION G: MEMORY AND KNOWLEDGE MANAGEMENT
29. Persistent Workflow State
Use LangGraph state and checkpointing to preserve the current investigation.
Support:
- Interrupted workflow recovery.
- Current iteration tracking.
- Completed experiment tracking.
- Approval state.
- Resource budget tracking.
30. Structured Historical Memory
Use SQLite or PostgreSQL to store:
- Monitoring incidents.
- Diagnostic reports.
- Research hypotheses.
- Experiment configurations.
- Numerical results.
- Model versions.
- Validation findings.
- Approval records.
31. Semantic Knowledge Base
Use ChromaDB to store:
- Research documents.
- Technical documentation.
- Textual diagnostic reports.
- Historical experiment summaries.
- Successful and unsuccessful strategies.
Store source identifiers and relevant metadata.
The agents should improve their recommendations using accumulated knowledge.
Do not claim that storing experience automatically updates the LLM's learned weights.

SECTION H: GUARDRAILS AND SECURITY
32. Layered Guardrails
Implement:
Input Guardrails
- Schema validation.
- Data type validation.
- Missing-field handling.
- Sensitive-information filtering.
- Input size limits.
Research Guardrails
- Prompt injection protection.
- Evidence grounding.
- Citation validation.
- Feature availability checks.
- Hypothesis schema validation.
- Duplicate proposal detection.
- Confidentiality controls.
Tool Guardrails
- Agent-specific tool allowlists.
- Argument validation.
- Execution limits.
- Resource budgets.
- Permission checks.
Experimentation Guardrails
- Approved feature transformations.
- Approved datasets.
- Data leakage prevention.
- Hyperparameter validation.
- Isolated execution.
- Deterministic metric calculation.
- Reproducibility checks.
Deployment Guardrails
- Independent validation.
- Exact model version verification.
- Authorised approval.
- Audit records.
- Rollback.
Mandatory safety and validation constraints must be enforced through deterministic software rather than relying solely on system prompts.

33. Human-in-the-Loop
The agents should autonomously perform diagnosis, research and experimentation.
Require human approval only for designated sensitive actions, especially active model replacement.
Use LangGraph interrupts or an equivalent approval mechanism.
Display:
- Current active model.
- Proposed candidate.
- Performance comparison.
- Fraud subtype performance.
- Operational constraints.
- Independent validation results.
- Relevant experiment history.
- Known limitations.
Support approve and reject actions.
Approved model activation must operate only within the simulation.

SECTION I: TECHNOLOGY STACK
34. Programming Environment
- Python 3.11 or 3.12.
- uv.
- Git.
- Environment variables.
- Reproducible dependency lockfile.
35. Data Engineering and Machine Learning
- Pandas.
- NumPy.
- PyArrow.
- Scikit-learn.
- XGBoost.
- SciPy.
- Optuna, optional.
- SHAP.
36. Graph Learning
- NetworkX for graph exploration and lightweight visualisation data.
- PyTorch.
- PyTorch Geometric.
- GraphSAGE, conditional on graph feasibility.
No LSTM, GRU or transformer sequence model is required.
37. Agentic AI
- LangChain.
- LangGraph.
- Pydantic.
- Configurable LLM integration.
- Optional Deep Agents.
38. LLM Gateway
Use LiteLLM or a lightweight provider abstraction.
Support configurable:
- OpenAI-compatible APIs.
- Google Gemini.
- Groq.
- Ollama-compatible local models.
Implement:
- Rate-limit handling.
- Retry limits.
- Exponential backoff.
- Request timeouts.
- Provider fallbacks.
- Token tracking.
- Cost budgets.
Never hard-code API credentials.
39. RAG
- Sentence Transformers.
- ChromaDB.
- LangChain document loaders.
- Recursive text splitters.
- Optional external research tools.
40. Backend and Storage
- FastAPI.
- Uvicorn.
- SQLAlchemy.
- Pydantic.
- SQLite as default.
- PostgreSQL as optional production-oriented storage.
- Local Parquet datasets.
41. Monitoring and Model Management
- MLflow or documented equivalent.
- Custom drift-monitoring utilities.
- Evidently, optional.
- Python logging.
- LangSmith, optional.
42. Frontend
- Streamlit.
- Plotly.
- PyVis or another suitable graph visualisation library.
43. Testing and Deployment
- Pytest.
- API integration tests.
- End-to-end scenario tests.
- Docker, optional.
Provide a lightweight CPU-compatible demonstration.
Use GPU acceleration only where available and beneficial.

SECTION J: DATABASE AND API
44. Database Schema
Implement tables for:
- accounts
- beneficiaries
- transactions
- predictions
- confirmed_labels
- monitoring_metrics
- drift_reports
- alerts
- investigations
- diagnostic_reports
- research_reports
- hypotheses
- experiments
- experiment_metrics
- model_versions
- agent_runs
- tool_calls
- approvals
- audit_logs
Maintain appropriate indexes and foreign-key relationships.
Preserve traceability from a prediction to its monitoring incident, diagnostic findings, hypotheses, experiments and model improvement decision.
Do not require database fields that are absent from the selected dataset.

45. Backend API Endpoints
System
- GET /health
- GET /system/status
Dataset Management
- POST /datasets/import
- GET /datasets
- GET /datasets/{dataset_id}/summary
- GET /datasets/{dataset_id}/quality-report
Transactions
- POST /transactions
- POST /transactions/batch
- GET /transactions
- GET /transactions/{transaction_id}
- POST /transactions/{transaction_id}/label
- GET /transactions/{transaction_id}/explanation
Accounts and Beneficiaries
- GET /accounts/{account_id}
- GET /accounts/{account_id}/transactions
- GET /accounts/{account_id}/behaviour
- GET /accounts/{account_id}/beneficiaries
- GET /beneficiaries/{beneficiary_id}/relationships
Fraud Prediction
- POST /predict
- GET /predictions/{transaction_id}
Monitoring
- GET /monitoring/metrics
- GET /monitoring/drift
- GET /monitoring/segments
- GET /monitoring/fraud-types
- GET /monitoring/review-workload
- GET /alerts
- POST /monitoring/run
Investigations
- POST /investigations
- GET /investigations
- GET /investigations/{incident_id}
- GET /investigations/{incident_id}/diagnosis
- GET /investigations/{incident_id}/research
- GET /investigations/{incident_id}/hypotheses
- GET /investigations/{incident_id}/experiments
- GET /investigations/{incident_id}/events
- POST /investigations/{incident_id}/cancel
Models
- GET /models
- GET /models/active
- GET /models/{model_id}
- POST /models/{model_id}/approve
- POST /models/{model_id}/reject
- POST /models/{model_id}/activate
- POST /models/{model_id}/rollback
Simulation
- POST /simulation/start
- POST /simulation/stop
- GET /simulation/status
- GET /simulation/scenarios
- POST /simulation/scenarios/{scenario_id}/run
Knowledge Base
- POST /knowledge/documents
- GET /knowledge/documents
- POST /knowledge/search
Implement:
- Request validation.
- Pagination.
- Meaningful error responses.
- Authentication for sensitive actions.
- Automatic OpenAPI documentation.
Long-running investigations must execute outside the synchronous request lifecycle using a persistent job mechanism.
Use Server-Sent Events or another suitable mechanism to display live investigation progress.
All payment and model activation operations remain simulated.

SECTION K: DASHBOARD
46. Banking Risk Overview
Display:
- Total bank transfers.
- Transaction value processed.
- Confirmed fraud.
- Fraudulent payment value detected.
- Fraudulent value missed.
- Recall.
- Precision.
- False positive rate.
- Active model version.
- Monitoring alerts.
- Active investigations.
47. Live Transaction Monitor
Display:
- Transaction amount.
- Originating account.
- Beneficiary.
- Transaction timestamp.
- Payment category.
- Individual risk scores.
- Final fraud probability or risk score.
- Risk recommendation.
- Prediction explanation.
48. Account and Beneficiary Intelligence
Display:
- Historical payment activity.
- Transaction amount distributions.
- Account behavioural deviations.
- New beneficiary activity.
- Historical beneficiary relationships.
- Transaction frequency changes.
49. Relationship Graph
Visualise observed:
- Sender accounts.
- Beneficiary accounts.
- Historical payment relationships.
- Repeated transfers.
- Shared beneficiaries where present.
Support transaction-level graph inspection.
Do not imply that all graph communities represent fraudulent networks.
50. Model Monitoring
Display:
- Recall over time.
- Precision over time.
- False positive rate.
- Feature drift.
- Fraud subtype performance.
- Small-business segment performance.
- Cross-border segment performance.
- Investigation workload.
51. Autonomous Agent Control Centre
Display:
- Diagnostic Agent status.
- Research Agent status.
- Experimentation Agent status.
- Current LangGraph node.
- Observable tool calls.
- Diagnostic findings.
- Retrieved research.
- Generated hypotheses.
- Current experiment.
- Iteration number.
- Remaining budgets.
Show execution summaries and evidence, not private LLM reasoning.
52. Research and Experiments
Display:
- Proposed strategies.
- Supporting sources.
- Experiment configurations.
- Baseline metrics.
- Candidate metrics.
- Successful experiments.
- Failed experiments.
- Revised hypotheses.
- Best feasible candidate.
- Constraint violations.
53. Model Governance
Display:
- Active model.
- Candidate models.
- Independent validation results.
- Model comparisons.
- Approval controls.
- Rollback controls.
- Historical model versions.
- Audit records.
54. Evaluation Dashboard
Display:
- Traditional ML evaluation.
- RAG evaluation.
- Individual agent evaluation.
- Workflow completion rate.
- Model recovery rate.
- Experiment efficiency.
- LLM usage.
- Resource consumption.
55. Simulation Playground
Allow users to replay existing labelled banking transaction records and initiate controlled monitoring scenarios.
Clearly distinguish original dataset replay from constructed drift experiments.

SECTION L: BANKING DEMONSTRATION SCENARIOS
56. Scenario 1: Genuine Bank Transfer
Replay legitimate transactions consistent with established account behaviour.
Expected outcome:
- Appropriate fraud scoring.
- Low unnecessary verification workload.
- Stable monitoring.
- No unnecessary agent activation.
57. Scenario 2: Corporate Invoice Fraud
Replay records belonging to the dataset's invoice fraud category.
Investigate the model's ability to differentiate fraudulent invoice payments from genuine business transactions.
Evaluate:
- Beneficiary history features.
- Historical payment patterns.
- New beneficiary indicators.
- Classification performance.
- False positives on legitimate business payments.
If sustained degradation is detected, initiate the three-agent workflow.
58. Scenario 3: CEO Impersonation and Business Email Compromise
Replay records belonging to the relevant executive impersonation fraud category.
Evaluate:
- Transaction-level risk prediction.
- Account behavioural features.
- Beneficiary relationship features.
- Performance across small-business accounts.
Do not assume that email content or authentication information is available unless it exists in the dataset.
59. Scenario 4: Bank Impersonation Fraud
Evaluate the model on labelled bank impersonation fraud transactions.
Measure:
- Detection recall.
- Alert precision.
- Anomaly detection contribution.
- Account behavioural feature contribution.
Investigate sustained performance changes through the Diagnostic Agent.
60. Scenario 5: Emerging Fraud Pattern and Model Degradation
Construct a controlled temporal distribution-shift scenario using the existing labelled dataset.
Possible approaches:
- Change the mixture of fraud subtypes in a later monitoring window.
- Evaluate the initial model on a previously underrepresented fraud segment.
- Replay a holdout period with different transaction distributions.
Clearly label artificial distribution shifts as controlled simulations.
Expected outcome:
1. The active model processes transactions.
2. Monitoring detects meaningful degradation.
3. Diagnostic Agent identifies affected segments.
4. Research Agent generates feasible improvement strategies.
5. Experimentation Agent executes actual experiments.
6. Research Agent revises hypotheses using measured results.
7. A candidate model is identified if one satisfies the criteria.
8. Independent validation evaluates the candidate.
9. Approved candidate replaces the active model in simulation.
10. Monitoring resumes.
The scenario must also support cases where no candidate is accepted.

SECTION M: EVALUATION FRAMEWORK
61. Traditional ML Evaluation
Evaluate:
- Logistic Regression.
- XGBoost.
- Isolation Forest.
- Graph-based model where implemented.
- Ensemble model.
Report:
- Confusion matrix.
- Precision.
- Recall.
- F1-score.
- Average precision.
- Precision-recall curve.
- ROC-AUC.
- False positive rate.
- Probability calibration.
- Inference latency.
- Fraudulent payment value detected.
- Alert workload.
Evaluate separately across customer personas and fraud subtypes.
Because the dataset is synthetic, report benchmark performance as synthetic-dataset effectiveness only.
Use repeated experimental runs or suitable confidence intervals where practical.

62. Diagnostic Agent Evaluation
Measure:
- Incident detection precision.
- Incident detection recall.
- Correct identification of affected segments.
- Metric calculation correctness.
- Evidence grounding.
- Tool-call correctness.
- Investigation latency.
Use controlled incidents with known scenario conditions.

63. Research Agent Evaluation
Measure:
- Hypothesis relevance.
- Technical correctness.
- Feature availability.
- Experimental feasibility.
- Evidence grounding.
- Citation validity.
- Hypothesis diversity.
- Testability.
- Downstream experimental effectiveness.
Use rubric-based evaluation, deterministic checks and optional LLM-as-a-judge assessment.
The quality of a proposed hypothesis and its eventual experimental success must be evaluated separately.

64. Experimentation Agent Evaluation
Measure:
- Experiment execution success.
- Configuration accuracy.
- Numerical metric accuracy.
- Reproducibility.
- Resource efficiency.
- Correct candidate selection.
- Constraint compliance.
Use deterministic evaluators for numerical results.

65. RAG Evaluation
Measure:
- Correctness.
- Answer relevance.
- Groundedness.
- Retrieval relevance.
- Precision@K.
- Recall@K where labelled retrieval references are available.
Preserve retrieved documents, reference answers and generated reports.
Use optional LangSmith integration or local Python-based evaluation.

66. End-to-End Evaluation
Evaluate:
- Model recovery rate.
- Fraud recall improvement.
- False positive rate change.
- Alert workload change.
- Time to validated improvement.
- Number of experiments required.
- Unexpected manual intervention rate.
- Resource consumption.
- Safe termination rate.
Compare against:
1. Fixed XGBoost model.
2. Conventional automatic retraining.
3. Single-agent model improvement workflow.
4. Proposed three-agent model improvement workflow.
Use comparable evaluation conditions, model capabilities and resource budgets.

67. Ablation Studies
Evaluate:
- XGBoost without historical behavioural features.
- XGBoost with historical behavioural features.
- Without graph features.
- Without the GNN, if implemented.
- Without Isolation Forest.
- Without RAG.
- Without historical experiment memory.
- Without iterative research feedback.
Perform shortcut-sensitivity comparisons:
- With and without remittance text.
- With and without direct geographical features.
- With and without supplied engineered features.
Do not claim that additional components improve the system unless supported by measured results.

SECTION N: REPOSITORY STRUCTURE
68. Suggested Structure
autonomous-banking-fraud/
|
|-- data/
|   |-- raw/
|   |-- processed/
|   |-- features/
|   |-- simulations/
|
|-- data_engineering/
|   |-- download.py
|   |-- validation.py
|   |-- preprocessing.py
|   |-- splitting.py
|   |-- features.py
|
|-- fraud_engine/
|   |-- baseline/
|   |-- tabular/
|   |-- graph/
|   |-- anomaly/
|   |-- ensemble/
|   |-- calibration/
|   |-- inference/
|
|-- agents/
|   |-- diagnostic/
|   |-- research/
|   |-- experimentation/
|   |-- tools/
|   |-- prompts/
|
|-- orchestration/
|   |-- graph.py
|   |-- state.py
|   |-- routing.py
|   |-- checkpoints.py
|
|-- monitoring/
|   |-- performance.py
|   |-- drift.py
|   |-- alerts.py
|   |-- banking_metrics.py
|
|-- experimentation/
|   |-- runner.py
|   |-- configurations.py
|   |-- validation.py
|   |-- optimisation.py
|
|-- knowledge_base/
|   |-- documents/
|   |-- ingestion.py
|   |-- embeddings.py
|   |-- retrieval.py
|
|-- guardrails/
|-- evaluation/
|-- model_registry/
|-- simulation/
|-- backend/
|-- frontend/
|-- tests/
|-- configs/
|-- artifacts/
|-- docs/
|-- .env.example
|-- .gitignore
|-- pyproject.toml
|-- uv.lock
|-- README.md
Maintain modularity and avoid unnecessary infrastructure complexity.

SECTION O: IMPLEMENTATION ROADMAP
69. Phase 1: Dataset and Working Baseline
Implement:
- Actual SynSEPA dataset acquisition.
- Dataset validation.
- Exploratory data analysis.
- Leakage analysis.
- Chronological splitting.
- Logistic Regression.
- XGBoost.
- Basic fraud metrics.
This phase must produce actual measured classification results.
70. Phase 2: Behavioural Features and Anomaly Detection
Implement:
- Historical account features.
- Beneficiary history features.
- Isolation Forest.
- Feature importance.
- SHAP explanations.
- Improved fraud model evaluation.
No recurrent neural network is required.
71. Phase 3: Graph Analysis
Implement:
- Account-beneficiary graph.
- Graph connectivity analysis.
- Historical graph features.
- Graph visualisation.
Implement GraphSAGE only if the graph feasibility analysis supports meaningful modelling.
72. Phase 4: Ensemble and Inference
Implement:
- Ensemble prediction.
- Probability calibration.
- Risk thresholds.
- Fraud prediction API.
- Model persistence.
73. Phase 5: Monitoring
Implement:
- Chronological transaction replay.
- Performance metrics.
- Segment evaluation.
- Drift detection.
- Delayed-label simulation.
- Monitoring alerts.
74. Phase 6: Autonomous Agents
Implement:
- Diagnostic Agent.
- Research Agent.
- RAG knowledge base.
- Experimentation Agent.
- Approved analytical and training tools.
75. Phase 7: LangGraph Orchestration
Implement:
- Shared state.
- Conditional routing.
- Iterative experimentation.
- Feedback loop.
- Checkpointing.
- Resource budgets.
- Failure handling.
76. Phase 8: Validation and Model Management
Implement:
- Independent validation.
- Model registry.
- Human approval.
- Simulated model activation.
- Rollback.
77. Phase 9: Frontend
Implement:
- Transaction monitor.
- Model monitoring.
- Account and beneficiary intelligence.
- Agent execution dashboard.
- Hypothesis history.
- Experiment comparison.
- Model approval.
- Simulation scenarios.
78. Phase 10: Evaluation and Documentation
Implement:
- Unit tests.
- Integration tests.
- End-to-end scenarios.
- Agent evaluation.
- RAG evaluation.
- Baseline comparisons.
- Ablation studies.
- Setup documentation.
- Architecture diagrams.
Prioritise the simplest functional end-to-end implementation before expanding individual model architectures or dashboard complexity.

SECTION P: FINAL DELIVERABLES
79. Required Deliverables
- Actual downloaded SynSEPA dataset integration.
- Dataset quality and leakage report.
- Chronological feature engineering.
- Logistic Regression baseline.
- XGBoost banking fraud classifier.
- Historical behavioural profiling.
- Isolation Forest.
- Banking graph analysis.
- GraphSAGE if justified by data.
- Ensemble fraud scoring.
- Risk recommendations.
- Continuous performance monitoring.
- Drift detection.
- Three functional AI agents.
- LangGraph orchestration.
- Persistent RAG knowledge base.
- Actual ML experimentation.
- Iterative hypothesis refinement.
- Independent model validation.
- Model versioning.
- Human approval.
- Simulated activation and rollback.
- FastAPI backend.
- Interactive dashboard.
- Evaluation framework.
- Automated tests.
- Complete README.

80. Definition of Done
The project is complete when the following workflow operates end to end:
1. The application loads the actual selected public banking dataset.
2. Transactions are replayed chronologically.
3. Historical account and beneficiary features are generated.
4. The fraud detection models produce actual predictions.
5. The system generates risk recommendations.
6. Monitoring identifies a meaningful performance degradation event.
7. Diagnostic Agent investigates the event using analytical tools.
8. Research Agent retrieves evidence and generates feasible hypotheses.
9. Experimentation Agent executes real machine learning experiments.
10. Measured results are returned to the Research Agent.
11. Hypotheses are revised within the resource budget.
12. A suitable candidate is selected if available.
13. Independent validation evaluates the candidate.
14. An authorised reviewer approves or rejects it.
15. An approved candidate replaces the simulated active model.
16. Continuous monitoring resumes.
17. All experimental outcomes remain available and auditable.
The system must terminate safely and retain the active model when no suitable improvement is found.

81. Critical Instructions for the AI Builder
- Build a real, functional application.
- Use the selected published dataset as the primary data source.
- Verify dataset schema before designing features.
- Adapt the implementation to actual available columns.
- Do not invent unavailable banking information.
- Do not fabricate model metrics.
- Do not hard-code successful experiments.
- Do not substitute LLM outputs for numerical ML calculations.
- Do not require LSTM or GRU.
- Do not force GNN implementation when graph connectivity is insufficient.
- Prevent chronological leakage and synthetic label shortcuts.
- Keep independent test data inaccessible to iterative model selection.
- Use the three specified principal agents only.
- Make external paid services optional wherever practical.
- Clearly distinguish live LLM execution from deterministic test modes.
- Maintain a lightweight CPU-compatible mode.
- Preserve actual experiment records.
- Implement safe failure handling.
- Keep all real financial transactions and banking infrastructure outside scope.
- Do not claim access to Standard Chartered's internal systems.
- Honestly document limitations and unfinished functionality.
- Test each component before integration.
- Provide reproducible setup and execution instructions.
The central contribution must be the autonomous, evidence-driven improvement of banking fraud detection models through three specialised agents performing diagnosis, research and controlled experimentation.
