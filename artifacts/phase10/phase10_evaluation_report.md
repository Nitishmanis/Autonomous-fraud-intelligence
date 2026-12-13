# Phase 10 Comprehensive Evaluation Report

## 0. Chronological Dataset Split & Fraud-Category Audit
| Split | Date Range | Total | Genuine | Romance | CEO | Invoice | Impersonation |
|---|---|---:|---:|---:|---:|---:|---:|
| Training | 2024-01-01 .. 2024-06-30 | 125,048 | 124,751 | 297 | 0 | 0 | 0 |
| Validation | 2024-07-01 .. 2024-08-31 | 41,635 | 41,477 | 158 | 0 | 0 | 0 |
| Monitoring (Replay) | 2024-09-01 .. 2024-10-31 | 41,759 | 41,648 | 111 | 0 | 0 | 0 |
| Final Holdout Test | 2024-11-01 .. 2024-12-31 | 41,911 | 41,512 | 10 | 68 | 123 | 198 |
| Adaptation Train (Scenario 5) | 2024-09-01 .. 2024-09-30 | 21,004 | 20,785 | 219 | 0 | 0 | 0 |
| Adaptation Val (Scenario 5) | 2024-09-30 .. 2024-10-31 | 21,005 | 20,863 | 142 | 0 | 0 | 0 |

## 1. RAG Retrieval Benchmark
- Queries evaluated: `6` (top_k=`3`, curated static corpus)
- Mean Precision@K: `0.7222`
- Mean Recall@K: `1.0`
- Mean Reciprocal Rank (MRR): `1.0`

## 2. ML Progression & Ablations (Validation Split)
| Stage | PR-AUC | Recall | Actual FPR |
|---|---:|---:|---:|
| Phase 1: Logistic Regression (Robust) | 0.11357 | 0.202532 | 0.009596 |
| Phase 1: XGBoost Baseline (Robust) | 0.150177 | 0.240506 | 0.009355 |
| Phase 2: Isolation Forest (Standalone) | 0.007595 | 0.050633 | 0.008511 |
| Phase 2: XGBoost + Behavioural (No IForest) | 0.946716 | 1.0 | 0.003327 |
| Phase 2: XGBoost + Behavioural + IForest | 0.94831 | 1.0 | 0.003327 |
| Phase 3: XGBoost + Chronological Graph | 0.93177 | 0.968354 | 0.00299 |
| Phase 4: Calibrated (phase2_behavioural_anomaly) @ Strict <=1% FPR | 0.939994 | 1.0 | 0.003327 |
| Phase 4: Calibrated (phase2_behavioural_anomaly) (Operating Cost Threshold) | 0.939994 | 0.879747 | 0.000362 |

## 3. Experiment B: Emerging December Typology Adaptation (Disjoint Accounts, Future Dec 22-31 Test)
- Disjoint accounts: `1000` (overlap with original holdout: `0`)
- Future test (`Dec 22-31`): `4,906` txns, `138` frauds (`{'impersonation': 134, 'ceo': 3, 'invoice': 1}`)
- Note: Future Dec 22-31 test has 2.81% fraud prevalence (dominated by impersonation=134; CEO=3 and invoice=1 are too small for standalone statistical claims). At a fixed 120/10k review capacity (58 reviews), maximum theoretical recall is 42.03%. All retrained models exceed the 2% FPR ceiling and 120/10k capacity on this enriched emerging cohort and are therefore explicitly flagged BREACH_REQUIRES_INVESTIGATION.
| Baseline | Recall | FPR | Alerts/10k | PR-AUC | Recall@120/10k | Retro Rec@<=1%FPR | Cost (EUR) | Governance Flag |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1. Fixed Champion | 0.0000 | 0.00000 | 0.0 | 0.5268 | 0.3406 | 0.5870 | €2,145,669.53 | ACCEPTABLE |
| 1b. Prob Recalibration & Threshold (No Retrain) | 0.2464 | 0.00231 | 91.7 | 0.6612 | 0.3406 | 0.5870 | €1,639,159.39 | ACCEPTABLE |
| 2. Conventional Retrain | 0.8188 | 0.02013 | 426.0 | 0.4582 | 0.1377 | 0.3478 | €299,081.34 | BREACH_REQUIRES_INVESTIGATION |
| 3. Single-Agent | 0.9203 | 0.03440 | 593.1 | 0.4472 | 0.1377 | 0.3478 | €128,062.29 | BREACH_REQUIRES_INVESTIGATION |
| 4. 3-Agent LangGraph (regularized_shallow_generalization) | 0.8406 | 0.03083 | 536.1 | 0.3547 | 0.0797 | 0.0797 | €276,722.07 | BREACH_REQUIRES_INVESTIGATION |

## 4. Measured Multi-Scenario Comparative Matrix (4 Governed Baselines x 4 Regimes)
| Operational Regime | Fixed Champion | Conventional Retrain (Governed) | Single-Agent | 3-Agent LangGraph |
|---|---|---|---|---|
| Regime 1: Stable Monitoring Stream (Oct 2024, n=20,880) | Retain | Rec=0.955, FPR=0.0006, €1,359, 0 retrains (0.021s) | Scheduled Retrain | Rec=1.000, FPR=0.0030, €3,140, 1 retrain (2.754s) | Diagnostic Retain | Rec=0.955, FPR=0.0006, €1,359, 0 retrains | Diagnostic Gate Retain | Rec=0.955, FPR=0.0006, €1,359, 0 retrains |
| Regime 2: Zero-Fraud / Insufficient Mature Labels (n=5,000, 0 frauds) | Retain | Rec=N/A, FPR=0.0004, 0 retrains | Governed Maturity Gate -> Postpone | Rec=N/A, FPR=0.0004, 0 retrains | Maturity Gate -> Postpone | Rec=N/A, FPR=0.0004, 0 retrains | Maturity Gate -> Postpone | Rec=N/A, FPR=0.0004, 0 retrains |
| Regime 3: Score Inflation / Miscalibration (Intact Ranking, FPR Breach) | FPR Breach (>2%) | Rec=1.000, FPR=1.0000, €834,100, 0 retrains | Full Tree Retrain | Rec=1.000, FPR=0.0030, €3,140, 1 retrain (2.754s) | Threshold Recal | Rec=1.000, FPR=0.0036, €3,700, 0 retrains (0.045s) | Targeted Threshold Recal | Rec=1.000, FPR=0.0036, €3,700, 0 retrains (0.045s) |
| Regime 4: Exp B Emerging Typologies (Dec 22-31, n=4,906, 138 frauds) | Collapse | Rec=0.000, FPR=0.0000, €2,145,670 (Feasible: Yes) | Retrain | Rec=0.819, FPR=0.0201, €299,081 (BREACH_REQUIRES_INVESTIGATION) | 1-Hyp Retrain | Rec=0.920, FPR=0.0344, €128,062 (BREACH_REQUIRES_INVESTIGATION) | 4-Hyp Search | Rec=0.841, FPR=0.0308, €276,722 (BREACH_REQUIRES_INVESTIGATION) |

## 5. Original Holdout Test Evaluation (Static Model, Frozen Validation Thresholds)
- Split: `data\features\graph_lightweight\holdout_test.parquet` (`41,911` txns, `399` frauds)
- Active Model: `v1.0_phase4` (`phase2_behavioural_anomaly`, frozen op threshold=`0.133803`)
- Operating Metrics: PR-AUC=`0.179217`, Recall=`0.02005`, Precision=`0.380952`, FPR=`0.000313`
- Retrospective Strict Recall @ FPR <= 1%: `0.333333` (Actual FPR=`0.0033`)
- Calibration on Test: Brier=`0.008675` (Deployable Historical Prev Brier=`0.009481`, Oracle Ref=`0.00943`), ECE=`0.008618`