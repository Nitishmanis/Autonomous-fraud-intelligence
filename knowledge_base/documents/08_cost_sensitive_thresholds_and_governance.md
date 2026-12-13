# Cost-Sensitive Threshold Optimization and Banking Model Governance

## Operational Cost Model
Total estimated operational cost = `missed_fraud_cost + investigation_cost + genuine_payment_disruption_cost`.
Thresholds must balance:
- Fraud recall and fraudulent EUR value detected.
- Manual review workload capacity (e.g., alerts per 10,000 transactions).
- False positive rate (e.g., target `<= 1–2%`) and genuine customer payment friction.

## Champion-Challenger Governance & Guardrails
1. **Strict Holdout Isolation**: Agents iterate only on development/monitoring adaptation partitions (`train`, `validation`, `adaptation_train`, `adaptation_val`). The reserved chronological `holdout_test` set is accessed once during deterministic Independent Validation.
2. **Acceptance Gates**: Candidate models must demonstrate recall improvement without breaching FPR, review workload, latency, or segment-level degradation limits.
3. **Human-in-the-Loop Approval**: Active model replacement requires explicit human approval after reviewing champion-challenger comparisons, subtype metrics, and constraints.
4. **Atomic Simulated Activation & Rollback**: Preserve prior active bundles so instant rollback restores service safely if post-activation monitoring detects regression.
