# XGBoost for Highly Imbalanced Banking Fraud Classification

SEPA instant payment fraud typically exhibits ~0.35%–0.40% prevalence, making accuracy misleading. Model selection must prioritize Average Precision (PR-AUC), recall at fixed FPR/review capacity, and operational cost.

## Approved Hyperparameter & Weighting Levers
- **`scale_pos_weight`**: Default ratio `neg / pos` on training data only; multiplying by 1.25x–2.5x increases sensitivity to emerging or underrepresented fraud subtypes at the risk of higher false positives.
- **`max_depth` & `min_child_weight`**: Lowering `max_depth` (e.g., 4–5) and increasing `min_child_weight` (5–15) reduces overfitting to transient synthetic/historical artifacts under distribution shift.
- **`learning_rate` & `n_estimators`**: Slower learning rates (`0.03–0.05`) with `aucpr` early stopping improve generalization across temporal splits.
- **`subsample` & `colsample_bytree`**: Values in `0.7–0.9` prevent single shortcut-prone features from dominating tree splits.
- **`reg_alpha` & `reg_lambda`**: L1/L2 leaf regularization stabilizes probability estimates under covariate drift.

## Strict Governance Rules
- Never oversample validation or holdout test splits.
- Never tune repeatedly against the independent reserved holdout set.
