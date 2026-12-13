# Isolation Forest, Ensemble Weighting, and Probability Calibration

## Anomaly Detection Role
Isolation Forest trained on legitimate historical transfers (`is_fraud == 0`) scores atypical account behaviour without supervised fraud labels. However, unsupervised anomalies do not always align with every fraud typology (especially familiarized or low-amount invoice fraud). Component retention must be justified by validation PR-AUC and operational cost rather than forced.

## Ensemble Weighting & Stacking
- Weighted blends (`w_xgb * p_xgb + w_anom * s_anom`) should renormalize automatically if graph GNN scores are unavailable.
- If Isolation Forest degrades PR-AUC on validation, reducing its ensemble weight (`xgboost >= 0.90`) or using `xgb_only` / calibrated stacking prevents false-positive inflation.

## Probability Calibration
Tree ensembles trained with `scale_pos_weight` produce distorted raw probabilities. Fitting post-hoc **Isotonic Regression** or **Platt Scaling (sigmoid)** strictly on held-out validation predictions dramatically reduces Brier score and Expected Calibration Error (ECE) while preserving ranking order.
