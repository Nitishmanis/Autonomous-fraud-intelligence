# Statistical Drift Detection, Concept Drift, and Delayed Labels

## Monitoring Metrics
- **Population Stability Index (PSI)**: `PSI >= 0.10` indicates moderate distribution shift; `PSI >= 0.25` indicates critical shift.
- **Kolmogorov-Smirnov (KS) & Wasserstein Distance**: Detect continuous shifts in transaction amounts, velocity, and score distributions.
- **Jensen-Shannon Divergence**: Tracks categorical shifts in customer personas, payment categories, and fraud subtype mixtures.

## Crucial Diagnostic Distinction
1. **Data Drift (Covariate Shift)**: Input feature distributions change (`PSI >= 0.10`), but confirmed recall remains stable. Do NOT diagnose concept drift from covariate drift alone.
2. **Label Distribution Drift**: Fraud prevalence or fraud subtype mix (`invoice`, `ceo`, `impersonation`, `romance`) shifts significantly across mature windows.
3. **Confirmed Performance Degradation / Possible Concept Drift**: Confirmed recall on mature labels drops significantly (e.g., >= 8 percentage points) or FPR breaches operational limits.

## Delayed Label Discipline
Only evaluate confirmed fraud performance on **mature** transactions whose simulated confirmation timestamp has passed. Pending transactions must never be treated as legitimate (`0`), as doing so artificially inflates precision and undercounts missed fraud.
