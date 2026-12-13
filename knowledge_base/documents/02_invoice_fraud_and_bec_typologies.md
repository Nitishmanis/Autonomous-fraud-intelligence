# Corporate Invoice Fraud and Business Email Compromise (BEC)

Corporate invoice fraud and CEO impersonation / Business Email Compromise (BEC) target small-business and corporate treasury accounts by mimicking supplier invoices or urgent executive payment requests.

## Operational Signatures in Transfer Data
- **New Beneficiary Redirection**: A legitimate supplier IBAN is swapped for a previously unseen beneficiary account, or a scammer establishes brief prior contact before escalating transfer size.
- **Velocity & Split-Payment Evasion**: Emerging BEC variants may split large invoices into smaller transfers below high-amount alert thresholds while increasing 7-day transaction frequency (`acct_txn_count_7d`).
- **Familiarized Beneficiary Shifts**: When fraudsters test an account with small repeated transfers before a larger payout, `calc_is_new_beneficiary` becomes `0` while `acct_freq_change_7d_vs_30d` and `bene_time_since_first_sec` remain informative.

## Recommended Adaptation Strategies
1. **Retrain on Recent Mature Labels (`retrain_recent_mature`)**: Incorporate recently confirmed invoice and CEO fraud cases into XGBoost training to adapt decision boundaries to lower-amount or repeated-beneficiary evasion patterns.
2. **Increase Minority/Subtype Recall via Class Weighting (`adjust_class_weight`)**: Scale `scale_pos_weight` when high-severity business fraud recall drops while FPR remains within budget.
3. **Cost-Sensitive Threshold Re-Optimization (`adjust_threshold`)**: Recalibrate operating thresholds on recent mature validation slices when score distributions shift.
