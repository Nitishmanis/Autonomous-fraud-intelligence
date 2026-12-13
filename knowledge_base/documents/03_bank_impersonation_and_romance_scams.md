# Bank Impersonation Fraud and Romance Scams

In bank impersonation fraud, attackers impersonate bank fraud teams or law enforcement, convincing victims to move funds to a "safe account." In romance scams, trust is cultivated over weeks before repeated escalating transfers occur.

## Behavioural Signatures
- **Bank Impersonation**: Sudden departure from the account's typical inter-transaction interval (`acct_interval_ratio`), unusual time-of-day activity, and large transfers relative to historical median (`amount_to_acct_median_ratio`) to a new beneficiary.
- **Romance Scams**: Escalating cumulative volume to a single beneficiary (`bene_hist_total_amount_from_acct`), rising share of transfers to new/non-routine payees (`acct_new_bene_ratio_hist`), and sustained 7d-vs-30d volume shift (`acct_volume_change_7d_vs_30d`).

## Model Sensitivity Considerations
- Romance scams often involve repeated payments to the same beneficiary over time, meaning models overly reliant on `calc_is_new_beneficiary == 1` miss later-stage transfers.
- Retraining with recent mature examples and tuning tree depth (`max_depth`) or regularization (`reg_alpha`, `reg_lambda`) prevents overfitting to single-indicator rules.
