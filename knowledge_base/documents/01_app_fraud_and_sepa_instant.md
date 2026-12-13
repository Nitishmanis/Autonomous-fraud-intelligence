# Authorised Push Payment (APP) Fraud in SEPA Instant Bank Transfers

Authorised Push Payment (APP) fraud occurs when a legitimate retail or corporate banking customer is deceived into authorising a transfer to a fraudulent beneficiary account. Unlike unauthorised card fraud, the payer explicitly authenticates the payment, making post-execution recovery difficult—particularly over SEPA Instant Credit Transfers, which settle in seconds and are largely irrevocable.

## International Banking & Transaction Banking Relevance
International transaction banking teams (such as those described in public Standard Chartered financial crime and real-time treasury resources) focus on preventing fraudulent beneficiary payments, corporate invoice redirection, executive impersonation, and bank impersonation across domestic and cross-border instant payment rails. Effective controls combine:
- Pre-execution behavioural anomaly and payee risk scoring.
- Tiered verification recommendations (`ADDITIONAL_VERIFICATION`, `MANUAL_REVIEW`, `HIGH_RISK`) aligned with operational review capacity.
- Continuous monitoring of mature confirmed fraud outcomes rather than treating unconfirmed alerts as genuine.

## Key Detection Principles
1. Evaluate transfers relative to the originating account's historical baseline (rolling 1h/24h/7d/30d velocity, spending mean/median/z-score, and typical inter-transaction interval).
2. Measure beneficiary relationship novelty (`calc_is_new_beneficiary`, prior payments to beneficiary, time since first payment, and distinct senders connected to the beneficiary).
3. Avoid relying on raw remittance text or static geographic shortcuts that fail when fraudsters adapt payment narratives.
