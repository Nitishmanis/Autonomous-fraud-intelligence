# SynSEPA Dataset Quality, EDA & Leakage Report

## 1. Schema & Integrity Validation
- Schema valid: `True`
- Total transactions: `250,353`
- Duplicate transaction IDs: `0`
- Invalid timestamps: `0`
- Negative amounts: `0`

## 2. Fraud Prevalence & Chronology
- Observation window: `2024-01-01T08:00:19` to `2024-12-31T23:47:01`
- Confirmed fraud count: `965` (0.386%)

### Fraud Subtypes
- `none`: 249,388
- `romance`: 576
- `impersonation`: 198
- `invoice`: 123
- `ceo`: 68

### Account Metadata Validation
- Unique metadata accounts: `1,360`
- Orphan transaction accounts: `0`
- Generation rule columns excluded from modeling: `['txn_per_month_min', 'txn_per_month_max', 'typical_amount', 'foreign_txn_prob']`

## 3. Leakage & Shortcut Audit
- Policy: Primary robust benchmark excludes raw identifiers, target columns, account-generation rules, remittance_text, direct geographical identifiers (beneficiary_country, country_type), and recomputes historical features strictly from past transactions rather than relying blindly on supplied engineered fields.

| Column | Kind | Unique | Signal | Note |
|---|---:|---:|---:|---|
| `amount` | numeric | 66,404 | 0.612 | standard_numeric |
| `hour_of_day` | numeric | 23 | 0.5379 | standard_numeric |
| `day_of_week` | numeric | 7 | 0.5126 | standard_numeric |
| `is_weekend` | numeric | 2 | 0.5195 | standard_numeric |
| `time_since_last_txn` | numeric | 79,753 | 0.5036 | supplied_engineered_field_recompute_chronologically |
| `is_new_beneficiary` | numeric | 2 | 0.9007 | supplied_engineered_field_recompute_chronologically |
| `remittance_category` | categorical_or_text | 9 | 0.9135 | standard_categorical |
| `remittance_text` | categorical_or_text | 8,205 | 1.0 | shortcut_prone_excluded_from_robust_benchmark |
| `beneficiary_country` | categorical_or_text | 18 | 0.9151 | shortcut_prone_excluded_from_robust_benchmark |
| `country_type` | categorical_or_text | 3 | 0.9358 | shortcut_prone_excluded_from_robust_benchmark |
| `persona` | categorical_or_text | 4 | 0.624 | standard_categorical |