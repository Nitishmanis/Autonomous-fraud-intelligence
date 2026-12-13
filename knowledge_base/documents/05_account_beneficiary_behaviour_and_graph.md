# Account Behavioural Profiling and Graph Connectivity Analysis

Historical statistical profiling replaces sequence neural networks (LSTM/GRU) with transparent, auditable, strictly prior-only aggregations:
- **Velocity Windows**: 1h, 24h, 7d, 30d counts and EUR volumes.
- **Deviation Metrics**: Z-score and ratio to expanding account mean/median.
- **Beneficiary History**: Prior transfer count, cumulative EUR sent, recency, and distinct prior senders per beneficiary.
- **Cold-Start Handling**: Explicit flags (`missing_prior_txn_flag`, `missing_bene_history_flag`, `acct_low_history_flag`) prevent cold-start customers from being penalized automatically as high risk.

## Graph Feasibility & Fallback Policy
Before deploying GraphSAGE, measure unique senders, unique beneficiaries, repeated edges, shared beneficiaries (in-degree >= 2), and connected component sizes. When beneficiary overlap across senders is sparse (e.g., < 2% shared beneficiaries), GNN message passing adds minimal value over chronological DSU/NetworkX graph statistics (`graph_sender_out_degree`, `graph_beneficiary_in_degree`, `graph_component_size`, `graph_component_tx_volume`) fed directly into XGBoost.
