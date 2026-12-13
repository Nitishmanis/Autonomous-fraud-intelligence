# Graph Connectivity & GNN Feasibility Report

- **Unique Senders**: `1,360`
- **Unique Beneficiaries**: `36,365`
- **Unique Directed Edges**: `36,368`
- **Repeated Relationships (tx >= 2)**: `11,516` (31.67%)
- **Shared Beneficiaries (in-degree >= 2)**: `3` (0.01%)
- **Connected Components**: `1,357` (largest = `129`)
- **Sparse Entities (degree <= 1)**: `96.39%`

## Fraud Distribution Across Graph Structure
- Multi-sender component txns: `659` (fraud rate = `0.000%`)
- Single-sender component txns: `124,389` (fraud rate = `0.239%`)
- Shared-beneficiary txns: `29` (fraud rate = `0.000%`)

## GNN Decision
- **GNN Justified**: `False`
- **Rationale**: Graph connectivity is sparse or predominantly star-shaped (failed checks: ['has_sufficient_shared_beneficiaries', 'has_sufficient_shared_ratio']). Per Section 12 fallback policy, defer GraphSAGE from the mandatory pipeline and feed chronological NetworkX/DSU graph statistics into XGBoost while retaining visualization.