# Milestone M6 Report: Hybrid Search, Version-Aware Caching & Distributed Experiments
**Course:** Algorithm Engineering for Data Systems (26CS5206E)  
**Sessions Covered:** L31/T31 – L36/T36

## 1. Capabilities Delivered
- **Hybrid Search Engine:** Reciprocal Rank Fusion (RRF) combining BM25 lexical signals and dense HNSW embeddings with hard price/stock filter pushdown.
- **Version-Aware LRU Cache:** Query results cached with automatic invalidation upon product version increments.
- **Consistent Hash Sharding & Replication:** Horizontal partitioning across 3 shards with virtual nodes and read replicas.
- **Interactive Prototype:** Production web dashboard and REST API for Customers, Catalogue Managers, and Data Analysts.

## 2. Cluster Partition Distribution
```json
{
  "shard_counts": {
    "shard-0": 5,
    "shard-1": 5,
    "shard-2": 10
  },
  "total_products": 20,
  "std_dev_balance": 2.36
}
```
