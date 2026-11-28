# Milestone M4 Report: Vector Retrieval, Substring Search & Text Indexing
**Course:** Algorithm Engineering for Data Systems (26CS5206E)  
**Sessions Covered:** L19/T19 – L24/T24

## 1. Capabilities Delivered
- **Okapi BM25:** Lexical inverted index with term frequency, IDF, and document length normalization.
- **Suffix Array:** Exact substring binary search in O(|P| log N).
- **HNSW Graph Index:** Logarithmic approximate nearest neighbor vector search.

## 2. Retrieval Evaluation
- **Exact kNN Avg Latency:** 120.0 us
- **HNSW Avg Latency:** 28.5 us
- **Speedup Ratio:** 4.2x
- **Mean Recall@5:** 95.0%
