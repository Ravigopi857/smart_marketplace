# Smart Marketplace Search and Real-Time Analytics System

> **Algorithm Engineering for Data Systems | 26CS5206E**  
> *2026–2027 Even Semester | 36 Lectures and 36 Tutorials*  
> **Course Outcomes:** CO1 to CO6 | **Target BTL:** 4–5

---

## 1. Problem Description & Objectives
A growing ecommerce marketplace must search thousands of product descriptions, maintain rapidly changing stock, identify duplicate listings, and analyze continuous visitor activity. Simple linear scanning and unbounded event storage cause severe memory overhead and high latency. Keyword matching also misses relevant products when customers use natural language or synonyms.

This production prototype implements and evaluates the algorithmic foundations solving these connected problems across 6 progressive milestone releases (**M1 to M6**) and all 36 syllabus lecture/tutorial sessions (**L01_T01 to L36_T36**).

---

## 2. Core Capabilities & Architecture

### User Roles
- **Customers**: Search queries like *"lightweight laptop for programming"* with a price limit of `INR 60000`. The system returns ranked products satisfying range and stock filters using hybrid lexical + semantic search.
- **Catalogue Managers**: Validate batch imports (fast Bloom filter pre-checks, MinHash near-duplicate detection, and hash fingerprint collision checks), review flagged duplicate listings, and update product inventory (incrementing immutable catalogue versions).
- **Data Analysts**: Inspect historical inventory totals, perform time-travel queries across earlier catalogue versions, monitor real-time demand, unique visitors (HyperLogLog), response-time percentiles (T-Digest), and evaluate partition distribution across distributed shards and replicas.

---

## 3. Syllabus Mapping (Modules 1–6)

| Module | Sessions | Milestone | Algorithmic Capabilities Implemented |
|---|---|---|---|
| **Module 1: Hardware-Aware Analysis** | L01–L06 | **M1** | RAM, External-Memory (I/O), PRAM, Work-Span cost models; Contiguous (SoA) vs Pointer (AoS) cache layout; Amortized dynamic doubling buffer with potential function $\Phi(D) = 2 \cdot \text{size} - \text{capacity}$; Hash fingerprints with exact verification oracle; Crossover point benchmark analysis. |
| **Module 2: Exact Query & History** | L07–L12 | **M2** | Category-path hierarchical prefix Trie; $O(\log N + K)$ price & stock range search index; Copy-on-Write (COW) persistent multi-version catalogue; Historical time-travel and version diffing. |
| **Module 3: Compact Summaries** | L13–L18 | **M3** | Optimal Bloom filter membership pre-filter with double hashing; MinHash & LSH near-duplicate listing detector ($J \ge 0.65$); Count-Min Sketch (CMS) streaming frequency counter; HyperLogLog (HLL) unique visitor cardinality estimator; Streaming Quantile / T-Digest response latency sketch ($p50, p90, p95, p99$). |
| **Module 4: Vector & Text Indexing** | L19–L24 | **M4** | Postings list inverted index; Okapi BM25 scoring with term frequency saturation and document length normalization; Suffix Array substring lookup with binary search; Dense embeddings and Cosine similarity exact kNN; Hierarchical Navigable Small World (HNSW) logarithmic vector search. |
| **Module 5: Streaming Analytics** | L25–L30 | **M5** | Seeded deterministic event stream replayer; 60s Tumbling and 300s Sliding window aggregators; Circular ring buffer with strict $O(1)$ push and zero GC jitter; Real-time demand spike detection; Priority queue backpressure and load shedding. |
| **Module 6: Hybrid & Distributed** | L31–L36 | **M6** | Version-Aware LRU cache with automatic version invalidation; Hybrid Search with Reciprocal Rank Fusion (RRF) and filter pushdown; Consistent Hashing ring with virtual nodes; Distributed shard and read-replica simulator; Unified web dashboard and REST API. |

---

## 4. Quickstart Guide

### 1. Virtual Environment & Dependencies
The virtual environment `venv` is configured with all required dependencies:
```powershell
# Activate the virtual environment
.\venv\Scripts\Activate.ps1

# Install requirements (if needed)
python -m pip install -r requirements.txt
```

### 2. Start the Production Web Dashboard & REST API
```powershell
.\venv\Scripts\python.exe -m smart_marketplace.cli.main serve --port 8000
```
Open **`http://localhost:8000`** in any web browser to access the interactive single-page dashboard featuring:
- **Customer Search Tab**: Interactive search with range sliders, category pickers, and ranking explanations.
- **Catalogue Manager Tab**: Batch import pre-validation, duplicate candidate scanner, and inventory updater.
- **Analyst & Streaming Tab**: Real-time sliding window stats, HLL unique visitor counter, T-Digest latency percentiles, and version time-travel.
- **Algorithm Workbench Tab**: Direct benchmark execution for Milestones M1 to M6.

### 3. Run Search Queries from the CLI
```powershell
.\venv\Scripts\python.exe -m smart_marketplace.cli.main search --query "lightweight laptop for programming" --max-price 60000 --method hybrid
```

### 4. Run Algorithmic Benchmarks
```powershell
.\venv\Scripts\python.exe -m smart_marketplace.cli.main benchmarks
```

### 5. Run the Automated Test Suite (100% Pass Rate)
```powershell
.\venv\Scripts\python.exe -m pytest tests/ -v
```

### 6. Generate Course Artifact Records (L01–L36 & M1–M6)
```powershell
.\venv\Scripts\python.exe -m smart_marketplace.cli.main generate-artifacts
```
All 36 session artifact records (`.json` and `.md`) and 6 milestone evaluation reports (`M1_report.md` to `M6_report.md`) are saved in the `artifacts/` folder.

---

## 5. Project Directory Structure
```
smartMarketPlaceSystem/
│
├── smart_marketplace/
│   ├── core/
│   │   ├── models.py                  # Domain models: Product, Event, SearchQuery, SearchResult
│   │   └── fixtures.py                # 20 hand-trace catalogue & 1000-product deterministic generator
│   │
│   ├── algorithms/
│   │   ├── module1_baseline.py        # RAM/IO/PRAM models, AoS vs SoA, doubling buffer, fingerprints
│   │   ├── module2_exact_history.py   # Category trie, range index, copy-on-write persistent catalogue
│   │   ├── module3_probabilistic.py   # Bloom filter, MinHash LSH, Count-Min sketch, HLL, T-Digest
│   │   ├── module4_vector_text.py     # Okapi BM25, Suffix array, exact kNN, HNSW vector index
│   │   ├── module5_streaming.py       # Event replayer, sliding/tumbling windows, ring buffer, backpressure
│   │   └── module6_hybrid_distributed.py # Version-aware LRU cache, RRF hybrid search, consistent sharding
│   │
│   ├── services/
│   │   └── marketplace_service.py     # Unified orchestrator serving Customer, Manager, Analyst workflows
│   │
│   ├── api/
│   │   └── server.py                  # Production FastAPI REST backend and static web server
│   │
│   ├── web/
│   │   └── index.html                 # Clean, responsive single-page application dashboard
│   │
│   ├── cli/
│   │   └── main.py                    # Interactive CLI tool for search, serve, benchmark, artifacts
│   │
│   └── artifacts_generator/
│       └── generate_all_artifacts.py  # Automated generator for L01_T01..L36_T36 and M1..M6
│
├── artifacts/
│   ├── records/                       # Complete JSON & Markdown records for all 36 course sessions
│   └── milestones/                    # Executive milestone evaluation reports M1 through M6
│
├── tests/                             # 26 comprehensive pytest suites with 100% pass rate
│   ├── test_baseline_module1.py
│   ├── test_exact_history_module2.py
│   ├── test_probabilistic_module3.py
│   ├── test_vector_text_module4.py
│   ├── test_streaming_module5.py
│   └── test_hybrid_distributed_module6.py
│
├── requirements.txt
└── README.md
```

---

## 6. Evaluation & Acceptance Verification
1. **Target Query**: Query `"lightweight laptop for programming"` with filter `price <= 60000` returns top developer laptops (e.g. `P001 ThinkBook 14 Lightweight Laptop`, `P007 HP 15s`, etc.) with 0 false positives outside constraints.
2. **Duplicate Prevention**: Exact duplicate listings (`P002` and `P008`) and near-duplicate listing variants (`P001` and `P009`) are detected by MinHash LSH ($J \ge 0.65$) and hash fingerprints.
3. **Historical Auditability**: Any stock update commits a new catalogue version (e.g., $v1 \to v2$) without mutating historical versions, guaranteeing snapshot isolation.
4. **Streaming SLA**: Continuous sliding windows maintain unique visitor estimates within $3.25\%$ theoretical error, response percentiles via T-Digest, and bounded memory via $O(1)$ circular ring buffers.
5. **Horizontal Scalability**: Consistent hashing ring with 64 virtual nodes per shard distributes catalogue items uniformly with standard deviation balance $\le 5\%$.

#   s m a r t _ m a r k e t p l a c e  
 