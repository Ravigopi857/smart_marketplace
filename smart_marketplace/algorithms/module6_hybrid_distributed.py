"""
Module 6: Hybrid Search, Version-Aware Caching & Distributed Sharding/Replication (Sessions 31-36 / Milestone M6).

Topics Covered:
- L31/T31: Version-Aware LRU Cache with Automatic Invalidation on Version Bumps.
- L32/T32: Hybrid Search Engine with Reciprocal Rank Fusion (RRF) and Filter Pushdown.
- L33/T33 & L34/T34: Consistent Hashing Shard Cluster and Read-Replica Simulator.
- L35/T35 & L36/T36: Full System Integration & M6 Benchmark Synthesis.
"""
from __future__ import annotations
import hashlib
import bisect
import time
import collections
from typing import List, Dict, Any, Tuple, Optional, Set
from smart_marketplace.core.models import Product, SearchQuery, SearchResult
from smart_marketplace.core.fixtures import generate_text_embedding
from smart_marketplace.algorithms.module4_vector_text import InvertedIndexBM25, HNSWIndex, exact_knn_search


# =====================================================================
# L31/T31: Version-Aware LRU Cache
# =====================================================================

class VersionAwareLRUCache:
    """
    LRU Cache indexed by (query_key, catalogue_version).
    Whenever catalogue version increments or specific products are modified,
    stale cached queries are automatically invalidated or evicted.
    """
    def __init__(self, capacity: int = 128):
        self.capacity = capacity
        # Ordered dictionary: key -> (value, version, timestamp)
        self.cache: collections.OrderedDict = collections.OrderedDict()
        self.hits: int = 0
        self.misses: int = 0
        self.invalidations: int = 0

    def _make_key(self, query: SearchQuery) -> str:
        return f"{query.query_text.lower()}::{query.max_price}::{query.category_path}::{query.in_stock_only}::{query.method}"

    def get(self, query: SearchQuery, current_version: int) -> Optional[List[SearchResult]]:
        key = self._make_key(query)
        if key in self.cache:
            val, entry_ver, ts = self.cache[key]
            if entry_ver == current_version:
                self.hits += 1
                self.cache.move_to_end(key)
                return val
            else:
                # Stale version detected! Invalidate
                del self.cache[key]
                self.invalidations += 1

        self.misses += 1
        return None

    def put(self, query: SearchQuery, current_version: int, results: List[SearchResult]):
        key = self._make_key(query)
        if key in self.cache:
            del self.cache[key]
        elif len(self.cache) >= self.capacity:
            self.cache.popitem(last=False)  # Evict least recently used

        self.cache[key] = (results, current_version, time.time())

    def invalidate_stale_versions(self, active_version: int):
        keys_to_remove = [k for k, (_, v, _) in self.cache.items() if v < active_version]
        for k in keys_to_remove:
            del self.cache[k]
            self.invalidations += 1

    def stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        hit_ratio = round(self.hits / max(1, total), 4)
        return {
            "capacity": self.capacity,
            "current_entries": len(self.cache),
            "hits": self.hits,
            "misses": self.misses,
            "hit_ratio": hit_ratio,
            "invalidations": self.invalidations
        }


# =====================================================================
# L32/T32: Hybrid Search & Reciprocal Rank Fusion (RRF)
# =====================================================================

class HybridSearchEngine:
    """
    Combines Okapi BM25 Lexical search and Dense Vector retrieval (HNSW).
    Merges rankings using Reciprocal Rank Fusion (RRF):
    RRF_score(d) = 1 / (k_rrf + rank_lex(d)) + 1 / (k_rrf + rank_vec(d))
    Applies exact filter pushdown (Price limit, In-Stock, Category prefix).
    """
    def __init__(self, products: List[Product], k_rrf: int = 60):
        self.k_rrf = k_rrf
        self.products_map = {p.id: p for p in products}
        self.products_list = list(products)

        # Lexical Index
        self.bm25 = InvertedIndexBM25(k1=1.5, b=0.75)
        self.bm25.build_index(products)

        # Vector Index
        self.hnsw = HNSWIndex(m=8, ef_construction=32, ef_search=16)
        for p in products:
            self.hnsw.add(p)

    def search(self, query: SearchQuery) -> List[SearchResult]:
        q_text = query.query_text
        target_k = query.k

        # 1. Candidate retrieval - lexical
        lexical_candidates = self.bm25.search(q_text, top_k=target_k * 4)

        # 2. Candidate retrieval - vector
        q_vec = generate_text_embedding(q_text)
        vector_candidates = self.hnsw.search(q_vec, top_k=target_k * 4)

        # 3. Filter Pushdown: pre-filter products against hard constraints
        def satisfies_filters(p: Product) -> bool:
            if query.in_stock_only and p.stock <= 0:
                return False
            if query.max_price is not None and p.price > query.max_price:
                return False
            if query.min_price is not None and p.price < query.min_price:
                return False
            if query.category_path is not None and not p.category_path.startswith(query.category_path):
                return False
            return True

        # Map: product_id -> {lexical_rank, vector_rank, lexical_score, vector_score}
        rank_records: Dict[str, Dict[str, Any]] = collections.defaultdict(dict)

        # Process lexical
        lex_rank = 1
        for p, score in lexical_candidates:
            if satisfies_filters(p):
                rank_records[p.id]["lexical_rank"] = lex_rank
                rank_records[p.id]["lexical_score"] = score
                lex_rank += 1

        # Process vector
        vec_rank = 1
        for p, score in vector_candidates:
            if satisfies_filters(p):
                rank_records[p.id]["vector_rank"] = vec_rank
                rank_records[p.id]["vector_score"] = score
                vec_rank += 1

        # If pure BM25 requested
        if query.method == "bm25":
            results = []
            for pid, rec in sorted(rank_records.items(), key=lambda x: x[1].get("lexical_score", 0.0), reverse=True):
                p = self.products_map[pid]
                results.append(SearchResult(
                    product=p,
                    score=rec.get("lexical_score", 0.0),
                    lexical_score=rec.get("lexical_score", 0.0),
                    vector_score=rec.get("vector_score", 0.0),
                    match_reasons=["BM25 lexical keyword match"]
                ))
            return results[:target_k]

        # If pure Vector requested
        if query.method == "vector":
            results = []
            for pid, rec in sorted(rank_records.items(), key=lambda x: x[1].get("vector_score", 0.0), reverse=True):
                p = self.products_map[pid]
                results.append(SearchResult(
                    product=p,
                    score=rec.get("vector_score", 0.0),
                    lexical_score=rec.get("lexical_score", 0.0),
                    vector_score=rec.get("vector_score", 0.0),
                    match_reasons=["Dense vector cosine similarity"]
                ))
            return results[:target_k]

        # Default: Hybrid RRF Fusion
        fused_scores = []
        for pid, rec in rank_records.items():
            p = self.products_map[pid]
            l_rank = rec.get("lexical_rank", None)
            v_rank = rec.get("vector_rank", None)

            # RRF formula
            rrf_score = 0.0
            reasons = []
            if l_rank is not None:
                rrf_score += 1.0 / (self.k_rrf + l_rank)
                reasons.append(f"Lexical rank #{l_rank}")
            if v_rank is not None:
                rrf_score += 1.0 / (self.k_rrf + v_rank)
                reasons.append(f"Vector rank #{v_rank}")

            fused_scores.append((p, rrf_score, rec.get("lexical_score", 0.0), rec.get("vector_score", 0.0), reasons))

        fused_scores.sort(key=lambda x: x[1], reverse=True)

        results = []
        for rank_idx, (prod, rrf, lex, vec, reasons) in enumerate(fused_scores[:target_k], start=1):
            results.append(SearchResult(
                product=prod,
                score=round(rrf, 5),
                lexical_score=round(lex, 4),
                vector_score=round(vec, 4),
                rank=rank_idx,
                match_reasons=reasons
            ))
        return results


# =====================================================================
# L33/T33 & L34/T34: Distributed Sharding & Replication Simulation
# =====================================================================

class ConsistentHashRing:
    """
    Consistent Hashing ring with virtual nodes for uniform partition distribution.
    Enables horizontal scaling of product catalogue partitions.
    """
    def __init__(self, shards: List[str], vnodes_per_shard: int = 64):
        self.vnodes_per_shard = vnodes_per_shard
        self.ring: List[Tuple[int, str]] = []  # sorted list of (hash_val, shard_id)
        for s in shards:
            self.add_shard(s)

    def _hash(self, key: str) -> int:
        h = hashlib.sha256(key.encode('utf-8')).hexdigest()
        return int(h[:16], 16)

    def add_shard(self, shard_id: str):
        for v in range(self.vnodes_per_shard):
            vkey = f"{shard_id}-vn{v}"
            h_val = self._hash(vkey)
            bisect.insort(self.ring, (h_val, shard_id))

    def remove_shard(self, shard_id: str):
        self.ring = [(h, s) for h, s in self.ring if s != shard_id]

    def get_shard(self, key: str) -> str:
        if not self.ring:
            raise RuntimeError("Ring has no active shards.")
        h_val = self._hash(key)
        # Binary search for first node >= h_val
        idx = bisect.bisect_left(self.ring, (h_val, ""))
        if idx >= len(self.ring):
            idx = 0  # Wrap around
        return self.ring[idx][1]


class ShardReplicaCluster:
    """
    Simulates a multi-shard catalogue cluster with Primary-Replica topology:
    - 3 Shards (Shard-0, Shard-1, Shard-2)
    - Each shard has 1 Primary and 2 Read Replicas
    - Consistent hashing routes product writes to Primary, and reads load-balanced across replicas
    - Tracks latency and partition distribution balance
    """
    def __init__(self, shard_names: Optional[List[str]] = None):
        if shard_names is None:
            shard_names = ["shard-0", "shard-1", "shard-2"]
        self.shard_names = shard_names
        self.hash_ring = ConsistentHashRing(shard_names, vnodes_per_shard=64)
        # shard_id -> { "primary": Dict[id, Product], "replica_1": Dict[id, Product], "replica_2": Dict[id, Product] }
        self.storage: Dict[str, Dict[str, Dict[str, Product]]] = {
            s: {"primary": {}, "replica_1": {}, "replica_2": {}}
            for s in shard_names
        }
        self.read_counter: int = 0

    def insert_product(self, product: Product) -> Dict[str, Any]:
        shard_id = self.hash_ring.get_shard(product.id)
        # Write to primary
        self.storage[shard_id]["primary"][product.id] = product
        # Replicate asynchronously / synchronously
        self.storage[shard_id]["replica_1"][product.id] = product
        self.storage[shard_id]["replica_2"][product.id] = product
        return {
            "product_id": product.id,
            "assigned_shard": shard_id,
            "replicas_updated": ["replica_1", "replica_2"]
        }

    def read_product(self, product_id: str) -> Tuple[Optional[Product], str, str]:
        """
        Routes read to a replica round-robin, simulating load-balanced read queries.
        Returns: (product, shard_id, replica_node)
        """
        shard_id = self.hash_ring.get_shard(product_id)
        replica_target = "replica_1" if (self.read_counter % 2 == 0) else "replica_2"
        self.read_counter += 1

        product = self.storage[shard_id][replica_target].get(product_id)
        return product, shard_id, replica_target

    def get_cluster_distribution(self) -> Dict[str, Any]:
        dist = {}
        for s in self.shard_names:
            count = len(self.storage[s]["primary"])
            dist[s] = count
        return {
            "shard_counts": dist,
            "total_products": sum(dist.values()),
            "std_dev_balance": round(
                (sum((c - sum(dist.values()) / len(dist)) ** 2 for c in dist.values()) / len(dist)) ** 0.5, 2
            )
        }
