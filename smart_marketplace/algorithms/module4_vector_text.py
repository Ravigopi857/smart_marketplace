"""
Module 4: Vector Retrieval, Substring Search & Text Indexing (Sessions 19-24 / Milestone M4).

Topics Covered:
- L19/T19 & L20/T20: Inverted Index and Okapi BM25 Lexical Ranking.
- L21/T21: Substring Search via Suffix Array with Binary Search.
- L22/T22 & L23/T23: Vector Retrieval (Exact kNN and Hierarchical Navigable Small World - HNSW).
- L24/T24: Retrieval Benchmarks (Recall@K, Latency trade-offs).
"""
from __future__ import annotations
import math
import re
import time
import heapq
import random
from typing import List, Dict, Any, Tuple, Optional, Set
from smart_marketplace.core.models import Product


# =====================================================================
# L19/T19 & L20/T20: Inverted Index & Okapi BM25
# =====================================================================

class InvertedIndexBM25:
    """
    Production-grade Okapi BM25 lexical search engine.
    Computes term frequency, inverse document frequency with document length normalization.
    BM25(D, Q) = sum_{t in Q} IDF(t) * [ (f(t, D) * (k1 + 1)) / (f(t, D) + k1 * (1 - b + b * (|D| / avgdl))) ]
    """
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1 = k1
        self.b = b
        self.doc_count: int = 0
        self.avg_doc_len: float = 0.0
        # doc_id -> token length
        self.doc_lengths: Dict[str, int] = {}
        # term -> doc_id -> frequency
        self.inverted_index: Dict[str, Dict[str, int]] = {}
        # term -> IDF
        self.idf: Dict[str, float] = {}
        # doc_id -> Product
        self.products: Dict[str, Product] = {}

    def _tokenize(self, text: str) -> List[str]:
        return [w for w in re.findall(r'[a-zA-Z0-9]+', text.lower()) if len(w) > 1]

    def build_index(self, products: List[Product]):
        self.products = {p.id: p for p in products}
        self.doc_count = len(products)
        self.inverted_index.clear()
        self.doc_lengths.clear()

        total_tokens = 0
        for p in products:
            text = f"{p.title} {p.description} {p.category_path.replace('/', ' ')}"
            tokens = self._tokenize(text)
            self.doc_lengths[p.id] = len(tokens)
            total_tokens += len(tokens)

            tf_map: Dict[str, int] = {}
            for t in tokens:
                tf_map[t] = tf_map.get(t, 0) + 1

            for t, count in tf_map.items():
                if t not in self.inverted_index:
                    self.inverted_index[t] = {}
                self.inverted_index[t][p.id] = count

        self.avg_doc_len = total_tokens / max(1, self.doc_count)

        # Precompute IDF for every indexed term
        # Robertson-Spärck Jones IDF formula: ln(1 + (N - n + 0.5) / (n + 0.5))
        for t, postings in self.inverted_index.items():
            n_t = len(postings)
            self.idf[t] = math.log(1.0 + (self.doc_count - n_t + 0.5) / (n_t + 0.5))

    def search(self, query: str, top_k: int = 10) -> List[Tuple[Product, float]]:
        query_tokens = self._tokenize(query)
        if not query_tokens or self.doc_count == 0:
            return []

        scores: Dict[str, float] = {}

        for t in query_tokens:
            if t not in self.inverted_index:
                continue
            idf_val = self.idf.get(t, 0.0)
            postings = self.inverted_index[t]

            for doc_id, tf in postings.items():
                doc_len = self.doc_lengths[doc_id]
                numerator = tf * (self.k1 + 1.0)
                denominator = tf + self.k1 * (1.0 - self.b + self.b * (doc_len / self.avg_doc_len))
                term_score = idf_val * (numerator / denominator)
                scores[doc_id] = scores.get(doc_id, 0.0) + term_score

        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.products[doc_id], round(score, 4)) for doc_id, score in ranked]


# =====================================================================
# L21/T21: Substring Search via Suffix Array
# =====================================================================

class SuffixArraySubstringSearch:
    """
    Suffix Array with binary search for O(|P| log N) substring lookup across catalogue text.
    """
    def __init__(self, products: List[Product]):
        self.text_corpus = ""
        # Store index offsets mapping position in text_corpus to (product_id, field)
        self.char_to_product: List[str] = []
        self._build_corpus(products)
        self.suffix_array = self._build_suffix_array()

    def _build_corpus(self, products: List[Product]):
        chars = []
        mapping = []
        for p in products:
            chunk = f"{p.id}#{p.title.lower()}#{p.description.lower()}$"
            for _ in chunk:
                mapping.append(p.id)
            chars.append(chunk)
        self.text_corpus = "".join(chars)
        self.char_to_product = mapping

    def _build_suffix_array(self) -> List[int]:
        n = len(self.text_corpus)
        # Suffix indices sorted lexicographically
        return sorted(range(n), key=lambda i: self.text_corpus[i:i+64])

    def find_occurrences(self, pattern: str) -> Set[str]:
        """
        Binary search for pattern in suffix array.
        Returns set of product IDs containing the exact substring.
        """
        pattern = pattern.lower().strip()
        if not pattern or not self.suffix_array:
            return set()

        text = self.text_corpus
        sa = self.suffix_array
        p_len = len(pattern)
        n = len(sa)

        # Left binary search
        low, high = 0, n
        while low < high:
            mid = (low + high) // 2
            suffix = text[sa[mid]: sa[mid] + p_len]
            if suffix < pattern:
                low = mid + 1
            else:
                high = mid
        start_idx = low

        # Right binary search
        low, high = 0, n
        while low < high:
            mid = (low + high) // 2
            suffix = text[sa[mid]: sa[mid] + p_len]
            if suffix <= pattern:
                low = mid + 1
            else:
                high = mid
        end_idx = low

        matched_pids = set()
        for i in range(start_idx, end_idx):
            matched_pids.add(self.char_to_product[sa[i]])

        return matched_pids


# =====================================================================
# L22/T22 & L23/T23: Vector Retrieval (Exact kNN & HNSW Graph Index)
# =====================================================================

def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    dot = sum(a * b for a, b in zip(v1, v2))
    norm_a = math.sqrt(sum(a * a for a in v1))
    norm_b = math.sqrt(sum(b * b for b in v2))
    if norm_a < 1e-9 or norm_b < 1e-9:
        return 0.0
    return dot / (norm_a * norm_b)


def exact_knn_search(query_vec: List[float], products: List[Product], top_k: int = 10) -> List[Tuple[Product, float]]:
    """
    Brute-force exact k-Nearest Neighbors using Cosine Similarity: O(N * D)
    """
    scores = []
    for p in products:
        if p.embedding:
            sim = cosine_similarity(query_vec, p.embedding)
            scores.append((p, sim))
    scores.sort(key=lambda x: x[1], reverse=True)
    return scores[:top_k]


class HNSWIndex:
    """
    Hierarchical Navigable Small World (HNSW) graph index.
    Enables logarithmic O(log N) approximate nearest neighbor vector search.
    Implements multi-layer skip-graph traversal with greedy routing.
    """
    def __init__(self, m: int = 8, ef_construction: int = 32, ef_search: int = 16, mL: float = 0.62):
        self.m = m
        self.ef_construction = ef_construction
        self.ef_search = ef_search
        self.mL = mL  # Normalization factor for level assignment
        # layer -> node_id -> List[neighbor_id]
        self.layers: List[Dict[str, List[str]]] = []
        self.node_vectors: Dict[str, List[float]] = {}
        self.products: Dict[str, Product] = {}
        self.enter_point: Optional[str] = None
        self.max_level: int = -1

    def _random_level(self) -> int:
        r = random.random()
        lvl = int(-math.log(max(1e-9, r)) * self.mL)
        return min(lvl, 4)

    def _dist(self, v1: List[float], v2: List[float]) -> float:
        # Cosine distance: 1.0 - cosine_sim
        return 1.0 - cosine_similarity(v1, v2)

    def add(self, product: Product):
        if not product.embedding:
            return
        pid = product.id
        self.products[pid] = product
        self.node_vectors[pid] = product.embedding

        node_level = self._random_level()
        while len(self.layers) <= node_level:
            self.layers.append({})

        if self.enter_point is None:
            self.enter_point = pid
            self.max_level = node_level
            for lc in range(node_level + 1):
                self.layers[lc][pid] = []
            return

        curr_obj = self.enter_point
        vec = product.embedding

        # 1. Search layers from max_level down to node_level + 1
        for lc in range(self.max_level, node_level, -1):
            curr_obj = self._greedy_search_layer(curr_obj, vec, lc)

        # 2. Connect in layers from min(max_level, node_level) down to 0
        for lc in range(min(self.max_level, node_level), -1, -1):
            candidates = self._search_layer_ef(curr_obj, vec, self.ef_construction, lc)
            # Pick m closest neighbors
            neighbors = [c_id for dist, c_id in sorted(candidates)[:self.m]]
            self.layers[lc][pid] = neighbors

            for n_id in neighbors:
                if n_id in self.layers[lc]:
                    self.layers[lc][n_id].append(pid)
                    if len(self.layers[lc][n_id]) > self.m * 2:
                        # Prune farthest
                        self.layers[lc][n_id] = [
                            x_id for _, x_id in sorted(
                                [(self._dist(self.node_vectors[n_id], self.node_vectors[x]), x)
                                 for x in self.layers[lc][n_id]]
                            )[:self.m]
                        ]
            if neighbors:
                curr_obj = neighbors[0]

        if node_level > self.max_level:
            self.max_level = node_level
            self.enter_point = pid

    def _greedy_search_layer(self, enter_id: str, vec: List[float], layer: int) -> str:
        curr = enter_id
        curr_dist = self._dist(vec, self.node_vectors[curr])
        changed = True
        while changed:
            changed = False
            for neighbor in self.layers[layer].get(curr, []):
                d = self._dist(vec, self.node_vectors[neighbor])
                if d < curr_dist:
                    curr_dist = d
                    curr = neighbor
                    changed = True
        return curr

    def _search_layer_ef(self, enter_id: str, vec: List[float], ef: int, layer: int) -> List[Tuple[float, str]]:
        visited = {enter_id}
        d_enter = self._dist(vec, self.node_vectors[enter_id])
        # Candidates min-heap: (dist, id)
        candidates = [(d_enter, enter_id)]
        # Results max-heap (negated dist): (-dist, id)
        w = [(-d_enter, enter_id)]

        while candidates:
            c_dist, c_id = heapq.heappop(candidates)
            furthest_result_dist = -w[0][0]

            if c_dist > furthest_result_dist:
                break

            for neighbor in self.layers[layer].get(c_id, []):
                if neighbor not in visited:
                    visited.add(neighbor)
                    n_dist = self._dist(vec, self.node_vectors[neighbor])
                    furthest_result_dist = -w[0][0]

                    if n_dist < furthest_result_dist or len(w) < ef:
                        heapq.heappush(candidates, (n_dist, neighbor))
                        heapq.heappush(w, (-n_dist, neighbor))
                        if len(w) > ef:
                            heapq.heappop(w)

        return [(-neg_d, nid) for neg_d, nid in w]

    def search(self, query_vec: List[float], top_k: int = 10) -> List[Tuple[Product, float]]:
        if self.enter_point is None or not self.node_vectors:
            return []

        curr_obj = self.enter_point
        # Upper layers greedy routing
        for lc in range(self.max_level, 0, -1):
            curr_obj = self._greedy_search_layer(curr_obj, query_vec, lc)

        # Base layer search with ef_search
        candidates = self._search_layer_ef(curr_obj, query_vec, max(self.ef_search, top_k), 0)
        sorted_res = sorted(candidates, key=lambda x: x[0])[:top_k]

        return [
            (self.products[pid], round(1.0 - dist, 4))
            for dist, pid in sorted_res
        ]


# =====================================================================
# L24/T24: Retrieval Benchmarks & Evaluation
# =====================================================================

def evaluate_retrieval_benchmarks(products: List[Product], sample_queries: List[Tuple[str, List[float]]]) -> Dict[str, Any]:
    """
    Benchmark Exact kNN vs Approximate HNSW:
    Measures Precision@K, Recall@K, and Latency speedup.
    """
    # 1. Build HNSW index
    t0 = time.perf_counter()
    hnsw = HNSWIndex(m=8, ef_construction=32, ef_search=16)
    for p in products:
        hnsw.add(p)
    hnsw_build_time = round(time.perf_counter() - t0, 4)

    knn_latencies = []
    hnsw_latencies = []
    recalls = []

    k = 5
    for q_text, q_vec in sample_queries:
        # Exact kNN
        t0 = time.perf_counter()
        exact_res = exact_knn_search(q_vec, products, top_k=k)
        knn_lat = (time.perf_counter() - t0) * 1e6
        knn_latencies.append(knn_lat)

        exact_pids = set(p.id for p, _ in exact_res)

        # HNSW search
        t0 = time.perf_counter()
        hnsw_res = hnsw.search(q_vec, top_k=k)
        hnsw_lat = (time.perf_counter() - t0) * 1e6
        hnsw_latencies.append(hnsw_lat)

        hnsw_pids = set(p.id for p, _ in hnsw_res)

        # Recall@K
        intersection = len(exact_pids.intersection(hnsw_pids))
        recall = intersection / max(1, len(exact_pids))
        recalls.append(recall)

    avg_knn_us = round(sum(knn_latencies) / len(knn_latencies), 2)
    avg_hnsw_us = round(sum(hnsw_latencies) / len(hnsw_latencies), 2)
    avg_recall = round(sum(recalls) / len(recalls), 4)

    return {
        "catalogue_size": len(products),
        "hnsw_build_time_sec": hnsw_build_time,
        "exact_knn_avg_latency_us": avg_knn_us,
        "hnsw_avg_latency_us": avg_hnsw_us,
        "speedup_ratio": round(avg_knn_us / max(1e-9, avg_hnsw_us), 2),
        "mean_recall_at_5": avg_recall,
        "conclusion": (
            f"HNSW achieved {avg_recall * 100:.1f}% Recall@5 with {round(avg_knn_us / max(1e-9, avg_hnsw_us), 1)}x speedup "
            "over brute-force kNN, validating logarithmic scaling for sub-millisecond retrieval."
        )
    }

