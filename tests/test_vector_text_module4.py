"""
Unit tests for Module 4 (Sessions 19-24 / Milestone M4).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products, generate_text_embedding
from smart_marketplace.algorithms.module4_vector_text import (
    InvertedIndexBM25,
    SuffixArraySubstringSearch,
    cosine_similarity,
    exact_knn_search,
    HNSWIndex
)

def test_bm25_search():
    products = get_20_hand_trace_products()
    bm25 = InvertedIndexBM25(k1=1.5, b=0.75)
    bm25.build_index(products)

    res = bm25.search("lightweight programming laptop", top_k=5)
    assert len(res) > 0
    top_p, top_score = res[0]
    assert "laptop" in top_p.title.lower() or "laptop" in top_p.description.lower()
    assert top_score > 0

def test_suffix_array_substring_search():
    products = get_20_hand_trace_products()
    sa = SuffixArraySubstringSearch(products)

    matches = sa.find_occurrences("ryzen")
    assert len(matches) > 0
    # Every matched product must actually contain 'ryzen' in title or description
    prod_map = {p.id: p for p in products}
    for pid in matches:
        p = prod_map[pid]
        assert "ryzen" in p.title.lower() or "ryzen" in p.description.lower()

def test_exact_knn_and_hnsw():
    products = get_20_hand_trace_products()
    q_vec = generate_text_embedding("portable coding laptop")

    # Exact kNN
    knn_res = exact_knn_search(q_vec, products, top_k=5)
    assert len(knn_res) == 5

    # HNSW Index
    hnsw = HNSWIndex(m=8, ef_construction=32, ef_search=16)
    for p in products:
        hnsw.add(p)

    hnsw_res = hnsw.search(q_vec, top_k=5)
    assert len(hnsw_res) == 5
    # High overlap between top results
    knn_pids = set(p.id for p, _ in knn_res)
    hnsw_pids = set(p.id for p, _ in hnsw_res)
    overlap = len(knn_pids.intersection(hnsw_pids))
    assert overlap >= 3

