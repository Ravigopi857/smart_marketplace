"""
Unit tests for Module 3 (Sessions 13-18 / Milestone M3).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products
from smart_marketplace.algorithms.module3_probabilistic import (
    BloomFilter,
    MinHashLSHDetector,
    CountMinSketch,
    HyperLogLog,
    StreamingQuantiles
)

def test_bloom_filter_membership():
    products = get_20_hand_trace_products()
    bf = BloomFilter(expected_elements=100, false_positive_rate=0.01)

    for p in products:
        bf.add(p.id)

    # Zero false negatives guarantee
    for p in products:
        assert bf.contains(p.id) is True

    # Check stats
    stats = bf.stats()
    assert stats["items_inserted"] == 20
    assert stats["bit_density"] > 0

def test_minhash_lsh_near_duplicates():
    products = get_20_hand_trace_products()
    detector = MinHashLSHDetector(num_perm=64, threshold=0.60, bands=16)
    for p in products:
        detector.add_product(p)

    # P001 and P009 are near-duplicates
    near_p1 = detector.find_near_duplicates(products[0])
    candidate_ids = [n["candidate_product"]["id"] for n in near_p1]
    assert "P009" in candidate_ids

    # P002 and P008 are identical
    near_p2 = detector.find_near_duplicates(products[1])
    p2_cands = [n["candidate_product"]["id"] for n in near_p2]
    assert "P008" in p2_cands

def test_count_min_sketch():
    cms = CountMinSketch(eps=0.01, delta=0.01)
    cms.add("product_alpha", 50)
    cms.add("product_beta", 12)

    est_a = cms.estimate("product_alpha")
    est_b = cms.estimate("product_beta")
    est_c = cms.estimate("product_gamma")

    assert est_a >= 50
    assert est_b >= 12
    assert est_c == 0

def test_hyperloglog_cardinality():
    hll = HyperLogLog(p=10)
    # Insert 400 distinct items with duplicates
    for i in range(400):
        hll.add(f"visitor_{i}")
    for i in range(200):
        hll.add(f"visitor_{i}")

    est = hll.estimate()
    # Within 10%
    assert 360 <= est <= 440

def test_streaming_quantiles():
    sq = StreamingQuantiles()
    for v in [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]:
        sq.add(v)

    p50 = sq.percentile(0.50)
    p95 = sq.percentile(0.95)
    assert 4.0 <= p50 <= 6.0
    assert p95 >= p50

