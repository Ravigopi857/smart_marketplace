"""
Unit tests for Module 1 (Sessions 1-6 / Milestone M1).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products
from smart_marketplace.algorithms.module1_baseline import (
    linear_scan_baseline,
    correctness_oracle,
    ContiguousCatalogueArray,
    ScatteredCatalogueList,
    DoublingBuffer,
    FingerprintDuplicateDetector,
    profile_scan_implementations,
    evaluate_crossover_points
)

def test_linear_scan_and_oracle():
    products = get_20_hand_trace_products()
    matched, metrics = linear_scan_baseline(products, max_price=60000.0, in_stock_only=True)
    oracle_ids = correctness_oracle(products, max_price=60000.0, in_stock_only=True)

    matched_ids = [p.id for p in matched]
    assert matched_ids == oracle_ids
    assert len(matched) > 0
    # Every matched product must satisfy constraints
    for p in matched:
        assert p.price <= 60000.0
        assert p.stock > 0

    assert metrics.ram_operations > 0
    assert metrics.block_transfers >= 1
    assert metrics.work == len(products)
    assert metrics.span >= 1
    assert metrics.parallelism > 0

def test_contiguous_vs_scattered_scan():
    products = get_20_hand_trace_products()
    ca = ContiguousCatalogueArray(products)
    sl = ScatteredCatalogueList(products)

    res_ca = ca.scan_contiguous(max_price=60000.0, in_stock_only=True)
    res_bf = ca.scan_branch_free(max_price=60000.0, in_stock_only=True)
    res_sl = sl.scan_indirect(max_price=60000.0, in_stock_only=True)

    assert set(res_ca) == set(res_sl)
    assert set(res_ca) == set(res_bf)

def test_doubling_buffer_potential():
    buf = DoublingBuffer(initial_capacity=1)
    for i in range(20):
        rec = buf.append(f"item_{i}")
        assert rec["size"] == i + 1
        assert buf.capacity >= rec["size"]

    assert buf.total_copies > 0
    # Potential method ensures bank never drops negative
    assert buf.credit_bank >= 0
    assert buf.potential() >= 0

def test_fingerprint_duplicate_detector():
    products = get_20_hand_trace_products()
    # P002 and P008 are identical duplicates
    detector = FingerprintDuplicateDetector(fingerprint_bits=64)
    is_dup1, _, _ = detector.register_and_check(products[1]) # P002
    assert is_dup1 is False

    is_dup2, existing_id, _ = detector.register_and_check(products[7]) # P008 (duplicate of P002)
    assert is_dup2 is True
    assert existing_id == products[1].id

def test_crossover_analysis():
    res = evaluate_crossover_points()
    assert res["milestone"] == "M1"
    assert len(res["benchmarks"]) == 4

