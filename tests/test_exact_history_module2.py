"""
Unit tests for Module 2 (Sessions 7-12 / Milestone M2).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products
from smart_marketplace.algorithms.module2_exact_history import CategoryPathTrie, RangeIndex, PersistentCatalogue

def test_category_path_trie():
    products = get_20_hand_trace_products()
    trie = CategoryPathTrie()
    for p in products:
        trie.insert(p.category_path, p.id)

    # Subtree query
    laptops = trie.query_subtree("Electronics/Computers/Laptops")
    assert len(laptops) >= 8
    # Prefix higher level query
    all_elec = trie.query_subtree("Electronics")
    assert len(all_elec) > len(laptops)
    # Non-existent query
    empty = trie.query_subtree("NonExistent/Category")
    assert len(empty) == 0

def test_range_index_queries():
    products = get_20_hand_trace_products()
    range_idx = RangeIndex(products)

    res = range_idx.query_range(min_price=10000.0, max_price=60000.0, in_stock_only=True)
    assert len(res) > 0
    for p in res:
        assert 10000.0 <= p.price <= 60000.0
        assert p.stock > 0

    # Delete test
    p_to_del = res[0]
    range_idx.delete(p_to_del.id)
    res_after = range_idx.query_range(min_price=10000.0, max_price=60000.0, in_stock_only=True)
    assert p_to_del.id not in [p.id for p in res_after]

def test_persistent_catalogue_versioning():
    products = get_20_hand_trace_products()
    pcat = PersistentCatalogue(products)
    assert pcat.current_version == 1

    # Time travel before update
    p_v1 = pcat.get_product_at_version("P001", 1)
    orig_stock = p_v1.stock
    orig_price = p_v1.price

    # Update product
    v2 = pcat.update_product_inventory("P001", new_stock=99, new_price=53999.0)
    assert v2 == 2
    assert pcat.current_version == 2

    # Verify v1 is immutable
    p_v1_again = pcat.get_product_at_version("P001", 1)
    assert p_v1_again.stock == orig_stock
    assert p_v1_again.price == orig_price

    # Verify v2 has new values
    p_v2 = pcat.get_product_at_version("P001", 2)
    assert p_v2.stock == 99
    assert p_v2.price == 53999.0

    # Diff
    diff = pcat.diff_versions(1, 2)
    assert diff["modified_count"] == 1
    assert diff["modifications"][0]["product_id"] == "P001"

