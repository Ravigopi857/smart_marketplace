"""
Unit tests for Module 6 & API Integration (Sessions 31-36 / Milestone M6).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products
from smart_marketplace.algorithms.module6_hybrid_distributed import (
    VersionAwareLRUCache,
    HybridSearchEngine,
    ConsistentHashRing,
    ShardReplicaCluster
)
from smart_marketplace.core.models import SearchQuery
from smart_marketplace.api.server import (
    get_health,
    search_products,
    update_inventory,
    get_streaming_dashboard,
    time_travel_version,
    SearchRequest,
    UpdateInventoryRequest
)

def test_version_aware_cache():
    cache = VersionAwareLRUCache(capacity=2)
    q1 = SearchQuery(query_text="laptop")

    # Miss
    assert cache.get(q1, current_version=1) is None
    cache.put(q1, current_version=1, results=[])
    # Hit
    assert cache.get(q1, current_version=1) is not None

    # Version bump -> Invalidation
    assert cache.get(q1, current_version=2) is None
    assert cache.invalidations >= 1

def test_consistent_hash_sharding():
    cluster = ShardReplicaCluster(["shard-0", "shard-1", "shard-2"])
    products = get_20_hand_trace_products()
    for p in products:
        cluster.insert_product(p)

    dist = cluster.get_cluster_distribution()
    assert dist["total_products"] == len(products)
    # All shards must receive items
    for s, cnt in dist["shard_counts"].items():
        assert cnt > 0

    # Read routing
    prod, shard, replica = cluster.read_product(products[0].id)
    assert prod is not None
    assert shard in ["shard-0", "shard-1", "shard-2"]
    assert replica in ["replica_1", "replica_2"]

def test_api_health():
    data = get_health()
    assert data["status"] == "healthy"
    assert data["catalogue_size"] > 0

def test_api_customer_search():
    req = SearchRequest(
        query_text="lightweight laptop for programming",
        max_price=60000.0,
        category_path="Electronics/Computers/Laptops",
        in_stock_only=True,
        k=5,
        method="hybrid"
    )
    data = search_products(req)
    assert data["results_count"] > 0
    # Verify all returned items satisfy price and stock
    for item in data["results"]:
        p = item["product"]
        assert p["price"] <= 60000.0
        assert p["stock"] > 0
        assert "Electronics/Computers/Laptops" in p["category_path"]

def test_api_manager_workflow():
    # 1. Update inventory
    upd_req = UpdateInventoryRequest(
        product_id="P001",
        new_stock=77,
        new_price=53500.0
    )
    data = update_inventory(upd_req)
    assert data["status"] == "SUCCESS"
    new_ver = data["new_version"]

    # 2. Time-travel query
    tt_data = time_travel_version(new_ver)
    assert tt_data["requested_version"] == new_ver

def test_api_analyst_dashboard():
    data = get_streaming_dashboard()
    assert "sliding_window_analytics" in data
    assert "top_trending_products" in data
