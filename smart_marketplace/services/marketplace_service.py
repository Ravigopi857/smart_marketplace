"""
Unified Marketplace Service orchestrating all algorithms for:
- Customers (Hybrid search, range filters, caching)
- Catalogue Managers (Validation, duplicate detection, inventory updates, versioning)
- Analysts (Historical time-travel, streaming demand, unique visitors, response percentiles, sharding)
"""
from __future__ import annotations
import time
from typing import List, Dict, Any, Optional, Tuple

from smart_marketplace.core.models import Product, Event, SearchQuery, SearchResult, VersionSnapshot
from smart_marketplace.core.fixtures import (
    get_20_hand_trace_products,
    generate_1000_catalogue,
    generate_seeded_events,
    generate_text_embedding
)
from smart_marketplace.algorithms.module1_baseline import (
    linear_scan_baseline,
    correctness_oracle,
    FingerprintDuplicateDetector,
    profile_scan_implementations,
    evaluate_crossover_points
)
from smart_marketplace.algorithms.module2_exact_history import (
    CategoryPathTrie,
    RangeIndex,
    PersistentCatalogue
)
from smart_marketplace.algorithms.module3_probabilistic import (
    BloomFilter,
    MinHashLSHDetector,
    CountMinSketch,
    HyperLogLog,
    StreamingQuantiles
)
from smart_marketplace.algorithms.module4_vector_text import (
    InvertedIndexBM25,
    HNSWIndex,
    SuffixArraySubstringSearch,
    exact_knn_search,
    evaluate_retrieval_benchmarks
)
from smart_marketplace.algorithms.module5_streaming import (
    EventStreamReplayer,
    SlidingWindowAnalytics,
    TumblingWindowAggregator,
    CircularRingBuffer,
    RealTimeDemandTracker,
    BackpressureBuffer
)
from smart_marketplace.algorithms.module6_hybrid_distributed import (
    VersionAwareLRUCache,
    HybridSearchEngine,
    ShardReplicaCluster
)


class MarketplaceService:
    def __init__(self, use_1000_catalogue: bool = True):
        # 1. Load Catalogue Fixtures
        if use_1000_catalogue:
            self.products = generate_1000_catalogue()
        else:
            self.products = get_20_hand_trace_products()

        # 2. Module 2: Exact Range, Trie & Versioned Catalogue
        self.persistent_catalog = PersistentCatalogue(self.products)
        self.category_trie = CategoryPathTrie()
        self.range_index = RangeIndex()
        for p in self.products:
            self.category_trie.insert(p.category_path, p.id)
            self.range_index.insert(p)

        # 3. Module 3: Probabilistic Structures
        self.bloom_filter = BloomFilter(expected_elements=max(1000, len(self.products)), false_positive_rate=0.01)
        self.minhash_lsh = MinHashLSHDetector(num_perm=64, threshold=0.65, bands=16)
        self.fingerprint_detector = FingerprintDuplicateDetector(fingerprint_bits=64)
        for p in self.products:
            self.bloom_filter.add(p.id)
            self.minhash_lsh.add_product(p)
            self.fingerprint_detector.register_and_check(p)

        # 4. Module 4 & 6: Search Engines & Cache
        self.suffix_search = SuffixArraySubstringSearch(self.products)
        self.hybrid_engine = HybridSearchEngine(self.products, k_rrf=60)
        self.cache = VersionAwareLRUCache(capacity=256)

        # 5. Module 5: Streaming Analytics
        self.events = generate_seeded_events(self.products, count=2000)
        self.stream_replayer = EventStreamReplayer(self.events)
        self.sliding_window = SlidingWindowAnalytics(window_duration_sec=300.0)
        self.tumbling_window = TumblingWindowAggregator(window_size_sec=60.0)
        self.ring_buffer = CircularRingBuffer(capacity=500)
        self.demand_tracker = RealTimeDemandTracker(top_k=5)
        self.backpressure = BackpressureBuffer(max_queue_size=100)

        # Replay a warmup burst of events into streaming processors
        self._warmup_streaming(count=250)

        # 6. Module 6: Shard Replica Cluster
        self.cluster = ShardReplicaCluster(["shard-0", "shard-1", "shard-2"])
        for p in self.products:
            self.cluster.insert_product(p)

    def _warmup_streaming(self, count: int = 250):
        warmup_events = self.stream_replayer.replay_next(count)
        for ev in warmup_events:
            sim_lat = round(0.5 + (hash(ev.event_id) % 30) * 0.15, 2)
            self.sliding_window.add_event(ev, simulated_latency_ms=sim_lat)
            self.tumbling_window.process_event(ev)
            self.ring_buffer.push(ev)
            if ev.product_id:
                self.demand_tracker.record_activity(ev.product_id, count=1, timestamp=ev.timestamp)

    # =================================================================
    # Customer APIs
    # =================================================================

    def customer_search(
        self,
        query_text: str = "lightweight laptop for programming",
        max_price: Optional[float] = 60000.0,
        min_price: Optional[float] = None,
        category_path: Optional[str] = "Electronics/Computers/Laptops",
        in_stock_only: bool = True,
        k: int = 10,
        method: str = "hybrid"
    ) -> Dict[str, Any]:
        """
        Executes customer search with multi-tier optimization:
        - Check Version-Aware LRU Cache
        - Filter Pushdown (Price limit INR 60000, Stock > 0, Category path)
        - Hybrid Ranking with BM25 + HNSW + Reciprocal Rank Fusion
        - Record event in streaming analytics and response-time percentiles
        """
        t0 = time.perf_counter()
        query = SearchQuery(
            query_text=query_text,
            max_price=max_price,
            min_price=min_price,
            category_path=category_path,
            in_stock_only=in_stock_only,
            k=k,
            method=method  # type: ignore
        )
        current_ver = self.persistent_catalog.current_version

        # 1. Check cache
        cached_res = self.cache.get(query, current_ver)
        cache_hit = False

        if cached_res is not None:
            results = cached_res
            cache_hit = True
        else:
            if method == "exact_scan":
                # Compare with linear scan baseline
                curr_products = self.persistent_catalog.get_catalogue_at_version(current_ver)
                matched, metrics = linear_scan_baseline(
                    curr_products,
                    max_price=max_price,
                    category_path=category_path,
                    in_stock_only=in_stock_only
                )
                results = [
                    SearchResult(product=p, score=1.0, rank=idx+1, match_reasons=["Exact scan filter match"])
                    for idx, p in enumerate(matched[:k])
                ]
            else:
                results = self.hybrid_engine.search(query)

            # Store in cache
            self.cache.put(query, current_ver, results)

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        # Record in streaming and percentile sketches
        self.sliding_window.latency_quantiles.add(elapsed_ms)
        search_evt = Event(
            event_id=f"EVT_SRCH_{int(time.time()*1000)%1000000}",
            event_type="search",
            user_id="customer_live",
            query=query_text,
            timestamp=time.time(),
            metadata={"max_price": max_price, "elapsed_ms": elapsed_ms, "cache_hit": cache_hit}
        )
        self.sliding_window.add_event(search_evt, simulated_latency_ms=elapsed_ms)
        self.ring_buffer.push(search_evt)

        return {
            "query": query_text,
            "filters": {
                "max_price": max_price,
                "min_price": min_price,
                "category_path": category_path,
                "in_stock_only": in_stock_only
            },
            "method": method,
            "catalogue_version": current_ver,
            "cache_hit": cache_hit,
            "elapsed_ms": elapsed_ms,
            "results_count": len(results),
            "results": [r.to_dict() for r in results]
        }

    # =================================================================
    # Catalogue Manager APIs
    # =================================================================

    def manager_validate_imports(self, candidate_products: List[Dict[str, Any]]) -> Dict[str, Any]:
        """
        Validate incoming batch imports:
        - Fast Bloom filter membership pre-check
        - Exact hash fingerprint duplicate checks
        - Near-duplicate detection via MinHash/LSH (Jaccard >= 0.65)
        """
        validation_results = []
        for raw in candidate_products:
            p = Product.from_dict(raw)
            # 1. Bloom check
            in_bloom = self.bloom_filter.contains(p.id)

            # 2. Fingerprint duplicate check
            is_fp_dup, existing_fp_id, had_collision = self.fingerprint_detector.register_and_check(p)

            # 3. MinHash near duplicate check
            near_dups = self.minhash_lsh.find_near_duplicates(p)

            status = "APPROVED"
            reasons = []
            if is_fp_dup:
                status = "REJECTED_EXACT_DUPLICATE"
                reasons.append(f"Identical text hash to existing product {existing_fp_id}")
            elif near_dups:
                status = "FLAGGED_FOR_REVIEW"
                top_match = near_dups[0]
                reasons.append(
                    f"Near-duplicate match with {top_match['candidate_product']['id']} "
                    f"(Jaccard={top_match['exact_jaccard_similarity']})"
                )

            validation_results.append({
                "product_id": p.id,
                "title": p.title,
                "status": status,
                "bloom_prefilter_hit": in_bloom,
                "fingerprint_exact_match": is_fp_dup,
                "near_duplicates_found": len(near_dups),
                "top_candidate": near_dups[0] if near_dups else None,
                "reasons": reasons
            })

        return {
            "total_submitted": len(candidate_products),
            "validation_results": validation_results
        }

    def manager_update_inventory(self, product_id: str, new_stock: int, new_price: Optional[float] = None) -> Dict[str, Any]:
        """
        Updates product inventory creating a new immutable version in PersistentCatalogue.
        Automatically invalidates stale cache entries.
        """
        new_version = self.persistent_catalog.update_product_inventory(
            product_id=product_id,
            new_stock=new_stock,
            new_price=new_price
        )
        updated_product = self.persistent_catalog.get_product_at_version(product_id, new_version)

        # Invalidate stale cache
        self.cache.invalidate_stale_versions(new_version)

        # Update range index
        if updated_product:
            self.range_index.update(updated_product)

        # Record inventory update event
        inv_evt = Event(
            event_id=f"EVT_INV_{new_version}",
            event_type="view",
            user_id="mgr_system",
            product_id=product_id,
            timestamp=time.time(),
            metadata={"new_version": new_version, "new_stock": new_stock, "new_price": new_price}
        )
        self.ring_buffer.push(inv_evt)

        return {
            "status": "SUCCESS",
            "product_id": product_id,
            "new_version": new_version,
            "updated_stock": updated_product.stock if updated_product else None,
            "updated_price": updated_product.price if updated_product else None,
            "cache_invalidated": True
        }

    def manager_find_duplicate_candidates(self) -> List[Dict[str, Any]]:
        """
        Scans current catalogue for near-duplicate and exact-duplicate listings.
        """
        duplicates = []
        for p in self.products[:50]:  # sample check
            near = self.minhash_lsh.find_near_duplicates(p)
            for n in near:
                if n["candidate_product"]["id"] > p.id:  # prevent symmetric duplicate pairs
                    duplicates.append({
                        "product_a": p.to_dict(),
                        "product_b": n["candidate_product"],
                        "jaccard_similarity": n["exact_jaccard_similarity"],
                        "minhash_est_similarity": n["minhash_estimated_similarity"],
                        "is_exact_match": n["is_exact_match"]
                    })
        return duplicates

    # =================================================================
    # Analyst APIs
    # =================================================================

    def analyst_historical_totals(self) -> List[Dict[str, Any]]:
        """
        Inspect historical totals and versions across catalogue lifecycle.
        """
        return self.persistent_catalog.get_version_history()

    def analyst_time_travel_catalogue(self, version: int) -> Dict[str, Any]:
        """
        Query earlier catalogue versions and inspect exact inventory state.
        """
        prods = self.persistent_catalog.get_catalogue_at_version(version)
        snap = self.persistent_catalog.snapshots.get(version)
        return {
            "requested_version": version,
            "snapshot_metadata": snap.__dict__ if snap else None,
            "product_count": len(prods),
            "sample_products": [p.to_dict() for p in prods[:10]]
        }

    def analyst_streaming_dashboard(self) -> Dict[str, Any]:
        """
        Returns active window analytics:
        - Unique visitors (HyperLogLog)
        - Response-time percentiles (T-Digest p50, p90, p95, p99)
        - Sliding window view/purchase counts & revenue
        - Recent demand spikes and top trending products
        """
        snapshot = self.sliding_window.get_snapshot()
        top_k = self.demand_tracker.get_top_k()
        spikes = self.demand_tracker.demand_spikes[-5:]

        # Lookup product titles for top_k
        top_items = []
        prod_map = {p.id: p for p in self.products}
        for pid, cnt in top_k:
            p_obj = prod_map.get(pid)
            top_items.append({
                "product_id": pid,
                "title": p_obj.title if p_obj else "Unknown",
                "price": p_obj.price if p_obj else 0.0,
                "event_count": cnt
            })

        return {
            "sliding_window_analytics": snapshot,
            "top_trending_products": top_items,
            "recent_demand_spikes": spikes,
            "recent_events_log": [e.to_dict() for e in self.ring_buffer.to_list()[-10:]],
            "hll_expected_error_pct": round(self.sliding_window.hll_visitors.expected_error_rate() * 100, 2),
            "cache_stats": self.cache.stats()
        }

    def analyst_run_shard_experiment(self) -> Dict[str, Any]:
        """
        Runs local sharding and replication experiment:
        - Tests consistent hashing distribution across 3 shards
        - Executes reads across replicas and measures distribution
        """
        dist = self.cluster.get_cluster_distribution()
        # Perform 50 sample reads
        sample_reads = []
        for p in self.products[:10]:
            prod, shard_id, replica_node = self.cluster.read_product(p.id)
            sample_reads.append({
                "product_id": p.id,
                "resolved_shard": shard_id,
                "served_by": replica_node,
                "status": "OK" if prod else "NOT_FOUND"
            })

        return {
            "cluster_topology": {
                "shards": self.cluster.shard_names,
                "vnodes_per_shard": self.cluster.hash_ring.vnodes_per_shard,
                "replicas_per_shard": 2
            },
            "partition_distribution": dist,
            "sample_replica_reads": sample_reads
        }

