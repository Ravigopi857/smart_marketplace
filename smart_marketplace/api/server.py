"""
FastAPI Server exposing production REST APIs and serving the web dashboard.
"""
from __future__ import annotations
import os
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Query, Body
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from smart_marketplace.services.marketplace_service import MarketplaceService
from smart_marketplace.algorithms.module1_baseline import (
    profile_scan_implementations,
    evaluate_crossover_points,
    DoublingBuffer,
    FingerprintDuplicateDetector
)
from smart_marketplace.algorithms.module4_vector_text import evaluate_retrieval_benchmarks
from smart_marketplace.core.fixtures import generate_text_embedding

app = FastAPI(
    title="Smart Marketplace Search and Real-Time Analytics System",
    description="Algorithm Engineering for Data Systems (26CS5206E) Production Prototype",
    version="1.0.0"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global service instance
service = MarketplaceService(use_1000_catalogue=True)


# =====================================================================
# Request / Response Schemas
# =====================================================================

class SearchRequest(BaseModel):
    query_text: str = Field(default="lightweight laptop for programming")
    max_price: Optional[float] = Field(default=60000.0)
    min_price: Optional[float] = Field(default=None)
    category_path: Optional[str] = Field(default="Electronics/Computers/Laptops")
    in_stock_only: bool = Field(default=True)
    k: int = Field(default=10)
    method: str = Field(default="hybrid")  # hybrid, bm25, vector, exact_scan


class ImportBatchRequest(BaseModel):
    products: List[Dict[str, Any]]


class UpdateInventoryRequest(BaseModel):
    product_id: str
    new_stock: int
    new_price: Optional[float] = None


class ReplayEventsRequest(BaseModel):
    count: int = Field(default=100)


# =====================================================================
# Health & Overview
# =====================================================================

@app.get("/api/health")
def get_health():
    return {
        "status": "healthy",
        "service": "Smart Marketplace Search & Real-Time Analytics",
        "version": "1.0.0",
        "catalogue_size": len(service.products),
        "active_catalogue_version": service.persistent_catalog.current_version
    }


# =====================================================================
# Customer Endpoints
# =====================================================================

@app.post("/api/customer/search")
def search_products(req: SearchRequest):
    return service.customer_search(
        query_text=req.query_text,
        max_price=req.max_price,
        min_price=req.min_price,
        category_path=req.category_path,
        in_stock_only=req.in_stock_only,
        k=req.k,
        method=req.method
    )


# =====================================================================
# Manager Endpoints
# =====================================================================

@app.post("/api/manager/validate-imports")
def validate_imports(req: ImportBatchRequest):
    return service.manager_validate_imports(req.products)


@app.post("/api/manager/update-inventory")
def update_inventory(req: UpdateInventoryRequest):
    try:
        return service.manager_update_inventory(
            product_id=req.product_id,
            new_stock=req.new_stock,
            new_price=req.new_price
        )
    except KeyError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.get("/api/manager/duplicate-candidates")
def get_duplicate_candidates():
    return service.manager_find_duplicate_candidates()


# =====================================================================
# Analyst Endpoints
# =====================================================================

@app.get("/api/analyst/historical-totals")
def get_historical_totals():
    return service.analyst_historical_totals()


@app.get("/api/analyst/time-travel/{version}")
def time_travel_version(version: int):
    return service.analyst_time_travel_catalogue(version)


@app.get("/api/analyst/streaming-dashboard")
def get_streaming_dashboard():
    return service.analyst_streaming_dashboard()


@app.post("/api/analyst/replay-events")
def replay_events(req: ReplayEventsRequest):
    replayed = service.stream_replayer.replay_next(req.count)
    for ev in replayed:
        sim_lat = round(0.5 + (hash(ev.event_id) % 30) * 0.15, 2)
        service.sliding_window.add_event(ev, simulated_latency_ms=sim_lat)
        service.tumbling_window.process_event(ev)
        service.ring_buffer.push(ev)
        if ev.product_id:
            service.demand_tracker.record_activity(ev.product_id, count=1, timestamp=ev.timestamp)
    return {
        "status": "SUCCESS",
        "replayed_events_count": len(replayed),
        "total_active_in_window": len(service.sliding_window.events_deque)
    }


@app.get("/api/analyst/shard-experiment")
def run_shard_experiment():
    return service.analyst_run_shard_experiment()


# =====================================================================
# Algorithm Workbench & Benchmark Endpoints (For All Milestones M1 - M6)
# =====================================================================

@app.get("/api/workbench/module/1")
def run_module1_benchmarks():
    prof = profile_scan_implementations(service.products[:500], max_price=60000.0, iterations=20)
    crossover = evaluate_crossover_points()
    return {
        "module": "Module 1 - Baseline and Hardware Aware Analysis",
        "profiling": prof,
        "crossover_analysis": crossover
    }


@app.get("/api/workbench/module/3")
def run_module3_benchmarks():
    bf_stats = service.bloom_filter.stats()
    cms_stats = service.sliding_window.cms_product_views.stats()
    hll_est = service.sliding_window.hll_visitors.estimate()
    hll_err = round(service.sliding_window.hll_visitors.expected_error_rate() * 100, 2)
    return {
        "module": "Module 3 - Compact Summaries and Duplicate Detection",
        "bloom_filter": bf_stats,
        "count_min_sketch": cms_stats,
        "hyperloglog": {
            "estimated_unique_visitors": hll_est,
            "expected_theoretical_error_pct": hll_err
        }
    }


@app.get("/api/workbench/module/4")
def run_module4_benchmarks():
    sample_queries = [
        ("lightweight laptop for programming", generate_text_embedding("lightweight laptop for programming")),
        ("mechanical keyboard fast typing", generate_text_embedding("mechanical keyboard fast typing")),
        ("ergonomic wireless mouse", generate_text_embedding("ergonomic wireless mouse"))
    ]
    bench = evaluate_retrieval_benchmarks(service.products[:300], sample_queries)
    return {
        "module": "Module 4 - Vector Retrieval & HNSW Benchmarks",
        "benchmark": bench
    }


# =====================================================================
# Serve Frontend Dashboard
# =====================================================================

INDEX_HTML_PATH = os.path.join(os.path.dirname(__file__), "..", "web", "index.html")

@app.get("/", response_class=HTMLResponse)
def serve_index():
    if os.path.exists(INDEX_HTML_PATH):
        with open(INDEX_HTML_PATH, "r", encoding="utf-8") as f:
            return f.read()
    return "<h1>Smart Marketplace API is running. UI file not found.</h1>"

