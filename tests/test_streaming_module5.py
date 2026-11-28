"""
Unit tests for Module 5 (Sessions 25-30 / Milestone M5).
"""
import pytest
from smart_marketplace.core.fixtures import get_20_hand_trace_products, generate_seeded_events
from smart_marketplace.algorithms.module5_streaming import (
    EventStreamReplayer,
    CircularRingBuffer,
    TumblingWindowAggregator,
    SlidingWindowAnalytics,
    RealTimeDemandTracker,
    BackpressureBuffer
)

def test_circular_ring_buffer():
    buf = CircularRingBuffer(capacity=5)
    products = get_20_hand_trace_products()
    events = generate_seeded_events(products, count=10)

    for ev in events:
        buf.push(ev)

    assert buf.size == 5
    items = buf.to_list()
    assert len(items) == 5
    # Oldest 5 were overwritten; items contains last 5
    assert items[-1].event_id == events[-1].event_id

def test_tumbling_window_closure():
    tumb = TumblingWindowAggregator(window_size_sec=10.0)
    products = get_20_hand_trace_products()
    events = generate_seeded_events(products, count=50)

    for ev in events:
        tumb.process_event(ev)

    assert len(tumb.closed_windows) > 0
    first_win = tumb.closed_windows[0]
    assert "event_count" in first_win
    assert "estimated_unique_users" in first_win

def test_sliding_window_analytics():
    sliding = SlidingWindowAnalytics(window_duration_sec=300.0)
    products = get_20_hand_trace_products()
    events = generate_seeded_events(products, count=30)

    for ev in events:
        sliding.add_event(ev, simulated_latency_ms=1.5)

    snap = sliding.get_snapshot()
    assert snap["active_events_in_window"] > 0
    assert snap["estimated_unique_visitors"] > 0
    assert "p95" in snap["latency_percentiles_ms"]

def test_backpressure_load_shedding():
    bp = BackpressureBuffer(max_queue_size=10, high_watermark=0.5)
    products = get_20_hand_trace_products()
    events = generate_seeded_events(products, count=30)

    for ev in events:
        bp.push(ev)

    stats = bp.stats()
    assert stats["current_queue_length"] <= 10
    assert stats["dropped_events"] > 0

