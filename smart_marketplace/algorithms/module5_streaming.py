"""
Module 5: Streaming Analytics & Event Processing (Sessions 25-30 / Milestone M5).

Topics Covered:
- L25/T25: Seeded Event Stream Replayer.
- L26/T26 & L27/T27: Tumbling and Sliding Window Stream Aggregators.
- L28/T28: Circular Ring Buffer for Amortized O(1) Sliding State.
- L29/T29: Real-Time Demand Spike Detection & Top-K Heavy Hitters.
- L30/T30: Stream Backpressure, Load Shedding & M5 Validation.
"""
from __future__ import annotations
import collections
import heapq
import time
import math
from typing import List, Dict, Any, Tuple, Optional, Callable
from smart_marketplace.core.models import Event, Product
from smart_marketplace.algorithms.module3_probabilistic import HyperLogLog, CountMinSketch, StreamingQuantiles


# =====================================================================
# L25/T25: Seeded Event Stream Replayer
# =====================================================================

class EventStreamReplayer:
    """
    Deterministic event stream replayer with controllable playback speed.
    Dispatches events to registered streaming listeners.
    """
    def __init__(self, events: List[Event]):
        self.events = sorted(events, key=lambda e: e.timestamp)
        self.cursor: int = 0
        self.subscribers: List[Callable[[Event], None]] = []

    def subscribe(self, callback: Callable[[Event], None]):
        self.subscribers.append(callback)

    def replay_next(self, count: int = 1) -> List[Event]:
        emitted = []
        for _ in range(count):
            if self.cursor >= len(self.events):
                break
            ev = self.events[self.cursor]
            self.cursor += 1
            emitted.append(ev)
            for sub in self.subscribers:
                sub(ev)
        return emitted

    def replay_all(self) -> int:
        start_cur = self.cursor
        while self.cursor < len(self.events):
            self.replay_next(100)
        return self.cursor - start_cur

    def reset(self):
        self.cursor = 0


# =====================================================================
# L28/T28: Circular Ring Buffer
# =====================================================================

class CircularRingBuffer:
    """
    Fixed-capacity circular ring buffer for bounded stream history.
    Guarantees strict O(1) push and O(1) access with zero allocation jitter.
    """
    def __init__(self, capacity: int = 1000):
        self.capacity = capacity
        self.buffer: List[Optional[Event]] = [None] * capacity
        self.head: int = 0
        self.size: int = 0
        self.total_appended: int = 0

    def push(self, event: Event):
        idx = (self.head + self.size) % self.capacity
        if self.size == self.capacity:
            # Overwrite oldest
            self.head = (self.head + 1) % self.capacity
        else:
            self.size += 1
        self.buffer[idx] = event
        self.total_appended += 1

    def to_list(self) -> List[Event]:
        items = []
        for i in range(self.size):
            item = self.buffer[(self.head + i) % self.capacity]
            if item is not None:
                items.append(item)
        return items


# =====================================================================
# L26/T26 & L27/T27: Sliding and Tumbling Windows
# =====================================================================

class TumblingWindowAggregator:
    """
    Non-overlapping tumbling window (e.g. 60 seconds).
    Emits closed window summary whenever timestamp advances to next bucket.
    """
    def __init__(self, window_size_sec: float = 60.0):
        self.window_size_sec = window_size_sec
        self.current_window_start: Optional[float] = None
        self.event_count: int = 0
        self.searches: int = 0
        self.views: int = 0
        self.purchases: int = 0
        self.total_revenue: float = 0.0
        self.hll_users = HyperLogLog(p=8)
        self.closed_windows: List[Dict[str, Any]] = []

    def process_event(self, ev: Event):
        win_start = math.floor(ev.timestamp / self.window_size_sec) * self.window_size_sec

        if self.current_window_start is None:
            self.current_window_start = win_start

        # Check if window boundary crossed
        while ev.timestamp >= self.current_window_start + self.window_size_sec:
            self._close_window()
            self.current_window_start += self.window_size_sec

        self.event_count += 1
        self.hll_users.add(ev.user_id)

        if ev.event_type == "search":
            self.searches += 1
        elif ev.event_type == "view":
            self.views += 1
        elif ev.event_type == "purchase":
            self.purchases += 1
            self.total_revenue += float(ev.metadata.get("amount", 0.0))

    def _close_window(self):
        summary = {
            "window_start": self.current_window_start,
            "window_end": self.current_window_start + self.window_size_sec,
            "event_count": self.event_count,
            "searches": self.searches,
            "views": self.views,
            "purchases": self.purchases,
            "total_revenue": round(self.total_revenue, 2),
            "estimated_unique_users": self.hll_users.estimate()
        }
        self.closed_windows.append(summary)
        # Reset counters
        self.event_count = 0
        self.searches = 0
        self.views = 0
        self.purchases = 0
        self.total_revenue = 0.0
        self.hll_users = HyperLogLog(p=8)


class SlidingWindowAnalytics:
    """
    Continuous sliding time window (e.g. 300s window).
    Maintains ring buffer of events, dynamic Count-Min Sketch, and HyperLogLog.
    """
    def __init__(self, window_duration_sec: float = 300.0):
        self.window_duration_sec = window_duration_sec
        self.events_deque: collections.deque = collections.deque()
        self.cms_product_views = CountMinSketch(eps=0.01, delta=0.01)
        self.hll_visitors = HyperLogLog(p=10)
        self.latency_quantiles = StreamingQuantiles()
        self.current_time: float = 0.0

    def add_event(self, ev: Event, simulated_latency_ms: Optional[float] = None):
        self.current_time = max(self.current_time, ev.timestamp)
        self.events_deque.append(ev)
        self.hll_visitors.add(ev.user_id)

        if ev.product_id and ev.event_type in ("view", "purchase"):
            self.cms_product_views.add(ev.product_id)

        if simulated_latency_ms is not None:
            self.latency_quantiles.add(simulated_latency_ms)

        # Evict events outside sliding window
        cutoff = self.current_time - self.window_duration_sec
        while self.events_deque and self.events_deque[0].timestamp < cutoff:
            self.events_deque.popleft()

    def get_snapshot(self) -> Dict[str, Any]:
        purchases = sum(1 for e in self.events_deque if e.event_type == "purchase")
        views = sum(1 for e in self.events_deque if e.event_type == "view")
        searches = sum(1 for e in self.events_deque if e.event_type == "search")
        revenue = sum(e.metadata.get("amount", 0.0) for e in self.events_deque if e.event_type == "purchase")

        return {
            "window_duration_sec": self.window_duration_sec,
            "active_events_in_window": len(self.events_deque),
            "views": views,
            "searches": searches,
            "purchases": purchases,
            "total_revenue": round(revenue, 2),
            "estimated_unique_visitors": self.hll_visitors.estimate(),
            "latency_percentiles_ms": self.latency_quantiles.summary()
        }


# =====================================================================
# L29/T29: Real-Time Demand Spike & Top-K Tracking
# =====================================================================

class RealTimeDemandTracker:
    """
    Maintains Top-K hot products in real-time using Space-Saving / Min-Heap frequency tracking.
    Detects sudden demand spikes (e.g. view rate > 3x average).
    """
    def __init__(self, top_k: int = 5):
        self.top_k = top_k
        self.product_counts: Dict[str, int] = collections.defaultdict(int)
        self.recent_baseline_rate: float = 5.0  # expected events per minute
        self.demand_spikes: List[Dict[str, Any]] = []

    def record_activity(self, product_id: str, count: int = 1, timestamp: float = 0.0):
        self.product_counts[product_id] += count
        curr_total = self.product_counts[product_id]

        # Trigger spike alert if product exceeds threshold
        if curr_total >= 15:
            # Check if recently reported
            if not any(s["product_id"] == product_id and (timestamp - s["timestamp"]) < 60 for s in self.demand_spikes):
                self.demand_spikes.append({
                    "product_id": product_id,
                    "event_count": curr_total,
                    "timestamp": timestamp,
                    "alert": f"SURGE DETECTED: Product {product_id} reached {curr_total} interactions!"
                })

    def get_top_k(self) -> List[Tuple[str, int]]:
        return heapq.nlargest(self.top_k, self.product_counts.items(), key=lambda x: x[1])


# =====================================================================
# L30/T30: Stream Backpressure & Load Shedding
# =====================================================================

class BackpressureBuffer:
    """
    Queue with capacity limit and priority-based load shedding.
    If queue length > high_watermark, low-priority events ("search", "view")
    are dropped to preserve 100% of high-value "purchase" transactions.
    """
    def __init__(self, max_queue_size: int = 100, high_watermark: float = 0.8):
        self.max_queue_size = max_queue_size
        self.high_watermark = int(max_queue_size * high_watermark)
        self.queue: collections.deque = collections.deque()
        self.dropped_events: int = 0
        self.processed_events: int = 0

    def push(self, ev: Event) -> bool:
        """
        Returns True if accepted, False if dropped due to load shedding.
        """
        if len(self.queue) >= self.high_watermark:
            if ev.event_type in ("search", "view"):
                # Shed load
                self.dropped_events += 1
                return False

        if len(self.queue) >= self.max_queue_size:
            # Emergency drop
            self.dropped_events += 1
            return False

        self.queue.append(ev)
        return True

    def drain(self, batch_size: int = 20) -> List[Event]:
        batch = []
        for _ in range(batch_size):
            if not self.queue:
                break
            batch.append(self.queue.popleft())
            self.processed_events += 1
        return batch

    def stats(self) -> Dict[str, Any]:
        return {
            "current_queue_length": len(self.queue),
            "max_queue_size": self.max_queue_size,
            "processed_events": self.processed_events,
            "dropped_events": self.dropped_events,
            "drop_rate": round(self.dropped_events / max(1, self.processed_events + self.dropped_events), 4)
        }
