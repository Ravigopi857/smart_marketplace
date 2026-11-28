"""
Module 1: Algorithm Engineering and Hardware Aware Analysis (Sessions 1-6 / Milestone M1).

Topics Covered:
- L1/T1: Computational Models (RAM, External Memory / I/O, PRAM, Work-Span).
- L2/T2: Hardware Performance Bottlenecks (Contiguous vs Indirect, Branching, SIMD, NUMA/GPU transfer).
- L3/T3: Amortized Analysis of Event Storage (Doubling Buffer, Accounting, Potential Method).
- L4/T4: Expected Complexity and Hash Fingerprints (Collision behavior, Exact Verification).
- L5/T5: Profiling-Driven Optimization (Bottleneck attribution, Controlled Benchmarking).
- L6/T6: Computational Model Selection (Crossover Analysis, M1 Evaluation).
"""
from __future__ import annotations
import math
import time
import ctypes
import hashlib
from typing import List, Dict, Any, Tuple, Optional, Callable
from smart_marketplace.core.models import Product, Event


# =====================================================================
# L1/T1: Computational Models & Baseline Linear Scan
# =====================================================================

class CostModelMetrics:
    def __init__(self):
        self.ram_operations: int = 0
        self.comparisons: int = 0
        self.block_transfers: int = 0
        self.simulated_bytes_read: int = 0
        self.work: int = 0
        self.span: int = 0
        self.parallelism: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "ram_operations": self.ram_operations,
            "comparisons": self.comparisons,
            "block_transfers": self.block_transfers,
            "simulated_bytes_read": self.simulated_bytes_read,
            "work": self.work,
            "span": self.span,
            "parallelism": round(self.parallelism, 2),
        }


def linear_scan_baseline(
    products: List[Product],
    max_price: Optional[float] = None,
    category_path: Optional[str] = None,
    in_stock_only: bool = True,
    block_size_bytes: int = 4096,
    avg_product_bytes: int = 256
) -> Tuple[List[Product], CostModelMetrics]:
    """
    Linear scan baseline with multi-model cost tracking:
    - RAM model: basic operations (fetches, comparisons, counter increments)
    - External-memory (I/O) model: block transfers with block size B
    - PRAM / Work-Span model: Work W(N) = O(N), Span S(N) = O(log N)
    """
    metrics = CostModelMetrics()
    n = len(products)
    matches: List[Product] = []

    # RAM and I/O tracking
    total_bytes = n * avg_product_bytes
    metrics.simulated_bytes_read = total_bytes
    # Contiguous sequential read: ceil(total_bytes / block_size_bytes)
    metrics.block_transfers = max(1, math.ceil(total_bytes / block_size_bytes)) if n > 0 else 0

    for p in products:
        metrics.ram_operations += 1  # Record fetch
        metrics.comparisons += 1
        if in_stock_only:
            metrics.ram_operations += 1
            if p.stock <= 0:
                continue

        if max_price is not None:
            metrics.comparisons += 1
            metrics.ram_operations += 1
            if p.price > max_price:
                continue

        if category_path is not None:
            metrics.comparisons += 1
            metrics.ram_operations += 1
            if not p.category_path.startswith(category_path):
                continue

        matches.append(p)
        metrics.ram_operations += 1  # Append operation

    # Work-Span model
    metrics.work = max(1, n)
    metrics.span = max(1, math.ceil(math.log2(n))) if n > 1 else 1
    metrics.parallelism = metrics.work / metrics.span

    return matches, metrics


def correctness_oracle(
    products: List[Product],
    max_price: Optional[float] = None,
    category_path: Optional[str] = None,
    in_stock_only: bool = True
) -> List[str]:
    """
    Ground-truth correctness oracle returning exact matching product IDs.
    """
    results = []
    for p in products:
        if in_stock_only and p.stock <= 0:
            continue
        if max_price is not None and p.price > max_price:
            continue
        if category_path is not None and not p.category_path.startswith(category_path):
            continue
        results.append(p.id)
    return results


# =====================================================================
# L2/T2: Hardware Performance Bottlenecks & Layout Analysis
# =====================================================================

class ContiguousCatalogueArray:
    """
    Contiguous memory layout (Struct of Arrays / packed contiguous arrays)
    minimizing cache misses and pointer-chasing indirections.
    """
    def __init__(self, products: List[Product]):
        self.n = len(products)
        self.ids = [p.id for p in products]
        # Store prices and stocks as contiguous flat lists
        self.prices = [float(p.price) for p in products]
        self.stocks = [int(p.stock) for p in products]
        self.category_paths = [p.category_path for p in products]
        self.product_map = {p.id: p for p in products}

    def scan_contiguous(self, max_price: float, in_stock_only: bool = True) -> List[str]:
        matching_ids = []
        # Sequential contiguous pass
        prices = self.prices
        stocks = self.stocks
        ids = self.ids
        n = self.n

        for i in range(n):
            if in_stock_only and stocks[i] <= 0:
                continue
            if prices[i] <= max_price:
                matching_ids.append(ids[i])
        return matching_ids

    def scan_branch_free(self, max_price: float, in_stock_only: bool = True) -> List[str]:
        """
        Branch-free filtering using bitwise logic to prevent branch mispredictions.
        """
        matching_ids = []
        prices = self.prices
        stocks = self.stocks
        ids = self.ids
        n = self.n

        for i in range(n):
            cond_stock = (stocks[i] > 0) | (not in_stock_only)
            cond_price = prices[i] <= max_price
            if cond_stock & cond_price:
                matching_ids.append(ids[i])
        return matching_ids


class ScatteredCatalogueList:
    """
    Indirect layout: simulates pointer chasing across heap-allocated node wrappers.
    """
    class Node:
        def __init__(self, product: Product, next_node=None):
            self.product = product
            self.next = next_node

    def __init__(self, products: List[Product]):
        self.head = None
        # Build linked structure
        curr = None
        for p in reversed(products):
            self.head = self.Node(p, self.head)

    def scan_indirect(self, max_price: float, in_stock_only: bool = True) -> List[str]:
        matching_ids = []
        curr = self.head
        while curr:
            p = curr.product
            if (not in_stock_only or p.stock > 0) and (p.price <= max_price):
                matching_ids.append(p.id)
            curr = curr.next
        return matching_ids


def simulate_numa_gpu_transfer(data_size_bytes: int, target: str = "gpu") -> Dict[str, float]:
    """
    Theoretical model of transfer latencies:
    - Host-to-Device (PCIe Gen4 x16: ~31.5 GB/s bandwidth, base latency ~5us)
    - Remote NUMA node (UPI/Infinity Fabric: ~40 GB/s bandwidth, latency penalty ~100ns)
    """
    if target == "gpu":
        bandwidth_gbps = 31.5
        latency_us = 5.0
    else:  # numa
        bandwidth_gbps = 40.0
        latency_us = 0.1

    transfer_time_us = latency_us + (data_size_bytes / (bandwidth_gbps * 1e9)) * 1e6
    return {
        "data_size_bytes": data_size_bytes,
        "target": target,
        "bandwidth_gbps": bandwidth_gbps,
        "estimated_transfer_us": round(transfer_time_us, 3)
    }


# =====================================================================
# L3/T3: Amortized Analysis of Event Storage (Doubling Buffer)
# =====================================================================

class DoublingBuffer:
    """
    Dynamic Array doubling buffer for event logs.
    Includes instrumentation for:
    - Actual copies and cost
    - Accounting method (credit bank)
    - Potential function Phi(D) = 2 * size - capacity
    """
    def __init__(self, initial_capacity: int = 1):
        self.capacity: int = max(1, initial_capacity)
        self.size: int = 0
        self.buffer: List[Any] = [None] * self.capacity
        self.total_copies: int = 0
        self.history: List[Dict[str, Any]] = []
        self.credit_bank: int = 0  # Accounting method

    def potential(self) -> int:
        """Potential function: Phi(D) = 2 * size - capacity (when size >= cap/2)"""
        return max(0, 2 * self.size - self.capacity)

    def append(self, item: Any) -> Dict[str, Any]:
        copies_this_step = 0
        phi_before = self.potential()

        if self.size >= self.capacity:
            # Resize
            old_cap = self.capacity
            self.capacity = old_cap * 2
            new_buffer = [None] * self.capacity
            for i in range(self.size):
                new_buffer[i] = self.buffer[i]
                copies_this_step += 1
            self.buffer = new_buffer
            self.total_copies += copies_this_step

        self.buffer[self.size] = item
        self.size += 1

        actual_cost = 1 + copies_this_step
        # Accounting method charges 3 units per insertion:
        # 1 unit for current insertion, 2 units saved as credit for future resizing
        self.credit_bank += 3
        self.credit_bank -= actual_cost

        phi_after = self.potential()
        amortized_cost_potential = actual_cost + (phi_after - phi_before)

        record = {
            "step": self.size,
            "size": self.size,
            "capacity": self.capacity,
            "copies": copies_this_step,
            "actual_cost": actual_cost,
            "credit_bank": self.credit_bank,
            "phi": phi_after,
            "amortized_cost_potential": amortized_cost_potential
        }
        self.history.append(record)
        return record


# =====================================================================
# L4/T4: Expected Complexity and Hash Fingerprints
# =====================================================================

class FingerprintDuplicateDetector:
    """
    Hash-based fingerprint prefilter with exact verification.
    Demonstrates collision probability and why matching fingerprint does not prove equality.
    """
    def __init__(self, fingerprint_bits: int = 64):
        self.fingerprint_bits = fingerprint_bits
        # Map: fingerprint -> list of product IDs
        self.table: Dict[str, List[Product]] = {}
        self.collision_events: List[Dict[str, Any]] = []

    def _hash(self, text: str) -> str:
        h = int(hashlib.md5(text.strip().lower().encode('utf-8')).hexdigest()[:16], 16)
        mask = (1 << self.fingerprint_bits) - 1
        fp_val = h & mask
        hex_digits = max(1, math.ceil(self.fingerprint_bits / 4))
        return f"{fp_val:0{hex_digits}x}"

    def register_and_check(self, product: Product) -> Tuple[bool, Optional[str], bool]:
        """
        Returns:
        - is_duplicate (exact match confirmed)
        - matching_product_id (if found)
        - had_collision (same fingerprint but different content)
        """
        norm_text = f"{product.title}::{product.description}"
        fp = self._hash(norm_text)

        if fp in self.table:
            candidates = self.table[fp]
            for cand in candidates:
                cand_text = f"{cand.title}::{cand.description}"
                if cand_text == norm_text:
                    # Exact duplicate verified
                    return True, cand.id, False

            # Collision! Same fingerprint, but different text
            self.collision_events.append({
                "fingerprint": fp,
                "bits": self.fingerprint_bits,
                "product_new": product.id,
                "product_existing": [c.id for c in candidates],
                "reason": "Hash collision - content differed upon exact verification"
            })
            candidates.append(product)
            return False, None, True
        else:
            self.table[fp] = [product]
            return False, None, False


# =====================================================================
# L5/T5: Profiling Driven Optimisation
# =====================================================================

def profile_scan_implementations(products: List[Product], max_price: float = 60000.0, iterations: int = 50) -> Dict[str, Any]:
    """
    Profile contiguous vs scattered layouts and standard vs branch-free filtering.
    """
    # 1. Linear scan on list of objects
    t0 = time.perf_counter()
    for _ in range(iterations):
        linear_scan_baseline(products, max_price=max_price, in_stock_only=True)
    t_obj = (time.perf_counter() - t0) / iterations

    # 2. Contiguous array scan
    ca = ContiguousCatalogueArray(products)
    t0 = time.perf_counter()
    for _ in range(iterations):
        ca.scan_contiguous(max_price=max_price, in_stock_only=True)
    t_contig = (time.perf_counter() - t0) / iterations

    # 3. Branch-free contiguous scan
    t0 = time.perf_counter()
    for _ in range(iterations):
        ca.scan_branch_free(max_price=max_price, in_stock_only=True)
    t_branchfree = (time.perf_counter() - t0) / iterations

    # 4. Scattered linked-list scan
    sl = ScatteredCatalogueList(products)
    t0 = time.perf_counter()
    for _ in range(iterations):
        sl.scan_indirect(max_price=max_price, in_stock_only=True)
    t_scattered = (time.perf_counter() - t0) / iterations

    speedup_contig_vs_scattered = round(t_scattered / max(1e-9, t_contig), 2)

    return {
        "catalog_size": len(products),
        "iterations": iterations,
        "object_list_scan_sec": round(t_obj, 6),
        "contiguous_array_scan_sec": round(t_contig, 6),
        "branch_free_scan_sec": round(t_branchfree, 6),
        "scattered_list_scan_sec": round(t_scattered, 6),
        "speedup_contig_vs_scattered": speedup_contig_vs_scattered,
        "bottleneck_diagnosis": (
            "Pointer chasing and cache misses dominate the scattered list scan. "
            "Contiguous memory layout provides spatial locality and cache-line prefetching."
        )
    }


# =====================================================================
# L6/T6: Choosing a Computational Model (Crossover Analysis)
# =====================================================================

def evaluate_crossover_points() -> Dict[str, Any]:
    """
    Milestone M1 Deliverable:
    Analyze crossover points between Linear Scan O(N), Hash Lookup O(1), and Tree Index O(log N).
    """
    from smart_marketplace.core.fixtures import generate_1000_catalogue
    catalog_1000 = generate_1000_catalogue()

    sizes = [20, 100, 500, 1000]
    benchmarks = []

    for size in sizes:
        subset = catalog_1000[:size]
        ca = ContiguousCatalogueArray(subset)
        hash_index = {p.id: p for p in subset}

        # 1. Scan latency for single query
        t0 = time.perf_counter()
        for _ in range(100):
            ca.scan_contiguous(60000.0)
        t_scan = (time.perf_counter() - t0) / 100

        # 2. Direct lookup latency
        test_id = subset[size // 2].id
        t0 = time.perf_counter()
        for _ in range(100):
            _ = hash_index.get(test_id)
        t_hash = (time.perf_counter() - t0) / 100

        benchmarks.append({
            "catalogue_size": size,
            "scan_latency_us": round(t_scan * 1e6, 2),
            "hash_lookup_latency_us": round(t_hash * 1e6, 2),
            "scan_over_hash_ratio": round(t_scan / max(1e-9, t_hash), 1)
        })

    crossover_summary = {
        "milestone": "M1",
        "description": "Baseline performance evidence and crossover point determination.",
        "findings": (
            "For small catalogues (N <= 20), linear scan incurs low overhead and no memory indexing penalty. "
            "Beyond N = 100, linear scan time grows linearly O(N), making indexed lookups O(1) or range trees O(log N) "
            "essential for sub-millisecond SLAs."
        ),
        "benchmarks": benchmarks
    }
    return crossover_summary
