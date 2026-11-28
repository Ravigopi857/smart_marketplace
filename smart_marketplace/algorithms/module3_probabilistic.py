"""
Module 3: Compact Summaries and Duplicate Detection (Sessions 13-18 / Milestone M3).

Topics Covered:
- L13/T13 & L14/T14: Bloom Filter Membership Prefilter.
- L15/T15: MinHash and LSH Near-Duplicate Listing Detection.
- L16/T16: Count-Min Sketch (CMS) for Stream Frequency Estimation.
- L17/T17: HyperLogLog (HLL) for Unique Visitor Cardinality.
- L18/T18: T-Digest / Streaming Quantile Estimator for Response-Time Percentiles.
"""
from __future__ import annotations
import math
import hashlib
import random
import bisect
from typing import List, Dict, Any, Tuple, Optional, Set
from smart_marketplace.core.models import Product


# =====================================================================
# L13/T13 & L14/T14: Bloom Filter
# =====================================================================

class BloomFilter:
    """
    Space-efficient probabilistic data structure for set membership.
    False positive probability eps, zero false negatives.
    Uses double hashing (Kirsch-Mitzenmacher technique):
    h_i(x) = (h1(x) + i * h2(x)) % m
    """
    def __init__(self, expected_elements: int = 1000, false_positive_rate: float = 0.01):
        self.n = max(1, expected_elements)
        self.p = false_positive_rate
        # Optimal m and k
        self.m = max(8, int(- (self.n * math.log(self.p)) / (math.log(2) ** 2)))
        self.k = max(1, int((self.m / self.n) * math.log(2)))
        self.bit_array = bytearray(math.ceil(self.m / 8))
        self.count = 0

    def _hashes(self, item: str) -> List[int]:
        # Generate two 64-bit independent hashes from MD5 + SHA1
        h1 = int(hashlib.md5(item.encode('utf-8')).hexdigest()[:16], 16)
        h2 = int(hashlib.sha1(item.encode('utf-8')).hexdigest()[:16], 16)
        return [(h1 + i * h2) % self.m for i in range(self.k)]

    def add(self, item: str):
        for bit_idx in self._hashes(item):
            byte_idx = bit_idx // 8
            offset = bit_idx % 8
            self.bit_array[byte_idx] |= (1 << offset)
        self.count += 1

    def contains(self, item: str) -> bool:
        for bit_idx in self._hashes(item):
            byte_idx = bit_idx // 8
            offset = bit_idx % 8
            if not (self.bit_array[byte_idx] & (1 << offset)):
                return False
        return True

    def theoretical_false_positive_rate(self) -> float:
        return (1.0 - math.exp(- self.k * self.count / self.m)) ** self.k

    def stats(self) -> Dict[str, Any]:
        set_bits = sum(bin(b).count('1') for b in self.bit_array)
        return {
            "bit_array_size_m": self.m,
            "hash_functions_k": self.k,
            "items_inserted": self.count,
            "set_bits": set_bits,
            "bit_density": round(set_bits / self.m, 4),
            "theoretical_fp_rate": round(self.theoretical_false_positive_rate(), 6)
        }


# =====================================================================
# L15/T15: MinHash & LSH Near-Duplicate Listing Detection
# =====================================================================

class MinHashLSHDetector:
    """
    MinHash with Locality Sensitive Hashing (LSH) for Jaccard similarity.
    Flags near-duplicate product titles and descriptions.
    """
    def __init__(self, num_perm: int = 64, threshold: float = 0.65, bands: int = 16):
        self.num_perm = num_perm
        self.threshold = threshold
        self.bands = bands
        self.rows_per_band = num_perm // bands
        # Generate deterministic random hash parameters
        rng = random.Random(42)
        # Large prime
        self.prime = 4294967311
        self.hash_params = [
            (rng.randint(1, self.prime - 1), rng.randint(0, self.prime - 1))
            for _ in range(num_perm)
        ]
        # LSH buckets: (band_idx, bucket_hash) -> List[product_id]
        self.lsh_buckets: Dict[Tuple[int, int], List[str]] = {}
        # product_id -> (product, shingles_set, minhash_signature)
        self.product_data: Dict[str, Tuple[Product, Set[str], List[int]]] = {}

    def _shingle(self, text: str, k: int = 3) -> Set[str]:
        cleaned = "".join(c.lower() for c in text if c.isalnum() or c.isspace()).strip()
        shingles = set()
        for i in range(len(cleaned) - k + 1):
            shingles.add(cleaned[i:i+k])
        return shingles if shingles else {cleaned}

    def _compute_minhash(self, shingles: Set[str]) -> List[int]:
        sig = [float('inf')] * self.num_perm
        shingle_hashes = [int(hashlib.md5(s.encode('utf-8')).hexdigest()[:8], 16) for s in shingles]
        for h in shingle_hashes:
            for i, (a, b) in enumerate(self.hash_params):
                val = (a * h + b) % self.prime
                if val < sig[i]:
                    sig[i] = val
        return [int(v) for v in sig]

    def add_product(self, product: Product):
        text = f"{product.title} {product.description}"
        shingles = self._shingle(text)
        sig = self._compute_minhash(shingles)
        self.product_data[product.id] = (product, shingles, sig)

        # Index in LSH bands
        for b in range(self.bands):
            start = b * self.rows_per_band
            end = start + self.rows_per_band
            band_tuple = tuple(sig[start:end])
            bucket_key = (b, hash(band_tuple))
            if bucket_key not in self.lsh_buckets:
                self.lsh_buckets[bucket_key] = []
            self.lsh_buckets[bucket_key].append(product.id)

    def find_near_duplicates(self, product: Product) -> List[Dict[str, Any]]:
        """
        Query LSH buckets for candidate matches, then perform exact Jaccard verification.
        """
        text = f"{product.title} {product.description}"
        query_shingles = self._shingle(text)
        query_sig = self._compute_minhash(query_shingles)

        candidates: Set[str] = set()
        for b in range(self.bands):
            start = b * self.rows_per_band
            end = start + self.rows_per_band
            band_tuple = tuple(query_sig[start:end])
            bucket_key = (b, hash(band_tuple))
            if bucket_key in self.lsh_buckets:
                for cand_id in self.lsh_buckets[bucket_key]:
                    if cand_id != product.id:
                        candidates.add(cand_id)

        # Exact Jaccard verification for candidates
        results = []
        for cand_id in candidates:
            cand_p, cand_shingles, cand_sig = self.product_data[cand_id]
            # Exact Jaccard
            intersection = len(query_shingles.intersection(cand_shingles))
            union = len(query_shingles.union(cand_shingles))
            jaccard = intersection / max(1, union)

            # MinHash estimated similarity
            est_sim = sum(1 for q, c in zip(query_sig, cand_sig) if q == c) / self.num_perm

            if jaccard >= self.threshold:
                results.append({
                    "candidate_product": cand_p.to_dict(),
                    "exact_jaccard_similarity": round(jaccard, 4),
                    "minhash_estimated_similarity": round(est_sim, 4),
                    "is_exact_match": (jaccard > 0.99)
                })

        results.sort(key=lambda x: x["exact_jaccard_similarity"], reverse=True)
        return results


# =====================================================================
# L16/T16: Count-Min Sketch (CMS) for Stream Frequency
# =====================================================================

class CountMinSketch:
    """
    Probabilistic frequency sketch with (eps, delta) guarantees:
    - width w = ceil(e / eps)
    - depth d = ceil(ln(1 / delta))
    Estimate f_hat satisfies: f <= f_hat <= f + eps * N with probability 1 - delta.
    """
    def __init__(self, eps: float = 0.005, delta: float = 0.01):
        self.eps = eps
        self.delta = delta
        self.w = max(10, math.ceil(math.e / eps))
        self.d = max(3, math.ceil(math.log(1.0 / delta)))
        self.table = [[0] * self.w for _ in range(self.d)]
        self.total_count = 0

        # Independent hash seeds
        rng = random.Random(1337)
        self.seeds = [rng.randint(1000, 100000) for _ in range(self.d)]

    def _hash(self, row: int, item: str) -> int:
        h = hashlib.md5(f"{self.seeds[row]}::{item}".encode('utf-8')).hexdigest()
        return int(h[:8], 16) % self.w

    def add(self, item: str, count: int = 1):
        for r in range(self.d):
            col = self._hash(r, item)
            self.table[r][col] += count
        self.total_count += count

    def estimate(self, item: str) -> int:
        min_val = float('inf')
        for r in range(self.d):
            col = self._hash(r, item)
            if self.table[r][col] < min_val:
                min_val = self.table[r][col]
        return int(min_val) if min_val != float('inf') else 0

    def stats(self) -> Dict[str, Any]:
        return {
            "depth_d": self.d,
            "width_w": self.w,
            "total_count": self.total_count,
            "memory_cells": self.d * self.w
        }


# =====================================================================
# L17/T17: HyperLogLog (HLL) for Unique Visitor Cardinality
# =====================================================================

class HyperLogLog:
    """
    HyperLogLog cardinality estimator for unique visitors.
    m = 2^p registers, standard error = 1.04 / sqrt(m).
    Uses 64-bit SHA256 and small-range linear counting correction.
    """
    def __init__(self, p: int = 10):
        self.p = p
        self.m = 1 << p
        self.registers = [0] * self.m

        # Bias correction constant alpha_m
        if self.m == 16:
            self.alpha = 0.673
        elif self.m == 32:
            self.alpha = 0.697
        elif self.m == 64:
            self.alpha = 0.709
        else:
            self.alpha = 0.7213 / (1.0 + 1.079 / self.m)

    def _rho(self, w: int, max_width: int = 64) -> int:
        """Find position of leading 1-bit."""
        if w == 0:
            return max_width - self.p + 1
        pos = 1
        while (w & 1) == 0:
            pos += 1
            w >>= 1
        return pos

    def add(self, item: str):
        h = int(hashlib.sha256(item.encode('utf-8')).hexdigest()[:16], 16)
        # Register index from top p bits
        j = h >> (64 - self.p)
        # Remaining bits for leading zero count
        w = h & ((1 << (64 - self.p)) - 1)
        r = self._rho(w)
        if r > self.registers[j]:
            self.registers[j] = r

    def estimate(self) -> int:
        # Harmonic mean
        z = sum(2.0 ** (-val) for val in self.registers)
        raw_e = self.alpha * (self.m ** 2) / z

        # Small range correction (Linear Counting)
        if raw_e <= 2.5 * self.m:
            v = self.registers.count(0)
            if v != 0:
                raw_e = self.m * math.log(self.m / v)

        return int(round(raw_e))

    def expected_error_rate(self) -> float:
        return 1.04 / math.sqrt(self.m)


# =====================================================================
# L18/T18: Streaming Quantile / Percentile Estimator (T-Digest Style)
# =====================================================================

class StreamingQuantiles:
    """
    Streaming centroid quantile sketch for latency percentiles (p50, p90, p95, p99).
    Maintains bounded sorted buffers and compressed centroids.
    """
    def __init__(self, max_buffer_size: int = 500):
        self.buffer: List[float] = []
        self.max_buffer_size = max_buffer_size
        self.centroids: List[Tuple[float, int]] = []  # (mean, weight)
        self.total_count: int = 0

    def add(self, val: float):
        self.buffer.append(float(val))
        self.total_count += 1
        if len(self.buffer) >= self.max_buffer_size:
            self._compress()

    def _compress(self):
        combined = []
        for m, w in self.centroids:
            combined.extend([m] * w)
        combined.extend(self.buffer)
        combined.sort()
        self.buffer = []

        # Cluster into centroids
        num_centroids = 100
        step = max(1, len(combined) // num_centroids)
        new_centroids = []
        for i in range(0, len(combined), step):
            chunk = combined[i:i+step]
            mean_val = sum(chunk) / len(chunk)
            new_centroids.append((mean_val, len(chunk)))
        self.centroids = new_centroids

    def percentile(self, q: float) -> float:
        """
        Query quantile q in [0.0, 1.0], e.g. 0.95 for p95.
        """
        all_samples = []
        for m, w in self.centroids:
            all_samples.extend([m] * w)
        all_samples.extend(self.buffer)

        if not all_samples:
            return 0.0

        all_samples.sort()
        n = len(all_samples)
        idx = int(round(q * (n - 1)))
        idx = max(0, min(n - 1, idx))
        return round(all_samples[idx], 3)

    def summary(self) -> Dict[str, float]:
        return {
            "p50": self.percentile(0.50),
            "p90": self.percentile(0.90),
            "p95": self.percentile(0.95),
            "p99": self.percentile(0.99),
            "count": self.total_count
        }

