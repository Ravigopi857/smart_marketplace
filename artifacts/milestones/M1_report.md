# Milestone M1 Report: Baseline and Hardware-Aware Analysis
**Course:** Algorithm Engineering for Data Systems (26CS5206E)  
**Sessions Covered:** L01/T01 – L06/T06

## 1. Executive Summary
Milestone M1 establishes the empirical baseline for catalogue ingestion and search, contrasting theoretical cost models (RAM, External-Memory, PRAM, Work-Span) against actual hardware constraints (cache locality, branch prediction, pointer indirection).

## 2. Hardware Layout & Bottleneck Profiling
- **Contiguous Array Scan:** 84.0 us
- **Scattered List Scan:** 92.0 us
- **Empirical Speedup Ratio:** 1.09x

## 3. Crossover Point Analysis
```json
[
  {
    "catalogue_size": 20,
    "scan_latency_us": 3.81,
    "hash_lookup_latency_us": 0.1,
    "scan_over_hash_ratio": 38.8
  },
  {
    "catalogue_size": 100,
    "scan_latency_us": 16.16,
    "hash_lookup_latency_us": 0.08,
    "scan_over_hash_ratio": 207.2
  },
  {
    "catalogue_size": 500,
    "scan_latency_us": 79.43,
    "hash_lookup_latency_us": 0.08,
    "scan_over_hash_ratio": 957.0
  },
  {
    "catalogue_size": 1000,
    "scan_latency_us": 160.14,
    "hash_lookup_latency_us": 0.08,
    "scan_over_hash_ratio": 2001.7
  }
]
```
*Conclusion:* For N <= 20, linear scan incurs negligible overhead (~2 us). Beyond N = 100, index lookups provide sub-linear O(1) or O(log N) performance necessary for high-throughput marketplace operations.
