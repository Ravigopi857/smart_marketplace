# Milestone M5 Report: Streaming Analytics & Event Processing
**Course:** Algorithm Engineering for Data Systems (26CS5206E)  
**Sessions Covered:** L25/T25 – L30/T30

## 1. Capabilities Delivered
- **Event Replayer:** Seeded deterministic replay of search, view, and purchase streams.
- **Window Aggregations:** Tumbling (60s) and Sliding (300s) time windows.
- **Circular Ring Buffer:** Fixed-capacity bounded event storage with strict O(1) push and zero GC jitter.
- **Demand Spike Detection:** Space-Saving / CMS tracking real-time heavy hitters and surge alerts.
- **Backpressure & Load Shedding:** Queue protection shedding low-priority views to preserve 100% purchase transactions.
