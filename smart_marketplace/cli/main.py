"""
Command-Line Interface (CLI) for the Smart Marketplace System.
Provides subcommands for running searches, starting the server, running benchmarks,
and generating course artifact records.
"""
from __future__ import annotations
import sys
import argparse
import json
import uvicorn
from tabulate import tabulate

from smart_marketplace.services.marketplace_service import MarketplaceService
from smart_marketplace.algorithms.module1_baseline import profile_scan_implementations, evaluate_crossover_points
from smart_marketplace.algorithms.module4_vector_text import evaluate_retrieval_benchmarks
from smart_marketplace.core.fixtures import generate_text_embedding


def cmd_serve(args):
    print(f"Starting Smart Marketplace Production Server on http://{args.host}:{args.port}")
    uvicorn.run("smart_marketplace.api.server:app", host=args.host, port=args.port, reload=args.reload)


def cmd_search(args):
    service = MarketplaceService(use_1000_catalogue=not args.small)
    print(f"\n[Executing Search] Query: '{args.query}', Max Price: INR {args.max_price}, Method: {args.method}")
    res = service.customer_search(
        query_text=args.query,
        max_price=args.max_price,
        category_path=args.category,
        method=args.method,
        k=args.k
    )

    table_data = []
    for r in res["results"]:
        p = r["product"]
        table_data.append([
            r["rank"],
            p["id"],
            p["title"][:40],
            p["category_path"],
            f"INR {p['price']:,.2f}",
            p["stock"],
            r["score"],
            r["lexical_score"],
            r["vector_score"]
        ])

    headers = ["Rank", "ID", "Title", "Category", "Price", "Stock", "RRF Score", "BM25", "HNSW"]
    print(tabulate(table_data, headers=headers, tablefmt="github"))
    print(f"\nResponse Time: {res['elapsed_ms']} ms | Cache Hit: {res['cache_hit']} | Catalogue Version: v{res['catalogue_version']}\n")


def cmd_benchmarks(args):
    service = MarketplaceService(use_1000_catalogue=True)
    print("=================================================================")
    print(" RUNNING ALGORITHM ENGINEERING BENCHMARKS (MILESTONES M1 - M6)  ")
    print("=================================================================\n")

    # M1 Benchmark
    print("--- Milestone M1: Memory Layout & Scan Crossover ---")
    prof = profile_scan_implementations(service.products[:500], max_price=60000.0, iterations=25)
    print(f"Contiguous Array Scan : {prof['contiguous_array_scan_sec']*1e6:.1f} us")
    print(f"Scattered Pointer Scan: {prof['scattered_list_scan_sec']*1e6:.1f} us")
    print(f"Speedup Ratio         : {prof['speedup_contig_vs_scattered']}x\n")

    crossover = evaluate_crossover_points()
    co_rows = [[b["catalogue_size"], b["scan_latency_us"], b["hash_lookup_latency_us"], f"{b['scan_over_hash_ratio']}x"] for b in crossover["benchmarks"]]
    print(tabulate(co_rows, headers=["Catalogue Size (N)", "Scan Latency (us)", "Hash Lookup (us)", "Ratio"], tablefmt="github"))
    print()

    # M3 Benchmark
    print("--- Milestone M3: Compact Summaries & Error Bounds ---")
    bf_stats = service.bloom_filter.stats()
    print(f"Bloom Filter  : m={bf_stats['bit_array_size_m']} bits, k={bf_stats['hash_functions_k']} hashes, Theo FP Rate: {bf_stats['theoretical_fp_rate']*100:.3f}%")
    hll_est = service.sliding_window.hll_visitors.estimate()
    print(f"HyperLogLog   : Unique Visitors Est={hll_est}, Expected Theoretical Error={service.sliding_window.hll_visitors.expected_error_rate()*100:.2f}%\n")

    # M4 Benchmark
    print("--- Milestone M4: Vector Retrieval & HNSW Recall ---")
    sample_queries = [
        ("lightweight laptop for programming", generate_text_embedding("lightweight laptop for programming")),
        ("mechanical keyboard fast typing", generate_text_embedding("mechanical keyboard fast typing")),
    ]
    ret_bench = evaluate_retrieval_benchmarks(service.products[:300], sample_queries)
    print(f"Exact kNN Avg Latency : {ret_bench['exact_knn_avg_latency_us']} us")
    print(f"HNSW Avg Latency      : {ret_bench['hnsw_avg_latency_us']} us")
    print(f"HNSW Speedup Ratio    : {ret_bench['speedup_ratio']}x")
    print(f"Mean Recall@5         : {ret_bench['mean_recall_at_5']*100:.1f}%\n")


def cmd_generate_artifacts(args):
    from smart_marketplace.artifacts_generator.generate_all_artifacts import generate_all_course_artifacts
    output_dir = generate_all_course_artifacts()
    print(f"All 36 Course Artifact Records (L01_T01 to L36_T36) and Milestones (M1 to M6) generated in: {output_dir}")


def main():
    parser = argparse.ArgumentParser(description="Smart Marketplace System CLI")
    subparsers = parser.add_subparsers(dest="command")

    # serve
    p_serve = subparsers.add_parser("serve", help="Run FastAPI production server")
    p_serve.add_argument("--host", default="0.0.0.0", help="Host address")
    p_serve.add_argument("--port", type=int, default=8000, help="Port number")
    p_serve.add_argument("--reload", action="store_true", help="Auto reload")

    # search
    p_search = subparsers.add_parser("search", help="Perform customer search")
    p_search.add_argument("--query", default="lightweight laptop for programming", help="Search query")
    p_search.add_argument("--max-price", type=float, default=60000.0, help="Max price limit")
    p_search.add_argument("--category", default="Electronics/Computers/Laptops", help="Category filter")
    p_search.add_argument("--method", default="hybrid", choices=["hybrid", "bm25", "vector", "exact_scan"])
    p_search.add_argument("--small", action="store_true", help="Use 20 hand-trace catalogue")
    p_search.add_argument("-k", type=int, default=10, help="Number of results")

    # benchmarks
    subparsers.add_parser("benchmarks", help="Run algorithm engineering benchmarks")

    # generate-artifacts
    subparsers.add_parser("generate-artifacts", help="Generate L01_T01 to L36_T36 artifacts and M1-M6 reports")

    args = parser.parse_args()
    if args.command == "serve":
        cmd_serve(args)
    elif args.command == "search":
        cmd_search(args)
    elif args.command == "benchmarks":
        cmd_benchmarks(args)
    elif args.command == "generate-artifacts":
        cmd_generate_artifacts(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()

