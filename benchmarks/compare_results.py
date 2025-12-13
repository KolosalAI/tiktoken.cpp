#!/usr/bin/env python3
"""
Compare C++ and Python tiktoken benchmark results.
Run after both benchmarks have completed.
"""

import csv
import os
import sys
from typing import Dict, List, Tuple


def load_csv(path: str) -> List[Dict]:
    """Load benchmark results from CSV."""
    if not os.path.exists(path):
        return []

    results = []
    with open(path, 'r') as f:
        reader = csv.DictReader(f)
        for row in reader:
            results.append({
                'benchmark': row['benchmark'],
                'text_size': int(row['text_size']),
                'num_tokens': int(row['num_tokens']),
                'time_ms': float(row['time_ms']),
                'tokens_per_sec': float(row['tokens_per_sec']),
                'mb_per_sec': float(row['mb_per_sec']),
                'num_threads': int(row['num_threads'])
            })
    return results


def find_comparable_benchmarks(cpp_results: List[Dict], py_results: List[Dict]) -> List[Tuple[Dict, Dict, str]]:
    """Find benchmarks that can be compared between C++ and Python."""
    comparisons = []

    # Map Python benchmarks by category
    py_by_size = {}
    py_batch = {}

    for r in py_results:
        name = r['benchmark']
        if 'single_' in name:
            size = r['text_size']
            py_by_size[size] = r
        elif 'native_batch_' in name:
            threads = r['num_threads']
            py_batch[threads] = r

    # Match C++ benchmarks
    for r in cpp_results:
        name = r['benchmark']
        if name.startswith('single_'):
            size = r['text_size']
            if size in py_by_size:
                comparisons.append((r, py_by_size[size], f"Single-threaded {size//1024}KB"))
        elif name.startswith('batch_'):
            threads = r['num_threads']
            if threads in py_batch:
                comparisons.append((r, py_batch[threads], f"Batch {threads} threads"))

    return comparisons


def print_comparison_table(comparisons: List[Tuple[Dict, Dict, str]]):
    """Print a formatted comparison table."""
    print("\n" + "=" * 100)
    print("C++ vs Python Comparison")
    print("=" * 100)
    print(f"{'Benchmark':<30} | {'C++ tok/s':>12} | {'Python tok/s':>12} | {'Speedup':>10} | {'C++ MB/s':>10} | {'Py MB/s':>10}")
    print("-" * 100)

    total_cpp_throughput = 0
    total_py_throughput = 0

    for cpp, py, label in comparisons:
        cpp_tps = cpp['tokens_per_sec']
        py_tps = py['tokens_per_sec']
        speedup = cpp_tps / py_tps if py_tps > 0 else float('inf')

        cpp_mbps = cpp['mb_per_sec']
        py_mbps = py['mb_per_sec']

        total_cpp_throughput += cpp_tps
        total_py_throughput += py_tps

        speedup_str = f"{speedup:.2f}x"
        if speedup >= 1.0:
            speedup_str = f"\033[92m{speedup_str}\033[0m"  # Green
        else:
            speedup_str = f"\033[91m{speedup_str}\033[0m"  # Red

        print(f"{label:<30} | {cpp_tps:>12,.0f} | {py_tps:>12,.0f} | {speedup_str:>18} | {cpp_mbps:>10.2f} | {py_mbps:>10.2f}")

    print("-" * 100)

    if total_py_throughput > 0:
        avg_speedup = total_cpp_throughput / total_py_throughput
        print(f"{'Average':<30} | {total_cpp_throughput/len(comparisons):>12,.0f} | {total_py_throughput/len(comparisons):>12,.0f} | {avg_speedup:>10.2f}x |")


def print_summary(cpp_results: List[Dict], py_results: List[Dict]):
    """Print summary statistics."""
    print("\n" + "=" * 60)
    print("Summary Statistics")
    print("=" * 60)

    if cpp_results:
        cpp_max_tps = max(r['tokens_per_sec'] for r in cpp_results)
        cpp_max_mbps = max(r['mb_per_sec'] for r in cpp_results)
        cpp_best_tps = next(r['benchmark'] for r in cpp_results if r['tokens_per_sec'] == cpp_max_tps)
        cpp_best_mbps = next(r['benchmark'] for r in cpp_results if r['mb_per_sec'] == cpp_max_mbps)

        print(f"\nC++ Peak Performance:")
        print(f"  Throughput: {cpp_max_tps:,.0f} tokens/sec ({cpp_best_tps})")
        print(f"  Bandwidth:  {cpp_max_mbps:.2f} MB/sec ({cpp_best_mbps})")

    if py_results:
        py_max_tps = max(r['tokens_per_sec'] for r in py_results)
        py_max_mbps = max(r['mb_per_sec'] for r in py_results)
        py_best_tps = next(r['benchmark'] for r in py_results if r['tokens_per_sec'] == py_max_tps)
        py_best_mbps = next(r['benchmark'] for r in py_results if r['mb_per_sec'] == py_max_mbps)

        print(f"\nPython Peak Performance:")
        print(f"  Throughput: {py_max_tps:,.0f} tokens/sec ({py_best_tps})")
        print(f"  Bandwidth:  {py_max_mbps:.2f} MB/sec ({py_best_mbps})")

    if cpp_results and py_results:
        overall_speedup = cpp_max_tps / py_max_tps
        print(f"\nOverall Peak Speedup: {overall_speedup:.2f}x")


def main():
    cpp_csv = "cpp_benchmark_results.csv"
    py_csv = "python_benchmark_results.csv"

    # Check for files in current directory or benchmarks directory
    for base_dir in ['.', 'benchmarks', '..']:
        cpp_path = os.path.join(base_dir, cpp_csv)
        py_path = os.path.join(base_dir, py_csv)

        if os.path.exists(cpp_path):
            cpp_csv = cpp_path
        if os.path.exists(py_path):
            py_csv = py_path

    cpp_results = load_csv(cpp_csv)
    py_results = load_csv(py_csv)

    if not cpp_results and not py_results:
        print("No benchmark results found!")
        print("Run the benchmarks first:")
        print("  1. ./build/build/Release/compare_benchmark --bpe <path-to-.tiktoken>")
        print("  2. python3 benchmarks/python_benchmark.py")
        sys.exit(1)

    print("\n" + "=" * 60)
    print("tiktoken.cpp vs Python tiktoken Benchmark Comparison")
    print("=" * 60)

    if cpp_results:
        print(f"\nC++ results loaded: {len(cpp_results)} benchmarks from {cpp_csv}")
    else:
        print("\nWarning: No C++ results found")

    if py_results:
        print(f"Python results loaded: {len(py_results)} benchmarks from {py_csv}")
    else:
        print("Warning: No Python results found")

    # Find and display comparable benchmarks
    if cpp_results and py_results:
        comparisons = find_comparable_benchmarks(cpp_results, py_results)
        if comparisons:
            print_comparison_table(comparisons)

    # Print detailed results
    if cpp_results:
        print("\n" + "=" * 60)
        print("Detailed C++ Results")
        print("=" * 60)
        print(f"{'Benchmark':<40} | {'Tokens/sec':>12} | {'MB/sec':>10} | {'Time (ms)':>12}")
        print("-" * 80)
        for r in cpp_results:
            print(f"{r['benchmark']:<40} | {r['tokens_per_sec']:>12,.0f} | {r['mb_per_sec']:>10.2f} | {r['time_ms']:>12.2f}")

    if py_results:
        print("\n" + "=" * 60)
        print("Detailed Python Results")
        print("=" * 60)
        print(f"{'Benchmark':<40} | {'Tokens/sec':>12} | {'MB/sec':>10} | {'Time (ms)':>12}")
        print("-" * 80)
        for r in py_results:
            print(f"{r['benchmark']:<40} | {r['tokens_per_sec']:>12,.0f} | {r['mb_per_sec']:>10.2f} | {r['time_ms']:>12.2f}")

    print_summary(cpp_results, py_results)


if __name__ == '__main__':
    main()
