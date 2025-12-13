#!/usr/bin/env python3
"""
Python tiktoken benchmark for comparison with C++ implementation.
Run both this and the C++ benchmark, then use compare_results.py to analyze.
"""

import time
import random
import csv
import sys
import os
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor
from typing import List, Tuple
import multiprocessing

# Try to import tiktoken
try:
    import tiktoken
except ImportError:
    print("Error: tiktoken not installed. Run: pip install tiktoken")
    sys.exit(1)


def generate_random_text(size: int, seed: int = 42) -> str:
    """Generate random text with mixed content."""
    words = [
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "hello", "world", "this", "is", "a", "test", "of", "tokenization",
        "performance", "benchmark", "comparing", "implementations",
        "artificial", "intelligence", "machine", "learning", "neural",
        "network", "deep", "transformer", "attention", "mechanism",
        "encoder", "decoder", "embedding", "vocabulary", "token",
        "Python", "C++", "Rust", "JavaScript", "programming", "language",
        "function", "class", "method", "variable", "constant", "loop",
        "conditional", "recursion", "iteration", "algorithm", "data",
        "structure", "array", "vector", "map", "set", "queue", "stack",
        "树", "木", "林", "森", "日", "月", "明", "水", "火", "土",
        "こんにちは", "世界", "東京", "大阪",
        "안녕하세요", "서울", "한국",
        "🚀", "🎉", "💻", "🔥", "✨", "🌟", "💡", "🎯",
    ]

    random.seed(seed)
    result = []
    current_len = 0

    while current_len < size:
        word = random.choice(words)
        sep_choice = random.randint(0, 10)
        if sep_choice < 6:
            sep = ' '
        elif sep_choice < 8:
            sep = '\n'
        elif sep_choice < 9:
            sep = ', '
        else:
            sep = '. '

        result.append(word)
        result.append(sep)
        current_len += len(word) + len(sep)

    return ''.join(result)[:size]


class BenchmarkResult:
    def __init__(self, name: str, text_size: int, num_tokens: int,
                 time_ms: float, tokens_per_sec: float, mb_per_sec: float,
                 num_threads: int):
        self.name = name
        self.text_size = text_size
        self.num_tokens = num_tokens
        self.time_ms = time_ms
        self.tokens_per_sec = tokens_per_sec
        self.mb_per_sec = mb_per_sec
        self.num_threads = num_threads

    def print(self):
        print(f"{self.name:<40} | size: {self.text_size:<10} | "
              f"tokens: {self.num_tokens:<8} | time: {self.time_ms:>10.2f} ms | "
              f"{self.tokens_per_sec:>12.0f} tok/s | {self.mb_per_sec:>8.2f} MB/s")


def benchmark_single(enc, text: str, iterations: int, name: str) -> BenchmarkResult:
    """Benchmark single-threaded encoding."""
    # Warmup
    _ = enc.encode_ordinary(text)

    start = time.perf_counter()
    total_tokens = 0

    for _ in range(iterations):
        tokens = enc.encode_ordinary(text)
        total_tokens += len(tokens)

    end = time.perf_counter()
    time_ms = (end - start) * 1000

    avg_tokens = total_tokens // iterations
    tokens_per_sec = (total_tokens / time_ms) * 1000
    mb_per_sec = (len(text.encode('utf-8')) * iterations / (1024 * 1024)) / (time_ms / 1000)

    return BenchmarkResult(name, len(text.encode('utf-8')), avg_tokens,
                          time_ms, tokens_per_sec, mb_per_sec, 1)


def _encode_worker(args):
    """Worker function for process pool."""
    enc_name, text = args
    enc = tiktoken.get_encoding(enc_name)
    return enc.encode_ordinary(text)


def benchmark_batch_threads(enc, texts: List[str], iterations: int,
                           num_threads: int, name: str) -> BenchmarkResult:
    """Benchmark batch encoding with thread pool."""
    total_size = sum(len(t.encode('utf-8')) for t in texts)

    # Warmup
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        list(executor.map(enc.encode_ordinary, texts))

    start = time.perf_counter()
    total_tokens = 0

    for _ in range(iterations):
        with ThreadPoolExecutor(max_workers=num_threads) as executor:
            results = list(executor.map(enc.encode_ordinary, texts))
            for tokens in results:
                total_tokens += len(tokens)

    end = time.perf_counter()
    time_ms = (end - start) * 1000

    avg_tokens = total_tokens // iterations
    tokens_per_sec = (total_tokens / time_ms) * 1000
    mb_per_sec = (total_size * iterations / (1024 * 1024)) / (time_ms / 1000)

    return BenchmarkResult(name, total_size, avg_tokens, time_ms,
                          tokens_per_sec, mb_per_sec, num_threads)


def benchmark_batch_processes(enc_name: str, texts: List[str], iterations: int,
                             num_processes: int, name: str) -> BenchmarkResult:
    """Benchmark batch encoding with process pool (bypasses GIL)."""
    total_size = sum(len(t.encode('utf-8')) for t in texts)

    # Prepare args
    args = [(enc_name, t) for t in texts]

    # Warmup
    with ProcessPoolExecutor(max_workers=num_processes) as executor:
        list(executor.map(_encode_worker, args))

    start = time.perf_counter()
    total_tokens = 0

    for _ in range(iterations):
        with ProcessPoolExecutor(max_workers=num_processes) as executor:
            results = list(executor.map(_encode_worker, args))
            for tokens in results:
                total_tokens += len(tokens)

    end = time.perf_counter()
    time_ms = (end - start) * 1000

    avg_tokens = total_tokens // iterations
    tokens_per_sec = (total_tokens / time_ms) * 1000
    mb_per_sec = (total_size * iterations / (1024 * 1024)) / (time_ms / 1000)

    return BenchmarkResult(name, total_size, avg_tokens, time_ms,
                          tokens_per_sec, mb_per_sec, num_processes)


def benchmark_encode_batch_native(enc, texts: List[str], iterations: int,
                                  num_threads: int, name: str) -> BenchmarkResult:
    """Benchmark using tiktoken's native encode_ordinary_batch."""
    total_size = sum(len(t.encode('utf-8')) for t in texts)

    # Warmup
    _ = enc.encode_ordinary_batch(texts, num_threads=num_threads)

    start = time.perf_counter()
    total_tokens = 0

    for _ in range(iterations):
        results = enc.encode_ordinary_batch(texts, num_threads=num_threads)
        for tokens in results:
            total_tokens += len(tokens)

    end = time.perf_counter()
    time_ms = (end - start) * 1000

    avg_tokens = total_tokens // iterations
    tokens_per_sec = (total_tokens / time_ms) * 1000
    mb_per_sec = (total_size * iterations / (1024 * 1024)) / (time_ms / 1000)

    return BenchmarkResult(name, total_size, avg_tokens, time_ms,
                          tokens_per_sec, mb_per_sec, num_threads)


def main():
    import argparse
    parser = argparse.ArgumentParser(description='Python tiktoken benchmark')
    parser.add_argument('--encoding', default='cl100k_base',
                       help='Encoding to use (default: cl100k_base)')
    parser.add_argument('--iters', type=int, default=10,
                       help='Iterations per test')
    parser.add_argument('--quiet', action='store_true',
                       help='Suppress detailed output')
    args = parser.parse_args()

    # Load encoding
    print(f"Loading encoding: {args.encoding}")
    enc = tiktoken.get_encoding(args.encoding)
    enc_name = args.encoding

    iterations = args.iters
    verbose = not args.quiet
    num_cpus = multiprocessing.cpu_count()

    # Generate test data
    sizes = [1024, 4096, 16384, 65536, 262144, 1048576]  # 1KB to 1MB
    test_texts = {size: generate_random_text(size) for size in sizes}

    # Generate batch test data
    random.seed(123)
    batch_texts = [generate_random_text(random.randint(100, 2000), 1000 + i)
                   for i in range(100)]

    print("\n========================================")
    print("Python tiktoken Performance Benchmark")
    print("========================================")
    print(f"Iterations per test: {iterations}")
    print(f"CPU cores: {num_cpus}")
    print(f"Encoding: {enc_name}")
    print("========================================\n")

    results = []

    # 1. Single-threaded encoding
    print("=== Single-threaded Encoding ===")
    for size in sizes:
        r = benchmark_single(enc, test_texts[size], iterations,
                            f"py_single_{size//1024}KB")
        results.append(r)
        if verbose:
            r.print()
    print()

    # 2. Native batch encoding (uses Rust multithreading under the hood)
    print("=== Native Batch Encoding (tiktoken's encode_ordinary_batch) ===")
    for threads in [1, 2, 4, 8, num_cpus]:
        if threads > num_cpus:
            continue
        r = benchmark_encode_batch_native(enc, batch_texts, iterations, threads,
                                         f"py_native_batch_{threads}threads")
        results.append(r)
        if verbose:
            r.print()
    print()

    # 3. Thread pool (limited by GIL)
    print("=== Thread Pool Encoding (100 texts) ===")
    for threads in [1, 2, 4]:
        r = benchmark_batch_threads(enc, batch_texts, iterations, threads,
                                   f"py_threadpool_{threads}threads")
        results.append(r)
        if verbose:
            r.print()
    print()

    # 4. Process pool (bypasses GIL)
    print("=== Process Pool Encoding (100 texts) ===")
    for procs in [2, 4, num_cpus]:
        if procs > num_cpus:
            continue
        r = benchmark_batch_processes(enc_name, batch_texts, max(1, iterations//2), procs,
                                     f"py_processpool_{procs}procs")
        results.append(r)
        if verbose:
            r.print()
    print()

    # Summary
    print("========================================")
    print("Summary")
    print("========================================")

    max_tokens_per_sec = 0
    max_mb_per_sec = 0
    best_tok_test = ""
    best_mb_test = ""

    for r in results:
        if r.tokens_per_sec > max_tokens_per_sec:
            max_tokens_per_sec = r.tokens_per_sec
            best_tok_test = r.name
        if r.mb_per_sec > max_mb_per_sec:
            max_mb_per_sec = r.mb_per_sec
            best_mb_test = r.name

    print(f"Peak throughput: {max_tokens_per_sec:.0f} tokens/sec ({best_tok_test})")
    print(f"Peak bandwidth:  {max_mb_per_sec:.2f} MB/sec ({best_mb_test})")

    # Save to CSV
    csv_path = "python_benchmark_results.csv"
    with open(csv_path, 'w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['benchmark', 'text_size', 'num_tokens', 'time_ms',
                        'tokens_per_sec', 'mb_per_sec', 'num_threads'])
        for r in results:
            writer.writerow([r.name, r.text_size, r.num_tokens, r.time_ms,
                           r.tokens_per_sec, r.mb_per_sec, r.num_threads])

    print(f"\nResults saved to {csv_path}")


if __name__ == '__main__':
    main()
