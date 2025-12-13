#!/usr/bin/env python3
"""
Quick benchmark comparing Python tiktoken vs C++ implementation.
Runs both and displays comparison.
"""

import subprocess
import time
import os
import sys

# Check for tiktoken
try:
    import tiktoken
except ImportError:
    print("Installing tiktoken...")
    subprocess.run([sys.executable, "-m", "pip", "install", "tiktoken", "-q"])
    import tiktoken

def generate_text(size, seed=42):
    """Generate random text."""
    import random
    random.seed(seed)
    words = ["the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
             "hello", "world", "artificial", "intelligence", "machine", "learning",
             "transformer", "attention", "neural", "network", "deep", "encoder"]
    result = []
    while len(' '.join(result)) < size:
        result.append(random.choice(words))
    return ' '.join(result)[:size]

def benchmark_python(enc, text, iterations):
    """Benchmark Python tiktoken."""
    # Warmup
    _ = enc.encode_ordinary(text)

    start = time.perf_counter()
    total_tokens = 0
    for _ in range(iterations):
        tokens = enc.encode_ordinary(text)
        total_tokens += len(tokens)
    elapsed = time.perf_counter() - start

    return total_tokens // iterations, elapsed * 1000, total_tokens / elapsed

def main():
    print("=" * 70)
    print("Quick C++ vs Python tiktoken Benchmark")
    print("=" * 70)

    # Download tiktoken file if needed
    tiktoken_path = "/tmp/cl100k_base.tiktoken"
    if not os.path.exists(tiktoken_path):
        print("Downloading cl100k_base.tiktoken...")
        import urllib.request
        urllib.request.urlretrieve(
            "https://openaipublic.blob.core.windows.net/encodings/cl100k_base.tiktoken",
            tiktoken_path
        )

    # Python encoding
    print("\nLoading Python tiktoken (cl100k_base)...")
    enc = tiktoken.get_encoding("cl100k_base")

    # Test sizes (smaller for quick results)
    sizes = [1024, 4096, 16384]
    iterations = 10

    print(f"\nIterations per test: {iterations}")
    print("-" * 70)

    # Generate test texts
    texts = {size: generate_text(size) for size in sizes}

    # Python benchmarks
    print("\n[Python tiktoken]")
    print(f"{'Size':<10} {'Tokens':<10} {'Time (ms)':<12} {'Tokens/sec':<15}")
    print("-" * 50)

    py_results = {}
    for size in sizes:
        tokens, time_ms, tps = benchmark_python(enc, texts[size], iterations)
        py_results[size] = (tokens, time_ms, tps)
        print(f"{size:<10} {tokens:<10} {time_ms:<12.2f} {tps:<15,.0f}")

    # C++ benchmark
    cpp_binary = "./build/build/Release/cpp_basic"
    if os.path.exists(cpp_binary):
        print("\n[C++ tiktoken]")
        print(f"{'Size':<10} {'Tokens':<10} {'Time (ms)':<12} {'Tokens/sec':<15}")
        print("-" * 50)

        cpp_results = {}
        for size in sizes:
            text = texts[size]

            # Run C++ encode via the basic example (modified for timing)
            start = time.perf_counter()
            total_tokens = 0

            for _ in range(iterations):
                # Use subprocess to call cpp_basic with the tiktoken file
                result = subprocess.run(
                    [cpp_binary, tiktoken_path, text],
                    capture_output=True, text=True, timeout=30
                )
                # Parse token count from output
                for line in result.stdout.split('\n'):
                    if line.startswith('Tokens ('):
                        count = int(line.split('(')[1].split(')')[0])
                        total_tokens += count
                        break

            elapsed = time.perf_counter() - start
            tokens = total_tokens // iterations
            time_ms = elapsed * 1000
            tps = total_tokens / elapsed
            cpp_results[size] = (tokens, time_ms, tps)
            print(f"{size:<10} {tokens:<10} {time_ms:<12.2f} {tps:<15,.0f}")

        # Comparison
        print("\n" + "=" * 70)
        print("Comparison (C++ vs Python)")
        print("=" * 70)
        print(f"{'Size':<10} {'C++ tok/s':<15} {'Py tok/s':<15} {'Speedup':<10}")
        print("-" * 50)

        for size in sizes:
            cpp_tps = cpp_results[size][2]
            py_tps = py_results[size][2]
            speedup = cpp_tps / py_tps if py_tps > 0 else 0
            print(f"{size:<10} {cpp_tps:<15,.0f} {py_tps:<15,.0f} {speedup:<10.2f}x")
    else:
        print(f"\nC++ binary not found at {cpp_binary}")
        print("Build with: cmake --preset conan-release && cmake --build --preset conan-release")

    # Also run native batch comparison
    print("\n" + "=" * 70)
    print("Batch Encoding Comparison (100 texts, ~500 chars each)")
    print("=" * 70)

    batch_texts = [generate_text(500, seed=i) for i in range(100)]

    # Python batch
    for num_threads in [1, 4, 8]:
        start = time.perf_counter()
        for _ in range(3):
            results = enc.encode_ordinary_batch(batch_texts, num_threads=num_threads)
        elapsed = time.perf_counter() - start

        total_tokens = sum(len(r) for r in results) * 3
        tps = total_tokens / elapsed
        print(f"Python batch ({num_threads} threads): {tps:,.0f} tokens/sec")

if __name__ == "__main__":
    main()
