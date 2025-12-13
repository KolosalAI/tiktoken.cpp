// compare_benchmark.cpp - Benchmark comparing C++ tiktoken vs baseline
// Run alongside Python comparison for full analysis

#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>
#include <future>
#include <atomic>

#include "../src/tiktoken.hpp"

using Clock = std::chrono::high_resolution_clock;
using Ms = std::chrono::duration<double, std::milli>;

// Generate random text of given size (UTF-8 safe)
std::string generate_random_text(std::size_t size, unsigned seed = 42) {
    // Use only ASCII words to avoid UTF-8 truncation issues
    static const char* words[] = {
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "hello", "world", "this", "is", "a", "test", "of", "tokenization",
        "performance", "benchmark", "comparing", "implementations",
        "artificial", "intelligence", "machine", "learning", "neural",
        "network", "deep", "transformer", "attention", "mechanism",
        "encoder", "decoder", "embedding", "vocabulary", "token",
        "Python", "CPlusPlus", "Rust", "JavaScript", "programming", "language",
        "function", "class", "method", "variable", "constant", "loop",
        "conditional", "recursion", "iteration", "algorithm", "data",
        "structure", "array", "vector", "map", "set", "queue", "stack",
        "computer", "science", "software", "hardware", "memory", "cache",
        "processor", "thread", "parallel", "concurrent", "async", "await",
    };
    constexpr std::size_t num_words = sizeof(words) / sizeof(words[0]);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> word_dist(0, num_words - 1);
    std::uniform_int_distribution<int> space_dist(0, 10);

    std::string result;
    result.reserve(size + 100);

    while (result.size() < size) {
        result += words[word_dist(rng)];
        // Add various separators
        int sep = space_dist(rng);
        if (sep < 6) result += ' ';
        else if (sep < 8) result += '\n';
        else if (sep < 9) result += ", ";
        else result += ". ";
    }

    // Ensure we don't exceed size and end on a space/newline
    if (result.size() > size) {
        result.resize(size);
        // Find last space to ensure valid word boundary
        auto last_space = result.rfind(' ');
        if (last_space != std::string::npos && last_space > size / 2) {
            result.resize(last_space + 1);
        }
    }

    return result;
}

// Benchmark result struct
struct BenchmarkResult {
    std::string name;
    std::size_t text_size;
    std::size_t num_tokens;
    double time_ms;
    double tokens_per_sec;
    double mb_per_sec;
    int num_threads;
};

void print_result(const BenchmarkResult& r) {
    std::cout << std::left << std::setw(40) << r.name
              << " | size: " << std::setw(10) << r.text_size
              << " | tokens: " << std::setw(8) << r.num_tokens
              << " | time: " << std::fixed << std::setprecision(2) << std::setw(10) << r.time_ms << " ms"
              << " | " << std::setprecision(0) << std::setw(12) << r.tokens_per_sec << " tok/s"
              << " | " << std::setprecision(2) << std::setw(8) << r.mb_per_sec << " MB/s"
              << std::endl;
}

// Run single-threaded benchmark
BenchmarkResult benchmark_single(
    const tiktoken::Encoding& enc,
    const std::string& text,
    int iterations,
    const std::string& name
) {
    // Warmup
    auto warmup = enc.encode_ordinary(text);

    auto start = Clock::now();
    std::size_t total_tokens = 0;

    for (int i = 0; i < iterations; ++i) {
        auto tokens = enc.encode_ordinary(text);
        total_tokens += tokens.size();
    }

    auto end = Clock::now();
    double time_ms = std::chrono::duration_cast<Ms>(end - start).count();

    std::size_t avg_tokens = total_tokens / iterations;
    double tokens_per_sec = (total_tokens / time_ms) * 1000.0;
    double mb_per_sec = (text.size() * iterations / (1024.0 * 1024.0)) / (time_ms / 1000.0);

    return {name, text.size(), avg_tokens, time_ms, tokens_per_sec, mb_per_sec, 1};
}

// Run parallel benchmark (single large text)
BenchmarkResult benchmark_parallel_single(
    const tiktoken::Encoding& enc,
    const std::string& text,
    int iterations,
    const std::string& name
) {
    // Warmup
    auto warmup = enc.encode_ordinary_parallel(text);

    auto start = Clock::now();
    std::size_t total_tokens = 0;

    for (int i = 0; i < iterations; ++i) {
        auto tokens = enc.encode_ordinary_parallel(text);
        total_tokens += tokens.size();
    }

    auto end = Clock::now();
    double time_ms = std::chrono::duration_cast<Ms>(end - start).count();

    std::size_t avg_tokens = total_tokens / iterations;
    double tokens_per_sec = (total_tokens / time_ms) * 1000.0;
    double mb_per_sec = (text.size() * iterations / (1024.0 * 1024.0)) / (time_ms / 1000.0);

    int num_threads = std::thread::hardware_concurrency();
    return {name, text.size(), avg_tokens, time_ms, tokens_per_sec, mb_per_sec, num_threads};
}

// Run batch parallel benchmark (multiple texts)
BenchmarkResult benchmark_batch_parallel(
    const tiktoken::Encoding& enc,
    const std::vector<std::string>& texts,
    int iterations,
    int num_threads,
    const std::string& name
) {
    // Calculate total size
    std::size_t total_size = 0;
    for (const auto& t : texts) total_size += t.size();

    // Warmup
    auto warmup = enc.encode_ordinary_batch(texts, num_threads);

    auto start = Clock::now();
    std::size_t total_tokens = 0;

    for (int i = 0; i < iterations; ++i) {
        auto batch_results = enc.encode_ordinary_batch(texts, num_threads);
        for (const auto& tokens : batch_results) {
            total_tokens += tokens.size();
        }
    }

    auto end = Clock::now();
    double time_ms = std::chrono::duration_cast<Ms>(end - start).count();

    std::size_t avg_tokens = total_tokens / iterations;
    double tokens_per_sec = (total_tokens / time_ms) * 1000.0;
    double mb_per_sec = (total_size * iterations / (1024.0 * 1024.0)) / (time_ms / 1000.0);

    return {name, total_size, avg_tokens, time_ms, tokens_per_sec, mb_per_sec, num_threads};
}

// Run concurrent stress test
BenchmarkResult benchmark_concurrent_stress(
    const tiktoken::Encoding& enc,
    const std::string& text,
    int num_threads,
    int iterations_per_thread,
    const std::string& name
) {
    std::atomic<std::size_t> total_tokens{0};

    auto start = Clock::now();

    std::vector<std::future<void>> futures;
    for (int t = 0; t < num_threads; ++t) {
        futures.push_back(std::async(std::launch::async, [&]() {
            for (int i = 0; i < iterations_per_thread; ++i) {
                auto tokens = enc.encode_ordinary(text);
                total_tokens.fetch_add(tokens.size(), std::memory_order_relaxed);
            }
        }));
    }

    for (auto& f : futures) f.get();

    auto end = Clock::now();
    double time_ms = std::chrono::duration_cast<Ms>(end - start).count();

    int total_iterations = num_threads * iterations_per_thread;
    std::size_t avg_tokens = total_tokens.load() / total_iterations;
    double tokens_per_sec = (total_tokens.load() / time_ms) * 1000.0;
    double mb_per_sec = (text.size() * total_iterations / (1024.0 * 1024.0)) / (time_ms / 1000.0);

    return {name, text.size(), avg_tokens, time_ms, tokens_per_sec, mb_per_sec, num_threads};
}

tiktoken::EncodingDefinition make_minimal_encoding() {
    using namespace tiktoken;
    std::vector<std::pair<U8Vec, Rank>> ranks;
    ranks.reserve(256);
    for (int b = 0; b < 256; ++b) {
        ranks.push_back({U8Vec{static_cast<U8>(b)}, static_cast<Rank>(b)});
    }
    std::vector<std::pair<std::string, Rank>> specials = {{"<|endoftext|>", 256}};

    return {"minimal", R"('(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s)",
            std::move(ranks), std::move(specials), 257};
}

void write_csv_header(std::ofstream& csv) {
    csv << "benchmark,text_size,num_tokens,time_ms,tokens_per_sec,mb_per_sec,num_threads\n";
}

void write_csv_row(std::ofstream& csv, const BenchmarkResult& r) {
    csv << r.name << "," << r.text_size << "," << r.num_tokens << ","
        << r.time_ms << "," << r.tokens_per_sec << "," << r.mb_per_sec << ","
        << r.num_threads << "\n";
}

int main(int argc, char** argv) {
    std::string bpe_path;
    int iterations = 10;
    bool verbose = true;

    // Parse arguments
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--bpe" && i + 1 < argc) {
            bpe_path = argv[++i];
        } else if (arg == "--iters" && i + 1 < argc) {
            iterations = std::stoi(argv[++i]);
        } else if (arg == "--quiet") {
            verbose = false;
        }
    }

    // Setup encoding
    std::shared_ptr<tiktoken::Encoding> enc;
    if (!bpe_path.empty()) {
        auto ranks = tiktoken::load_tiktoken_bpe_from_file(bpe_path);
        std::vector<std::pair<std::string, tiktoken::Rank>> specials = {
            {"<|endoftext|>", 100257},
            {"<|fim_prefix|>", 100258},
            {"<|fim_middle|>", 100259},
            {"<|fim_suffix|>", 100260},
            {"<|endofprompt|>", 100276},
        };
        tiktoken::EncodingDefinition def;
        def.name = "cl100k_base";
        def.pat_str = R"('(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?+\p{L}++|\p{N}{1,3}+| ?[^\s\p{L}\p{N}]++[\r\n]*+|\s++$|\s*[\r\n]|\s+(?!\S)|\s)";
        def.mergeable_ranks = std::move(ranks);
        def.special_tokens = std::move(specials);
        tiktoken::register_encoding(def);
        enc = tiktoken::get_encoding("cl100k_base");
        std::cout << "Loaded encoding: cl100k_base from " << bpe_path << std::endl;
    } else {
        auto def = make_minimal_encoding();
        tiktoken::register_encoding(def);
        enc = tiktoken::get_encoding("minimal");
        std::cout << "Using minimal demo encoding" << std::endl;
    }

    // Generate test data
    std::vector<std::size_t> sizes = {1024, 4096, 16384, 65536, 262144, 1048576};  // 1KB to 1MB
    std::map<std::size_t, std::string> test_texts;
    for (auto size : sizes) {
        test_texts[size] = generate_random_text(size);
    }

    // Generate batch test data (100 texts of varying sizes)
    std::vector<std::string> batch_texts;
    std::mt19937 rng(123);
    std::uniform_int_distribution<std::size_t> size_dist(100, 2000);
    for (int i = 0; i < 100; ++i) {
        batch_texts.push_back(generate_random_text(size_dist(rng), 1000 + i));
    }

    int num_threads = std::thread::hardware_concurrency();
    std::cout << "\n========================================" << std::endl;
    std::cout << "tiktoken.cpp Performance Benchmark" << std::endl;
    std::cout << "========================================" << std::endl;
    std::cout << "Iterations per test: " << iterations << std::endl;
    std::cout << "Hardware threads: " << num_threads << std::endl;
    std::cout << "Encoding: " << enc->name() << " (vocab: " << enc->n_vocab() << ")" << std::endl;
    std::cout << "========================================\n" << std::endl;

    std::vector<BenchmarkResult> results;

    // Open CSV file for results
    std::ofstream csv("cpp_benchmark_results.csv");
    write_csv_header(csv);

    // 1. Single-threaded encoding at various sizes
    std::cout << "=== Single-threaded Encoding ===" << std::endl;
    for (auto size : sizes) {
        auto r = benchmark_single(*enc, test_texts[size], iterations,
                                  "single_" + std::to_string(size/1024) + "KB");
        results.push_back(r);
        write_csv_row(csv, r);
        if (verbose) print_result(r);
    }
    std::cout << std::endl;

    // 2. Parallel single-text encoding (for large texts)
    std::cout << "=== Parallel Single-Text Encoding ===" << std::endl;
    for (auto size : {65536UL, 262144UL, 1048576UL}) {
        auto r = benchmark_parallel_single(*enc, test_texts[size], iterations,
                                           "parallel_single_" + std::to_string(size/1024) + "KB");
        results.push_back(r);
        write_csv_row(csv, r);
        if (verbose) print_result(r);
    }
    std::cout << std::endl;

    // 3. Batch parallel encoding
    std::cout << "=== Batch Parallel Encoding (100 texts) ===" << std::endl;
    for (int threads : {1, 2, 4, 8, num_threads}) {
        if (threads > num_threads) continue;
        auto r = benchmark_batch_parallel(*enc, batch_texts, iterations, threads,
                                          "batch_" + std::to_string(threads) + "threads");
        results.push_back(r);
        write_csv_row(csv, r);
        if (verbose) print_result(r);
    }
    std::cout << std::endl;

    // 4. Concurrent stress test
    std::cout << "=== Concurrent Stress Test ===" << std::endl;
    for (int threads : {2, 4, 8, num_threads}) {
        if (threads > num_threads) continue;
        auto r = benchmark_concurrent_stress(*enc, test_texts[16384], threads, iterations,
                                             "concurrent_" + std::to_string(threads) + "threads");
        results.push_back(r);
        write_csv_row(csv, r);
        if (verbose) print_result(r);
    }
    std::cout << std::endl;

    // Summary statistics
    std::cout << "========================================" << std::endl;
    std::cout << "Summary" << std::endl;
    std::cout << "========================================" << std::endl;

    double max_tokens_per_sec = 0;
    double max_mb_per_sec = 0;
    std::string best_tok_test, best_mb_test;

    for (const auto& r : results) {
        if (r.tokens_per_sec > max_tokens_per_sec) {
            max_tokens_per_sec = r.tokens_per_sec;
            best_tok_test = r.name;
        }
        if (r.mb_per_sec > max_mb_per_sec) {
            max_mb_per_sec = r.mb_per_sec;
            best_mb_test = r.name;
        }
    }

    std::cout << "Peak throughput: " << std::fixed << std::setprecision(0)
              << max_tokens_per_sec << " tokens/sec (" << best_tok_test << ")" << std::endl;
    std::cout << "Peak bandwidth:  " << std::fixed << std::setprecision(2)
              << max_mb_per_sec << " MB/sec (" << best_mb_test << ")" << std::endl;

    csv.close();
    std::cout << "\nResults saved to cpp_benchmark_results.csv" << std::endl;

    return 0;
}
