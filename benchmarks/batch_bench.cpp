// batch_bench.cpp - Focused batch/concurrent benchmark for comparison
#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>
#include <thread>
#include <future>
#include <atomic>

#include "../src/tiktoken.hpp"

using Clock = std::chrono::high_resolution_clock;

std::string generate_text(std::size_t size, unsigned seed = 42) {
    static const char* words[] = {
        "the", "quick", "brown", "fox", "jumps", "over", "lazy", "dog",
        "hello", "world", "artificial", "intelligence", "machine", "learning",
        "transformer", "attention", "neural", "network", "deep", "encoder"
    };
    constexpr std::size_t num_words = sizeof(words) / sizeof(words[0]);

    std::mt19937 rng(seed);
    std::uniform_int_distribution<std::size_t> dist(0, num_words - 1);

    std::string result;
    result.reserve(size + 100);
    while (result.size() < size) {
        result += words[dist(rng)];
        result += ' ';
    }
    return result.substr(0, size);
}

int main(int argc, char** argv) {
    std::string bpe_path = argc > 1 ? argv[1] : "";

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
    } else {
        std::cerr << "Usage: " << argv[0] << " <path-to-cl100k_base.tiktoken>\n";
        return 1;
    }

    int hw_threads = std::thread::hardware_concurrency();

    std::cout << std::string(70, '=') << "\n";
    std::cout << "C++ TIKTOKEN BENCHMARK\n";
    std::cout << std::string(70, '=') << "\n";
    std::cout << "Hardware threads: " << hw_threads << "\n";

    // Batch benchmark with varying sizes
    std::cout << "\n=== Batch Encoding Performance ===\n";

    for (int batch_size : {100, 500, 1000}) {
        std::vector<std::string> batch_texts;
        for (int i = 0; i < batch_size; ++i) {
            batch_texts.push_back(generate_text(500, i));
        }

        for (int threads : {1, 4, 8, 16}) {
            if (threads > hw_threads) continue;

            // Warmup
            auto warmup = enc->encode_ordinary_batch(batch_texts, threads);

            auto start = Clock::now();
            int iterations = 5;
            std::size_t total_tokens = 0;

            for (int i = 0; i < iterations; ++i) {
                auto results = enc->encode_ordinary_batch(batch_texts, threads);
                for (const auto& r : results) total_tokens += r.size();
            }

            auto end = Clock::now();
            double elapsed = std::chrono::duration<double>(end - start).count();
            double tps = total_tokens / elapsed;

            std::cout << "Batch " << std::setw(4) << batch_size
                      << " texts x " << std::setw(2) << threads
                      << " threads: " << std::setw(12) << std::fixed << std::setprecision(0)
                      << tps << " tokens/sec\n";
        }
        std::cout << "\n";
    }

    // Large text concurrent encoding
    std::cout << "=== Large Text Concurrent Encoding ===\n";
    std::vector<std::string> large_texts;
    for (int i = 0; i < 50; ++i) {
        large_texts.push_back(generate_text(10000, i));
    }

    for (int threads : {1, 4, 8, 16}) {
        if (threads > hw_threads) continue;

        // Warmup
        auto warmup = enc->encode_ordinary_batch(large_texts, threads);

        auto start = Clock::now();
        int iterations = 3;
        std::size_t total_tokens = 0;

        for (int i = 0; i < iterations; ++i) {
            auto results = enc->encode_ordinary_batch(large_texts, threads);
            for (const auto& r : results) total_tokens += r.size();
        }

        auto end = Clock::now();
        double elapsed = std::chrono::duration<double>(end - start).count();
        double tps = total_tokens / elapsed;

        std::cout << "50 large texts (10KB each) x " << std::setw(2) << threads
                  << " threads: " << std::setw(10) << std::fixed << std::setprecision(0)
                  << tps << " tokens/sec\n";
    }

    return 0;
}
