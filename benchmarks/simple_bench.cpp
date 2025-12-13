// simple_bench.cpp - Simple in-process benchmark for fair comparison
#include <chrono>
#include <iostream>
#include <iomanip>
#include <random>
#include <string>
#include <vector>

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
    int iterations = argc > 2 ? std::stoi(argv[2]) : 100;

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
        // Minimal encoding
        std::vector<std::pair<tiktoken::U8Vec, tiktoken::Rank>> ranks;
        for (int b = 0; b < 256; ++b) {
            ranks.push_back({tiktoken::U8Vec{static_cast<tiktoken::U8>(b)}, static_cast<tiktoken::Rank>(b)});
        }
        tiktoken::EncodingDefinition def;
        def.name = "minimal";
        def.pat_str = R"('(?:[sdmt]|ll|ve|re)| ?\p{L}++| ?\p{N}++| ?[^\s\p{L}\p{N}]++|\s++$|\s+(?!\S)|\s)";
        def.mergeable_ranks = std::move(ranks);
        def.special_tokens = {{"<|endoftext|>", 256}};
        def.explicit_n_vocab = 257;
        tiktoken::register_encoding(def);
        enc = tiktoken::get_encoding("minimal");
    }

    std::cout << "Encoding: " << enc->name() << " (vocab: " << enc->n_vocab() << ")\n";
    std::cout << "Iterations: " << iterations << "\n\n";

    // Test sizes
    std::vector<std::size_t> sizes = {1024, 4096, 16384};

    std::cout << std::left << std::setw(10) << "Size"
              << std::setw(10) << "Tokens"
              << std::setw(15) << "Time (ms)"
              << std::setw(15) << "Tokens/sec"
              << std::setw(15) << "MB/sec" << "\n";
    std::cout << std::string(65, '-') << "\n";

    for (auto size : sizes) {
        std::string text = generate_text(size);

        // Warmup
        auto warmup = enc->encode_ordinary(text);

        // Benchmark
        auto start = Clock::now();
        std::size_t total_tokens = 0;

        for (int i = 0; i < iterations; ++i) {
            auto tokens = enc->encode_ordinary(text);
            total_tokens += tokens.size();
        }

        auto end = Clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(end - start).count();

        std::size_t avg_tokens = total_tokens / iterations;
        double tps = (total_tokens / time_ms) * 1000.0;
        double mbps = (size * iterations / (1024.0 * 1024.0)) / (time_ms / 1000.0);

        std::cout << std::left << std::setw(10) << size
                  << std::setw(10) << avg_tokens
                  << std::fixed << std::setprecision(2)
                  << std::setw(15) << time_ms
                  << std::setprecision(0)
                  << std::setw(15) << tps
                  << std::setprecision(2)
                  << std::setw(15) << mbps << "\n";
    }

    // Batch benchmark
    std::cout << "\nBatch encoding (100 texts, ~500 chars each):\n";
    std::cout << std::string(50, '-') << "\n";

    std::vector<std::string> batch_texts;
    for (int i = 0; i < 100; ++i) {
        batch_texts.push_back(generate_text(500, 1000 + i));
    }

    for (int threads : {1, 4, 8}) {
        auto start = Clock::now();
        std::size_t total_tokens = 0;

        for (int i = 0; i < iterations / 10; ++i) {
            auto results = enc->encode_ordinary_batch(batch_texts, threads);
            for (const auto& r : results) total_tokens += r.size();
        }

        auto end = Clock::now();
        double time_ms = std::chrono::duration<double, std::milli>(end - start).count();
        double tps = (total_tokens / time_ms) * 1000.0;

        std::cout << threads << " threads: " << std::fixed << std::setprecision(0)
                  << tps << " tokens/sec\n";
    }

    return 0;
}
