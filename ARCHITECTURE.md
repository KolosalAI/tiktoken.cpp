# tiktoken.cpp Architecture Analysis

## Project Structure

```
tiktoken.cpp/
├── src/
│   ├── tiktoken.hpp      # Public API layer (422 lines)
│   └── _tiktoken.hpp     # Core BPE implementation (773 lines)
├── examples/
│   ├── cpp_basic.cpp     # Basic usage example
│   └── python_compare.py # Python comparison script
├── benchmarks/
│   └── encode_benchmark.cpp  # Performance benchmarking
├── CMakeLists.txt        # Build configuration
├── conanfile.txt         # Dependencies (PCRE2, utf8cpp)
└── README.md
```

## Core Components

### 1. Public API Layer (`src/tiktoken.hpp`)

| Component | Description |
|-----------|-------------|
| `EncodingDefinition` | Configuration struct for encoding (name, pattern, ranks, special tokens) |
| `Encoding` | High-level encoding/decoding interface wrapping `CoreBPE` |
| `Registry` | Thread-safe singleton for storing/retrieving encodings |
| Utility Functions | `load_tiktoken_bpe_from_file()`, `base64_decode()`, model mapping helpers |

### 2. Core Implementation Layer (`src/_tiktoken.hpp`)

| Component | Description |
|-----------|-------------|
| `CoreBPE` | Main tokenization engine with encoder/decoder maps |
| `Pcre2Regex` | PCRE2 wrapper with JIT support |
| `_byte_pair_merge()` | BPE merge algorithm |
| `byte_pair_encode()` | Full byte-pair encoding pipeline |

### 3. Type System

```cpp
using Rank = std::uint32_t;        // Token ID type
using U8 = std::uint8_t;           // Byte type
using U8Vec = std::vector<U8>;     // Byte vector
using EncoderMap = std::unordered_map<U8Vec, Rank, VecU8Hash, VecU8Eq>;
using DecoderMap = std::unordered_map<Rank, U8Vec>;
using SpecialEncMap = std::unordered_map<std::string, Rank>;
```

---

## Workflow: Input to Output

### Non-Stream Mode (Synchronous Encoding)

The library operates synchronously. Below is the complete data flow:

#### **Encoding Flow: Text → Tokens**

```
                    ┌─────────────────────────────────────────────────┐
                    │              ENCODING WORKFLOW                   │
                    └─────────────────────────────────────────────────┘

User Input: "Hello world"
        │
        ▼
┌───────────────────┐
│  Encoding::encode │  (tiktoken.hpp:111-114)
│  or encode_ordinary│
└─────────┬─────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│                    CoreBPE::encode()                               │
│                    (_tiktoken.hpp:423-489)                         │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. Get thread-local regex instances                               │
│     ├─ get_tl_regex_() for main pattern                           │
│     └─ get_tl_special_regex_() for special tokens                 │
│                                                                   │
│  2. Find next special token (if allowed)                          │
│     └─ sre.find_from() → scans for special token positions        │
│                                                                   │
│  3. Process text chunks between special tokens                     │
│     └─ re.for_each_match() iterates regex matches                 │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          │  For each regex match (word/subword piece):
          ▼
┌───────────────────────────────────────────────────────────────────┐
│              TOKEN LOOKUP / BPE ENCODING                          │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. Direct lookup in encoder_ map:                                │
│     encoder_.find(lookup_vec(bytes, 0, len))                      │
│                                                                   │
│     ┌─────────────┐                                               │
│     │ Found?      │──YES──▶ Return single token rank              │
│     └──────┬──────┘                                               │
│            │ NO                                                   │
│            ▼                                                      │
│  2. Byte-pair encoding (BPE):                                     │
│     byte_pair_encode(bytes, len, encoder_)                        │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│              _byte_pair_merge() Algorithm                         │
│              (_tiktoken.hpp:297-348)                              │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  Input: "Hello" → [H,e,l,l,o]                                     │
│                                                                   │
│  1. Initialize parts with bigram ranks:                           │
│     [(0,rank_He), (1,rank_el), (2,rank_ll), (3,rank_lo), (4,∞)]   │
│                                                                   │
│  2. Find minimum rank bigram                                      │
│                                                                   │
│  3. Merge: If "ll" has lowest rank                                │
│     [H,e,ll,o] → [(0,rank_He), (1,rank_ell), (2,rank_llo), (3,∞)] │
│                                                                   │
│  4. Repeat until no more merges possible                          │
│                                                                   │
│  5. Return final part boundaries                                  │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│              OUTPUT: Vector of Token IDs                          │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  "Hello world" → [15496, 995]  (cl100k_base example)              │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

#### **Decoding Flow: Tokens → Text**

```
                    ┌─────────────────────────────────────────────────┐
                    │              DECODING WORKFLOW                   │
                    └─────────────────────────────────────────────────┘

Input: [15496, 995]
        │
        ▼
┌───────────────────┐
│ Encoding::decode  │  (tiktoken.hpp:161-164)
│ or decode_bytes   │
└─────────┬─────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│              CoreBPE::decode_bytes()                              │
│              (_tiktoken.hpp:499-520)                              │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  For each token:                                                  │
│    1. Look up in dec_ (decoder map)                               │
│       └─ dec_.find(token) → byte sequence                         │
│                                                                   │
│    2. If not found, look up in special_dec_                       │
│       └─ special_dec_.find(token) → special token bytes           │
│                                                                   │
│    3. If still not found → throw DecodeKeyError                   │
│                                                                   │
│    4. Concatenate all byte sequences                              │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
┌───────────────────────────────────────────────────────────────────┐
│              OUTPUT: String                                       │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  [15496, 995] → "Hello world"                                     │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
```

---

### Batch/Parallel Mode

The library supports parallel encoding via `encode_batch()` and `encode_ordinary_batch()`:

```
                    ┌─────────────────────────────────────────────────┐
                    │            BATCH ENCODING WORKFLOW              │
                    └─────────────────────────────────────────────────┘

Input: ["text1", "text2", "text3", ...]
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│              Encoding::encode_batch()                             │
│              (tiktoken.hpp:124-130)                               │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  parallel_map() implementation:                                   │
│                                                                   │
│  1. Determine thread count: min(num_threads, hardware_concurrency)│
│                                                                   │
│  2. Launch async workers:                                         │
│     ┌──────────┬──────────┬──────────┐                            │
│     │ Thread 0 │ Thread 1 │ Thread 2 │ ...                        │
│     │ texts[0] │ texts[1] │ texts[2] │                            │
│     │ texts[T] │texts[T+1]│texts[T+2]│                            │
│     │   ...    │   ...    │   ...    │                            │
│     └──────────┴──────────┴──────────┘                            │
│                                                                   │
│  3. Each thread uses thread-local regex (regex_tls_[idx])         │
│                                                                   │
│  4. Wait for all futures, return combined results                 │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
Output: [[tokens1], [tokens2], [tokens3], ...]
```

---

### Unstable Encoding Mode

For handling incomplete sequences (streaming input scenarios):

```
                    ┌─────────────────────────────────────────────────┐
                    │         UNSTABLE ENCODING WORKFLOW              │
                    └─────────────────────────────────────────────────┘

Input: "partial tex"  (incomplete word)
        │
        ▼
┌───────────────────────────────────────────────────────────────────┐
│         CoreBPE::encode_with_unstable()                           │
│         (_tiktoken.hpp:532-664)                                   │
├───────────────────────────────────────────────────────────────────┤
│                                                                   │
│  1. Normal encode() → returns tokens + last_piece_len             │
│                                                                   │
│  2. Extract "unstable" trailing tokens                            │
│     └─ Last N tokens that could change with more input            │
│                                                                   │
│  3. Generate completions:                                         │
│     a) Single tokens starting with unstable_bytes                 │
│        └─ Binary search in sorted_token_bytes_                    │
│                                                                   │
│     b) Combinations: prefix + suffix tokens                       │
│        └─ Try all split points                                    │
│                                                                   │
│     c) UTF-8 boundary handling                                    │
│        └─ Special handling for trailing whitespace                │
│                                                                   │
│  4. Deduplicate and sort completions                              │
│                                                                   │
└───────────────────────────────────────────────────────────────────┘
          │
          ▼
Output: {
  stable_tokens: [tokens that won't change],
  completions: [[possible1], [possible2], ...]
}
```

---

## Key Data Structures

### CoreBPE Internal State

```cpp
class CoreBPE {
private:
    EncoderMap encoder_;              // bytes → rank (token lookup)
    SpecialEncMap special_enc_;       // special token string → rank
    DecoderMap dec_;                  // rank → bytes (reverse lookup)
    SpecialDecMap special_dec_;       // special rank → bytes

    Pcre2Regex regex_;                // Main tokenization pattern
    Pcre2Regex special_regex_;        // Special tokens pattern (joined with |)

    std::vector<Pcre2Regex> regex_tls_;        // Thread-local regex copies
    std::vector<Pcre2Regex> special_regex_tls_; // Thread-local special regex copies

    std::vector<U8Vec> sorted_token_bytes_;    // For unstable encoding lookups
};
```

### Encoding Registry (Singleton)

```cpp
class Registry {
    mutable std::mutex mu_;
    std::unordered_map<std::string, std::shared_ptr<Encoding>> encodings_;
};
```

---

## Performance Optimizations

### 1. PCRE2 JIT Compilation

```cpp
// _tiktoken.hpp:176-181
if (want_jit && jit_available) {
    int rc = pcre2_jit_compile(re_, PCRE2_JIT_COMPLETE);
    has_jit_ = (rc == 0);
}

// Can be disabled via environment variable:
// TIKTOKEN_NO_JIT=1
```

### 2. Thread-Local Scratch Buffers (Zero-Allocation Lookups)

```cpp
// _tiktoken.hpp:77-84
inline const U8Vec &lookup_vec(const U8 *p, std::size_t s, std::size_t e) {
    static thread_local U8Vec tmp;
    tmp.resize(e - s);
    if (e > s) std::memcpy(tmp.data(), p + s, e - s);
    return tmp;
}
```

### 3. Thread-Local Regex Instances

```cpp
// _tiktoken.hpp:700-707
const Pcre2Regex &get_tl_regex_() const {
    static thread_local std::size_t idx = hash_current_thread();
    return regex_tls_[idx];
}
```

### 4. Stable Hashing (FNV-1a 64-bit variant)

```cpp
// _tiktoken.hpp:49-61
struct VecU8Hash {
    std::size_t operator()(const U8Vec &v) const noexcept {
        std::size_t h = 1469598103934665603ULL;  // FNV offset basis
        for (auto b : v) {
            h ^= static_cast<std::size_t>(b);
            h *= 1099511628211ULL;  // FNV prime
        }
        return h;
    }
};
```

---

## Streaming Considerations

**Note:** This library does **not** have a dedicated streaming API. However, for streaming use cases:

1. **Use `encode_with_unstable()`**: Returns stable tokens + possible completions for trailing bytes
2. **Batch Processing**: Use `encode_batch()` for parallel processing of multiple texts
3. **Incremental Strategy**:
   - Keep a buffer of unprocessed trailing bytes
   - Use `encode_with_unstable()` to get stable prefix tokens
   - Wait for more input before finalizing trailing tokens

### Streaming Pattern Example

```cpp
// Pseudo-code for streaming tokenization
class StreamingTokenizer {
    Encoding& enc_;
    std::string buffer_;

public:
    std::vector<Rank> feed(const std::string& chunk) {
        buffer_ += chunk;
        auto [stable, completions] = enc_.encode_with_unstable(buffer_);

        // Remove processed bytes from buffer
        // (keep unstable trailing portion)
        auto unstable_bytes = /* calculate from completions */;
        buffer_ = std::string(buffer_.end() - unstable_bytes.size(), buffer_.end());

        return stable;
    }

    std::vector<Rank> flush() {
        auto tokens = enc_.encode(buffer_);
        buffer_.clear();
        return tokens;
    }
};
```

---

## API Summary

### Encoding Methods

| Method | Description |
|--------|-------------|
| `encode(text, allowed_special)` | Full encoding with optional special tokens |
| `encode_ordinary(text)` | Encode without special token handling |
| `encode_single_piece(bytes)` | Encode a single regex-matched piece |
| `encode_single_token(bytes)` | Get single token (throws if multiple) |
| `encode_batch(texts, threads)` | Parallel batch encoding |
| `encode_with_unstable(text, allowed)` | Encoding with completion alternatives |

### Decoding Methods

| Method | Description |
|--------|-------------|
| `decode(tokens)` | Decode to string |
| `decode_bytes(tokens)` | Decode to raw bytes |
| `decode_single_token_bytes(token)` | Decode single token |
| `decode_with_offsets(tokens)` | Decode with byte offsets |

### Utility Methods

| Method | Description |
|--------|-------------|
| `name()` | Get encoding name |
| `n_vocab()` | Get vocabulary size |
| `special_tokens_set()` | Get set of special token strings |
| `eot_token()` | Get end-of-text token ID |
| `token_byte_values()` | Get all token byte sequences |

---

## Dependencies

| Library | Version | Purpose |
|---------|---------|---------|
| PCRE2 | 10.44 | High-performance regex with JIT |
| utf8cpp | 4.0.5 | UTF-8 validation and iteration |
| C++17 STL | - | Containers, threading, algorithms |

---

## Build Configuration

```cmake
# Required: C++17
set(CMAKE_CXX_STANDARD 17)

# Library type: Header-only (INTERFACE)
add_library(tiktoken INTERFACE)

# Dependencies via Conan
find_package(PCRE2 REQUIRED)
find_package(utf8cpp REQUIRED)
```
