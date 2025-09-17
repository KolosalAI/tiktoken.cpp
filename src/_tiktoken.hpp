#pragma once
#include <algorithm>
#include <cstdint>
#include <exception>
#include <cstring>
#include <limits>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <utility>
#include <vector>
#include <cstdlib>

// --- deps ---
// 1) PCRE2-8 (package often named libpcre2-8)
// 2) utf8cpp (single-header; e.g., <utf8.h>)
#ifndef PCRE2_CODE_UNIT_WIDTH
#define PCRE2_CODE_UNIT_WIDTH 8
#endif
#include <pcre2.h>
#include <utf8.h>

namespace tiktoken
{

    using Rank = std::uint32_t;
    using U8 = std::uint8_t;
    using U8Vec = std::vector<U8>;

    struct DecodeKeyError : std::runtime_error
    {
        Rank token;
        explicit DecodeKeyError(Rank t)
            : std::runtime_error("Invalid token for decoding: " + std::to_string(t)), token(t) {}
    };
    struct DecodeError : std::runtime_error
    {
        explicit DecodeError(const std::string &m) : std::runtime_error("Could not decode tokens: " + m) {}
    };
    struct EncodeError : std::runtime_error
    {
        explicit EncodeError(const std::string &m) : std::runtime_error("Could not encode string: " + m) {}
    };

    // --------- hashing for vector<uint8_t> keys ---------
    struct VecU8Hash
    {
        std::size_t operator()(const U8Vec &v) const noexcept
        {
            std::size_t h = 1469598103934665603ULL;
            for (auto b : v)
            {
                h ^= static_cast<std::size_t>(b);
                h *= 1099511628211ULL;
            }
            return h;
        }
    };
    struct VecU8Eq
    {
        bool operator()(const U8Vec &a, const U8Vec &b) const noexcept { return a == b; }
    };

    using EncoderMap = std::unordered_map<U8Vec, Rank, VecU8Hash, VecU8Eq>;
    using DecoderMap = std::unordered_map<Rank, U8Vec>;
    using SpecialEncMap = std::unordered_map<std::string, Rank>;
    using SpecialDecMap = std::unordered_map<Rank, U8Vec>;

    static constexpr std::size_t MAX_NUM_THREADS = 128;

    // --- utils ---
    inline U8Vec slice_to_vec(const U8 *p, std::size_t s, std::size_t e) { return U8Vec{p + s, p + e}; }
    // Thread-local scratch buffers to avoid allocations during unordered_map lookups
    inline const U8Vec &lookup_vec(const U8 *p, std::size_t s, std::size_t e)
    {
        static thread_local U8Vec tmp;
        tmp.resize(e - s);
        if (e > s)
            std::memcpy(tmp.data(), p + s, e - s);
        return tmp;
    }
    inline const std::string &scratch_string(const char *p, std::size_t n)
    {
        static thread_local std::string tmp;
        tmp.assign(p, n);
        return tmp;
    }

    inline std::string regex_escape(const std::string &s)
    {
        static const std::string met = R"(\.^$|()[]{}*+?-)"; // include '-' for safety inside []
        std::string out;
        out.reserve(s.size() * 2);
        for (char c : s)
        {
            if (met.find(c) != std::string::npos)
                out.push_back('\\');
            out.push_back(c);
        }
        return out;
    }

    inline std::size_t hash_current_thread()
    {
        return std::hash<std::thread::id>{}(std::this_thread::get_id()) % MAX_NUM_THREADS;
    }

    // ========= PCRE2 tiny wrapper (with graceful JIT fallback) =========
    class Pcre2Regex
    {
    public:
        Pcre2Regex() : re_(nullptr), has_jit_(false) {}
        explicit Pcre2Regex(const std::string &pattern, uint32_t options = 0) : re_(nullptr), has_jit_(false)
        {
            compile(pattern, options);
        }
        Pcre2Regex(const Pcre2Regex &o) : re_(nullptr), has_jit_(o.has_jit_)
        {
            if (o.re_)
                re_ = pcre2_code_copy(o.re_);
        }
        Pcre2Regex &operator=(const Pcre2Regex &o)
        {
            if (this == &o)
                return *this;
            free_();
            re_ = o.re_ ? pcre2_code_copy(o.re_) : nullptr;
            has_jit_ = o.has_jit_;
            return *this;
        }
        Pcre2Regex(Pcre2Regex &&o) noexcept : re_(o.re_), has_jit_(o.has_jit_) { o.re_ = nullptr; o.has_jit_ = false; }
        Pcre2Regex &operator=(Pcre2Regex &&o) noexcept
        {
            if (this != &o)
            {
                free_();
                re_ = o.re_;
                o.re_ = nullptr;
                has_jit_ = o.has_jit_;
                o.has_jit_ = false;
            }
            return *this;
        }
        ~Pcre2Regex() { free_(); }

        void compile(const std::string &pattern, uint32_t options = 0)
        {
            free_();
            int errcode = 0;
            PCRE2_SIZE erroff = 0;
            re_ = pcre2_compile(reinterpret_cast<PCRE2_SPTR>(pattern.c_str()),
                                pattern.size(), options, &errcode, &erroff, nullptr);
            if (!re_)
            {
                PCRE2_UCHAR buffer[256];
                pcre2_get_error_message(errcode, buffer, sizeof(buffer));
                throw EncodeError("Invalid regex pattern: " + std::string(reinterpret_cast<char *>(buffer)));
            }

            // Decide whether to attempt JIT
            bool want_jit = true;
            if (const char *no_jit = std::getenv("TIKTOKEN_NO_JIT"))
            {
                // Any non-empty value disables JIT; commonly "1"
                if (no_jit[0] != '\0')
                    want_jit = false;
            }

            int jit_available = 0;
            (void)pcre2_config(PCRE2_CONFIG_JIT, &jit_available);

            has_jit_ = false;
            if (want_jit && jit_available)
            {
                // Try to JIT; on any failure we silently fall back
                int rc = pcre2_jit_compile(re_, PCRE2_JIT_COMPLETE);
                has_jit_ = (rc == 0);
            }
        }

        // Iterate matches over [begin, end)
        template <class Callback>
        void for_each_match(const char *begin, const char *end, Callback &&cb) const
        {
            if (!re_)
                return;
            pcre2_match_data *md = pcre2_match_data_create_from_pattern(re_, nullptr);
            const char *cur = begin;
            while (cur < end)
            {
                int rc;
                if (has_jit_)
                    rc = pcre2_jit_match(re_, reinterpret_cast<PCRE2_SPTR>(cur), end - cur, 0, 0, md, nullptr);
                else
                    rc = pcre2_match(re_, reinterpret_cast<PCRE2_SPTR>(cur), end - cur, 0, 0, md, nullptr);
                if (rc == PCRE2_ERROR_NOMATCH)
                    break;
                if (rc < 0)
                {
                    PCRE2_UCHAR buffer[256];
                    pcre2_get_error_message(rc, buffer, sizeof(buffer));
                    pcre2_match_data_free(md);
                    throw EncodeError("Regex error while tokenizing: " + std::string(reinterpret_cast<char *>(buffer)));
                }
                PCRE2_SIZE *ovec = pcre2_get_ovector_pointer(md);
                std::size_t s = static_cast<std::size_t>((cur - begin) + ovec[0]);
                std::size_t e = static_cast<std::size_t>((cur - begin) + ovec[1]);
                // callback sees absolute indices relative to original 'begin'
                if (!cb(s, e))
                {
                    break;
                }
                // Advance to end of this match to find next (like find_iter)
                if (e == s)
                {
                    // Zero-length match: advance by one UTF-8 codepoint if possible, else by 1 byte
                    const unsigned char *ucur = reinterpret_cast<const unsigned char *>(cur);
                    const unsigned char *uend = reinterpret_cast<const unsigned char *>(end);
                    if (ucur < uend)
                    {
                        try
                        {
                            auto tmp = ucur;
                            utf8::next(tmp, uend);
                            cur = reinterpret_cast<const char *>(tmp);
                        }
                        catch (...)
                        {
                            cur = reinterpret_cast<const char *>(ucur + 1);
                        }
                    }
                    else
                    {
                        break;
                    }
                }
                else
                {
                    cur = begin + e;
                }
            }
            pcre2_match_data_free(md);
        }

        // Find first match from absolute offset 'from'
        std::optional<std::pair<std::size_t, std::size_t>>
        find_from(const char *base, std::size_t total_len, std::size_t from) const
        {
            if (!re_ || from >= total_len)
                return std::nullopt;
            pcre2_match_data *md = pcre2_match_data_create_from_pattern(re_, nullptr);
            const char *start = base + from;
            int rc;
            if (has_jit_)
                rc = pcre2_jit_match(re_, reinterpret_cast<PCRE2_SPTR>(start), total_len - from, 0, 0, md, nullptr);
            else
                rc = pcre2_match(re_, reinterpret_cast<PCRE2_SPTR>(start), total_len - from, 0, 0, md, nullptr);
            if (rc == PCRE2_ERROR_NOMATCH)
            {
                pcre2_match_data_free(md);
                return std::nullopt;
            }
            if (rc < 0)
            {
                PCRE2_UCHAR buffer[256];
                pcre2_get_error_message(rc, buffer, sizeof(buffer));
                pcre2_match_data_free(md);
                throw EncodeError("Regex error while tokenizing: " + std::string(reinterpret_cast<char *>(buffer)));
            }
            PCRE2_SIZE *ovec = pcre2_get_ovector_pointer(md);
            std::size_t s = static_cast<std::size_t>(from + ovec[0]);
            std::size_t e = static_cast<std::size_t>(from + ovec[1]);
            pcre2_match_data_free(md);
            return std::make_pair(s, e);
        }

        pcre2_code *raw() const { return re_; }

    private:
        pcre2_code *re_;
        bool has_jit_;
        void free_()
        {
            if (re_)
            {
                pcre2_code_free(re_);
                re_ = nullptr;
            }
            has_jit_ = false;
        }
    };

    // ======== Core BPE merge (same shape as the Rust code) ========
    inline std::vector<std::pair<std::size_t, Rank>>
    _byte_pair_merge(const EncoderMap &ranks, const U8 *piece, std::size_t len)
    {
        if (len == 0)
        {
            return {};
        }
        std::vector<std::pair<std::size_t, Rank>> parts;
        parts.reserve(len + 1);
        auto get_pair_rank = [&](std::size_t i) -> Rank
        {
            if ((i + 3) < parts.size())
            {
                auto s = parts[i].first, e = parts[i + 3].first;
                auto it = ranks.find(lookup_vec(piece, s, e));
                return (it == ranks.end()) ? std::numeric_limits<Rank>::max() : it->second;
            }
            return std::numeric_limits<Rank>::max();
        };

        std::pair<Rank, std::size_t> min_rank{std::numeric_limits<Rank>::max(), std::numeric_limits<std::size_t>::max()};
        if (len >= 2)
        {
            for (std::size_t i = 0; i + 1 < len; ++i)
            {
                auto it = ranks.find(lookup_vec(piece, i, i + 2));
                Rank r = (it == ranks.end()) ? std::numeric_limits<Rank>::max() : it->second;
                if (r < min_rank.first)
                    min_rank = {r, i};
                parts.emplace_back(i, r);
            }
        }
        parts.emplace_back(len - 1, std::numeric_limits<Rank>::max());
        parts.emplace_back(len, std::numeric_limits<Rank>::max());

        while (min_rank.first != std::numeric_limits<Rank>::max())
        {
            std::size_t i = min_rank.second;
            if (i > 0)
                parts[i - 1].second = get_pair_rank(i - 1);
            parts[i].second = get_pair_rank(i);
            parts.erase(parts.begin() + static_cast<std::ptrdiff_t>(i + 1));
            min_rank = {std::numeric_limits<Rank>::max(), std::numeric_limits<std::size_t>::max()};
            for (std::size_t j = 0; j + 1 < parts.size(); ++j)
            {
                Rank r = parts[j].second;
                if (r < min_rank.first)
                    min_rank = {r, j};
            }
        }
        return parts;
    }

    inline std::vector<Rank> byte_pair_encode(const U8 *piece, std::size_t len, const EncoderMap &ranks)
    {
        if (len == 1)
        {
            auto it = ranks.find(lookup_vec(piece, 0, 1));
            if (it == ranks.end())
                throw EncodeError("Missing single-byte token in encoder");
            return {it->second};
        }
        auto parts = _byte_pair_merge(ranks, piece, len);
        std::vector<Rank> out;
        out.reserve(parts.size());
        for (std::size_t i = 0; i + 1 < parts.size(); ++i)
        {
            auto s = parts[i].first, e = parts[i + 1].first;
            auto it = ranks.find(lookup_vec(piece, s, e));
            if (it == ranks.end())
                throw EncodeError("Missing merged token in encoder");
            out.push_back(it->second);
        }
        return out;
    }

    // ========= CoreBPE =========
    class CoreBPE
    {
    public:
        CoreBPE(EncoderMap encoder, SpecialEncMap special_tokens_encoder, const std::string &pattern)
            : encoder_(std::move(encoder)), special_enc_(std::move(special_tokens_encoder))
        {
            build_regex_(pattern);
            build_special_regex_();
            build_decoders_();
            build_sorted_token_bytes_();
            regex_tls_.assign(MAX_NUM_THREADS, regex_);
            special_regex_tls_.assign(MAX_NUM_THREADS, special_regex_);
        }

        static CoreBPE New(const std::vector<std::pair<U8Vec, Rank>> &encoder,
                           const std::vector<std::pair<std::string, Rank>> &special_tokens_encoder,
                           const std::string &pattern)
        {
            EncoderMap enc;
            enc.reserve(encoder.size());
            for (auto &kv : encoder)
                enc.emplace(kv.first, kv.second);
            SpecialEncMap se;
            se.reserve(special_tokens_encoder.size());
            for (auto &kv : special_tokens_encoder)
                se.emplace(kv.first, kv.second);
            return CoreBPE(std::move(enc), std::move(se), pattern);
        }

        std::vector<Rank> encode_ordinary(const std::string &text) const
        {
            const Pcre2Regex &re = get_tl_regex_();
            std::vector<Rank> out;
            const char *base = text.c_str();
            const char *end = base + text.size();
            re.for_each_match(base, end, [&](std::size_t s, std::size_t e)
                              {
      const U8* bytes = reinterpret_cast<const U8*>(base + s);
      std::size_t len = e - s;
            auto it = encoder_.find(lookup_vec(bytes, 0, len));
      if (it != encoder_.end()) { out.push_back(it->second); }
      else {
        auto toks = byte_pair_encode(bytes, len, encoder_);
        out.insert(out.end(), toks.begin(), toks.end());
      }
      return true; });
            return out;
        }

        std::pair<std::vector<Rank>, std::size_t>
        encode(const std::string &text, const std::set<std::string> &allowed_special) const
        {
            const Pcre2Regex &re = get_tl_regex_();
            const Pcre2Regex &sre = get_tl_special_regex_();
            std::vector<Rank> out;
            std::size_t start = 0, last_piece_len = 0;
            const char *base = text.c_str();
            std::size_t N = text.size();

            auto next_allowed_special = [&](std::size_t from)
                -> std::optional<std::pair<std::size_t, std::size_t>>
            {
                std::size_t pos = from;
                while (true)
                {
                    auto m = sre.find_from(base, N, pos);
                    if (!m)
                        return std::nullopt;
                    auto [s, e] = *m;
                    if (allowed_special.count(scratch_string(base + s, e - s)))
                        return m;
                    pos = s + 1;
                }
            };

            while (true)
            {
                auto next_sp = next_allowed_special(start);
                std::size_t end_span = next_sp ? next_sp->first : N;

                if (end_span > start)
                {
                    const char *chunk_b = base + start;
                    const char *chunk_e = base + end_span;
                    re.for_each_match(chunk_b, chunk_e, [&](std::size_t s_rel, std::size_t e_rel)
                                      {
          std::size_t s = start + s_rel, e = start + e_rel;
          const U8* bytes = reinterpret_cast<const U8*>(base + s);
          std::size_t len = e - s;
          auto it = encoder_.find(lookup_vec(bytes, 0, len));
          if (it != encoder_.end()) { last_piece_len = 1; out.push_back(it->second); }
          else {
            auto toks = byte_pair_encode(bytes, len, encoder_);
            last_piece_len = toks.size();
            out.insert(out.end(), toks.begin(), toks.end());
          }
          return true; });
                }

                if (next_sp)
                {
                    auto [s, e] = *next_sp;
                    // Reuse thread-local scratch string to avoid frequent allocations
                    const auto &sv = scratch_string(base + s, e - s);
                    auto it = special_enc_.find(sv);
                    if (it == special_enc_.end())
                        throw EncodeError("Unknown special token during encode");
                    out.push_back(it->second);
                    start = e;
                    last_piece_len = 0;
                }
                else
                    break;
            }
            return {out, last_piece_len};
        }

        std::vector<Rank> encode_with_special_tokens(const std::string &text) const
        {
            std::set<std::string> allowed;
            for (auto &kv : special_enc_)
                allowed.insert(kv.first);
            return encode(text, allowed).first;
        }

        std::vector<U8> decode_bytes(const std::vector<Rank> &tokens) const
        {
            std::vector<U8> out;
            out.reserve(tokens.size() * 2);
            for (auto t : tokens)
            {
                auto it = dec_.find(t);
                if (it != dec_.end())
                {
                    out.insert(out.end(), it->second.begin(), it->second.end());
                    continue;
                }
                auto is = special_dec_.find(t);
                if (is != special_dec_.end())
                {
                    out.insert(out.end(), is->second.begin(), is->second.end());
                    continue;
                }
                throw DecodeKeyError(t);
            }
            return out;
        }

        std::set<std::string> special_tokens() const
        {
            std::set<std::string> s;
            for (auto &kv : special_enc_)
                s.insert(kv.first);
            return s;
        }
        const std::vector<U8Vec> &token_byte_values_sorted() const { return sorted_token_bytes_; }

        // Optional: unstable variant (kept compact; mirrors Rust behavior closely)
        std::pair<std::vector<Rank>, std::vector<std::vector<Rank>>>
        encode_with_unstable(const std::string &text, const std::set<std::string> &allowed_special) const
        {
            auto enc_res = encode(text, allowed_special);
            auto tokens = std::move(enc_res.first);
            std::size_t last_len = enc_res.second;
            if (last_len == 0)
                return {tokens, {}};

            increase_last_piece_len_(tokens, last_len);

            auto unstable_bytes = decode_bytes(std::vector<Rank>(tokens.end() - last_len, tokens.end()));
            tokens.resize(tokens.size() - last_len);
            std::vector<std::vector<Rank>> completions;
            if (unstable_bytes.empty())
                return {tokens, completions};

            // 1) single tokens starting with unstable_bytes
            auto lb = std::lower_bound(sorted_token_bytes_.begin(), sorted_token_bytes_.end(), unstable_bytes,
                                       [](const U8Vec &a, const U8Vec &b)
                                       { return a < b; });
            for (auto it = lb; it != sorted_token_bytes_.end(); ++it)
            {
                const auto &bytes = *it;
                if (bytes.size() < unstable_bytes.size())
                    break;
                if (!std::equal(unstable_bytes.begin(), unstable_bytes.end(), bytes.begin()))
                    break;
                auto e = encoder_.find(bytes);
                if (e != encoder_.end())
                    completions.push_back({e->second});
            }

            // 2) brute force combinations
            for (std::size_t i = 1; i < unstable_bytes.size(); ++i)
            {
                U8Vec prefix(unstable_bytes.begin(), unstable_bytes.begin() + static_cast<std::ptrdiff_t>(i));
                U8Vec suffix(unstable_bytes.begin() + static_cast<std::ptrdiff_t>(i), unstable_bytes.end());
                auto lb2 = std::lower_bound(sorted_token_bytes_.begin(), sorted_token_bytes_.end(), suffix,
                                            [](const U8Vec &a, const U8Vec &b)
                                            { return a < b; });
                for (auto it = lb2; it != sorted_token_bytes_.end(); ++it)
                {
                    const auto &bytes = *it;
                    if (bytes.size() < suffix.size())
                        break;
                    if (!std::equal(suffix.begin(), suffix.end(), bytes.begin()))
                        break;
                    U8Vec possibility;
                    possibility.reserve(prefix.size() + bytes.size());
                    possibility.insert(possibility.end(), prefix.begin(), prefix.end());
                    possibility.insert(possibility.end(), bytes.begin(), bytes.end());

                    std::vector<Rank> encoded;
                    if (utf8::is_valid(possibility.begin(), possibility.end()))
                    {
                        std::string s(reinterpret_cast<const char *>(possibility.data()), possibility.size());
                        encoded = encode_ordinary(s);
                    }
                    else
                    {
                        encoded = byte_pair_encode(possibility.data(), possibility.size(), encoder_);
                    }
                    std::size_t covered = 0;
                    std::vector<Rank> seq;
                    for (Rank t : encoded)
                    {
                        seq.push_back(t);
                        covered += dec_.at(t).size();
                        if (covered >= unstable_bytes.size())
                            break;
                    }
                    completions.push_back(std::move(seq));
                }
            }

            // 3) trailing incomplete UTF-8 quick-fix (align with Rust behavior)
            if (unstable_bytes.size() > 1)
            {
                const U8 *data = unstable_bytes.data();
                std::size_t n = unstable_bytes.size();
                // Determine trailing continuation bytes
                std::size_t cont = 0;
                std::size_t pos = n;
                while (pos > 0 && (data[pos - 1] & 0xC0) == 0x80)
                {
                    --pos;
                    ++cont;
                }
                // Find start of last codepoint candidate
                std::size_t start_cp = pos ? pos - 1 : 0;
                if (pos > 0)
                {
                    unsigned char lead = data[start_cp];
                    std::size_t need = 0;
                    if ((lead & 0x80) == 0x00)
                        need = 0; // 1-byte ASCII
                    else if ((lead & 0xE0) == 0xC0)
                        need = 1; // 2-byte
                    else if ((lead & 0xF0) == 0xE0)
                        need = 2; // 3-byte
                    else if ((lead & 0xF8) == 0xF0)
                        need = 3; // 4-byte
                    else
                        need = cont + 1; // invalid start ensures mismatch
                    if (need == cont)
                    {
                        // Last codepoint is valid and ends at n
                        try
                        {
                            auto cp_start_it = unstable_bytes.begin() + static_cast<std::ptrdiff_t>(start_cp);
                            uint32_t cp = utf8::peek_next(cp_start_it, unstable_bytes.end());
                            bool is_space = (cp == ' ' || cp == '\n' || cp == '\t' || cp == '\r' || cp == 0x0C || cp == 0x0B);
                            if (is_space && start_cp > 0)
                            {
                                auto ra = byte_pair_encode(data, start_cp, encoder_);
                                auto rb = byte_pair_encode(data + start_cp, n - start_cp, encoder_);
                                ra.insert(ra.end(), rb.begin(), rb.end());
                                completions.push_back(std::move(ra));
                            }
                        }
                        catch (...)
                        {
                            // Ignore decoding errors; no quick-fix
                        }
                    }
                }
            }

            std::sort(completions.begin(), completions.end());
            completions.erase(std::unique(completions.begin(), completions.end()), completions.end());
            return {tokens, completions};
        }

        // Single-piece helpers
        std::vector<Rank> encode_single_piece(const U8 *bytes, std::size_t len) const
        {
            auto it = encoder_.find(lookup_vec(bytes, 0, len));
            if (it == encoder_.end())
                return byte_pair_encode(bytes, len, encoder_);
            return std::vector<Rank>{it->second};
        }
        Rank encode_single_token(const U8 *bytes, std::size_t len) const
        {
            auto it = encoder_.find(lookup_vec(bytes, 0, len));
            if (it != encoder_.end())
                return it->second;
            if (utf8::is_valid(bytes, bytes + len))
            {
                std::string s(reinterpret_cast<const char *>(bytes), len);
                auto it2 = special_enc_.find(s);
                if (it2 != special_enc_.end())
                    return it2->second;
            }
            throw std::out_of_range("encode_single_token: piece not found");
        }

    private:
        EncoderMap encoder_;
        SpecialEncMap special_enc_;
        DecoderMap dec_;
        SpecialDecMap special_dec_;
        Pcre2Regex regex_;
        Pcre2Regex special_regex_;
        std::vector<Pcre2Regex> regex_tls_;
        std::vector<Pcre2Regex> special_regex_tls_;
        std::vector<U8Vec> sorted_token_bytes_;

        const Pcre2Regex &get_tl_regex_() const {
            static thread_local std::size_t idx = hash_current_thread();
            return regex_tls_[idx];
        }
        const Pcre2Regex &get_tl_special_regex_() const {
            static thread_local std::size_t idx = hash_current_thread();
            return special_regex_tls_[idx];
        }

        void build_regex_(const std::string &pattern)
        {
            // PCRE2_UTF enables UTF handling in patterns like \b, \w, etc., mirroring fancy_regex usage.
            regex_ = Pcre2Regex(pattern, PCRE2_UTF | PCRE2_UCP);
        }
        void build_special_regex_()
        {
            std::string joined;
            bool first = true;
            for (auto &kv : special_enc_)
            {
                if (!first)
                    joined += "|";
                first = false;
                joined += regex_escape(kv.first);
            }
            if (joined.empty())
                joined = "(?!)";
            special_regex_ = Pcre2Regex(joined, PCRE2_UTF | PCRE2_UCP);
        }
        void build_decoders_()
        {
            for (const auto &kv : encoder_)
                dec_.emplace(kv.second, kv.first);
            if (dec_.size() != encoder_.size())
            {
                throw std::runtime_error("Encoder and decoder must be of equal length (duplicate indices?)");
            }
            for (const auto &kv : special_enc_)
                special_dec_.emplace(kv.second, U8Vec(kv.first.begin(), kv.first.end()));
        }
        void build_sorted_token_bytes_()
        {
            sorted_token_bytes_.reserve(encoder_.size());
            for (const auto &kv : encoder_)
                sorted_token_bytes_.push_back(kv.first);
            std::sort(sorted_token_bytes_.begin(), sorted_token_bytes_.end());
        }

        void increase_last_piece_len_(std::vector<Rank> &tokens, std::size_t &last_len) const
        {
            auto all_space = [&](Rank t) -> bool
            {
                auto it = dec_.find(t);
                if (it == dec_.end())
                    return false;
                const auto &b = it->second;
                for (auto rit = b.rbegin(); rit != b.rend(); ++rit)
                {
                    if (!(*rit == ' ' || *rit == '\n' || *rit == '\t'))
                        return false;
                }
                return true;
            };
            if (last_len > 0 && all_space(tokens[tokens.size() - last_len]))
            {
                while (last_len < tokens.size() && all_space(tokens[tokens.size() - last_len - 1]))
                    ++last_len;
            }
            if (last_len > tokens.size())
                last_len = tokens.size();
        }
    };

} // namespace tiktoken
