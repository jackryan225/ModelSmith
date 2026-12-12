#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace inkling2 {

// Zero-cost CPU suffix-lookup (n-gram) proposal cache for copy/edit/rewriting spans.
// Inspired by mlx-dspark/lookup.py. Strictly lossless under target verification.
class SuffixLookupCache {
public:
    explicit SuffixLookupCache(int min_n = 3, int max_n = 4, int base_draft = 7, int max_long_draft = 16)
        : min_n_(std::max(1, min_n)),
          max_n_(std::max(min_n_, max_n)),
          base_draft_(std::max(1, base_draft)),
          max_long_draft_(std::max(base_draft_, max_long_draft)) {}

    void reset() {
        tokens_.clear();
        index_.clear();
        fail_streak_ = 0;
        rounds_since_long_ = 0;
    }

    void extend(const int32_t* tokens, size_t count) {
        tokens_.reserve(tokens_.size() + count);
        for (size_t i = 0; i < count; ++i) {
            tokens_.push_back(tokens[i]);
            const int32_t end = static_cast<int32_t>(tokens_.size());
            for (int n = min_n_; n <= max_n_; ++n) {
                if (end >= n) {
                    const uint64_t key = hash_ngram(tokens_.data() + (end - n), n);
                    auto& entry = index_[key];
                    entry.prev = entry.latest;
                    entry.latest = end;
                }
            }
        }
    }

    void extend(const std::vector<int32_t>& tokens) { extend(tokens.data(), tokens.size()); }

    std::vector<int32_t> propose(int max_tokens, int* matched_context_out = nullptr) const {
        if (matched_context_out) *matched_context_out = 0;
        if (max_tokens <= 0) return {};
        const int32_t end = static_cast<int32_t>(tokens_.size());
        const bool allow_long = (fail_streak_ < 2) || (rounds_since_long_ >= 8);

        for (int n = max_n_; n >= min_n_; --n) {
            if (end < n) continue;
            const uint64_t key = hash_ngram(tokens_.data() + (end - n), n);
            auto it = index_.find(key);
            if (it == index_.end()) continue;
            const int32_t pos = (it->second.latest != end) ? it->second.latest : it->second.prev;
            if (pos < n || pos >= end) continue;

            // Verify exact match (guard against any 64-bit hash collision)
            bool exact = true;
            for (int k = 0; k < n; ++k) {
                if (tokens_[static_cast<size_t>(pos - n + k)] != tokens_[static_cast<size_t>(end - n + k)]) {
                    exact = false;
                    break;
                }
            }
            if (!exact) continue;

            // Extend match backwards to measure verbatim copy depth
            int matched = n;
            int32_t i = end - n - 1;
            int32_t j = pos - n - 1;
            while (j >= 0 && matched < max_long_draft_ &&
                   tokens_[static_cast<size_t>(i)] == tokens_[static_cast<size_t>(j)]) {
                ++matched;
                --i;
                --j;
            }
            if (matched_context_out) *matched_context_out = matched;

            int cap = base_draft_;
            if (allow_long && matched >= 8) {
                cap = std::min(max_long_draft_, 2 * matched);
            }
            cap = std::min(cap, max_tokens);
            const int avail = end - pos;
            const int take = std::min(cap, avail);
            if (take <= 0) continue;

            return std::vector<int32_t>(tokens_.begin() + pos, tokens_.begin() + pos + take);
        }
        return {};
    }

    void record_verification(int drafted, int accepted) {
        if (drafted <= base_draft_) {
            ++rounds_since_long_;
            return;
        }
        fail_streak_ = (2 * accepted < drafted) ? (fail_streak_ + 1) : 0;
        rounds_since_long_ = 0;
    }

    size_t length() const { return tokens_.size(); }

private:
    struct PairPos {
        int32_t prev = -1;
        int32_t latest = -1;
    };

    static uint64_t hash_ngram(const int32_t* p, int n) {
        uint64_t h = static_cast<uint64_t>(n) * 0x9e3779b97f4a7c15ULL;
        for (int i = 0; i < n; ++i) {
            uint64_t x = static_cast<uint64_t>(static_cast<uint32_t>(p[i])) + 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            h ^= x ^ (x >> 31);
            h = (h << 13) | (h >> 51);
            h *= 0x517cc1b727220a95ULL;
        }
        return h;
    }

    int min_n_;
    int max_n_;
    int base_draft_;
    int max_long_draft_;
    int fail_streak_ = 0;
    int rounds_since_long_ = 0;
    std::vector<int32_t> tokens_;
    std::unordered_map<uint64_t, PairPos> index_;
};

}  // namespace inkling2
