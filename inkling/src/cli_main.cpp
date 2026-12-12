// inkling2-metal-turbo: Bare-metal C++20 / ObjC++ / Metal 4.0 inference engine
// for thinkingmachines/Inkling-2-Mini + incoai/Inkling-2-Mini-DFlash2 on Apple M5 Silicon.
//
// Features:
//   - Zero-copy mmap NVFP4 (L0..19) & MXFP8 (L20..23) MoE + Metal 4.0 NAX Q8G64 dense linears
//   - Standalone Metal 4.0 DFlash 2 drafter (Q6 / Hybrid-Q4 / Backbone-Q4 / Full-Q4) with
//     zero-reduce In-TG Split-K, fused SwiGLU-Q8, 2-bit screened LM head, and 7x16x16 lattice
//   - Mathematically exact Leviathan (2023) & SpecInfer (2024) lossless stochastic rejection sampling
//   - Optional zero-cost CPU 3-tier SuffixLookupCache + AdaptiveTreePolicy
//   - Optional DSpark drafter & external MoE prefill hook when compiled with -DENABLE_DSPARK

#include "inkling2/adaptive_policy.hpp"
#include "inkling2/config.hpp"
#include "inkling2/engine.hpp"
#include "inkling2/tokenizer.hpp"

#include "dflash2_drafter.hpp"

#ifdef ENABLE_DSPARK
#include "dspark_drafter.hpp"
#include "nax_moe_prefill.hpp"
#else
#include "suffix_lookup.hpp"
#endif

#include <libproc.h>
#include <mach-o/dyld.h>
#include <objc/message.h>
#include <objc/runtime.h>
#include <sys/resource.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

namespace {

constexpr int32_t kTokEndMessage = 200010;
constexpr int32_t kTokEndSampling = 200006;
constexpr int32_t kTokEndOfText = 199999;

inline bool is_stop_token(int32_t tok) noexcept {
    return tok == kTokEndMessage || tok == kTokEndSampling || tok == kTokEndOfText;
}

std::string executable_dir() {
    uint32_t size = 0;
    _NSGetExecutablePath(nullptr, &size);
    if (size == 0) return ".";
    std::string buf(size, '\0');
    if (_NSGetExecutablePath(buf.data(), &size) != 0) return ".";
    std::error_code ec;
    auto p = std::filesystem::weakly_canonical(std::filesystem::path(buf.c_str()), ec);
    if (ec) p = std::filesystem::path(buf.c_str());
    return p.parent_path().string();
}

std::string resolve_metallib(const std::string& explicit_path,
                             const char* filename,
                             const char* subproject_rel) {
    if (!explicit_path.empty()) return explicit_path;
    const std::string exe_dir = executable_dir();
    const std::array<std::filesystem::path, 5> candidates = {
        std::filesystem::path(exe_dir) / filename,
        std::filesystem::path(exe_dir) / ".." / subproject_rel,
        std::filesystem::path("build") / filename,
        std::filesystem::path(subproject_rel),
        std::filesystem::path(filename),
    };
    std::error_code ec;
    for (const auto& c : candidates) {
        if (std::filesystem::exists(c, ec)) return c.string();
    }
    return (std::filesystem::path(exe_dir) / filename).string();
}

std::string env_or_empty(const char* name) {
    const char* v = std::getenv(name);
    return (v && v[0] != '\0') ? std::string(v) : std::string();
}

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double percentile_of(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    if (v.size() == 1) return v[0];
    const double clamped = std::clamp(p, 0.0, 100.0);
    const double pos = (clamped / 100.0) * static_cast<double>(v.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(v.size() - 1, lo + 1);
    const double frac = pos - static_cast<double>(lo);
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    for (unsigned char c : s) {
        switch (c) {
            case '\"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned int>(c));
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

struct MemSnapshot {
    uint64_t rss_bytes = 0;
    uint64_t phys_footprint_bytes = 0;
    uint64_t max_rss_bytes = 0;
    uint64_t metal_allocated_bytes = 0;
};

MemSnapshot sample_memory(void* mtl_device) {
    MemSnapshot m{};
    rusage_info_v4 ri{};
    if (proc_pid_rusage(getpid(), RUSAGE_INFO_V4, reinterpret_cast<rusage_info_t*>(&ri)) == 0) {
        m.rss_bytes = ri.ri_resident_size;
        m.phys_footprint_bytes = std::max(ri.ri_phys_footprint, ri.ri_lifetime_max_phys_footprint);
    }
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0 && ru.ru_maxrss > 0) {
        m.max_rss_bytes = static_cast<uint64_t>(ru.ru_maxrss);
        m.rss_bytes = std::max(m.rss_bytes, m.max_rss_bytes);
    }
    if (mtl_device != nullptr) {
        using MsgSendU64 = uint64_t (*)(id, SEL);
        auto fn = reinterpret_cast<MsgSendU64>(&objc_msgSend);
        m.metal_allocated_bytes = fn(reinterpret_cast<id>(mtl_device), sel_registerName("currentAllocatedSize"));
    }
    return m;
}

std::string read_file_raw(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "Failed to open input file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

std::string format_chat_prompt(const std::string& system_prompt,
                               const std::string& user_prefix,
                               const std::string& body,
                               bool raw_prompt) {
    if (raw_prompt || body.find("<|message_model|>") != std::string::npos) {
        return body;
    }
    std::string prompt;
    if (!system_prompt.empty()) {
        prompt += "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>";
    }
    prompt += "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
              "<|message_user|><|content_text|>" + user_prefix + body + "<|end_message|>"
              "<|message_model|><|content_text|>";
    return prompt;
}

std::vector<uint64_t> parse_u64_csv(const std::string& csv) {
    std::vector<uint64_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(std::stoull(item.substr(a, b - a)));
    }
    return out;
}

std::vector<std::string> parse_string_csv(const std::string& csv) {
    std::vector<std::string> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        size_t a = 0;
        while (a < item.size() && std::isspace(static_cast<unsigned char>(item[a]))) ++a;
        size_t b = item.size();
        while (b > a && std::isspace(static_cast<unsigned char>(item[b - 1]))) --b;
        if (b > a) out.push_back(item.substr(a, b - a));
    }
    return out;
}

std::string read_file_text(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        std::fprintf(stderr, "Failed to open input file: %s\n", path.c_str());
        std::exit(1);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    std::string s = ss.str();
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
    size_t start = 0;
    while (start < s.size() && (s[start] == '\n' || s[start] == '\r' || s[start] == ' ')) ++start;
    return s.substr(start);
}

void write_file_text(const std::string& path, const std::string& content) {
    std::ofstream f(path);
    if (!f) {
        std::fprintf(stderr, "Failed to write output file: %s\n", path.c_str());
        std::exit(1);
    }
    f << content;
}

int count_words(const std::string& s) {
    std::istringstream iss(s);
    std::string w;
    int n = 0;
    while (iss >> w) ++n;
    return n;
}

std::string trim_whitespace(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    size_t b = s.size();
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

struct TargetDist {
    int count = 0;
    std::vector<int32_t> ids;
    std::vector<double> probs;

    double prob_of(int32_t tok) const noexcept {
        for (int i = 0; i < count; ++i) {
            if (ids[static_cast<size_t>(i)] == tok) return probs[static_cast<size_t>(i)];
        }
        return 0.0;
    }

    int32_t sample(std::mt19937_64& rng) const {
        if (count <= 0) return 0;
        if (count == 1) return ids[0];
        std::uniform_real_distribution<double> uni(0.0, 1.0);
        const double r = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < count; ++i) {
            acc += probs[static_cast<size_t>(i)];
            if (acc >= r) return ids[static_cast<size_t>(i)];
        }
        return ids[static_cast<size_t>(count - 1)];
    }
};

// ---------------------------------------------------------------------------
// Fast Exact Logit Sampler (Full + GPU-Sparse Zero-Copy Fast Path + Exact Dist)
// ---------------------------------------------------------------------------
class FastExactSampler {
public:
    FastExactSampler() {
        candidates_.reserve(4096);
        cand_vals_.reserve(4096);
        probs_.reserve(512);
    }

    void compute_target_dist(
        const inkling2::SparseLogitsView& sp,
        int row,
        bool use_sparse,
        const float* fallback_logits,
        const std::vector<int32_t>& gen_base,
        const std::vector<int32_t>& gen_extra,
        float temperature,
        float top_p,
        float min_p,
        int top_k,
        float rep_penalty,
        TargetDist& out) {
        const uint32_t cnt = (use_sparse && sp.counts != nullptr) ? sp.counts[row] : (sp.max_per_row + 1u);
        if (use_sparse && cnt > 0u && cnt <= sp.max_per_row && rep_penalty <= 1.0f) {
            const int32_t* ids = sp.ids + static_cast<size_t>(row) * sp.max_per_row;
            const float* vals = sp.vals + static_cast<size_t>(row) * sp.max_per_row;
            const int m = static_cast<int>(cnt);
            const bool has_top_k = (top_k > 0);
            const int k = has_top_k ? std::min(inkling2::kVocabSize, top_k) : inkling2::kVocabSize;

            if (temperature <= 1e-5f) {
                int best = 0;
                for (int i = 1; i < m; ++i) {
                    if (vals[i] > vals[best] || (vals[i] == vals[best] && ids[i] < ids[best])) best = i;
                }
                out.count = 1;
                out.ids.resize(1); out.probs.resize(1);
                out.ids[0] = ids[best]; out.probs[0] = 1.0;
                return;
            }
            if (min_p > 0.0f || !has_top_k || m >= k) {
                candidates_.resize(static_cast<size_t>(m));
                for (int i = 0; i < m; ++i) candidates_[static_cast<size_t>(i)] = i;
                const int keep_k = has_top_k ? std::min(m, k) : m;
                auto cmp = [&](int32_t a, int32_t b) {
                    const float la = vals[a];
                    const float lb = vals[b];
                    return (la != lb) ? (la > lb) : (ids[a] < ids[b]);
                };
                if (m > keep_k) {
                    std::partial_sort(candidates_.begin(), candidates_.begin() + keep_k, candidates_.end(), cmp);
                } else {
                    std::sort(candidates_.begin(), candidates_.end(), cmp);
                }
                const float inv_t = 1.0f / temperature;
                const float top_lg = vals[candidates_[0]];
                probs_.resize(static_cast<size_t>(keep_k));
                double sum_p = 0.0;
                for (int i = 0; i < keep_k; ++i) {
                    const double p = std::exp(static_cast<double>((vals[candidates_[static_cast<size_t>(i)]] - top_lg) * inv_t));
                    probs_[static_cast<size_t>(i)] = p;
                    sum_p += p;
                }
                int active = keep_k;
                if (min_p > 0.0f) {
                    const double min_thresh = static_cast<double>(min_p) * probs_[0];
                    double filtered_sum = 0.0;
                    active = 0;
                    for (int i = 0; i < keep_k; ++i) {
                        if (i == 0 || probs_[static_cast<size_t>(i)] >= min_thresh) {
                            filtered_sum += probs_[static_cast<size_t>(i)];
                            active = i + 1;
                        } else {
                            break;
                        }
                    }
                    sum_p = filtered_sum;
                }
                double cum = 0.0;
                int keep = 0;
                const double cutoff = static_cast<double>(top_p) * sum_p;
                for (int i = 0; i < active; ++i) {
                    cum += probs_[static_cast<size_t>(i)];
                    keep = i + 1;
                    if (cum >= cutoff) break;
                }
                const double inv_cum = 1.0 / std::max(cum, 1e-30);
                out.count = keep;
                out.ids.resize(static_cast<size_t>(keep));
                out.probs.resize(static_cast<size_t>(keep));
                for (int i = 0; i < keep; ++i) {
                    out.ids[static_cast<size_t>(i)] = ids[candidates_[static_cast<size_t>(i)]];
                    out.probs[static_cast<size_t>(i)] = probs_[static_cast<size_t>(i)] * inv_cum;
                }
                return;
            }
        }

        // Exact dense fallback
        const int n = inkling2::kVocabSize;
        const float* logits = fallback_logits;
        if (rep_penalty > 1.0f && (!gen_base.empty() || !gen_extra.empty())) {
            rep_buf_.assign(fallback_logits, fallback_logits + n);
            const size_t total = gen_base.size() + gen_extra.size();
            const size_t start = total > 256 ? total - 256 : 0;
            seen_.clear();
            for (size_t i = start; i < total; ++i) {
                const int32_t tid = (i < gen_base.size()) ? gen_base[i] : gen_extra[i - gen_base.size()];
                seen_.insert(tid);
            }
            for (int32_t tid : seen_) {
                if (tid >= 0 && tid < n) {
                    float& lg = rep_buf_[static_cast<size_t>(tid)];
                    lg = (lg < 0.0f) ? (lg * rep_penalty) : (lg / rep_penalty);
                }
            }
            logits = rep_buf_.data();
        }
        if (temperature <= 1e-5f) {
            int32_t best = 0;
            float best_v = logits[0];
            for (int i = 1; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] > best_v) {
                    best_v = logits[static_cast<size_t>(i)];
                    best = i;
                }
            }
            out.count = 1;
            out.ids.resize(1); out.probs.resize(1);
            out.ids[0] = best; out.probs[0] = 1.0;
            return;
        }
        float max_lg = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[static_cast<size_t>(i)] > max_lg) max_lg = logits[static_cast<size_t>(i)];
        }
        const bool has_top_k = (top_k > 0);
        const int k = has_top_k ? std::min(n, top_k) : n;
        candidates_.clear();
        if (min_p > 0.0f) {
            const float min_lg_thresh = max_lg + temperature * std::log(min_p) - 1e-3f;
            for (int i = 0; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] >= min_lg_thresh) candidates_.push_back(i);
            }
        } else {
            const float soft_thresh = max_lg - 16.0f * temperature;
            for (int i = 0; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] >= soft_thresh) candidates_.push_back(i);
            }
            if (has_top_k && static_cast<int>(candidates_.size()) < k) {
                candidates_.resize(static_cast<size_t>(n));
                std::iota(candidates_.begin(), candidates_.end(), 0);
            }
        }
        const int m = static_cast<int>(candidates_.size());
        const int keep_k = has_top_k ? std::min(m, k) : m;
        auto cmp = [&](int32_t a, int32_t b) {
            const float la = logits[static_cast<size_t>(a)];
            const float lb = logits[static_cast<size_t>(b)];
            return (la != lb) ? (la > lb) : (a < b);
        };
        if (m > keep_k) {
            std::partial_sort(candidates_.begin(), candidates_.begin() + keep_k, candidates_.end(), cmp);
        } else {
            std::sort(candidates_.begin(), candidates_.end(), cmp);
        }
        const float inv_t = 1.0f / temperature;
        const float top_lg = logits[static_cast<size_t>(candidates_[0])];
        probs_.resize(static_cast<size_t>(keep_k));
        double sum_p = 0.0;
        for (int i = 0; i < keep_k; ++i) {
            const double p = std::exp(
                static_cast<double>((logits[static_cast<size_t>(candidates_[static_cast<size_t>(i)])] - top_lg) * inv_t));
            probs_[static_cast<size_t>(i)] = p;
            sum_p += p;
        }
        int active = keep_k;
        if (min_p > 0.0f) {
            const double min_thresh = static_cast<double>(min_p) * probs_[0];
            double filtered_sum = 0.0;
            active = 0;
            for (int i = 0; i < keep_k; ++i) {
                if (i == 0 || probs_[static_cast<size_t>(i)] >= min_thresh) {
                    filtered_sum += probs_[static_cast<size_t>(i)];
                    active = i + 1;
                } else {
                    break;
                }
            }
            sum_p = filtered_sum;
        }
        double cum = 0.0;
        int keep = 0;
        const double cutoff = static_cast<double>(top_p) * sum_p;
        for (int i = 0; i < active; ++i) {
            cum += probs_[static_cast<size_t>(i)];
            keep = i + 1;
            if (cum >= cutoff) break;
        }
        const double inv_cum = 1.0 / std::max(cum, 1e-30);
        out.count = keep;
        out.ids.resize(static_cast<size_t>(keep));
        out.probs.resize(static_cast<size_t>(keep));
        for (int i = 0; i < keep; ++i) {
            out.ids[static_cast<size_t>(i)] = candidates_[static_cast<size_t>(i)];
            out.probs[static_cast<size_t>(i)] = probs_[static_cast<size_t>(i)] * inv_cum;
        }
    }

    int32_t sample_sparse(
        const inkling2::SparseLogitsView& sp,
        int row,
        const float* fallback_logits,
        const std::vector<int32_t>& gen_base,
        const std::vector<int32_t>& gen_extra,
        float temperature,
        float top_p,
        float min_p,
        int top_k,
        float rep_penalty,
        std::mt19937_64& rng) {
        const uint32_t cnt = (sp.counts != nullptr) ? sp.counts[row] : (sp.max_per_row + 1u);
        if (cnt == 0u || cnt > sp.max_per_row || rep_penalty > 1.0f) {
            return sample_dense(fallback_logits, gen_base, gen_extra,
                                temperature, top_p, min_p, top_k, rep_penalty, rng);
        }
        const int32_t* ids = sp.ids + static_cast<size_t>(row) * sp.max_per_row;
        const float* vals = sp.vals + static_cast<size_t>(row) * sp.max_per_row;
        const int m = static_cast<int>(cnt);
        const bool has_top_k = (top_k > 0);
        const int k = has_top_k ? std::min(inkling2::kVocabSize, top_k) : inkling2::kVocabSize;

        if (temperature <= 1e-5f) {
            int best = 0;
            for (int i = 1; i < m; ++i) {
                if (vals[i] > vals[best] || (vals[i] == vals[best] && ids[i] < ids[best])) best = i;
            }
            return ids[best];
        }

        if (min_p <= 0.0f && has_top_k && m < k) {
            return sample_dense(fallback_logits, gen_base, gen_extra,
                                temperature, top_p, min_p, top_k, rep_penalty, rng);
        }

        candidates_.resize(static_cast<size_t>(m));
        for (int i = 0; i < m; ++i) candidates_[static_cast<size_t>(i)] = i;
        const int keep_k = has_top_k ? std::min(m, k) : m;
        auto cmp = [&](int32_t a, int32_t b) {
            const float la = vals[a];
            const float lb = vals[b];
            return (la != lb) ? (la > lb) : (ids[a] < ids[b]);
        };
        if (m > keep_k) {
            std::partial_sort(candidates_.begin(), candidates_.begin() + keep_k, candidates_.end(), cmp);
        } else {
            std::sort(candidates_.begin(), candidates_.end(), cmp);
        }

        const float inv_t = 1.0f / temperature;
        const float top_lg = vals[candidates_[0]];
        probs_.resize(static_cast<size_t>(keep_k));
        double sum_p = 0.0;
        for (int i = 0; i < keep_k; ++i) {
            const double p = std::exp(static_cast<double>((vals[candidates_[static_cast<size_t>(i)]] - top_lg) * inv_t));
            probs_[static_cast<size_t>(i)] = p;
            sum_p += p;
        }

        int active = keep_k;
        if (min_p > 0.0f) {
            const double min_thresh = static_cast<double>(min_p) * probs_[0];
            double filtered_sum = 0.0;
            active = 0;
            for (int i = 0; i < keep_k; ++i) {
                if (i == 0 || probs_[static_cast<size_t>(i)] >= min_thresh) {
                    filtered_sum += probs_[static_cast<size_t>(i)];
                    active = i + 1;
                } else {
                    break;
                }
            }
            sum_p = filtered_sum;
        }

        double cum = 0.0;
        int keep = 0;
        const double cutoff = static_cast<double>(top_p) * sum_p;
        for (int i = 0; i < active; ++i) {
            cum += probs_[static_cast<size_t>(i)];
            keep = i + 1;
            if (cum >= cutoff) break;
        }

        std::uniform_real_distribution<double> uni(0.0, cum);
        const double r = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs_[static_cast<size_t>(i)];
            if (acc >= r) return ids[candidates_[static_cast<size_t>(i)]];
        }
        return ids[candidates_[static_cast<size_t>(keep - 1)]];
    }

    int32_t sample_dense(
        const float* logits_in,
        const std::vector<int32_t>& gen_base,
        const std::vector<int32_t>& gen_extra,
        float temperature,
        float top_p,
        float min_p,
        int top_k,
        float rep_penalty,
        std::mt19937_64& rng) {
        const int n = inkling2::kVocabSize;
        const float* logits = logits_in;
        if (rep_penalty > 1.0f && (!gen_base.empty() || !gen_extra.empty())) {
            rep_buf_.assign(logits_in, logits_in + n);
            const size_t total = gen_base.size() + gen_extra.size();
            const size_t start = total > 256 ? total - 256 : 0;
            seen_.clear();
            for (size_t i = start; i < total; ++i) {
                const int32_t tid = (i < gen_base.size()) ? gen_base[i] : gen_extra[i - gen_base.size()];
                seen_.insert(tid);
            }
            for (int32_t tid : seen_) {
                if (tid >= 0 && tid < n) {
                    float& lg = rep_buf_[static_cast<size_t>(tid)];
                    lg = (lg < 0.0f) ? (lg * rep_penalty) : (lg / rep_penalty);
                }
            }
            logits = rep_buf_.data();
        }

        if (temperature <= 1e-5f) {
            int32_t best = 0;
            float best_v = logits[0];
            for (int i = 1; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] > best_v) {
                    best_v = logits[static_cast<size_t>(i)];
                    best = i;
                }
            }
            return best;
        }

        float max_lg = logits[0];
        for (int i = 1; i < n; ++i) {
            if (logits[static_cast<size_t>(i)] > max_lg) max_lg = logits[static_cast<size_t>(i)];
        }

        const bool has_top_k = (top_k > 0);
        const int k = has_top_k ? std::min(n, top_k) : n;
        candidates_.clear();
        if (min_p > 0.0f) {
            const float min_lg_thresh = max_lg + temperature * std::log(min_p) - 1e-3f;
            for (int i = 0; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] >= min_lg_thresh) candidates_.push_back(i);
            }
        } else {
            const float soft_thresh = max_lg - 16.0f * temperature;
            for (int i = 0; i < n; ++i) {
                if (logits[static_cast<size_t>(i)] >= soft_thresh) candidates_.push_back(i);
            }
            if (has_top_k && static_cast<int>(candidates_.size()) < k) {
                candidates_.resize(static_cast<size_t>(n));
                std::iota(candidates_.begin(), candidates_.end(), 0);
            }
        }

        const int m = static_cast<int>(candidates_.size());
        const int keep_k = has_top_k ? std::min(m, k) : m;
        auto cmp = [&](int32_t a, int32_t b) {
            const float la = logits[static_cast<size_t>(a)];
            const float lb = logits[static_cast<size_t>(b)];
            return (la != lb) ? (la > lb) : (a < b);
        };
        if (m > keep_k) {
            std::partial_sort(candidates_.begin(), candidates_.begin() + keep_k, candidates_.end(), cmp);
        } else {
            std::sort(candidates_.begin(), candidates_.end(), cmp);
        }

        const float inv_t = 1.0f / temperature;
        const float top_lg = logits[static_cast<size_t>(candidates_[0])];
        probs_.resize(static_cast<size_t>(keep_k));
        double sum_p = 0.0;
        for (int i = 0; i < keep_k; ++i) {
            const double p = std::exp(
                static_cast<double>((logits[static_cast<size_t>(candidates_[static_cast<size_t>(i)])] - top_lg) * inv_t));
            probs_[static_cast<size_t>(i)] = p;
            sum_p += p;
        }

        int active = keep_k;
        if (min_p > 0.0f) {
            const double min_thresh = static_cast<double>(min_p) * probs_[0];
            double filtered_sum = 0.0;
            active = 0;
            for (int i = 0; i < keep_k; ++i) {
                if (i == 0 || probs_[static_cast<size_t>(i)] >= min_thresh) {
                    filtered_sum += probs_[static_cast<size_t>(i)];
                    active = i + 1;
                } else {
                    break;
                }
            }
            sum_p = filtered_sum;
        }

        double cum = 0.0;
        int keep = 0;
        const double cutoff = static_cast<double>(top_p) * sum_p;
        for (int i = 0; i < active; ++i) {
            cum += probs_[static_cast<size_t>(i)];
            keep = i + 1;
            if (cum >= cutoff) break;
        }

        std::uniform_real_distribution<double> uni(0.0, cum);
        const double r = uni(rng);
        double acc = 0.0;
        for (int i = 0; i < keep; ++i) {
            acc += probs_[static_cast<size_t>(i)];
            if (acc >= r) return candidates_[static_cast<size_t>(i)];
        }
        return candidates_[static_cast<size_t>(keep - 1)];
    }

private:
    std::vector<int32_t> candidates_;
    std::vector<float> cand_vals_;
    std::vector<double> probs_;
    std::vector<float> rep_buf_;
    std::unordered_set<int32_t> seen_;
};

// ---------------------------------------------------------------------------
// Drafter Modes & Compact Tree Builder
// ---------------------------------------------------------------------------
enum class DrafterKind {
    DFlash2
#ifdef ENABLE_DSPARK
    , DSpark
#endif
};

enum class DraftMode { Off, Block8, Tree8, Adapt, Adapt16, Tree16 };

const char* drafter_kind_name(DrafterKind k) {
#ifdef ENABLE_DSPARK
    return (k == DrafterKind::DFlash2) ? "dflash2" : "dspark";
#else
    (void)k;
    return "dflash2";
#endif
}

const char* draft_mode_name(DraftMode m) {
    switch (m) {
        case DraftMode::Off: return "off";
        case DraftMode::Block8: return "block8";
        case DraftMode::Tree8: return "tree8";
        case DraftMode::Adapt: return "adapt";
        case DraftMode::Adapt16: return "adapt16";
        case DraftMode::Tree16: return "tree16";
    }
    return "unknown";
}

struct DraftProposalDist {
    int count = 0;
    std::array<int32_t, 16> ids {};
    std::array<float, 16> probs {};
    float chosen_prob = 1.0f;

    double prob_of(int32_t tok) const noexcept {
        for (int i = 0; i < count; ++i) {
            if (ids[static_cast<size_t>(i)] == tok) return static_cast<double>(probs[static_cast<size_t>(i)]);
        }
        return 0.0;
    }
};

struct CompactTree {
    int num_nodes = 0;
    bool is_linear = true;
    bool has_proposals = false;
    std::array<int32_t, 32> token_ids {};
    std::array<int32_t, 32> parent {};
    std::array<int32_t, 32> depth {};
    std::array<uint64_t, 32> mask {};
    std::array<float, 32> node_probs {};
    std::array<DraftProposalDist, 32> proposals {};
};

inline DraftProposalDist make_dirac_proposal(int32_t tok) noexcept {
    DraftProposalDist d{};
    d.count = 1;
    d.ids[0] = tok;
    d.probs[0] = 1.0f;
    d.chosen_prob = 1.0f;
    return d;
}

inline void compute_dflash2_slot_probs(
    const inkling2::DFlash2DraftResult& df,
    int pp,
    int prev_j,
    float temperature,
    float top_p,
    float min_p,
    int top_k,
    bool apply_target_filter,
    std::array<double, 16>& raw_q_by_k) {
    raw_q_by_k.fill(0.0);
    const float* sc = df.edge_scores[pp][pp == 0 ? 0 : prev_j];
    const int32_t* cids = df.cand_ids[pp];

    std::array<int, 16> ord {};
    int valid = 0;
    for (int k = 0; k < 16; ++k) {
        if (cids[k] >= 0 && cids[k] < inkling2::kVocabSize) {
            ord[static_cast<size_t>(valid++)] = k;
        }
    }
    if (valid == 0) return;

    std::sort(ord.begin(), ord.begin() + valid, [&](int a, int b) {
        return (sc[a] != sc[b]) ? (sc[a] > sc[b]) : (cids[a] < cids[b]);
    });

    const int keep_k = (apply_target_filter && top_k > 0) ? std::min(valid, top_k) : valid;
    const float eff_t = std::max(temperature, 1e-4f);
    const float inv_t = 1.0f / eff_t;
    const float mx = sc[ord[0]];

    std::array<double, 16> w {};
    double sum_w = 0.0;
    for (int i = 0; i < keep_k; ++i) {
        const double p = std::exp(static_cast<double>((sc[ord[static_cast<size_t>(i)]] - mx) * inv_t));
        w[static_cast<size_t>(i)] = p;
        sum_w += p;
    }

    int active = keep_k;
    if (apply_target_filter && min_p > 0.0f) {
        const double min_thresh = static_cast<double>(min_p) * w[0];
        double fsum = 0.0;
        active = 0;
        for (int i = 0; i < keep_k; ++i) {
            if (i == 0 || w[static_cast<size_t>(i)] >= min_thresh) {
                fsum += w[static_cast<size_t>(i)];
                active = i + 1;
            } else {
                break;
            }
        }
        sum_w = fsum;
    }

    double cum = 0.0;
    int keep = 0;
    const double cutoff = apply_target_filter ? (static_cast<double>(top_p) * sum_w) : sum_w;
    for (int i = 0; i < active; ++i) {
        cum += w[static_cast<size_t>(i)];
        keep = i + 1;
        if (apply_target_filter && cum >= cutoff) break;
    }

    const double inv_cum = 1.0 / std::max(cum, 1e-30);
    for (int i = 0; i < keep; ++i) {
        raw_q_by_k[static_cast<size_t>(ord[static_cast<size_t>(i)])] = w[static_cast<size_t>(i)] * inv_cum;
    }
}

CompactTree build_stochastic_chain_dflash2(
    int anchor_tok,
    const inkling2::DFlash2DraftResult& df,
    int max_drafts,
    float draft_temp,
    float top_p,
    float min_p,
    int top_k,
    bool apply_target_filter,
    std::mt19937_64& rng) {
    CompactTree out{};
    const int nd = std::clamp(max_drafts, 0, 7);
    out.num_nodes = 1 + nd;
    out.is_linear = true;
    out.has_proposals = true;
    out.token_ids[0] = anchor_tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.mask[0] = 1ull;
    out.node_probs[0] = 1.0f;

    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    int prev_j = 0;
    for (int pp = 0; pp < nd; ++pp) {
        std::array<double, 16> raw_q {};
        compute_dflash2_slot_probs(df, pp, prev_j, draft_temp, top_p, min_p, top_k, apply_target_filter, raw_q);

        DraftProposalDist prop{};
        std::array<int, 16> prop_k {};
        for (int k = 0; k < 16; ++k) {
            if (raw_q[static_cast<size_t>(k)] > 0.0) {
                const int idx = prop.count++;
                prop.ids[static_cast<size_t>(idx)] = df.cand_ids[pp][k];
                prop.probs[static_cast<size_t>(idx)] = static_cast<float>(raw_q[static_cast<size_t>(k)]);
                prop_k[static_cast<size_t>(idx)] = k;
            }
        }
        if (prop.count == 0) {
            out.num_nodes = 1 + pp;
            break;
        }
        double fsum = 0.0;
        for (int i = 0; i < prop.count; ++i) fsum += static_cast<double>(prop.probs[static_cast<size_t>(i)]);
        const double inv_fsum = 1.0 / std::max(fsum, 1e-30);
        for (int i = 0; i < prop.count; ++i) {
            prop.probs[static_cast<size_t>(i)] = static_cast<float>(prop.probs[static_cast<size_t>(i)] * inv_fsum);
        }

        const double u = uni01(rng);
        double acc = 0.0;
        int picked_i = prop.count - 1;
        for (int i = 0; i < prop.count; ++i) {
            acc += static_cast<double>(prop.probs[static_cast<size_t>(i)]);
            if (acc >= u) { picked_i = i; break; }
        }
        const int chosen_k = prop_k[static_cast<size_t>(picked_i)];
        prop.chosen_prob = prop.probs[static_cast<size_t>(picked_i)];

        const int node = pp + 1;
        out.token_ids[static_cast<size_t>(node)] = prop.ids[static_cast<size_t>(picked_i)];
        out.parent[static_cast<size_t>(node)] = node - 1;
        out.depth[static_cast<size_t>(node)] = node;
        out.mask[static_cast<size_t>(node)] = (1ull << static_cast<uint64_t>(node + 1)) - 1ull;
        out.node_probs[static_cast<size_t>(node)] = std::min(0.98f, 0.72f + 0.26f * prop.chosen_prob);
        out.proposals[static_cast<size_t>(node)] = prop;
        prev_j = chosen_k;
    }
    return out;
}

CompactTree build_stochastic_tree_dflash2(
    int anchor_tok,
    const inkling2::DFlash2DraftResult& df,
    int max_nodes,
    int max_depth_allowed,
    float draft_temp,
    float top_p,
    float min_p,
    int top_k,
    bool apply_target_filter,
    int max_branch,
    float branch_beta,
    const inkling2::AdaptiveTreePolicy* policy,
    std::mt19937_64& rng) {
    const int cap = std::clamp(max_nodes, 2, 32);
    const int max_d = std::clamp(max_depth_allowed, 1, 7);
    const int max_br = std::clamp(max_branch, 1, 16);

    CompactTree out{};
    out.has_proposals = true;
    out.num_nodes = 1;
    out.is_linear = true;
    out.token_ids[0] = anchor_tok;
    out.parent[0] = -1;
    out.depth[0] = 0;
    out.mask[0] = 1ull;
    out.node_probs[0] = 1.0f;

    struct NodeState {
        int cand_k = 0;
        double cum_reach = 1.0;
        uint16_t used_mask = 0;
        int n_children = 0;
        double rem_mass = 1.0;
        bool q_computed = false;
        std::array<double, 16> raw_q {};
    };
    std::array<NodeState, 32> st {};
    auto ensure_q = [&](int u) {
        if (st[static_cast<size_t>(u)].q_computed) return;
        const int d = out.depth[static_cast<size_t>(u)];
        if (d < max_d) {
            compute_dflash2_slot_probs(df, d, st[static_cast<size_t>(u)].cand_k,
                                       draft_temp, top_p, min_p, top_k, apply_target_filter,
                                       st[static_cast<size_t>(u)].raw_q);
            double m = 0.0;
            for (int k = 0; k < 16; ++k) m += st[static_cast<size_t>(u)].raw_q[static_cast<size_t>(k)];
            st[static_cast<size_t>(u)].rem_mass = m;
        } else {
            st[static_cast<size_t>(u)].rem_mass = 0.0;
        }
        st[static_cast<size_t>(u)].q_computed = true;
    };

    ensure_q(0);
    std::uniform_real_distribution<double> uni01(0.0, 1.0);
    std::array<double, 32> cum_cal {};
    cum_cal[0] = 1.0;

    while (out.num_nodes < cap) {
        int best_u = -1;
        double best_score = -1.0;
        for (int u = 0; u < out.num_nodes; ++u) {
            if (out.depth[static_cast<size_t>(u)] >= max_d) continue;
            auto& su = st[static_cast<size_t>(u)];
            if (su.n_children >= max_br) continue;
            ensure_q(u);
            if (su.rem_mass <= 1e-6) continue;
            const double sc = (su.n_children == 0)
                ? su.cum_reach
                : (su.cum_reach * static_cast<double>(branch_beta) * su.rem_mass);
            if (sc > best_score) {
                best_score = sc;
                best_u = u;
            }
        }
        if (best_u < 0) break;

        auto& su = st[static_cast<size_t>(best_u)];
        const int pp = out.depth[static_cast<size_t>(best_u)];
        DraftProposalDist prop{};
        std::array<int, 16> prop_k {};
        const double inv_rem = 1.0 / std::max(su.rem_mass, 1e-30);
        for (int k = 0; k < 16; ++k) {
            if (su.used_mask & (1u << static_cast<uint16_t>(k))) continue;
            const double p = su.raw_q[static_cast<size_t>(k)] * inv_rem;
            if (p > 0.0) {
                const int idx = prop.count++;
                prop.ids[static_cast<size_t>(idx)] = df.cand_ids[pp][k];
                prop.probs[static_cast<size_t>(idx)] = static_cast<float>(p);
                prop_k[static_cast<size_t>(idx)] = k;
            }
        }
        if (prop.count == 0) {
            su.rem_mass = 0.0;
            continue;
        }
        double fsum = 0.0;
        for (int i = 0; i < prop.count; ++i) fsum += static_cast<double>(prop.probs[static_cast<size_t>(i)]);
        const double inv_fsum = 1.0 / std::max(fsum, 1e-30);
        for (int i = 0; i < prop.count; ++i) {
            prop.probs[static_cast<size_t>(i)] = static_cast<float>(prop.probs[static_cast<size_t>(i)] * inv_fsum);
        }

        const double u_rand = uni01(rng);
        double acc = 0.0;
        int picked_i = prop.count - 1;
        for (int i = 0; i < prop.count; ++i) {
            acc += static_cast<double>(prop.probs[static_cast<size_t>(i)]);
            if (acc >= u_rand) { picked_i = i; break; }
        }
        const int chosen_k = prop_k[static_cast<size_t>(picked_i)];
        prop.chosen_prob = prop.probs[static_cast<size_t>(picked_i)];
        const double chosen_raw = su.raw_q[static_cast<size_t>(chosen_k)];

        const int my_idx = out.num_nodes++;
        out.token_ids[static_cast<size_t>(my_idx)] = prop.ids[static_cast<size_t>(picked_i)];
        out.parent[static_cast<size_t>(my_idx)] = best_u;
        out.depth[static_cast<size_t>(my_idx)] = pp + 1;
        out.mask[static_cast<size_t>(my_idx)] = out.mask[static_cast<size_t>(best_u)] | (1ull << static_cast<uint64_t>(my_idx));
        if (best_u != my_idx - 1) out.is_linear = false;

        const float est_acc = (su.n_children == 0)
            ? std::min(0.98f, 0.72f + 0.26f * prop.chosen_prob)
            : std::min(0.95f, branch_beta * static_cast<float>(chosen_raw));
        out.node_probs[static_cast<size_t>(my_idx)] = est_acc;
        out.proposals[static_cast<size_t>(my_idx)] = prop;

        st[static_cast<size_t>(my_idx)].cand_k = chosen_k;
        st[static_cast<size_t>(my_idx)].cum_reach = (su.n_children == 0)
            ? (su.cum_reach * static_cast<double>(est_acc))
            : (su.cum_reach * static_cast<double>(branch_beta) * chosen_raw);

        const double cal_edge = policy ? policy->calibrate_prob(est_acc) : static_cast<double>(est_acc);
        cum_cal[static_cast<size_t>(my_idx)] = cum_cal[static_cast<size_t>(best_u)] * cal_edge;

        su.used_mask |= static_cast<uint16_t>(1u << static_cast<uint16_t>(chosen_k));
        su.rem_mass = std::max(0.0, su.rem_mass - chosen_raw);
        su.n_children += 1;
    }

    if (policy && out.num_nodes > 1) {
        const int trimmed = policy->choose_tree_size(cum_cal.data(), out.num_nodes);
        out.num_nodes = std::clamp(trimmed, 2, out.num_nodes);
        out.is_linear = true;
        for (int k = 1; k < out.num_nodes; ++k) {
            if (out.parent[static_cast<size_t>(k)] != k - 1) { out.is_linear = false; break; }
        }
    }
    return out;
}

// Statistical self-test proving 100% exact marginal target distribution for both
// Linear Leviathan (B=1) and Multi-Child SpecInfer Tree Verification (B=3).
bool run_leviathan_self_test() {
    std::mt19937_64 rng(12345);
    const std::array<double, 8> p_true = {0.32, 0.24, 0.16, 0.10, 0.08, 0.05, 0.03, 0.02};
    const std::array<double, 8> q_base = {0.20, 0.30, 0.12, 0.18, 0.04, 0.10, 0.05, 0.01};
    const int kTrials = 250000;
    std::uniform_real_distribution<double> uni01(0.0, 1.0);

    for (int num_children : {1, 3}) {
        std::array<int64_t, 8> counts {};
        int64_t accepts = 0;
        for (int t = 0; t < kTrials; ++t) {
            std::array<int, 3> drawn_tok {};
            std::array<DraftProposalDist, 3> props {};
            uint16_t used = 0;
            double rem = 1.0;
            for (int b = 0; b < num_children; ++b) {
                DraftProposalDist prop{};
                for (int k = 0; k < 8; ++k) {
                    if (used & (1u << k)) continue;
                    const int idx = prop.count++;
                    prop.ids[static_cast<size_t>(idx)] = k;
                    prop.probs[static_cast<size_t>(idx)] = static_cast<float>(q_base[static_cast<size_t>(k)] / rem);
                }
                const double u = uni01(rng);
                double acc = 0.0;
                int pick = prop.count - 1;
                for (int i = 0; i < prop.count; ++i) {
                    acc += static_cast<double>(prop.probs[static_cast<size_t>(i)]);
                    if (acc >= u) { pick = i; break; }
                }
                const int tok = prop.ids[static_cast<size_t>(pick)];
                prop.chosen_prob = prop.probs[static_cast<size_t>(pick)];
                drawn_tok[static_cast<size_t>(b)] = tok;
                props[static_cast<size_t>(b)] = prop;
                used |= static_cast<uint16_t>(1u << tok);
                rem -= q_base[static_cast<size_t>(tok)];
            }

            TargetDist r;
            r.count = 8;
            r.ids.resize(8);
            r.probs.resize(8);
            for (int k = 0; k < 8; ++k) {
                r.ids[static_cast<size_t>(k)] = k;
                r.probs[static_cast<size_t>(k)] = p_true[static_cast<size_t>(k)];
            }

            int emitted = -1;
            for (int b = 0; b < num_children; ++b) {
                const int tok = drawn_tok[static_cast<size_t>(b)];
                const double pc = r.prob_of(tok);
                const double qc = static_cast<double>(props[static_cast<size_t>(b)].chosen_prob);
                const double ap = (qc > 0.0) ? std::min(1.0, pc / qc) : 0.0;
                if (uni01(rng) < ap) {
                    emitted = tok;
                    accepts += 1;
                    break;
                }
                double sres = 0.0;
                for (int i = 0; i < r.count; ++i) {
                    const double diff = r.probs[static_cast<size_t>(i)] - props[static_cast<size_t>(b)].prob_of(r.ids[static_cast<size_t>(i)]);
                    r.probs[static_cast<size_t>(i)] = (diff > 0.0) ? diff : 0.0;
                    sres += r.probs[static_cast<size_t>(i)];
                }
                if (sres <= 1e-15) { emitted = tok; accepts += 1; break; }
                const double inv = 1.0 / sres;
                for (int i = 0; i < r.count; ++i) r.probs[static_cast<size_t>(i)] *= inv;
            }
            if (emitted < 0) emitted = r.sample(rng);
            counts[static_cast<size_t>(emitted)] += 1;
        }
        double chi2 = 0.0;
        double max_abs_err = 0.0;
        for (int k = 0; k < 8; ++k) {
            const double exp_c = p_true[static_cast<size_t>(k)] * kTrials;
            const double diff = static_cast<double>(counts[static_cast<size_t>(k)]) - exp_c;
            chi2 += (diff * diff) / exp_c;
            max_abs_err = std::max(max_abs_err, std::abs(static_cast<double>(counts[static_cast<size_t>(k)]) / kTrials - p_true[static_cast<size_t>(k)]));
        }
        const double acc_rate = static_cast<double>(accepts) / kTrials;
        std::printf("[self-test-leviathan] B=%d children: trials=%d accept_rate=%.4f max_abs_err=%.5f chi2(df=7)=%.2f -> %s\n",
                    num_children, kTrials, acc_rate, max_abs_err, chi2, (chi2 < 24.32 && max_abs_err < 0.003) ? "PASS" : "FAIL");
        if (!(chi2 < 24.32 && max_abs_err < 0.003)) return false;
    }
    return true;
}

#ifdef ENABLE_DSPARK
CompactTree build_compact_tree_dspark(
    const inkling2::DSparkTreeResult& t16,
    int max_nodes,
    int max_depth_allowed,
    const inkling2::AdaptiveTreePolicy* policy = nullptr) {
    CompactTree out{};
    const int n_src = std::min(t16.num_nodes, inkling2::DSparkGeometry::kMaxTreeNodes);
    const int cap = std::clamp(max_nodes, 1, std::min(n_src, 32));
    if (n_src <= 0) return out;

    std::array<double, 16> score_p {};
    score_p[0] = 1.0;
    for (int i = 1; i < n_src; ++i) {
        const int par = t16.parent[static_cast<size_t>(i)];
        const double p_edge = policy ? policy->calibrate_prob(t16.probs[static_cast<size_t>(i)])
                                     : static_cast<double>(t16.probs[static_cast<size_t>(i)]);
        score_p[static_cast<size_t>(i)] = (par >= 0) ? (score_p[static_cast<size_t>(par)] * p_edge) : 0.0;
    }

    std::array<bool, 16> picked {};
    std::array<int, 16> old_to_new {};
    old_to_new.fill(-1);
    std::vector<int> sel;
    std::vector<double> sel_cum_p;
    picked[0] = true; old_to_new[0] = 0; sel.push_back(0); sel_cum_p.push_back(1.0);

    while (static_cast<int>(sel.size()) < cap) {
        int best_i = -1;
        double best_p = -1.0;
        for (int i = 1; i < n_src; ++i) {
            if (picked[static_cast<size_t>(i)]) continue;
            const int par = t16.parent[static_cast<size_t>(i)];
            if (par < 0 || !picked[static_cast<size_t>(par)]) continue;
            if (t16.depth[static_cast<size_t>(i)] > max_depth_allowed) continue;
            bool dup = false;
            for (int prev : sel) {
                if (prev != 0 && t16.parent[static_cast<size_t>(prev)] == par &&
                    t16.token_ids[static_cast<size_t>(prev)] == t16.token_ids[static_cast<size_t>(i)]) {
                    dup = true; break;
                }
            }
            if (dup) continue;
            if (score_p[static_cast<size_t>(i)] > best_p) {
                best_p = score_p[static_cast<size_t>(i)];
                best_i = i;
            }
        }
        if (best_i < 0) break;
        picked[static_cast<size_t>(best_i)] = true;
        old_to_new[static_cast<size_t>(best_i)] = static_cast<int>(sel.size());
        sel.push_back(best_i);
        sel_cum_p.push_back(best_p);
    }

    int final_n = static_cast<int>(sel.size());
    if (policy && final_n > 1) {
        final_n = policy->choose_tree_size(sel_cum_p.data(), final_n);
    }

    out.num_nodes = final_n;
    out.is_linear = true;
    for (int k = 0; k < out.num_nodes; ++k) {
        const int src = sel[static_cast<size_t>(k)];
        out.token_ids[static_cast<size_t>(k)] = t16.token_ids[static_cast<size_t>(src)];
        out.depth[static_cast<size_t>(k)] = t16.depth[static_cast<size_t>(src)];
        out.node_probs[static_cast<size_t>(k)] = t16.probs[static_cast<size_t>(src)];
        out.parent[static_cast<size_t>(k)] =
            (k == 0) ? -1 : old_to_new[static_cast<size_t>(t16.parent[static_cast<size_t>(src)])];
        if (out.parent[static_cast<size_t>(k)] != k - 1) out.is_linear = false;
        out.mask[static_cast<size_t>(k)] = (k == 0)
            ? 1ull
            : (out.mask[static_cast<size_t>(out.parent[static_cast<size_t>(k)])] | (1ull << static_cast<uint64_t>(k)));
    }
    return out;
}

bool commit_accepted_dspark(
    inkling2::DSparkDrafter& drafter,
    const inkling2::DsparkTapBufferView& taps,
    const std::vector<int32_t>& accepted_nodes,
    int32_t base_pos,
    std::string& err) {
    const int n = static_cast<int>(accepted_nodes.size());
    int idx = 0;
    while (idx < n) {
        const int32_t node_start = accepted_nodes[static_cast<size_t>(idx)];
        int run_len = 1;
        while (idx + run_len < n &&
               accepted_nodes[static_cast<size_t>(idx + run_len)] == node_start + run_len) {
            ++run_len;
        }
        void* bufs[4] = {taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer};
        const size_t row_bytes = static_cast<size_t>(node_start) * inkling2::kHiddenSize * sizeof(float);
        size_t offs[4] = {
            static_cast<size_t>(taps.plane_byte_offsets[0]) + row_bytes,
            static_cast<size_t>(taps.plane_byte_offsets[1]) + row_bytes,
            static_cast<size_t>(taps.plane_byte_offsets[2]) + row_bytes,
            static_cast<size_t>(taps.plane_byte_offsets[3]) + row_bytes,
        };
        if (!drafter.commit_target_features_gpu(bufs, offs, false, base_pos + idx, run_len, nullptr, err)) {
            return false;
        }
        idx += run_len;
    }
    return true;
}
#endif

CompactTree build_compact_tree_dflash2(
    int anchor_tok,
    int base_pos,
    const inkling2::DFlash2DraftResult& df,
    int max_nodes,
    int max_depth_allowed,
    float sel_temp,
    int max_branch,
    const inkling2::AdaptiveTreePolicy* policy = nullptr) {
    auto tr = inkling2::DFlash2Drafter::build_tree_from_lattice(
        anchor_tok, base_pos, df, std::clamp(max_nodes, 2, 16), sel_temp, max_branch);

    std::vector<int> keep;
    std::vector<double> cum_p;
    std::array<int, 32> old_to_new {};
    old_to_new.fill(-1);
    for (int i = 0; i < tr.num_nodes; ++i) {
        if (tr.depth[static_cast<size_t>(i)] > max_depth_allowed) continue;
        if (i > 0 && old_to_new[static_cast<size_t>(tr.parent_row[static_cast<size_t>(i)])] < 0) continue;
        old_to_new[static_cast<size_t>(i)] = static_cast<int>(keep.size());
        keep.push_back(i);
        cum_p.push_back(static_cast<double>(tr.node_prob[static_cast<size_t>(i)]));
    }

    int final_n = static_cast<int>(keep.size());
    if (policy && final_n > 1) {
        std::vector<double> cal_cum(static_cast<size_t>(final_n), 1.0);
        for (int k = 1; k < final_n; ++k) {
            const int src = keep[static_cast<size_t>(k)];
            const int p_src = tr.parent_row[static_cast<size_t>(src)];
            const int p_new = old_to_new[static_cast<size_t>(p_src)];
            const float p_edge = tr.node_prob[static_cast<size_t>(src)] /
                                 std::max(tr.node_prob[static_cast<size_t>(p_src)], 1e-6f);
            cal_cum[static_cast<size_t>(k)] = cal_cum[static_cast<size_t>(p_new)] * policy->calibrate_prob(p_edge);
        }
        final_n = policy->choose_tree_size(cal_cum.data(), final_n);
    }

    CompactTree out{};
    out.num_nodes = final_n;
    out.is_linear = true;
    for (int k = 0; k < final_n; ++k) {
        const int src = keep[static_cast<size_t>(k)];
        const int p_src = tr.parent_row[static_cast<size_t>(src)];
        out.token_ids[static_cast<size_t>(k)] = tr.tokens[static_cast<size_t>(src)];
        out.depth[static_cast<size_t>(k)] = tr.depth[static_cast<size_t>(src)];
        out.parent[static_cast<size_t>(k)] = (k == 0) ? -1 : old_to_new[static_cast<size_t>(p_src)];
        out.node_probs[static_cast<size_t>(k)] = (k == 0) ? 1.0f
            : (tr.node_prob[static_cast<size_t>(src)] / std::max(tr.node_prob[static_cast<size_t>(p_src)], 1e-6f));
        if (out.parent[static_cast<size_t>(k)] != k - 1) out.is_linear = false;
        out.mask[static_cast<size_t>(k)] = (k == 0)
            ? 1ull
            : (out.mask[static_cast<size_t>(out.parent[static_cast<size_t>(k)])] | (1ull << static_cast<uint64_t>(k)));
    }
    return out;
}

struct PassResult {
    std::vector<int32_t> gen_ids;
    double prefill_ms = 0.0;
    double prefill_gpu_ms = 0.0;
    double prefill_encode_ms = 0.0;
    double prefill_tok_s = 0.0;
    double prefill_gpu_tok_s = 0.0;
    double ttft_ms = 0.0;
    double decode_wall_ms = 0.0;
    double decode_tok_s = 0.0;
    double total_s = 0.0;
    int prompt_tokens = 0;
    int initial_ctx = 0;
    int final_ctx = 0;
    int committed_tokens = 0;
    int rounds = 0;
    int neural_rounds = 0;
    int suffix_rounds = 0;
    int tree_rounds = 0;
    int verified_steps = 0;
    int emitted_in_decode = 0;
    int sum_verify_rows = 0;
    int64_t proposed_draft_tokens = 0;
    int64_t accepted_draft_tokens = 0;
    double acceptance_rate = 0.0;
    double avg_committed_per_verify = 0.0;
    double tau = 1.0;
    double mean_verify_rows = 1.0;
    double sum_draft_ms = 0.0;
    double sum_verify_ms = 0.0;
    double sum_commit_ms = 0.0;
    double sum_sample_ms = 0.0;
    double mean_draft_ms = 0.0;
    double mean_verify_ms = 0.0;
    double mean_commit_ms = 0.0;
    double mean_sample_ms = 0.0;
    bool early_eos = false;
    bool truncated_by_context = false;
    std::vector<double> step_itl_ms;
    std::vector<double> token_itl_ms;
    double itl_step_ms_p50 = 0.0;
    double itl_step_ms_p95 = 0.0;
    double itl_step_ms_p99 = 0.0;
    double itl_token_ms_p50 = 0.0;
    double itl_token_ms_p95 = 0.0;
    double itl_token_ms_p99 = 0.0;
    uint64_t peak_rss_bytes = 0;
    uint64_t peak_phys_footprint_bytes = 0;
    uint64_t process_max_rss_bytes = 0;
    uint64_t peak_metal_allocated_bytes = 0;
};

struct RunConfig {
    DrafterKind drafter_kind = DrafterKind::DFlash2;
    DraftMode draft_mode = DraftMode::Block8;
    bool use_suffix = true;
    int suffix_min_match = 4;
    int suffix_max_draft = 31;
    int max_tokens = 1200;
    float temperature = 1.0f;
    float top_p = 0.95f;
    float min_p = 0.03f;
    int top_k = 256;
    float rep_penalty = 1.0f;
    float sel_temp = 1.0f;
    int max_branch = 4;
    bool use_leviathan = true;
    bool draft_filter = true;
    float draft_temp_scale = 0.70f;
    float branch_beta = 0.25f;
    bool stream = false;
    bool prefill_only = false;
    bool record_itl = false;
};

#ifdef ENABLE_DSPARK
using DSparkDrafterPtr = inkling2::DSparkDrafter*;
#else
using DSparkDrafterPtr = void*;
#endif

bool run_one_pass(
    inkling2::Engine& eng,
    inkling2::DFlash2Drafter* df2,
    DSparkDrafterPtr ds,
    const inkling2::Tokenizer& tok,
    FastExactSampler& sampler,
    inkling2::AdaptiveTreePolicy* adapt_policy,
    const std::vector<int32_t>& prompt_ids,
    const RunConfig& cfg,
    std::mt19937_64& rng,
    PassResult& out,
    std::string& err) {
#ifndef ENABLE_DSPARK
    (void)ds;
#endif
    out = PassResult{};
    out.prompt_tokens = static_cast<int>(prompt_ids.size());
    out.initial_ctx = out.prompt_tokens;
    eng.reset_cache();
    const bool has_drafter = (cfg.draft_mode != DraftMode::Off) &&
                             ((cfg.drafter_kind == DrafterKind::DFlash2 && df2 != nullptr)
#ifdef ENABLE_DSPARK
                              || (cfg.drafter_kind == DrafterKind::DSpark && ds != nullptr)
#endif
                             );
    if (has_drafter) {
        if (cfg.drafter_kind == DrafterKind::DFlash2) df2->reset();
#ifdef ENABLE_DSPARK
        else ds->reset();
#endif
    }

    auto update_peak_mem = [&]() {
        const MemSnapshot ms = sample_memory(eng.metal_device());
        out.peak_rss_bytes = std::max(out.peak_rss_bytes, ms.rss_bytes);
        out.peak_phys_footprint_bytes = std::max(out.peak_phys_footprint_bytes, ms.phys_footprint_bytes);
        out.process_max_rss_bytes = std::max(out.process_max_rss_bytes, ms.max_rss_bytes);
        out.peak_metal_allocated_bytes = std::max(out.peak_metal_allocated_bytes, ms.metal_allocated_bytes);
    };

    inkling2::SuffixLookupCache suffix(3, 4, 7, std::max(7, cfg.suffix_max_draft));
    if (cfg.use_suffix && has_drafter) suffix.extend(prompt_ids);

    const bool need_logits = (cfg.temperature > 1e-5f || cfg.rep_penalty > 1.0f);
    const float sparse_window = (need_logits && cfg.rep_penalty <= 1.0f)
        ? ((cfg.min_p > 0.0f) ? (cfg.temperature * std::max(5.0f, -std::log(cfg.min_p) + 1.5f))
                              : (cfg.temperature * 16.0f))
        : 0.0f;

    update_peak_mem();
    const auto t_pass0 = std::chrono::steady_clock::now();

    // 1. Prefill + Zero-copy tap commit (GPU-synchronized at prefill completion)
    int32_t first_argmax = 0;
    std::vector<float> first_logits;
    inkling2::StepTiming pf_t{};
    inkling2::Engine::ChunkTapCallback tap_cb = nullptr;
    if (has_drafter) {
        if (cfg.drafter_kind == DrafterKind::DFlash2) {
            tap_cb = [&](int32_t base_pos, int32_t rows, const inkling2::DsparkTapBufferView& taps, std::string& cerr) {
                return df2->commit_target_features_gpu(taps, base_pos, rows, nullptr, cerr);
            };
        }
#ifdef ENABLE_DSPARK
        else {
            tap_cb = [&](int32_t base_pos, int32_t rows, const inkling2::DsparkTapBufferView& taps, std::string& cerr) {
                void* bufs[4] = {taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer};
                size_t offs[4] = {
                    static_cast<size_t>(taps.plane_byte_offsets[0]),
                    static_cast<size_t>(taps.plane_byte_offsets[1]),
                    static_cast<size_t>(taps.plane_byte_offsets[2]),
                    static_cast<size_t>(taps.plane_byte_offsets[3]),
                };
                return ds->commit_target_features_gpu(bufs, offs, false, base_pos, rows, nullptr, cerr);
            };
        }
#endif
    }

    const auto t_pf0 = std::chrono::steady_clock::now();
    if (!eng.prefill(prompt_ids, first_argmax, need_logits ? &first_logits : nullptr, &pf_t, err, tap_cb)) {
        return false;
    }
    out.prefill_ms = pf_t.total_ms;
    out.prefill_gpu_ms = pf_t.gpu_ms;
    out.prefill_encode_ms = pf_t.encode_ms;
    out.prefill_tok_s = static_cast<double>(prompt_ids.size()) * 1000.0 / std::max(pf_t.total_ms, 1e-6);
    out.prefill_gpu_tok_s = (pf_t.gpu_ms > 0.0)
        ? (static_cast<double>(prompt_ids.size()) * 1000.0 / pf_t.gpu_ms)
        : out.prefill_tok_s;

    out.gen_ids.reserve(static_cast<size_t>(std::max(1, cfg.max_tokens)));
    const std::vector<int32_t> empty_extra;
    int32_t anchor_tok = need_logits
        ? sampler.sample_dense(first_logits.data(), out.gen_ids, empty_extra,
                               cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty, rng)
        : first_argmax;
    const auto t_first_tok = std::chrono::steady_clock::now();
    out.ttft_ms = std::chrono::duration<double, std::milli>(t_first_tok - t_pf0).count();
    update_peak_mem();

    if (is_stop_token(anchor_tok) || cfg.max_tokens <= 0) {
        out.early_eos = is_stop_token(anchor_tok);
        out.committed_tokens = static_cast<int>(out.gen_ids.size());
        out.final_ctx = out.initial_ctx + out.committed_tokens;
        out.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass0).count();
        return true;
    }

    out.gen_ids.push_back(anchor_tok);
    if (cfg.use_suffix && has_drafter && !cfg.prefill_only) suffix.extend(&anchor_tok, 1);
    if (cfg.stream && !cfg.prefill_only) { std::printf("%s", tok.decode_token(anchor_tok).c_str()); std::fflush(stdout); }
    if (cfg.prefill_only || cfg.max_tokens == 1) {
        out.committed_tokens = static_cast<int>(out.gen_ids.size());
        out.final_ctx = out.initial_ctx + out.committed_tokens;
        out.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass0).count();
        return true;
    }

    if (cfg.record_itl) {
        out.step_itl_ms.reserve(static_cast<size_t>(cfg.max_tokens));
        out.token_itl_ms.reserve(static_cast<size_t>(cfg.max_tokens));
    }

    const auto t_dec0 = std::chrono::steady_clock::now();
    auto t_prev_emit = t_dec0;

    // 2A. M=1 baseline path
    if (!has_drafter) {
        std::vector<float> logits;
        while (static_cast<int>(out.gen_ids.size()) < cfg.max_tokens) {
            if (eng.committed_pos() >= eng.max_context()) {
                out.truncated_by_context = true;
                break;
            }
            int32_t next_argmax = 0;
            inkling2::StepTiming dt{};
            if (!eng.decode_step(anchor_tok, next_argmax, need_logits ? &logits : nullptr, &dt, err)) return false;
            out.rounds += 1; out.verified_steps += 1; out.sum_verify_rows += 1; out.sum_verify_ms += dt.total_ms;
            int32_t next_tok = next_argmax;
            if (need_logits) {
                const auto ts0 = std::chrono::steady_clock::now();
                next_tok = sampler.sample_dense(logits.data(), out.gen_ids, empty_extra,
                                                cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty, rng);
                out.sum_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            }
            if (is_stop_token(next_tok)) {
                out.early_eos = true;
                if (cfg.record_itl) {
                    const auto t_now = std::chrono::steady_clock::now();
                    out.step_itl_ms.push_back(std::chrono::duration<double, std::milli>(t_now - t_prev_emit).count());
                    t_prev_emit = t_now;
                }
                break;
            }
            out.gen_ids.push_back(next_tok);
            out.emitted_in_decode += 1;
            if (cfg.record_itl) {
                const auto t_now = std::chrono::steady_clock::now();
                const double step_ms = std::chrono::duration<double, std::milli>(t_now - t_prev_emit).count();
                t_prev_emit = t_now;
                out.step_itl_ms.push_back(step_ms);
                out.token_itl_ms.push_back(step_ms);
            }
            if (cfg.stream) { std::printf("%s", tok.decode_token(next_tok).c_str()); std::fflush(stdout); }
            anchor_tok = next_tok;
        }
        out.decode_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        out.committed_tokens = static_cast<int>(out.gen_ids.size());
        out.final_ctx = out.initial_ctx + out.committed_tokens;
        out.decode_tok_s = out.emitted_in_decode > 0
            ? (static_cast<double>(out.emitted_in_decode) * 1000.0 / std::max(out.decode_wall_ms, 1e-6))
            : 0.0;
        out.avg_committed_per_verify = out.rounds > 0
            ? (static_cast<double>(out.emitted_in_decode) / static_cast<double>(out.rounds))
            : 0.0;
        out.tau = out.avg_committed_per_verify;
        out.mean_verify_ms = out.rounds > 0 ? out.sum_verify_ms / out.rounds : 0.0;
        out.mean_sample_ms = out.rounds > 0 ? out.sum_sample_ms / out.rounds : 0.0;
        if (cfg.record_itl) {
            out.itl_step_ms_p50 = percentile_of(out.step_itl_ms, 50.0);
            out.itl_step_ms_p95 = percentile_of(out.step_itl_ms, 95.0);
            out.itl_step_ms_p99 = percentile_of(out.step_itl_ms, 99.0);
            out.itl_token_ms_p50 = percentile_of(out.token_itl_ms, 50.0);
            out.itl_token_ms_p95 = percentile_of(out.token_itl_ms, 95.0);
            out.itl_token_ms_p99 = percentile_of(out.token_itl_ms, 99.0);
        }
        update_peak_mem();
        out.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass0).count();
        return true;
    }

    // 2B. Speculative Decode Loop
    std::vector<float> single_logits;
    while (static_cast<int>(out.gen_ids.size()) < cfg.max_tokens) {
        const int need = cfg.max_tokens - static_cast<int>(out.gen_ids.size());
        const int32_t base_pos = eng.committed_pos();
        const int max_ctx_room = eng.max_context() - base_pos;
        if (need <= 0) break;
        if (max_ctx_room <= 0) {
            out.truncated_by_context = true;
            break;
        }

        if (need == 1 || max_ctx_room == 1) {
            int32_t next_argmax = 0;
            inkling2::StepTiming dt{};
            if (!eng.decode_step(anchor_tok, next_argmax, need_logits ? &single_logits : nullptr, &dt, err)) return false;
            out.rounds += 1; out.verified_steps += 1; out.sum_verify_rows += 1; out.sum_verify_ms += dt.total_ms;
            int32_t next_tok = next_argmax;
            if (need_logits) {
                const auto ts0 = std::chrono::steady_clock::now();
                next_tok = sampler.sample_dense(single_logits.data(), out.gen_ids, empty_extra,
                                                cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty, rng);
                out.sum_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            }
            if (is_stop_token(next_tok)) {
                out.early_eos = true;
                if (cfg.record_itl) {
                    const auto t_now = std::chrono::steady_clock::now();
                    out.step_itl_ms.push_back(std::chrono::duration<double, std::milli>(t_now - t_prev_emit).count());
                    t_prev_emit = t_now;
                }
            } else {
                out.gen_ids.push_back(next_tok);
                out.emitted_in_decode += 1;
                if (cfg.record_itl) {
                    const auto t_now = std::chrono::steady_clock::now();
                    const double step_ms = std::chrono::duration<double, std::milli>(t_now - t_prev_emit).count();
                    t_prev_emit = t_now;
                    out.step_itl_ms.push_back(step_ms);
                    out.token_itl_ms.push_back(step_ms);
                }
                if (cfg.stream) { std::printf("%s", tok.decode_token(next_tok).c_str()); std::fflush(stdout); }
                if (need > 1 && max_ctx_room == 1) out.truncated_by_context = true;
            }
            break;
        }

        const int max_linear_drafts = std::min(need - 1, max_ctx_room - 1);

        // Zero-GPU-cost SuffixLookupCache bypass
        bool used_suffix = false;
        std::vector<int32_t> suffix_drafts;
        if (cfg.use_suffix) {
            int matched_ctx = 0;
            const int s_cap = std::min(std::min(cfg.suffix_max_draft, 31), max_linear_drafts);
            auto prop = suffix.propose(s_cap, &matched_ctx);
            if (matched_ctx >= cfg.suffix_min_match && !prop.empty()) {
                const size_t tier_cap = (matched_ctx >= 10) ? prop.size()
                    : ((matched_ctx >= 7) ? std::min<size_t>(prop.size(), 15u)
                                          : std::min<size_t>(prop.size(), 7u));
                if (tier_cap >= 3u || static_cast<int>(tier_cap) == max_linear_drafts) {
                    suffix_drafts.assign(prop.begin(), prop.begin() + static_cast<ptrdiff_t>(tier_cap));
                    used_suffix = true;
                }
            }
        }

        CompactTree ctree{};
        double round_draft_ms = 0.0;
        const bool use_stochastic_leviathan = cfg.use_leviathan && (cfg.temperature > 1e-5f);
        if (used_suffix) {
            out.suffix_rounds += 1;
            ctree.num_nodes = 1 + static_cast<int>(suffix_drafts.size());
            ctree.is_linear = true;
            ctree.has_proposals = use_stochastic_leviathan;
            ctree.token_ids[0] = anchor_tok; ctree.parent[0] = -1; ctree.depth[0] = 0; ctree.mask[0] = 1ull;
            for (int i = 0; i < static_cast<int>(suffix_drafts.size()); ++i) {
                const int k = i + 1;
                ctree.token_ids[static_cast<size_t>(k)] = suffix_drafts[static_cast<size_t>(i)];
                ctree.parent[static_cast<size_t>(k)] = k - 1;
                ctree.depth[static_cast<size_t>(k)] = k;
                ctree.mask[static_cast<size_t>(k)] = (1ull << static_cast<uint64_t>(k + 1)) - 1ull;
                if (use_stochastic_leviathan) {
                    ctree.proposals[static_cast<size_t>(k)] = make_dirac_proposal(suffix_drafts[static_cast<size_t>(i)]);
                }
            }
        } else {
            out.neural_rounds += 1;
            if (cfg.drafter_kind == DrafterKind::DFlash2) {
                inkling2::DFlash2DraftResult df{};
                if (!df2->draft_block(anchor_tok, base_pos, df, err, cfg.sel_temp)) return false;
                round_draft_ms = df.wall_ms;
                out.sum_draft_ms += df.wall_ms;
                if (use_stochastic_leviathan) {
                    const float dtemp = cfg.temperature * cfg.draft_temp_scale;
                    if (cfg.draft_mode == DraftMode::Block8) {
                        ctree = build_stochastic_chain_dflash2(
                            anchor_tok, df, std::min(7, max_linear_drafts),
                            dtemp, cfg.top_p, cfg.min_p, cfg.top_k, cfg.draft_filter, rng);
                    } else {
                        const bool use_adapt = (cfg.draft_mode == DraftMode::Adapt || cfg.draft_mode == DraftMode::Adapt16);
                        const int target_nodes = (cfg.draft_mode == DraftMode::Tree16 || cfg.draft_mode == DraftMode::Adapt16) ? 16 : 8;
                        ctree = build_stochastic_tree_dflash2(
                            anchor_tok, df, target_nodes, max_linear_drafts,
                            dtemp, cfg.top_p, cfg.min_p, cfg.top_k, cfg.draft_filter,
                            cfg.max_branch, cfg.branch_beta, use_adapt ? adapt_policy : nullptr, rng);
                    }
                } else if (cfg.draft_mode == DraftMode::Block8) {
                    const int nd = std::min(7, max_linear_drafts);
                    ctree.num_nodes = 1 + nd;
                    ctree.is_linear = true;
                    ctree.token_ids[0] = anchor_tok; ctree.parent[0] = -1; ctree.depth[0] = 0; ctree.mask[0] = 1ull;
                    for (int i = 0; i < nd; ++i) {
                        const int k = i + 1;
                        ctree.token_ids[static_cast<size_t>(k)] = df.tokens[static_cast<size_t>(i)];
                        ctree.parent[static_cast<size_t>(k)] = k - 1;
                        ctree.depth[static_cast<size_t>(k)] = k;
                        ctree.mask[static_cast<size_t>(k)] = (1ull << static_cast<uint64_t>(k + 1)) - 1ull;
                        ctree.node_probs[static_cast<size_t>(k)] = df.probs[static_cast<size_t>(i)];
                    }
                } else {
                    const bool use_adapt = (cfg.draft_mode == DraftMode::Adapt || cfg.draft_mode == DraftMode::Adapt16);
                    const int target_nodes = (cfg.draft_mode == DraftMode::Tree16 || cfg.draft_mode == DraftMode::Adapt16) ? 16 : 8;
                    ctree = build_compact_tree_dflash2(
                        anchor_tok, base_pos, df, target_nodes, max_linear_drafts,
                        cfg.sel_temp, cfg.max_branch, use_adapt ? adapt_policy : nullptr);
                }
            }
#ifdef ENABLE_DSPARK
            else {
                if (cfg.draft_mode == DraftMode::Block8) {
                    const int nd = std::min(7, max_linear_drafts);
                    inkling2::DSparkBlockResult blk{};
                    if (!ds->draft_block(anchor_tok, base_pos, nd, blk, err)) return false;
                    round_draft_ms = blk.wall_ms;
                    out.sum_draft_ms += blk.wall_ms;
                    ctree.num_nodes = 1 + blk.num_drafts;
                    ctree.is_linear = true;
                    ctree.token_ids[0] = anchor_tok; ctree.parent[0] = -1; ctree.depth[0] = 0; ctree.mask[0] = 1ull;
                    for (int i = 0; i < blk.num_drafts; ++i) {
                        const int k = i + 1;
                        ctree.token_ids[static_cast<size_t>(k)] = blk.token_ids[static_cast<size_t>(i)];
                        ctree.parent[static_cast<size_t>(k)] = k - 1;
                        ctree.depth[static_cast<size_t>(k)] = k;
                        ctree.mask[static_cast<size_t>(k)] = (1ull << static_cast<uint64_t>(k + 1)) - 1ull;
                    }
                } else {
                    const bool use_adapt = (cfg.draft_mode == DraftMode::Adapt || cfg.draft_mode == DraftMode::Adapt16);
                    const int target_nodes = (cfg.draft_mode == DraftMode::Tree16 || cfg.draft_mode == DraftMode::Adapt16) ? 16 : 8;
                    inkling2::DSparkTreeResult t16{};
                    if (!ds->draft_tree16(anchor_tok, base_pos, 16, t16, err)) return false;
                    round_draft_ms = t16.wall_ms;
                    out.sum_draft_ms += t16.wall_ms;
                    ctree = build_compact_tree_dspark(t16, target_nodes, max_linear_drafts, use_adapt ? adapt_policy : nullptr);
                }
            }
#endif
        }

        // Verify batch with zero-copy unified memory + GPU sparse logit extraction
        std::array<int32_t, 32> v_pos {};
        for (int i = 0; i < ctree.num_nodes; ++i) v_pos[static_cast<size_t>(i)] = base_pos + ctree.depth[static_cast<size_t>(i)];

        inkling2::VerifyBatchRequest vreq{};
        vreq.tokens = ctree.token_ids.data();
        vreq.num_tokens = ctree.num_nodes;
        vreq.base_pos = base_pos;
        vreq.want_logits = need_logits;
        vreq.zero_copy_logits = true;
        vreq.sparse_logit_window = sparse_window;
        vreq.capture_dspark_taps = true;
        if (ctree.is_linear) {
            vreq.auto_commit_linear = true;
        } else {
            out.tree_rounds += 1;
            vreq.positions = v_pos.data();
            vreq.parent_row = ctree.parent.data();
            vreq.tree_mask = ctree.mask.data();
            vreq.auto_commit_linear = false;
        }

        inkling2::VerifyBatchResult vres;
        const auto tv0 = std::chrono::steady_clock::now();
        if (!eng.verify_batch(vreq, vres, err)) return false;
        const double v_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
        out.sum_verify_ms += v_wall;

        std::vector<int32_t> accepted_nodes;
        accepted_nodes.reserve(static_cast<size_t>(ctree.num_nodes));
        accepted_nodes.push_back(0);
        std::vector<int32_t> newly_emitted;
        newly_emitted.reserve(static_cast<size_t>(ctree.num_nodes));

        int cur = 0;
        int32_t next_anchor = -1;
        bool hit_eos = false;
        int verified_this_round = 0;
        TargetDist target_r;
        std::uniform_real_distribution<double> uni01(0.0, 1.0);

        while (true) {
            int32_t pred = 0;
            int matched_child = -1;
            if (!need_logits) {
                pred = vres.argmax_tokens[static_cast<size_t>(cur)];
                for (int c = cur + 1; c < ctree.num_nodes; ++c) {
                    if (ctree.parent[static_cast<size_t>(c)] == cur &&
                        ctree.token_ids[static_cast<size_t>(c)] == pred) {
                        matched_child = c; break;
                    }
                }
            } else if (ctree.has_proposals) {
                const auto ts0 = std::chrono::steady_clock::now();
                const float* row_lg = vres.logits_ptr + static_cast<size_t>(cur) * inkling2::kVocabSize;
                sampler.compute_target_dist(vres.sparse_logits, cur, sparse_window > 0.0f, row_lg,
                                            out.gen_ids, newly_emitted,
                                            cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty,
                                            target_r);
                for (int c = cur + 1; c < ctree.num_nodes; ++c) {
                    if (ctree.parent[static_cast<size_t>(c)] != cur) continue;
                    const auto& q = ctree.proposals[static_cast<size_t>(c)];
                    const int32_t tok_c = ctree.token_ids[static_cast<size_t>(c)];
                    const double p_c = target_r.prob_of(tok_c);
                    const double q_c = static_cast<double>(q.chosen_prob);
                    const double accept_prob = (q_c > 0.0) ? std::min(1.0, p_c / q_c) : 0.0;
                    if (uni01(rng) < accept_prob) {
                        pred = tok_c;
                        matched_child = c;
                        break;
                    }
                    double sum_res = 0.0;
                    for (int i = 0; i < target_r.count; ++i) {
                        const double qi = q.prob_of(target_r.ids[static_cast<size_t>(i)]);
                        const double diff = target_r.probs[static_cast<size_t>(i)] - qi;
                        target_r.probs[static_cast<size_t>(i)] = (diff > 0.0) ? diff : 0.0;
                        sum_res += target_r.probs[static_cast<size_t>(i)];
                    }
                    if (sum_res <= 1e-15) {
                        pred = tok_c;
                        matched_child = c;
                        break;
                    }
                    const double inv_res = 1.0 / sum_res;
                    for (int i = 0; i < target_r.count; ++i) {
                        target_r.probs[static_cast<size_t>(i)] *= inv_res;
                    }
                }
                if (matched_child < 0) {
                    pred = target_r.sample(rng);
                }
                out.sum_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
            } else {
                const auto ts0 = std::chrono::steady_clock::now();
                const float* row_lg = vres.logits_ptr + static_cast<size_t>(cur) * inkling2::kVocabSize;
                pred = (sparse_window > 0.0f)
                    ? sampler.sample_sparse(vres.sparse_logits, cur, row_lg, out.gen_ids, newly_emitted,
                                            cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty, rng)
                    : sampler.sample_dense(row_lg, out.gen_ids, newly_emitted,
                                           cfg.temperature, cfg.top_p, cfg.min_p, cfg.top_k, cfg.rep_penalty, rng);
                out.sum_sample_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                for (int c = cur + 1; c < ctree.num_nodes; ++c) {
                    if (ctree.parent[static_cast<size_t>(c)] == cur &&
                        ctree.token_ids[static_cast<size_t>(c)] == pred) {
                        matched_child = c; break;
                    }
                }
            }
            ++verified_this_round;

            if (is_stop_token(pred)) { hit_eos = true; next_anchor = pred; break; }
            newly_emitted.push_back(pred);
            if (static_cast<int>(out.gen_ids.size() + newly_emitted.size()) >= cfg.max_tokens) {
                next_anchor = pred; break;
            }

            if (matched_child >= 0) {
                accepted_nodes.push_back(matched_child);
                cur = matched_child;
            } else {
                next_anchor = pred; break;
            }
        }

        const int accepted_rows = static_cast<int>(accepted_nodes.size());
        const int n_draft_acc = accepted_rows - 1;
        out.rounds += 1;
        out.verified_steps += verified_this_round;
        out.sum_verify_rows += ctree.num_nodes;
        out.proposed_draft_tokens += static_cast<int64_t>(std::max(0, ctree.num_nodes - 1));
        out.accepted_draft_tokens += static_cast<int64_t>(std::max(0, n_draft_acc));
        if (hit_eos) out.early_eos = true;

        if (used_suffix) {
            suffix.record_verification(ctree.num_nodes - 1, n_draft_acc);
        } else if (adapt_policy && (cfg.draft_mode == DraftMode::Adapt || cfg.draft_mode == DraftMode::Adapt16)) {
            std::array<float, 16> tp {};
            std::array<bool, 16> tok_ok {};
            int nt = 0;
            for (int idx = 0; idx < accepted_rows; ++idx) {
                const int node = accepted_nodes[static_cast<size_t>(idx)];
                const int next_acc = (idx + 1 < accepted_rows) ? accepted_nodes[static_cast<size_t>(idx + 1)] : -1;
                for (int c = node + 1; c < ctree.num_nodes && nt < 16; ++c) {
                    if (ctree.parent[static_cast<size_t>(c)] == node) {
                        tp[static_cast<size_t>(nt)] = ctree.node_probs[static_cast<size_t>(c)];
                        tok_ok[static_cast<size_t>(nt)] = (c == next_acc);
                        ++nt;
                    }
                }
            }
            adapt_policy->observe_round(ctree.num_nodes, v_wall, round_draft_ms, tp.data(), tok_ok.data(), nt);
        }

        for (int32_t t : newly_emitted) {
            out.gen_ids.push_back(t);
            out.emitted_in_decode += 1;
            if (cfg.stream) { std::printf("%s", tok.decode_token(t).c_str()); std::fflush(stdout); }
        }
        if (cfg.record_itl) {
            const auto t_now = std::chrono::steady_clock::now();
            const double step_ms = std::chrono::duration<double, std::milli>(t_now - t_prev_emit).count();
            t_prev_emit = t_now;
            out.step_itl_ms.push_back(step_ms);
            const int k_em = static_cast<int>(newly_emitted.size());
            if (k_em > 0) {
                const double per_tok_ms = step_ms / static_cast<double>(k_em);
                for (int j = 0; j < k_em; ++j) out.token_itl_ms.push_back(per_tok_ms);
            }
        }
        if (hit_eos || static_cast<int>(out.gen_ids.size()) >= cfg.max_tokens) break;

        // Commit KV + Drafter target taps
        const auto tc0 = std::chrono::steady_clock::now();
        if (ctree.is_linear) {
            eng.rollback_to(base_pos + accepted_rows);
        } else {
            if (!eng.commit_tree_accepted(accepted_nodes.data(), accepted_rows, err)) return false;
        }
        if (cfg.drafter_kind == DrafterKind::DFlash2) {
            if (!df2->commit_target_features_gpu(vres.taps, base_pos, accepted_rows,
                                                 ctree.is_linear ? nullptr : accepted_nodes.data(), err)) return false;
        }
#ifdef ENABLE_DSPARK
        else {
            if (!commit_accepted_dspark(*ds, vres.taps, accepted_nodes, base_pos, err)) return false;
        }
#endif
        out.sum_commit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();

        if (cfg.use_suffix && !newly_emitted.empty()) suffix.extend(newly_emitted);
        anchor_tok = next_anchor;
    }

    out.decode_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    out.committed_tokens = static_cast<int>(out.gen_ids.size());
    out.final_ctx = out.initial_ctx + out.committed_tokens;
    out.decode_tok_s = out.emitted_in_decode > 0
        ? (static_cast<double>(out.emitted_in_decode) * 1000.0 / std::max(out.decode_wall_ms, 1e-6))
        : 0.0;
    out.acceptance_rate = out.proposed_draft_tokens > 0
        ? (static_cast<double>(out.accepted_draft_tokens) / static_cast<double>(out.proposed_draft_tokens))
        : 0.0;
    out.avg_committed_per_verify = out.rounds > 0
        ? (static_cast<double>(out.emitted_in_decode) / static_cast<double>(out.rounds))
        : 0.0;
    out.tau = out.avg_committed_per_verify;
    out.mean_verify_rows = out.rounds > 0 ? (static_cast<double>(out.sum_verify_rows) / out.rounds) : 1.0;
    out.mean_draft_ms = out.neural_rounds > 0 ? (out.sum_draft_ms / out.neural_rounds) : 0.0;
    out.mean_verify_ms = out.rounds > 0 ? (out.sum_verify_ms / out.rounds) : 0.0;
    out.mean_commit_ms = out.rounds > 0 ? (out.sum_commit_ms / out.rounds) : 0.0;
    out.mean_sample_ms = out.rounds > 0 ? (out.sum_sample_ms / out.rounds) : 0.0;
    if (cfg.record_itl) {
        out.itl_step_ms_p50 = percentile_of(out.step_itl_ms, 50.0);
        out.itl_step_ms_p95 = percentile_of(out.step_itl_ms, 95.0);
        out.itl_step_ms_p99 = percentile_of(out.step_itl_ms, 99.0);
        out.itl_token_ms_p50 = percentile_of(out.token_itl_ms, 50.0);
        out.itl_token_ms_p95 = percentile_of(out.token_itl_ms, 95.0);
        out.itl_token_ms_p99 = percentile_of(out.token_itl_ms, 99.0);
    }
    update_peak_mem();
    out.total_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_pass0).count();
    return true;
}

int run_verify_bench(
    inkling2::Engine& eng,
    inkling2::DFlash2Drafter* df2,
    const inkling2::Tokenizer& tok,
    bool q8_dense,
    const std::string& json_out) {
    std::string err;
    std::vector<int32_t> seed_ids = tok.encode(
        "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
        "    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n"
        "    middle = [x for x in arr if x == pivot]\n"
        "    right = [x for x in arr if x > pivot]\n"
        "    return quicksort(left) + middle + quicksort(right)\n\n", false);
    auto make_seq = [&](int n) {
        std::vector<int32_t> s(static_cast<size_t>(n));
        for (int i = 0; i < n; ++i) s[static_cast<size_t>(i)] = seed_ids[static_cast<size_t>(i) % seed_ids.size()];
        return s;
    };

    auto ctx128 = make_seq(128);
    int32_t nt = 0;
    eng.reset_cache();
    if (df2) df2->reset();
    inkling2::Engine::ChunkTapCallback tap_cb = nullptr;
    if (df2) {
        tap_cb = [&](int32_t bp, int32_t rows, const inkling2::DsparkTapBufferView& taps, std::string& cerr) {
            return df2->commit_target_features_gpu(taps, bp, rows, nullptr, cerr);
        };
    }
    if (!eng.prefill(ctx128, nt, nullptr, nullptr, err, tap_cb)) {
        std::fprintf(stderr, "verify-bench prefill err: %s\n", err.c_str());
        return 1;
    }
    const int32_t base_p = eng.committed_pos();

    // M=1 Decode
    for (int w = 0; w < 6; ++w) {
        if (!eng.decode_step(nt, nt, nullptr, nullptr, err)) {
            std::fprintf(stderr, "verify-bench M=1 err: %s\n", err.c_str());
            return 1;
        }
    }
    std::vector<double> m1_w, m1_g;
    for (int it = 0; it < 24; ++it) {
        inkling2::StepTiming dt{};
        if (!eng.decode_step(nt, nt, nullptr, &dt, err)) return 1;
        m1_w.push_back(dt.total_ms);
        m1_g.push_back(dt.gpu_ms);
    }
    const double m1_wall = median_of(m1_w), m1_gpu = median_of(m1_g);
    std::printf("[M=1 Decode   ] wall=%.2f ms (%.2f tok/s) | gpu=%.2f ms\n", m1_wall, 1000.0 / m1_wall, m1_gpu);

    auto bench_v = [&](int M, bool tree, const char* lbl) {
        eng.reset_cache();
        if (!eng.prefill(ctx128, nt, nullptr, nullptr, err)) std::exit(1);
        auto cand = make_seq(M);
        std::vector<int32_t> pos_v(static_cast<size_t>(M)), par_v(static_cast<size_t>(M));
        std::vector<uint64_t> mask_v(static_cast<size_t>(M));
        for (int i = 0; i < M; ++i) {
            pos_v[static_cast<size_t>(i)] = base_p + i;
            par_v[static_cast<size_t>(i)] = i - 1;
            mask_v[static_cast<size_t>(i)] = (1ull << static_cast<uint64_t>(i + 1)) - 1ull;
        }
        inkling2::VerifyBatchRequest req{};
        req.tokens = cand.data(); req.num_tokens = M; req.base_pos = base_p;
        if (tree) { req.positions = pos_v.data(); req.parent_row = par_v.data(); req.tree_mask = mask_v.data(); }
        req.capture_dspark_taps = true; req.auto_commit_linear = false;
        inkling2::VerifyBatchResult res;
        for (int w = 0; w < 4; ++w) {
            if (!eng.verify_batch(req, res, err)) std::exit(1);
        }
        std::vector<double> wv, gv;
        for (int it = 0; it < 16; ++it) {
            const auto t0 = std::chrono::steady_clock::now();
            if (!eng.verify_batch(req, res, err)) std::exit(1);
            wv.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            gv.push_back(res.gpu_ms);
        }
        const double wm = median_of(wv), gm = median_of(gv);
        std::printf("[%-13s] wall=%.2f ms | gpu=%.2f ms\n", lbl, wm, gm);
        return std::make_pair(wm, gm);
    };

    auto r2 = bench_v(2, false, "M=2 Linear");
    auto r4 = bench_v(4, false, "M=4 Linear");
    auto r8 = bench_v(8, false, "M=8 Linear");
    auto r8t = bench_v(8, true, "M=8 Tree");
    auto r16 = bench_v(16, false, "M=16 Verify");

    double df2_w_med = 0.0, df2_g_med = 0.0;
    if (df2) {
        std::vector<double> db_w, db_g;
        for (int w = 0; w < 4; ++w) {
            inkling2::DFlash2DraftResult d{};
            if (!df2->draft_block(nt, base_p, d, err, 1.0f)) {
                std::fprintf(stderr, "verify-bench DFlash2 err: %s\n", err.c_str());
                return 1;
            }
        }
        for (int it = 0; it < 20; ++it) {
            inkling2::DFlash2DraftResult d{};
            if (!df2->draft_block(nt, base_p, d, err, 1.0f)) return 1;
            db_w.push_back(d.wall_ms);
            db_g.push_back(d.gpu_ms);
        }
        df2_w_med = median_of(db_w);
        df2_g_med = median_of(db_g);
        std::printf("[DFlash2 Blk-8] wall=%.3f ms | gpu=%.3f ms\n", df2_w_med, df2_g_med);
    }

    if (!json_out.empty()) {
        std::ofstream f(json_out);
        f << std::fixed << std::setprecision(4)
          << "{\n"
          << "  \"q8_dense\": " << (q8_dense ? "true" : "false") << ",\n"
          << "  \"m1_wall_ms\": " << m1_wall << ", \"m1_gpu_ms\": " << m1_gpu << ", \"m1_tok_s\": " << (1000.0 / m1_wall) << ",\n"
          << "  \"m2_wall_ms\": " << r2.first << ", \"m2_gpu_ms\": " << r2.second << ",\n"
          << "  \"m4_wall_ms\": " << r4.first << ", \"m4_gpu_ms\": " << r4.second << ",\n"
          << "  \"m8_wall_ms\": " << r8.first << ", \"m8_gpu_ms\": " << r8.second << ",\n"
          << "  \"m8_tree_wall_ms\": " << r8t.first << ", \"m8_tree_gpu_ms\": " << r8t.second << ",\n"
          << "  \"m16_wall_ms\": " << r16.first << ", \"m16_gpu_ms\": " << r16.second;
        if (df2) {
            f << ",\n  \"dflash2_blk8_wall_ms\": " << df2_w_med << ", \"dflash2_blk8_gpu_ms\": " << df2_g_med << "\n";
        } else {
            f << "\n";
        }
        f << "}\n";
        std::printf("Wrote verify-bench JSON to %s\n", json_out.c_str());
    }
    return 0;
}

struct BenchOptions {
    std::vector<std::string> prompt_files;
    std::string inline_prompt;
    std::string system_prompt;
    std::string user_prefix;
    std::string checkpoint;
    std::string dflash2_dir;
    std::string json_out;
    std::string dump_tokens_out;
    int expect_prompt_tokens = 0;
    int trials = 1;
    std::vector<uint64_t> seeds;
    uint64_t base_seed = 42;
    bool warmup = true;
    bool raw_prompt = false;
    bool q8_dense = true;
    int df2_quant_mode = 1;
    int max_context = 4096;
    int chunk = 1024;
    int shortlist_k = 640;
    double init_ms = 0.0;
    double drafter_init_ms = 0.0;
    size_t drafter_gpu_bytes = 0;
};

int run_bench_mode(
    inkling2::Engine& eng,
    inkling2::DFlash2Drafter* df2,
    DSparkDrafterPtr ds,
    const inkling2::Tokenizer& tok,
    const BenchOptions& bopt,
    const RunConfig& base_rcfg) {
    RunConfig rcfg = base_rcfg;
    rcfg.record_itl = true;
    rcfg.stream = false;

    const int n_files = static_cast<int>(bopt.prompt_files.size());
    const int n_trials = std::max(1, bopt.trials);

    // Pre-load raw prompt texts and verify exact token counts BEFORE GPU work so any mismatch fails fast.
    struct TrialInput {
        std::string source_label;
        std::string formatted_prompt;
        std::vector<int32_t> prompt_ids;
        double tokenize_ms = 0.0;
        uint64_t seed = 42;
    };
    std::vector<TrialInput> inputs(static_cast<size_t>(n_trials));
    for (int t = 0; t < n_trials; ++t) {
        auto& ti = inputs[static_cast<size_t>(t)];
        std::string body;
        if (n_files > 0) {
            ti.source_label = bopt.prompt_files[static_cast<size_t>(t % n_files)];
            body = read_file_raw(ti.source_label);
        } else {
            ti.source_label = "<inline>";
            body = bopt.inline_prompt;
        }
        ti.formatted_prompt = format_chat_prompt(bopt.system_prompt, bopt.user_prefix, body, bopt.raw_prompt);
        const auto tk0 = std::chrono::steady_clock::now();
        ti.prompt_ids = tok.encode(ti.formatted_prompt, true);
        ti.tokenize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();

        const int ptok = static_cast<int>(ti.prompt_ids.size());
        if (bopt.expect_prompt_tokens > 0 && ptok != bopt.expect_prompt_tokens) {
            std::fprintf(
                stderr,
                "ASSERTION FAILED: prompt '%s' tokenized to %d tokens, expected exactly %d tokens (--expect-prompt-tokens).\n",
                ti.source_label.c_str(), ptok, bopt.expect_prompt_tokens);
            return 1;
        }
        const int needed_ctx = ptok + (rcfg.prefill_only ? 1 : rcfg.max_tokens);
        if (needed_ctx > eng.max_context()) {
            std::fprintf(
                stderr,
                "ASSERTION FAILED: prompt '%s' requires %d context tokens (%d prompt + %d output) > --max-context %d.\n",
                ti.source_label.c_str(), needed_ctx, ptok, (rcfg.prefill_only ? 1 : rcfg.max_tokens), eng.max_context());
            return 1;
        }
        if (!bopt.seeds.empty()) {
            ti.seed = bopt.seeds[static_cast<size_t>(t % static_cast<int>(bopt.seeds.size()))];
        } else {
            ti.seed = bopt.base_seed + static_cast<uint64_t>(t);
        }
    }

    const int adapt_max_m = (rcfg.draft_mode == DraftMode::Adapt16) ? 16 : 8;
    const double draft_seed_ms = (rcfg.drafter_kind == DrafterKind::DFlash2) ? 1.80 : 1.28;
    FastExactSampler sampler;
    std::string err;

    // Untimed warmup pass (always followed by full cache + drafter reset)
    if (bopt.warmup) {
        RunConfig wcfg = rcfg;
        wcfg.record_itl = false;
        wcfg.max_tokens = rcfg.prefill_only ? 1 : std::min(rcfg.max_tokens, 16);
        const int w_len = std::min<int>(static_cast<int>(inputs[0].prompt_ids.size()), std::min(bopt.chunk, 256));
        std::vector<int32_t> w_ids(inputs[0].prompt_ids.begin(), inputs[0].prompt_ids.begin() + w_len);
        inkling2::AdaptiveTreePolicy w_policy(bopt.q8_dense, adapt_max_m, draft_seed_ms);
        if (bopt.q8_dense) w_policy.seed_costs(12.08, 25.07, 37.57, draft_seed_ms);
        std::mt19937_64 w_rng(inputs[0].seed);
        PassResult w_res{};
        if (!run_one_pass(eng, df2, ds, tok, sampler, &w_policy, w_ids, wcfg, w_rng, w_res, err)) {
            std::fprintf(stderr, "Warmup pass error: %s\n", err.c_str());
            return 1;
        }
        eng.reset_cache();
        if (df2) df2->reset();
#ifdef ENABLE_DSPARK
        if (ds) ds->reset();
#endif
        std::fprintf(stderr, "  [bench warmup] ctx=%d pf=%.1fms dec_tok=%d -> cache reset\n",
                     w_len, w_res.prefill_ms, w_res.committed_tokens);
    }

    struct TrialRecord {
        int trial_index = 0;
        uint64_t seed = 0;
        std::string prompt_file;
        double tokenize_ms = 0.0;
        PassResult pr;
        std::string output_preview;
    };
    std::vector<TrialRecord> records;
    records.reserve(static_cast<size_t>(n_trials));

    for (int t = 0; t < n_trials; ++t) {
        // Explicit full cross-request KV + drafter reset before every trial
        eng.reset_cache();
        if (df2) df2->reset();
#ifdef ENABLE_DSPARK
        if (ds) ds->reset();
#endif
        // Re-time tokenization cleanly for this trial (separated from prefill & TTFT)
        const auto tk0 = std::chrono::steady_clock::now();
        std::vector<int32_t> trial_ids = tok.encode(inputs[static_cast<size_t>(t)].formatted_prompt, true);
        const double trial_tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tk0).count();
        if (bopt.expect_prompt_tokens > 0 && static_cast<int>(trial_ids.size()) != bopt.expect_prompt_tokens) {
            std::fprintf(stderr, "ASSERTION FAILED on trial %d: prompt_tokens=%zu != %d\n",
                         t, trial_ids.size(), bopt.expect_prompt_tokens);
            return 1;
        }

        inkling2::AdaptiveTreePolicy adapt_policy(bopt.q8_dense, adapt_max_m, draft_seed_ms);
        if (bopt.q8_dense) adapt_policy.seed_costs(12.08, 25.07, 37.57, draft_seed_ms);
        std::mt19937_64 rng(inputs[static_cast<size_t>(t)].seed);

        TrialRecord rec{};
        rec.trial_index = t;
        rec.seed = inputs[static_cast<size_t>(t)].seed;
        rec.prompt_file = inputs[static_cast<size_t>(t)].source_label;
        rec.tokenize_ms = trial_tok_ms;

        if (!run_one_pass(eng, df2, ds, tok, sampler, &adapt_policy, trial_ids, rcfg, rng, rec.pr, err)) {
            std::fprintf(stderr, "Bench trial %d error: %s\n", t, err.c_str());
            return 1;
        }

        std::string decoded = trim_whitespace(tok.decode(rec.pr.gen_ids));
        if (decoded.size() > 160) {
            size_t cut = 160;
            while (cut > 0 && (static_cast<unsigned char>(decoded[cut]) & 0xC0u) == 0x80u) {
                --cut;
            }
            rec.output_preview = decoded.substr(0, cut);
        } else {
            rec.output_preview = decoded;
        }

        std::fprintf(
            stderr,
            "  [bench trial %d/%d] seed=%llu ctx=%d->%d tok=%.1fms | pf_wall=%.1fms (%.0f tok/s) "
            "pf_gpu=%.1fms (%.0f tok/s) ttft=%.1fms | dec=%.1f tok/s (%d tok, r=%d, acc=%.3f, tau=%.2f, eos=%d) "
            "| itl_step p50=%.2f p95=%.2f p99=%.2fms | itl_tok p50=%.2f p95=%.2f p99=%.2fms | rss=%.2fGiB mtl=%.2fGiB\n",
            t + 1, n_trials, static_cast<unsigned long long>(rec.seed),
            rec.pr.initial_ctx, rec.pr.final_ctx, rec.tokenize_ms,
            rec.pr.prefill_ms, rec.pr.prefill_tok_s,
            rec.pr.prefill_gpu_ms, rec.pr.prefill_gpu_tok_s, rec.pr.ttft_ms,
            rec.pr.decode_tok_s, rec.pr.committed_tokens, rec.pr.rounds,
            rec.pr.acceptance_rate, rec.pr.avg_committed_per_verify, rec.pr.early_eos ? 1 : 0,
            rec.pr.itl_step_ms_p50, rec.pr.itl_step_ms_p95, rec.pr.itl_step_ms_p99,
            rec.pr.itl_token_ms_p50, rec.pr.itl_token_ms_p95, rec.pr.itl_token_ms_p99,
            double(rec.pr.peak_rss_bytes) / (1024.0 * 1024.0 * 1024.0),
            double(rec.pr.peak_metal_allocated_bytes) / (1024.0 * 1024.0 * 1024.0));

        records.push_back(std::move(rec));
    }

    const char* df2_q_names[] = {"q6", "mlp-q4", "backbone-q4", "q4"};
    std::ostringstream js;
    js << std::fixed << std::setprecision(4);
    js << "{\n";
    js << "  \"mode\": \"bench\",\n";
    js << "  \"config\": {\n";
    js << "    \"device\": \"" << json_escape(eng.device_name()) << "\",\n";
    js << "    \"gpu_cores\": " << eng.gpu_core_count() << ",\n";
    js << "    \"model\": \"" << json_escape(bopt.checkpoint) << "\",\n";
    js << "    \"dflash2\": \"" << json_escape(bopt.dflash2_dir) << "\",\n";
    js << "    \"drafter\": \"" << ((rcfg.draft_mode == DraftMode::Off) ? "none" : drafter_kind_name(rcfg.drafter_kind)) << "\",\n";
    js << "    \"draft_mode\": \"" << draft_mode_name(rcfg.draft_mode) << "\",\n";
    js << "    \"df2_quant\": \"" << df2_q_names[std::clamp(bopt.df2_quant_mode, 0, 3)] << "\",\n";
    js << "    \"q8_dense\": " << (bopt.q8_dense ? "true" : "false") << ",\n";
    js << "    \"use_suffix\": " << (rcfg.use_suffix ? "true" : "false") << ",\n";
    js << "    \"use_leviathan\": " << (rcfg.use_leviathan ? "true" : "false") << ",\n";
    js << "    \"draft_temp_scale\": " << rcfg.draft_temp_scale << ",\n";
    js << "    \"draft_filter\": " << (rcfg.draft_filter ? "true" : "false") << ",\n";
    js << "    \"temperature\": " << rcfg.temperature << ",\n";
    js << "    \"top_p\": " << rcfg.top_p << ",\n";
    js << "    \"min_p\": " << rcfg.min_p << ",\n";
    js << "    \"top_k\": " << rcfg.top_k << ",\n";
    js << "    \"rep_penalty\": " << rcfg.rep_penalty << ",\n";
    js << "    \"max_tokens\": " << rcfg.max_tokens << ",\n";
    js << "    \"max_context\": " << eng.max_context() << ",\n";
    js << "    \"chunk\": " << bopt.chunk << ",\n";
    js << "    \"shortlist_k\": " << bopt.shortlist_k << ",\n";
    js << "    \"prefill_only\": " << (rcfg.prefill_only ? "true" : "false") << ",\n";
    js << "    \"warmup\": " << (bopt.warmup ? "true" : "false") << ",\n";
    js << "    \"expect_prompt_tokens\": " << bopt.expect_prompt_tokens << "\n";
    js << "  },\n";
    js << "  \"init\": {\n";
    js << "    \"init_ms\": " << bopt.init_ms << ",\n";
    js << "    \"drafter_init_ms\": " << bopt.drafter_init_ms << ",\n";
    js << "    \"zero_copy_weight_bytes\": " << eng.zero_copy_weight_bytes() << ",\n";
    js << "    \"kv_cache_bytes\": " << eng.kv_cache_bytes() << ",\n";
    js << "    \"aux_weight_bytes\": " << eng.aux_weight_bytes() << ",\n";
    js << "    \"q8_weight_bytes\": " << eng.q8_weight_bytes() << ",\n";
    js << "    \"drafter_gpu_bytes\": " << bopt.drafter_gpu_bytes << "\n";
    js << "  },\n";
    js << "  \"itl_definitions\": {\n";
    js << "    \"itl_step_ms\": \"Per-verify-round (or M=1 decode step) wall-clock latency in ms between consecutive token emission boundaries; percentiles computed over all verify rounds.\",\n";
    js << "    \"itl_token_ms\": \"Per-emitted-token effective inter-token latency in ms (round_wall_ms / round_committed_tokens, weighted once per committed decode token); percentiles computed over all committed decode tokens.\"\n";
    js << "  },\n";
    js << "  \"trials\": [\n";
    for (size_t i = 0; i < records.size(); ++i) {
        const auto& rec = records[i];
        const auto& pr = rec.pr;
        js << "    {\n";
        js << "      \"trial_index\": " << rec.trial_index << ",\n";
        js << "      \"seed\": " << rec.seed << ",\n";
        js << "      \"prompt_file\": \"" << json_escape(rec.prompt_file) << "\",\n";
        js << "      \"tokenize_ms\": " << rec.tokenize_ms << ",\n";
        js << "      \"prompt_tokens\": " << pr.prompt_tokens << ",\n";
        js << "      \"initial_ctx\": " << pr.initial_ctx << ",\n";
        js << "      \"final_ctx\": " << pr.final_ctx << ",\n";
        js << "      \"prefill_wall_ms\": " << pr.prefill_ms << ",\n";
        js << "      \"prefill_gpu_ms\": " << pr.prefill_gpu_ms << ",\n";
        js << "      \"prefill_encode_ms\": " << pr.prefill_encode_ms << ",\n";
        js << "      \"prefill_tok_s\": " << pr.prefill_tok_s << ",\n";
        js << "      \"prefill_gpu_tok_s\": " << pr.prefill_gpu_tok_s << ",\n";
        js << "      \"ttft_ms\": " << pr.ttft_ms << ",\n";
        js << "      \"ttft_incl_tokenize_ms\": " << (rec.tokenize_ms + pr.ttft_ms) << ",\n";
        js << "      \"decode_wall_ms\": " << pr.decode_wall_ms << ",\n";
        js << "      \"decode_tok_s\": " << pr.decode_tok_s << ",\n";
        js << "      \"total_s\": " << pr.total_s << ",\n";
        js << "      \"committed_tokens\": " << pr.committed_tokens << ",\n";
        js << "      \"committed_decode_tokens\": " << pr.emitted_in_decode << ",\n";
        js << "      \"proposed_draft_tokens\": " << pr.proposed_draft_tokens << ",\n";
        js << "      \"accepted_draft_tokens\": " << pr.accepted_draft_tokens << ",\n";
        js << "      \"acceptance_rate\": " << pr.acceptance_rate << ",\n";
        js << "      \"avg_committed_per_verify\": " << pr.avg_committed_per_verify << ",\n";
        js << "      \"tau\": " << pr.tau << ",\n";
        js << "      \"verify_rounds\": " << pr.rounds << ",\n";
        js << "      \"neural_rounds\": " << pr.neural_rounds << ",\n";
        js << "      \"suffix_rounds\": " << pr.suffix_rounds << ",\n";
        js << "      \"tree_rounds\": " << pr.tree_rounds << ",\n";
        js << "      \"mean_verify_rows\": " << pr.mean_verify_rows << ",\n";
        js << "      \"mean_draft_ms\": " << pr.mean_draft_ms << ",\n";
        js << "      \"mean_verify_ms\": " << pr.mean_verify_ms << ",\n";
        js << "      \"mean_commit_ms\": " << pr.mean_commit_ms << ",\n";
        js << "      \"mean_sample_ms\": " << pr.mean_sample_ms << ",\n";
        js << "      \"itl_step_ms_p50\": " << pr.itl_step_ms_p50 << ",\n";
        js << "      \"itl_step_ms_p95\": " << pr.itl_step_ms_p95 << ",\n";
        js << "      \"itl_step_ms_p99\": " << pr.itl_step_ms_p99 << ",\n";
        js << "      \"itl_token_ms_p50\": " << pr.itl_token_ms_p50 << ",\n";
        js << "      \"itl_token_ms_p95\": " << pr.itl_token_ms_p95 << ",\n";
        js << "      \"itl_token_ms_p99\": " << pr.itl_token_ms_p99 << ",\n";
        js << "      \"early_eos\": " << (pr.early_eos ? "true" : "false") << ",\n";
        js << "      \"truncated_by_context\": " << (pr.truncated_by_context ? "true" : "false") << ",\n";
        js << "      \"peak_rss_bytes\": " << pr.peak_rss_bytes << ",\n";
        js << "      \"peak_phys_footprint_bytes\": " << pr.peak_phys_footprint_bytes << ",\n";
        js << "      \"process_max_rss_bytes\": " << pr.process_max_rss_bytes << ",\n";
        js << "      \"peak_metal_allocated_bytes\": " << pr.peak_metal_allocated_bytes << ",\n";
        js << "      \"output_preview\": \"" << json_escape(rec.output_preview) << "\"\n";
        js << "    }" << (i + 1 < records.size() ? "," : "") << "\n";
    }
    js << "  ]\n";
    js << "}\n";

    if (!bopt.json_out.empty()) {
        std::filesystem::path jp(bopt.json_out);
        if (jp.has_parent_path()) std::filesystem::create_directories(jp.parent_path());
        write_file_text(bopt.json_out, js.str());
        std::fprintf(stderr, "Wrote bench JSON to %s\n", bopt.json_out.c_str());
    } else {
        std::printf("%s", js.str().c_str());
    }

    if (!bopt.dump_tokens_out.empty()) {
        std::filesystem::path dp(bopt.dump_tokens_out);
        if (dp.has_parent_path()) std::filesystem::create_directories(dp.parent_path());
        std::ostringstream ts;
        ts << "{\n  \"trials\": [\n";
        for (size_t i = 0; i < records.size(); ++i) {
            ts << "    {\"trial_index\": " << records[i].trial_index
               << ", \"seed\": " << records[i].seed
               << ", \"prompt_file\": \"" << json_escape(records[i].prompt_file) << "\""
               << ", \"token_ids\": [";
            const auto& g = records[i].pr.gen_ids;
            for (size_t j = 0; j < g.size(); ++j) {
                if (j > 0) ts << ",";
                ts << g[j];
            }
            ts << "]}" << (i + 1 < records.size() ? "," : "") << "\n";
        }
        ts << "  ]\n}\n";
        write_file_text(bopt.dump_tokens_out, ts.str());
        std::fprintf(stderr, "Wrote token IDs JSON to %s\n", bopt.dump_tokens_out.c_str());
    }
    return 0;
}

void print_usage() {
    std::printf(
        "inkling2-metal-turbo — Bare-metal Metal 4.0 NAX inference for Inkling-2-Mini + DFlash 2\n"
        "\n"
        "Usage:\n"
        "  inkling2-metal-turbo --model DIR --dflash2 DIR --prompt \"...\" [options]\n"
        "  inkling2-metal-turbo --model DIR --dflash2 DIR --input FILE [options]\n"
        "  inkling2-metal-turbo bench --model DIR [--dflash2 DIR] --prompt-file FILE [bench options]\n"
        "  inkling2-metal-turbo verify-bench --model DIR [--dflash2 DIR] [--json-out FILE]\n"
        "  inkling2-metal-turbo --count-tokens --model DIR --prompt-file FILE [--expect-prompt-tokens N]\n"
        "  inkling2-metal-turbo --self-test-leviathan\n"
        "\n"
        "Model & Input:\n"
        "  --model, --checkpoint DIR   Path to Inkling-2-Mini safetensors directory (or $INKLING2_MODEL_DIR)\n"
        "  --dflash2, --dflash2-dir DIR Path to incoai/Inkling-2-Mini-DFlash2 directory (or $INKLING2_DFLASH2_DIR)\n"
        "  --prompt TEXT               Inline user prompt text\n"
        "  --input, --input-file PATH  Read user prompt/document from a file\n"
        "  --prompt-file PATH          Read prompt from a file (repeatable in bench mode)\n"
        "  --prompt-files CSV          Comma-separated prompt files for multi-trial bench mode\n"
        "  --raw-prompt                Encode prompt verbatim without adding Inkling-2 chat template\n"
        "  --system TEXT               Optional system prompt (default: empty)\n"
        "  --user-prefix TEXT          Optional prefix prepended to user message (default: empty)\n"
        "  --passes N                  Number of chained generation passes (default: 1)\n"
        "  --output-dir DIR            Write per-pass outputs as iter_01.md, iter_02.md, ...\n"
        "  --stream                    Stream tokens to stdout as they are verified\n"
        "\n"
        "Speculative Decoding & Precision:\n"
        "  --draft-mode MODE           off | block8 | tree8 | adapt | adapt16 | tree16 (default: block8)\n"
        "  --df2-quant MODE            DFlash 2 weight quant: q6 | mlp-q4 | backbone-q4 | q4 (default: mlp-q4)\n"
        "  --df2-q4 / --df2-q6         Shorthand for --df2-quant q4 / q6\n"
        "  --suffix / --no-suffix      Enable/disable zero-cost CPU SuffixLookupCache (default: on;\n"
        "                              use --no-suffix for pure neural benchmarks)\n"
        "  --suffix-min-match N        Min n-gram context length to trigger suffix bypass (default: 4)\n"
        "  --suffix-max-draft N        Max suffix draft length up to 31 (default: 31)\n"
        "  --leviathan / --no-leviathan Exact Leviathan/SpecInfer rejection sampling (default: on)\n"
        "  --draft-temp-scale F        Draft proposal temperature multiplier (default: 0.70)\n"
        "  --draft-filter / --no-draft-filter  Apply target min_p/top_p to draft q(x) (default: on)\n"
        "  --branch-beta F             SpecInfer sibling branch weight (default: 0.25)\n"
        "  --sel-temp F                DFlash 2 lattice selector temperature (default: 1.0)\n"
        "  --max-branch N              Max children/node in DFlash 2 lattice tree (default: 4)\n"
        "  --shortlist-k N             2-bit LM head shortlist size: 320, 640, or 1280 (default: 640)\n"
        "  --q8-dense / --bf16-dense   In-memory Q8G64 dense projections vs exact BF16 (default: --q8-dense)\n"
        "  --exact-head                Use full BF16 unembed in DFlash 2 (diagnostic)\n"
        "  --no-embed-norm             Disable target embed_norm in DFlash 2 (diagnostic)\n"
#ifdef ENABLE_DSPARK
        "  --drafter dflash2|dspark    Select speculative drafter (default: dflash2)\n"
        "  --dspark-metallib PATH      Path to dspark_kernels.metallib\n"
        "  --moe-metallib PATH         Path to moe_nax_prefill.metallib\n"
        "  --dspark-moe-prefill / --no-dspark-moe-prefill  Toggle external NAX MoE prefill hook\n"
#endif
        "\n"
        "Sampling & Context:\n"
        "  --max-tokens N              Max generated tokens per pass (default: 1200)\n"
        "  --max-context N             KV cache context capacity (default: 4096)\n"
        "  --chunk, --max-prefill-chunk N  Prefill chunk size (default: 1024)\n"
        "  --temperature F             Sampling temperature; 0.0 = greedy (default: 1.0)\n"
        "  --top-p F                   Nucleus sampling probability (default: 0.95)\n"
        "  --min-p F                   Min-p relative probability threshold; 0.0 disables (default: 0.03)\n"
        "  --top-k N                   Top-k cutoff; 0 disables (default: 256)\n"
        "  --rep-penalty F             Repetition penalty over last 256 tokens (default: 1.0)\n"
        "  --seed N                    RNG seed (default: 42)\n"
        "\n"
        "Benchmarking & Verification:\n"
        "  bench, --bench              Run instrumented benchmark mode (full KV/drafter reset per trial)\n"
        "  --expect-prompt-tokens N    Hard-assert prompt token count == N (bench / --count-tokens)\n"
        "  --trials N                  Number of timed trials in bench mode (default: 1 or #prompt-files)\n"
        "  --seeds CSV                 Comma-separated per-trial RNG seeds (e.g. 101,202,303,404,505)\n"
        "  --warmup 0|1                Run untimed warmup pass before bench trials (default: 1)\n"
        "  --prefill-only              Measure pure prefill + TTFT only, skipping decode loop\n"
        "  --dump-tokens PATH          Write per-trial committed token IDs JSON (exactness parity check)\n"
        "  --count-tokens              CPU-only: load tokenizer, count prompt tokens, verify assertion, exit\n"
        "  --self-test-leviathan       Run 250k-trial chi-squared exactness self-test (CPU-only) and exit\n"
        "  verify-bench, --verify-bench Micro-benchmark M=1..16 verify + DFlash 2 draft latency\n"
        "  --json-out PATH             Write bench or verify-bench JSON summary\n"
        "  --metallib PATH             Override path to inkling2.metallib\n"
        "  --dflash2-metallib PATH     Override path to dflash2_kernels.metallib\n"
        "  --force-metal3              Force Metal 3.2 simdgroup_matrix fallback metallibs (auto on M1-M4)\n"
        "  -h, --help                  Show this help message\n");
}

}  // namespace

int main(int argc, char** argv) {
    std::string checkpoint = env_or_empty("INKLING2_MODEL_DIR");
    std::string metallib_override;
    std::string dflash2_dir = env_or_empty("INKLING2_DFLASH2_DIR");
    std::string dflash2_metallib_override;
#ifdef ENABLE_DSPARK
    std::string dspark_metallib = "dspark_kernels.metallib";
    std::string moe_metallib = "moe_nax_prefill.metallib";
    bool use_dspark_moe_prefill = false;
#endif
    std::string prompt_text;
    std::string input_file;
    std::vector<std::string> prompt_files;
    std::string output_dir;
    std::string json_out;
    std::string dump_tokens_out;
    std::string system_prompt;
    std::string user_prefix;
    bool run_vbench = false;
    bool run_bench = false;
    bool count_tokens_only = false;
    bool raw_prompt = false;
    int expect_prompt_tokens = 0;
    int bench_trials = 0;
    bool bench_trials_explicit = false;
    std::vector<uint64_t> bench_seeds;
    bool bench_warmup = true;
    int passes = 1;
    int max_context = 4096;
    bool max_context_explicit = false;
    int chunk = 1024;
    int shortlist_k = 640;
    uint64_t seed = 42;
    bool q8_dense = true;
    bool force_metal3 = false;
    bool df2_embed_norm = true;
    bool df2_exact_head = false;
    int df2_quant_mode = 1;  // 0=q6, 1=mlp-q4, 2=backbone-q4, 3=q4
    RunConfig rcfg{};

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) { std::fprintf(stderr, "Missing value for %s\n", flag); std::exit(2); }
            return argv[++i];
        };
        if (a == "--self-test-leviathan") return run_leviathan_self_test() ? 0 : 1;
        else if (a == "verify-bench" || a == "--verify-bench") run_vbench = true;
        else if (a == "bench" || a == "--bench") run_bench = true;
        else if (a == "--count-tokens") count_tokens_only = true;
        else if (a == "--model" || a == "--checkpoint") checkpoint = need(a.c_str());
        else if (a == "--metallib") metallib_override = need("--metallib");
        else if (a == "--dflash2" || a == "--dflash2-dir") dflash2_dir = need(a.c_str());
        else if (a == "--dflash2-metallib") dflash2_metallib_override = need("--dflash2-metallib");
        else if (a == "--prompt") prompt_text = need("--prompt");
        else if (a == "--input" || a == "--input-file") input_file = need(a.c_str());
        else if (a == "--prompt-file") prompt_files.push_back(need("--prompt-file"));
        else if (a == "--prompt-files") {
            auto parsed = parse_string_csv(need("--prompt-files"));
            prompt_files.insert(prompt_files.end(), parsed.begin(), parsed.end());
        }
        else if (a == "--raw-prompt") raw_prompt = true;
        else if (a == "--expect-prompt-tokens") expect_prompt_tokens = std::stoi(need("--expect-prompt-tokens"));
        else if (a == "--trials") { bench_trials = std::stoi(need("--trials")); bench_trials_explicit = true; }
        else if (a == "--seeds") bench_seeds = parse_u64_csv(need("--seeds"));
        else if (a == "--warmup") {
            std::string w = need("--warmup");
            if (w == "0" || w == "false" || w == "no") bench_warmup = false;
            else if (w == "1" || w == "true" || w == "yes") bench_warmup = true;
            else { std::fprintf(stderr, "Invalid --warmup value (expected 0 or 1): %s\n", w.c_str()); return 2; }
        }
        else if (a == "--prefill-only") rcfg.prefill_only = true;
        else if (a == "--dump-tokens") dump_tokens_out = need("--dump-tokens");
        else if (a == "--output-dir") output_dir = need("--output-dir");
        else if (a == "--json-out") json_out = need("--json-out");
        else if (a == "--passes") passes = std::stoi(need("--passes"));
        else if (a == "--max-tokens") rcfg.max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--max-context") { max_context = std::stoi(need("--max-context")); max_context_explicit = true; }
        else if (a == "--chunk" || a == "--max-prefill-chunk") chunk = std::stoi(need(a.c_str()));
        else if (a == "--temperature") rcfg.temperature = std::stof(need("--temperature"));
        else if (a == "--top-p") rcfg.top_p = std::stof(need("--top-p"));
        else if (a == "--min-p") rcfg.min_p = std::stof(need("--min-p"));
        else if (a == "--top-k") rcfg.top_k = std::stoi(need("--top-k"));
        else if (a == "--rep-penalty") rcfg.rep_penalty = std::stof(need("--rep-penalty"));
        else if (a == "--sel-temp") rcfg.sel_temp = std::stof(need("--sel-temp"));
        else if (a == "--max-branch") rcfg.max_branch = std::stoi(need("--max-branch"));
        else if (a == "--leviathan") rcfg.use_leviathan = true;
        else if (a == "--no-leviathan") rcfg.use_leviathan = false;
        else if (a == "--draft-temp-scale") rcfg.draft_temp_scale = std::stof(need("--draft-temp-scale"));
        else if (a == "--draft-filter") rcfg.draft_filter = true;
        else if (a == "--no-draft-filter") rcfg.draft_filter = false;
        else if (a == "--branch-beta") rcfg.branch_beta = std::stof(need("--branch-beta"));
        else if (a == "--seed") seed = std::stoull(need("--seed"));
        else if (a == "--system") system_prompt = need("--system");
        else if (a == "--user-prefix") user_prefix = need("--user-prefix");
        else if (a == "--shortlist-k") shortlist_k = std::stoi(need("--shortlist-k"));
        else if (a == "--suffix") rcfg.use_suffix = true;
        else if (a == "--no-suffix") rcfg.use_suffix = false;
        else if (a == "--suffix-min-match") rcfg.suffix_min_match = std::stoi(need("--suffix-min-match"));
        else if (a == "--suffix-max-draft") rcfg.suffix_max_draft = std::stoi(need("--suffix-max-draft"));
        else if (a == "--q8-dense") q8_dense = true;
        else if (a == "--bf16-dense") q8_dense = false;
        else if (a == "--force-metal3") force_metal3 = true;
        else if (a == "--no-embed-norm") df2_embed_norm = false;
        else if (a == "--exact-head") df2_exact_head = true;
        else if (a == "--df2-q4") df2_quant_mode = 3;
        else if (a == "--df2-q6") df2_quant_mode = 0;
        else if (a == "--df2-quant") {
            std::string q = need("--df2-quant");
            if (q == "q6") df2_quant_mode = 0;
            else if (q == "mlp-q4") df2_quant_mode = 1;
            else if (q == "backbone-q4") df2_quant_mode = 2;
            else if (q == "q4") df2_quant_mode = 3;
            else { std::fprintf(stderr, "Unknown --df2-quant: %s\n", q.c_str()); return 2; }
        }
        else if (a == "--stream") rcfg.stream = true;
        else if (a == "--drafter") {
            std::string k = need("--drafter");
            if (k == "dflash2") rcfg.drafter_kind = DrafterKind::DFlash2;
#ifdef ENABLE_DSPARK
            else if (k == "dspark") rcfg.drafter_kind = DrafterKind::DSpark;
#else
            else if (k == "dspark") {
                std::fprintf(stderr, "DSpark drafter is disabled in this build. Rebuild with `make ENABLE_DSPARK=1 DSPARK_DIR=...`.\n");
                return 2;
            }
#endif
            else { std::fprintf(stderr, "Unknown --drafter: %s\n", k.c_str()); return 2; }
        }
#ifdef ENABLE_DSPARK
        else if (a == "--dspark-metallib") dspark_metallib = need("--dspark-metallib");
        else if (a == "--moe-metallib") moe_metallib = need("--moe-metallib");
        else if (a == "--dspark-moe-prefill") use_dspark_moe_prefill = true;
        else if (a == "--no-dspark-moe-prefill") use_dspark_moe_prefill = false;
#endif
        else if (a == "--draft-mode") {
            std::string m = need("--draft-mode");
            if (m == "off") rcfg.draft_mode = DraftMode::Off;
            else if (m == "block8") rcfg.draft_mode = DraftMode::Block8;
            else if (m == "tree8") rcfg.draft_mode = DraftMode::Tree8;
            else if (m == "adapt") rcfg.draft_mode = DraftMode::Adapt;
            else if (m == "adapt16") rcfg.draft_mode = DraftMode::Adapt16;
            else if (m == "tree16") rcfg.draft_mode = DraftMode::Tree16;
            else { std::fprintf(stderr, "Unknown --draft-mode: %s\n", m.c_str()); return 2; }
        } else if (a == "-h" || a == "--help") {
            print_usage(); return 0;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", a.c_str()); return 2;
        }
    }

    if (checkpoint.empty()) {
        std::fprintf(stderr, "Error: --model <DIR> is required (or set INKLING2_MODEL_DIR).\n\n");
        print_usage();
        return 1;
    }
    if (prompt_files.empty() && !input_file.empty()) {
        prompt_files.push_back(input_file);
    }

    if (count_tokens_only) {
        std::string terr;
        inkling2::Tokenizer tok;
        if (!tok.load_from_checkpoint_dir(checkpoint, terr)) {
            std::fprintf(stderr, "Tokenizer error: %s\n", terr.c_str());
            return 1;
        }
        if (prompt_files.empty() && prompt_text.empty()) {
            std::fprintf(stderr, "Error: --count-tokens requires --prompt-file or --prompt.\n");
            return 1;
        }
        bool all_ok = true;
        std::printf("[\n");
        const size_t n_items = !prompt_files.empty() ? prompt_files.size() : 1u;
        for (size_t idx = 0; idx < n_items; ++idx) {
            const std::string label = !prompt_files.empty() ? prompt_files[idx] : "<inline>";
            const std::string body = !prompt_files.empty() ? read_file_raw(label) : prompt_text;
            const std::string formatted = format_chat_prompt(system_prompt, user_prefix, body, raw_prompt);
            const auto raw_ids = tok.encode(body, true);
            const auto full_ids = tok.encode(formatted, true);
            const bool match = (expect_prompt_tokens <= 0) || (static_cast<int>(full_ids.size()) == expect_prompt_tokens);
            if (!match) all_ok = false;
            std::printf("  {\"file\": \"%s\", \"raw_tokens\": %zu, \"prompt_tokens\": %zu, \"expected\": %d, \"ok\": %s}%s\n",
                        json_escape(label).c_str(), raw_ids.size(), full_ids.size(),
                        expect_prompt_tokens, match ? "true" : "false",
                        (idx + 1 < n_items ? "," : ""));
        }
        std::printf("]\n");
        return all_ok ? 0 : 1;
    }

    if (!run_vbench && prompt_text.empty() && prompt_files.empty()) {
        std::fprintf(stderr, "Error: provide --prompt \"...\", --input <PATH>, or --prompt-file <PATH> (or run verify-bench / --self-test-leviathan).\n\n");
        print_usage();
        return 1;
    }
    if (!output_dir.empty()) std::filesystem::create_directories(output_dir);

    const bool hw_metal4 = inkling2::Engine::supports_metal4();
    const bool use_metal3 = force_metal3 || !hw_metal4;
    const char* ink_lib_name = use_metal3 ? "inkling2_m3.metallib" : "inkling2.metallib";
    const char* ink_lib_rel  = use_metal3 ? "metal3_port/build/inkling2_m3.metallib"
                                          : "inkling2-metal-opt-v2/build/inkling2.metallib";
    const char* df2_lib_name = use_metal3 ? "dflash2_kernels_m3.metallib" : "dflash2_kernels.metallib";
    const char* df2_lib_rel  = use_metal3 ? "metal3_port/build/dflash2_kernels_m3.metallib"
                                          : "dflash2_inkling2_v2/build/dflash2_kernels.metallib";
    const std::string metallib = resolve_metallib(
        metallib_override, ink_lib_name, ink_lib_rel);
    const std::string dflash2_metallib = resolve_metallib(
        dflash2_metallib_override, df2_lib_name, df2_lib_rel);

    std::string err;
    const auto t_init0 = std::chrono::steady_clock::now();
    inkling2::Tokenizer tok;
    if (!tok.load_from_checkpoint_dir(checkpoint, err)) {
        std::fprintf(stderr, "Tokenizer error: %s\n", err.c_str()); return 1;
    }

    // In bench mode, pre-check prompt lengths before Engine::init so mismatches fail immediately
    // (before allocating multi-GiB KV caches) and auto-size max_context if not explicitly specified.
    if (run_bench) {
        int max_prompt_tok = 0;
        const size_t n_check = !prompt_files.empty() ? prompt_files.size() : 1u;
        for (size_t idx = 0; idx < n_check; ++idx) {
            const std::string label = !prompt_files.empty() ? prompt_files[idx] : "<inline>";
            const std::string body = !prompt_files.empty() ? read_file_raw(label) : prompt_text;
            const std::string formatted = format_chat_prompt(system_prompt, user_prefix, body, raw_prompt);
            const int ptok = static_cast<int>(tok.encode(formatted, true).size());
            if (expect_prompt_tokens > 0 && ptok != expect_prompt_tokens) {
                std::fprintf(
                    stderr,
                    "ASSERTION FAILED: prompt '%s' tokenized to %d tokens, expected exactly %d tokens (--expect-prompt-tokens).\n",
                    label.c_str(), ptok, expect_prompt_tokens);
                return 1;
            }
            max_prompt_tok = std::max(max_prompt_tok, ptok);
        }
        const int needed_ctx = max_prompt_tok + (rcfg.prefill_only ? 64 : (rcfg.max_tokens + 64));
        if (!max_context_explicit && needed_ctx > max_context) {
            max_context = needed_ctx;
        } else if (max_context_explicit && max_prompt_tok + (rcfg.prefill_only ? 1 : rcfg.max_tokens) > max_context) {
            std::fprintf(
                stderr,
                "ASSERTION FAILED: prompt requires %d context tokens (%d prompt + %d output) > --max-context %d.\n",
                max_prompt_tok + (rcfg.prefill_only ? 1 : rcfg.max_tokens),
                max_prompt_tok, (rcfg.prefill_only ? 1 : rcfg.max_tokens), max_context);
            return 1;
        }
    }

    inkling2::EngineOptions opts;
    opts.checkpoint_dir = checkpoint;
    opts.metallib_path = metallib;
    opts.max_context = max_context;
    opts.max_prefill_chunk = chunk;
    opts.use_nax_prefill = true;
    opts.q8_dense = q8_dense;
    opts.force_metal3 = use_metal3;

    inkling2::Engine eng;
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "Engine init error: %s\n", err.c_str()); return 1;
    }

#ifdef ENABLE_DSPARK
    std::unique_ptr<inkling2::Inkling2MoePrefill> ext_moe;
    std::array<inkling2::MoeLayerWeights, inkling2::kNumPhysicalLayers> ext_moe_w {};
    if (use_dspark_moe_prefill) {
        ext_moe = std::make_unique<inkling2::Inkling2MoePrefill>();
        inkling2::MoePrefillConfig mcfg{};
        mcfg.metallib_path = moe_metallib;
        mcfg.max_tokens = std::max(chunk, 1024);
        mcfg.mtl_device = eng.metal_device();
        mcfg.mtl_command_queue = eng.metal_command_queue();
        if (!ext_moe->init(mcfg, err)) {
            std::fprintf(stderr, "Inkling2MoePrefill init error: %s\n", err.c_str()); return 1;
        }
        for (int l = 0; l < inkling2::kNumPhysicalLayers; ++l) {
            const auto lv = eng.layer_moe_weight_view(l);
            auto& mw = ext_moe_w[static_cast<size_t>(l)];
            mw.format = lv.mxfp8 ? inkling2::MoeWeightFormat::MXFP8 : inkling2::MoeWeightFormat::NVFP4;
            mw.gate_weight_buf = lv.weights_mtl_buffer; mw.gate_weight_off = static_cast<size_t>(lv.gate_weight_off);
            mw.gate_bias_buf = lv.gate_bias_mtl_buffer; mw.gate_bias_off = 0;
            mw.w13_weight_buf = lv.weights_mtl_buffer; mw.w13_weight_off = static_cast<size_t>(lv.w13_weight_off);
            mw.w13_scale_buf = lv.weights_mtl_buffer; mw.w13_scale_off = static_cast<size_t>(lv.w13_scale_off);
            mw.w2_weight_buf = lv.weights_mtl_buffer; mw.w2_weight_off = static_cast<size_t>(lv.w2_weight_off);
            mw.w2_scale_buf = lv.weights_mtl_buffer; mw.w2_scale_off = static_cast<size_t>(lv.w2_scale_off);
            mw.w13_outer_scale_buf = lv.w13_outer_scale_mtl_buffer; mw.w13_outer_scale_off = 0;
            mw.w2_outer_scale_buf = lv.w2_outer_scale_mtl_buffer; mw.w2_outer_scale_off = 0;
        }
        eng.set_external_moe_prefill_hook(
            [&](int phys_layer, void* x_bf16_buf, void* moe_sum_buf, int32_t rows, void* mtl_cb, std::string& herr) {
                return ext_moe->forward_gpu(ext_moe_w[static_cast<size_t>(phys_layer)],
                                            x_bf16_buf, 0, moe_sum_buf, 0, true, rows, mtl_cb, nullptr, herr);
            });
    }
#endif

    std::unique_ptr<inkling2::DFlash2Drafter> df2;
#ifdef ENABLE_DSPARK
    std::unique_ptr<inkling2::DSparkDrafter> ds;
#endif
    double drafter_init_ms = 0.0;
    size_t drafter_gpu_bytes = 0;
    const bool want_df2 = (rcfg.draft_mode != DraftMode::Off && rcfg.drafter_kind == DrafterKind::DFlash2 && !dflash2_dir.empty());
    if (!run_vbench && rcfg.draft_mode != DraftMode::Off && rcfg.drafter_kind == DrafterKind::DFlash2 && dflash2_dir.empty()) {
        std::fprintf(stderr, "Note: --dflash2 not provided; falling back to --draft-mode off (M=1 baseline).\n");
        rcfg.draft_mode = DraftMode::Off;
    }

    if (want_df2) {
        df2 = std::make_unique<inkling2::DFlash2Drafter>();
        inkling2::DFlash2Config dcfg{};
        dcfg.dflash2_dir = dflash2_dir;
        dcfg.target_safetensors_path = checkpoint + "/model-00001-of-00001.safetensors";
        dcfg.metallib_path = dflash2_metallib;
        dcfg.mtl_device = eng.metal_device();
        dcfg.mtl_command_queue = eng.metal_command_queue();
        dcfg.use_embed_norm = df2_embed_norm;
        dcfg.exact_head_bf16 = df2_exact_head;
        dcfg.quant_mode = df2_quant_mode;
        dcfg.shortlist_k = shortlist_k;
        dcfg.force_metal3 = use_metal3;
        if (!df2->init(dcfg, err)) {
            std::fprintf(stderr, "DFlash2Drafter init error: %s\n", err.c_str()); return 1;
        }
        drafter_init_ms = df2->init_ms();
        drafter_gpu_bytes = df2->gpu_memory_bytes();
    }
#ifdef ENABLE_DSPARK
    else if (rcfg.draft_mode != DraftMode::Off && rcfg.drafter_kind == DrafterKind::DSpark) {
        ds = std::make_unique<inkling2::DSparkDrafter>();
        inkling2::DSparkConfig dcfg{};
        dcfg.mtp_safetensors_path = checkpoint + "/mtp.safetensors";
        dcfg.target_safetensors_path = checkpoint + "/model-00001-of-00001.safetensors";
        dcfg.metallib_path = dspark_metallib;
        dcfg.max_context = max_context;
        dcfg.vocab_size = inkling2::DSparkGeometry::kVocabUnpadded;
        dcfg.shortlist_k = shortlist_k;
        dcfg.mode = inkling2::DSparkMode::FastQ6ScreenedTopK;
        dcfg.mtl_device = eng.metal_device();
        dcfg.mtl_command_queue = eng.metal_command_queue();
        const auto td0 = std::chrono::steady_clock::now();
        if (!ds->init(dcfg, err)) {
            std::fprintf(stderr, "DSparkDrafter init error: %s\n", err.c_str()); return 1;
        }
        drafter_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }
#endif

    const char* df2_q_names[] = {"q6", "mlp-q4", "backbone-q4", "q4"};
    const double init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_init0).count();
    std::fprintf(
        stderr,
        "[inkling2-metal-turbo] device=%s (%u cores) backend=%s init=%.1f ms (q8_dense=%d, drafter=%s/%s init=%.1f ms %.1f MiB) "
        "mode=%s lev=%d dts=%.2f suffix=%d chunk=%d max_ctx=%d temp=%.2f top_p=%.2f min_p=%.2f top_k=%d seed=%llu\n",
        eng.device_name().c_str(), eng.gpu_core_count(), use_metal3 ? "metal3-sg" : "metal4-nax", init_ms,
        q8_dense ? 1 : 0,
        (rcfg.draft_mode == DraftMode::Off) ? "none" : drafter_kind_name(rcfg.drafter_kind),
        df2_q_names[std::clamp(df2_quant_mode, 0, 3)], drafter_init_ms,
        double(drafter_gpu_bytes) / (1024.0 * 1024.0),
        draft_mode_name(rcfg.draft_mode), rcfg.use_leviathan ? 1 : 0, rcfg.draft_temp_scale, rcfg.use_suffix ? 1 : 0,
        chunk, max_context, rcfg.temperature, rcfg.top_p, rcfg.min_p, rcfg.top_k, static_cast<unsigned long long>(seed));

    if (run_vbench) {
        return run_verify_bench(eng, df2.get(), tok, q8_dense, json_out);
    }

    if (run_bench) {
        BenchOptions bopt{};
        bopt.prompt_files = prompt_files;
        bopt.inline_prompt = prompt_text;
        bopt.system_prompt = system_prompt;
        bopt.user_prefix = user_prefix;
        bopt.checkpoint = checkpoint;
        bopt.dflash2_dir = dflash2_dir;
        bopt.json_out = json_out;
        bopt.dump_tokens_out = dump_tokens_out;
        bopt.expect_prompt_tokens = expect_prompt_tokens;
        if (bench_trials_explicit) {
            bopt.trials = std::max(1, bench_trials);
        } else if (!prompt_files.empty()) {
            bopt.trials = static_cast<int>(prompt_files.size());
        } else if (!bench_seeds.empty()) {
            bopt.trials = static_cast<int>(bench_seeds.size());
        } else {
            bopt.trials = 1;
        }
        bopt.seeds = bench_seeds;
        bopt.base_seed = seed;
        bopt.warmup = bench_warmup;
        bopt.raw_prompt = raw_prompt;
        bopt.q8_dense = q8_dense;
        bopt.df2_quant_mode = df2_quant_mode;
        bopt.max_context = max_context;
        bopt.chunk = chunk;
        bopt.shortlist_k = shortlist_k;
        bopt.init_ms = init_ms;
        bopt.drafter_init_ms = drafter_init_ms;
        bopt.drafter_gpu_bytes = drafter_gpu_bytes;
#ifdef ENABLE_DSPARK
        DSparkDrafterPtr ds_ptr = ds.get();
#else
        DSparkDrafterPtr ds_ptr = nullptr;
#endif
        return run_bench_mode(eng, df2.get(), ds_ptr, tok, bopt, rcfg);
    }

    std::string current = !prompt_text.empty() ? prompt_text : read_file_text(prompt_files[0]);

    // Seed AdaptiveTreePolicy with measured M5 Max Metal 4.0 Q8 verify curve
    const int adapt_max_m = (rcfg.draft_mode == DraftMode::Adapt16) ? 16 : 8;
    const double draft_seed_ms = (rcfg.drafter_kind == DrafterKind::DFlash2) ? 1.80 : 1.28;
    inkling2::AdaptiveTreePolicy adapt_policy(q8_dense, adapt_max_m, draft_seed_ms);
    if (q8_dense) {
        adapt_policy.seed_costs(12.08, 25.07, 37.57, draft_seed_ms);
    }

    FastExactSampler sampler;
    std::mt19937_64 rng(seed);
    double total_wall_s = 0.0, total_decode_ms = 0.0, total_prefill_ms = 0.0;
    int total_gen_tokens = 0, total_prompt_tokens = 0, total_verified_steps = 0, total_rounds = 0;

    for (int r = 1; r <= passes; ++r) {
        std::string prompt;
        if (!system_prompt.empty()) {
            prompt += "<|message_system|><|content_text|>" + system_prompt + "<|end_message|>";
        }
        prompt += "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                  "<|message_user|><|content_text|>" + user_prefix + current + "<|end_message|>"
                  "<|message_model|><|content_text|>";
        std::vector<int32_t> ids = tok.encode(prompt, true);

        PassResult pr{};
#ifdef ENABLE_DSPARK
        DSparkDrafterPtr ds_ptr = ds.get();
#else
        DSparkDrafterPtr ds_ptr = nullptr;
#endif
        if (!run_one_pass(eng, df2.get(), ds_ptr, tok, sampler, &adapt_policy, ids, rcfg, rng, pr, err)) {
            std::fprintf(stderr, "Pass %d error: %s\n", r, err.c_str()); return 1;
        }
        total_wall_s += pr.total_s;
        total_decode_ms += pr.decode_wall_ms;
        total_prefill_ms += pr.prefill_ms;
        total_gen_tokens += static_cast<int>(pr.gen_ids.size());
        total_prompt_tokens += pr.prompt_tokens;
        total_verified_steps += pr.verified_steps;
        total_rounds += pr.rounds;

        std::string decoded = trim_whitespace(tok.decode(pr.gen_ids));
        if (rcfg.stream) {
            std::printf("\n");
            std::fflush(stdout);
        } else if (passes == 1 && output_dir.empty()) {
            std::printf("%s\n", decoded.c_str());
            std::fflush(stdout);
        }

        const int words = count_words(decoded);
        std::fprintf(
            stderr,
            "  Pass %d: %3d words | %4zu tok (ctx=%d) | total=%5.2fs "
            "(pf=%.0fms %.0f tok/s | dec=%.1f tok/s | tau=%.2f avgM=%.1f r=%d[dr=%d,sfx=%d,tr=%d] "
            "d=%.2f v=%.2f c=%.2f s=%.3fms)\n",
            r, words, pr.gen_ids.size(), pr.prompt_tokens, pr.total_s,
            pr.prefill_ms, pr.prefill_tok_s, pr.decode_tok_s,
            pr.tau, pr.mean_verify_rows, pr.rounds, pr.neural_rounds, pr.suffix_rounds, pr.tree_rounds,
            pr.mean_draft_ms, pr.mean_verify_ms, pr.mean_commit_ms, pr.mean_sample_ms);

        if (!output_dir.empty()) {
            char fname[64];
            std::snprintf(fname, sizeof(fname), "iter_%02d.md", r);
            write_file_text(output_dir + "/" + fname, decoded + "\n");
        }
        current = decoded;
    }

    const double agg_dec_tps = total_decode_ms > 0.0 ? (total_verified_steps * 1000.0 / total_decode_ms) : 0.0;
    const double agg_pf_tps = total_prefill_ms > 0.0 ? (total_prompt_tokens * 1000.0 / total_prefill_ms) : 0.0;
    const double agg_tau = total_rounds > 0 ? (static_cast<double>(total_verified_steps) / total_rounds) : 1.0;

    std::fprintf(
        stderr,
        "[inkling2-metal-turbo] DONE (%d pass%s, %.2fs | %d gen tok | agg_pf=%.0f tok/s | agg_dec=%.1f tok/s | agg_tau=%.2f)\n",
        passes, (passes == 1 ? "" : "es"), total_wall_s, total_gen_tokens, agg_pf_tps, agg_dec_tps, agg_tau);
    return 0;
}
