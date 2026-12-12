#include "inkling2/adaptive_policy.hpp"
#include "inkling2/engine.hpp"
#include "inkling2/tokenizer.hpp"

#include "dspark_drafter.hpp"
#include "nax_moe_prefill.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultCheckpoint = "";
constexpr const char* kDefaultMetallib = "build/inkling2.metallib";
constexpr const char* kDefaultDsparkMetallib = "../inkling2-dspark/build/dspark_kernels.metallib";
constexpr const char* kDefaultMoeMetallib = "../inkling2-dspark/build/moe_nax_prefill.metallib";
constexpr const char* kDefaultOracleJson = "";

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
    const size_t n = std::min(a.size(), b.size());
    double dot = 0.0, na = 0.0, nb = 0.0;
    for (size_t i = 0; i < n; ++i) {
        dot += static_cast<double>(a[i]) * static_cast<double>(b[i]);
        na += static_cast<double>(a[i]) * static_cast<double>(a[i]);
        nb += static_cast<double>(b[i]) * static_cast<double>(b[i]);
    }
    return dot / std::max(std::sqrt(na * nb), 1e-12);
}

std::vector<int32_t> parse_csv_tokens(const std::string& csv) {
    std::vector<int32_t> out;
    std::stringstream ss(csv);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) out.push_back(std::stoi(item));
    }
    return out;
}

// ---------------------------------------------------------------------------
// Minimal Zero-Dependency JSON Parser (for ref_inkling2.json)
// ---------------------------------------------------------------------------
struct JsonVal {
    enum Type { Null, Bool, Num, Str, Arr, Obj } type = Null;
    bool bval = false;
    double nval = 0.0;
    std::string sval;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    const JsonVal& at(const std::string& k) const { return obj.at(k); }
    bool has(const std::string& k) const { return type == Obj && obj.find(k) != obj.end(); }
};

class JsonParser {
public:
    explicit JsonParser(const std::string& s) : s_(s) {}

    JsonVal parse() {
        skip_ws();
        return parse_value();
    }

private:
    const std::string& s_;
    size_t pos_ = 0;

    void skip_ws() {
        while (pos_ < s_.size() && std::isspace(static_cast<unsigned char>(s_[pos_]))) ++pos_;
    }

    char peek() const { return pos_ < s_.size() ? s_[pos_] : '\0'; }

    JsonVal parse_value() {
        skip_ws();
        const char c = peek();
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') return parse_str_val();
        if (c == 't') { pos_ += 4; JsonVal v; v.type = JsonVal::Bool; v.bval = true; return v; }
        if (c == 'f') { pos_ += 5; JsonVal v; v.type = JsonVal::Bool; v.bval = false; return v; }
        if (c == 'n') { pos_ += 4; return JsonVal{}; }
        return parse_num();
    }

    std::string parse_str() {
        skip_ws();
        if (peek() != '"') throw std::runtime_error("JSON expected '\"'");
        ++pos_;
        std::string out;
        while (pos_ < s_.size() && s_[pos_] != '"') {
            if (s_[pos_] == '\\' && pos_ + 1 < s_.size()) {
                ++pos_;
                char e = s_[pos_++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (pos_ + 4 <= s_.size()) {
                            unsigned cp = static_cast<unsigned>(std::stoul(s_.substr(pos_, 4), nullptr, 16));
                            pos_ += 4;
                            if (cp < 0x80u) out.push_back(static_cast<char>(cp));
                            else if (cp < 0x800u) {
                                out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            } else {
                                out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
                                out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
                                out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
                            }
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(s_[pos_++]);
            }
        }
        if (pos_ < s_.size()) ++pos_;
        return out;
    }

    JsonVal parse_str_val() {
        JsonVal v;
        v.type = JsonVal::Str;
        v.sval = parse_str();
        return v;
    }

    JsonVal parse_num() {
        skip_ws();
        size_t start = pos_;
        if (pos_ < s_.size() && (s_[pos_] == '-' || s_[pos_] == '+')) ++pos_;
        while (pos_ < s_.size() && (std::isdigit(static_cast<unsigned char>(s_[pos_])) ||
                                    s_[pos_] == '.' || s_[pos_] == 'e' || s_[pos_] == 'E' ||
                                    s_[pos_] == '+' || s_[pos_] == '-')) {
            ++pos_;
        }
        JsonVal v;
        v.type = JsonVal::Num;
        v.nval = std::stod(s_.substr(start, pos_ - start));
        return v;
    }

    JsonVal parse_arr() {
        ++pos_;  // '['
        JsonVal v;
        v.type = JsonVal::Arr;
        skip_ws();
        if (peek() == ']') { ++pos_; return v; }
        while (pos_ < s_.size()) {
            v.arr.push_back(parse_value());
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == ']') { ++pos_; break; }
            throw std::runtime_error("JSON expected ',' or ']'");
        }
        return v;
    }

    JsonVal parse_obj() {
        ++pos_;  // '{'
        JsonVal v;
        v.type = JsonVal::Obj;
        skip_ws();
        if (peek() == '}') { ++pos_; return v; }
        while (pos_ < s_.size()) {
            std::string k = parse_str();
            skip_ws();
            if (peek() != ':') throw std::runtime_error("JSON expected ':'");
            ++pos_;
            v.obj.emplace(std::move(k), parse_value());
            skip_ws();
            if (peek() == ',') { ++pos_; continue; }
            if (peek() == '}') { ++pos_; break; }
            throw std::runtime_error("JSON expected ',' or '}'");
        }
        return v;
    }
};

// ---------------------------------------------------------------------------
// Speculative Decoding Core (DSpark Block-8 / Compact Tree-8 / Tree-16 + Suffix)
// ---------------------------------------------------------------------------
enum class DraftMode { Off, Block8, Tree8, Adapt, Tree16 };

const char* draft_mode_name(DraftMode m) {
    switch (m) {
        case DraftMode::Off: return "off";
        case DraftMode::Block8: return "block8";
        case DraftMode::Tree8: return "tree8";
        case DraftMode::Adapt: return "adapt";
        case DraftMode::Tree16: return "tree16";
    }
    return "unknown";
}

struct CompactTree {
    int num_nodes = 0;
    bool is_linear = true;
    std::array<int32_t, 32> token_ids {};
    std::array<int32_t, 32> parent {};
    std::array<int32_t, 32> depth {};
    std::array<uint64_t, 32> mask {};
    std::array<float, 32> node_probs {};
};

// Best-first connected subtree selector: picks top `max_nodes` nodes by (optionally calibrated)
// cumulative probability from DSpark's 16-node multi-branch tree. When `policy != nullptr`, dynamically
// chooses optimal subtree size k* in [1..max_nodes] maximizing E[tokens(T_k)] / (draft_ms + cost_ms(k)).
CompactTree build_compact_tree(const inkling2::DSparkTreeResult& t16, int max_nodes, int max_depth_allowed,
                               const inkling2::AdaptiveTreePolicy* policy = nullptr) {
    CompactTree out{};
    const int n_src = std::min(t16.num_nodes, inkling2::DSparkGeometry::kMaxTreeNodes);
    const int cap = std::clamp(max_nodes, 1, std::min(n_src, 32));
    if (n_src <= 0) return out;

    // Precompute calibrated cumulative probabilities when adaptive policy is active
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
    sel.reserve(static_cast<size_t>(cap));
    sel_cum_p.reserve(static_cast<size_t>(cap));

    picked[0] = true;
    old_to_new[0] = 0;
    sel.push_back(0);
    sel_cum_p.push_back(1.0);

    while (static_cast<int>(sel.size()) < cap) {
        int best_i = -1;
        double best_p = -1.0;
        for (int i = 1; i < n_src; ++i) {
            if (picked[static_cast<size_t>(i)]) continue;
            const int par = t16.parent[static_cast<size_t>(i)];
            if (par < 0 || !picked[static_cast<size_t>(par)]) continue;
            if (t16.depth[static_cast<size_t>(i)] > max_depth_allowed) continue;
            // Avoid duplicate sibling tokens under same parent
            bool dup = false;
            for (int prev : sel) {
                if (prev != 0 && t16.parent[static_cast<size_t>(prev)] == par &&
                    t16.token_ids[static_cast<size_t>(prev)] == t16.token_ids[static_cast<size_t>(i)]) {
                    dup = true;
                    break;
                }
            }
            if (dup) continue;
            const double sp = score_p[static_cast<size_t>(i)];
            if (sp > best_p) {
                best_p = sp;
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
        out.parent[static_cast<size_t>(k)] = (k == 0) ? -1 : old_to_new[static_cast<size_t>(t16.parent[static_cast<size_t>(src)])];
        if (out.parent[static_cast<size_t>(k)] != k - 1) out.is_linear = false;
        out.mask[static_cast<size_t>(k)] = (k == 0)
            ? 1ull
            : (out.mask[static_cast<size_t>(out.parent[static_cast<size_t>(k)])] | (1ull << static_cast<uint64_t>(k)));
    }
    return out;
}

bool commit_accepted_taps_gpu(inkling2::DSparkDrafter& drafter,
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
        if (!drafter.commit_target_features_gpu(bufs, offs, /*taps_are_bf16=*/false,
                                                base_pos + idx, run_len, nullptr, err)) {
            return false;
        }
        idx += run_len;
    }
    return true;
}

struct DecodeStats {
    std::vector<int32_t> generated_ids;
    double prefill_ms = 0.0;
    double prefill_gpu_ms = 0.0;
    double prefill_tok_s = 0.0;
    double decode_wall_ms = 0.0;
    double decode_tok_s = 0.0;
    int rounds = 0;
    int dspark_rounds = 0;
    int suffix_rounds = 0;
    int tree_rounds = 0;
    int total_drafted = 0;
    int total_accepted_drafts = 0;
    int total_emitted_in_decode = 0;
    int sum_verify_rows = 0;
    double mean_verify_rows = 1.0;
    double tau = 1.0;
    double sum_draft_ms = 0.0;
    double sum_draft_gpu_ms = 0.0;
    double sum_verify_ms = 0.0;
    double sum_verify_gpu_ms = 0.0;
    double sum_commit_ms = 0.0;
    double mean_draft_ms = 0.0;
    double mean_verify_ms = 0.0;
    double mean_commit_ms = 0.0;
    // Step-0 diagnostics (captured at end of prefill)
    int32_t step0_top1_id = -1;
    float step0_top1_logit = 0.0f;
    std::array<double, 4> tap_l2 {};
    std::vector<float> final_normed;
};

struct SpecConfig {
    DraftMode draft_mode = DraftMode::Tree8;
    bool use_suffix = true;
    int suffix_min_match = 4;
    int suffix_max_draft = 15;
    bool stop_eos = true;
    bool capture_prefill_diag = false;
    bool stream_output = false;
};

bool run_decode_session(inkling2::Engine& eng,
                        inkling2::DSparkDrafter* drafter,
                        const inkling2::Tokenizer* tok,
                        const std::vector<int32_t>& prompt_ids,
                        int max_tokens,
                        const SpecConfig& scfg,
                        DecodeStats& out,
                        std::string& err) {
    out = DecodeStats{};
    eng.reset_cache();
    if (drafter && scfg.draft_mode != DraftMode::Off) {
        drafter->reset();
    }

    inkling2::SuffixLookupCache suffix(3, 4, 7, std::max(7, scfg.suffix_max_draft));
    if (scfg.use_suffix) {
        suffix.extend(prompt_ids);
    }

    // 1. Prefill with zero-copy DSpark tap callback
    int32_t anchor_tok = 0;
    std::vector<float> first_logits;
    inkling2::StepTiming pf_t{};
    inkling2::Engine::ChunkTapCallback tap_cb = nullptr;
    if (drafter && scfg.draft_mode != DraftMode::Off) {
        tap_cb = [&](int32_t base_pos, int32_t rows, const inkling2::DsparkTapBufferView& taps, std::string& cerr) {
            void* bufs[4] = {taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer};
            size_t offs[4] = {
                static_cast<size_t>(taps.plane_byte_offsets[0]),
                static_cast<size_t>(taps.plane_byte_offsets[1]),
                static_cast<size_t>(taps.plane_byte_offsets[2]),
                static_cast<size_t>(taps.plane_byte_offsets[3]),
            };
            return drafter->commit_target_features_gpu(bufs, offs, /*taps_are_bf16=*/false,
                                                       base_pos, rows, nullptr, cerr);
        };
    }

    if (!eng.prefill(prompt_ids, anchor_tok, scfg.capture_prefill_diag ? &first_logits : nullptr,
                     &pf_t, err, tap_cb)) {
        return false;
    }
    out.prefill_ms = pf_t.total_ms;
    out.prefill_gpu_ms = pf_t.gpu_ms;
    out.prefill_tok_s = static_cast<double>(prompt_ids.size()) * 1000.0 / std::max(pf_t.total_ms, 1e-6);

    if (scfg.capture_prefill_diag) {
        out.step0_top1_id = anchor_tok;
        if (anchor_tok >= 0 && static_cast<size_t>(anchor_tok) < first_logits.size()) {
            out.step0_top1_logit = first_logits[static_cast<size_t>(anchor_tok)];
        }
        const auto tv = eng.dspark_tap_view();
        out.final_normed.resize(tv.hidden_size);
        for (int s = 0; s < 4; ++s) {
            const float* rp = tv.cpu_ptr + (static_cast<size_t>(s) * tv.max_rows + (tv.valid_rows - 1)) * tv.hidden_size;
            double ss = 0.0;
            for (uint32_t c = 0; c < tv.hidden_size; ++c) ss += static_cast<double>(rp[c]) * rp[c];
            out.tap_l2[static_cast<size_t>(s)] = std::sqrt(ss);
            if (s == 3) std::memcpy(out.final_normed.data(), rp, tv.hidden_size * sizeof(float));
        }
    }

    out.generated_ids.reserve(static_cast<size_t>(max_tokens));
    out.generated_ids.push_back(anchor_tok);
    if (scfg.use_suffix) {
        suffix.extend(&anchor_tok, 1);
    }
    if (scfg.stream_output && tok) {
        std::printf("%s", tok->decode_token(anchor_tok).c_str());
        std::fflush(stdout);
    }

    if (max_tokens <= 1 || (scfg.stop_eos && (anchor_tok == inkling2::kEosTokenId || anchor_tok == inkling2::kPadTokenId))) {
        return true;
    }

    const auto t_dec0 = std::chrono::steady_clock::now();

    // 2A. Non-speculative M=1 baseline loop
    if (scfg.draft_mode == DraftMode::Off || !drafter) {
        for (int step = 1; step < max_tokens; ++step) {
            if (scfg.stop_eos && (anchor_tok == inkling2::kEosTokenId || anchor_tok == inkling2::kPadTokenId)) break;
            inkling2::StepTiming dt{};
            if (!eng.decode_step(anchor_tok, anchor_tok, nullptr, &dt, err)) return false;
            out.rounds += 1;
            out.total_emitted_in_decode += 1;
            out.sum_verify_ms += dt.total_ms;
            out.sum_verify_gpu_ms += dt.gpu_ms;
            out.generated_ids.push_back(anchor_tok);
            if (scfg.stream_output && tok) {
                std::printf("%s", tok->decode_token(anchor_tok).c_str());
                std::fflush(stdout);
            }
        }
        out.decode_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
        out.decode_tok_s = out.total_emitted_in_decode > 0
            ? (static_cast<double>(out.total_emitted_in_decode) * 1000.0 / std::max(out.decode_wall_ms, 1e-6))
            : 0.0;
        out.tau = 1.0;
        out.mean_verify_ms = out.rounds > 0 ? (out.sum_verify_ms / out.rounds) : 0.0;
        return true;
    }

    // 2B. Speculative Decode Loop (SuffixLookupCache + DSpark Block-8 / Compact Tree-8 / Adapt / Tree-16)
    inkling2::AdaptiveTreePolicy adapt_policy(eng.is_q8_dense(), 8, 1.20);
    while (static_cast<int>(out.generated_ids.size()) < max_tokens) {
        if (scfg.stop_eos && (anchor_tok == inkling2::kEosTokenId || anchor_tok == inkling2::kPadTokenId)) break;
        const int need = max_tokens - static_cast<int>(out.generated_ids.size());
        const int32_t base_pos = eng.committed_pos();
        const int max_ctx_room = eng.max_context() - base_pos;
        if (max_ctx_room <= 0) break;

        if (need == 1 || max_ctx_room == 1) {
            inkling2::StepTiming dt{};
            if (!eng.decode_step(anchor_tok, anchor_tok, nullptr, &dt, err)) return false;
            out.rounds += 1;
            out.total_emitted_in_decode += 1;
            out.sum_verify_ms += dt.total_ms;
            out.sum_verify_gpu_ms += dt.gpu_ms;
            out.generated_ids.push_back(anchor_tok);
            if (scfg.stream_output && tok) {
                std::printf("%s", tok->decode_token(anchor_tok).c_str());
                std::fflush(stdout);
            }
            break;
        }

        const int max_linear_drafts = std::min(need - 1, max_ctx_room - 1);

        // Try zero-GPU-cost SuffixLookupCache bypass first
        bool used_suffix = false;
        std::vector<int32_t> suffix_drafts;
        if (scfg.use_suffix) {
            int matched_ctx = 0;
            const int s_cap = std::min(scfg.suffix_max_draft, max_linear_drafts);
            auto prop = suffix.propose(s_cap, &matched_ctx);
            if (matched_ctx >= scfg.suffix_min_match && !prop.empty()) {
                // For moderate matches (< 8), cap to M=8 (7 drafts) to stay on the fast MoE verify knee!
                const size_t cap_n = (matched_ctx >= 8) ? prop.size() : std::min<size_t>(prop.size(), 7u);
                if (cap_n >= 3u || static_cast<int>(cap_n) == max_linear_drafts) {
                    suffix_drafts.assign(prop.begin(), prop.begin() + static_cast<ptrdiff_t>(cap_n));
                    used_suffix = true;
                }
            }
        }

        CompactTree ctree{};
        double round_draft_ms = 0.0;
        if (used_suffix) {
            out.suffix_rounds += 1;
            ctree.num_nodes = 1 + static_cast<int>(suffix_drafts.size());
            ctree.is_linear = true;
            ctree.token_ids[0] = anchor_tok;
            ctree.parent[0] = -1;
            ctree.depth[0] = 0;
            ctree.mask[0] = 1ull;
            for (int i = 0; i < static_cast<int>(suffix_drafts.size()); ++i) {
                const int k = i + 1;
                ctree.token_ids[static_cast<size_t>(k)] = suffix_drafts[static_cast<size_t>(i)];
                ctree.parent[static_cast<size_t>(k)] = k - 1;
                ctree.depth[static_cast<size_t>(k)] = k;
                ctree.mask[static_cast<size_t>(k)] = (1ull << static_cast<uint64_t>(k + 1)) - 1ull;
            }
        } else {
            out.dspark_rounds += 1;
            if (scfg.draft_mode == DraftMode::Block8) {
                const int nd = std::min(7, max_linear_drafts);
                inkling2::DSparkBlockResult blk{};
                if (!drafter->draft_block(anchor_tok, base_pos, nd, blk, err)) return false;
                round_draft_ms = blk.wall_ms;
                out.sum_draft_ms += blk.wall_ms;
                out.sum_draft_gpu_ms += blk.gpu_ms;
                ctree.num_nodes = 1 + blk.num_drafts;
                ctree.is_linear = true;
                ctree.token_ids[0] = anchor_tok;
                ctree.parent[0] = -1;
                ctree.depth[0] = 0;
                ctree.mask[0] = 1ull;
                for (int i = 0; i < blk.num_drafts; ++i) {
                    const int k = i + 1;
                    ctree.token_ids[static_cast<size_t>(k)] = blk.token_ids[static_cast<size_t>(i)];
                    ctree.parent[static_cast<size_t>(k)] = k - 1;
                    ctree.depth[static_cast<size_t>(k)] = k;
                    ctree.mask[static_cast<size_t>(k)] = (1ull << static_cast<uint64_t>(k + 1)) - 1ull;
                }
            } else {
                const int target_nodes = (scfg.draft_mode == DraftMode::Tree16) ? 16 : 8;
                inkling2::DSparkTreeResult t16{};
                if (!drafter->draft_tree16(anchor_tok, base_pos, 16, t16, err)) return false;
                round_draft_ms = t16.wall_ms;
                out.sum_draft_ms += t16.wall_ms;
                out.sum_draft_gpu_ms += t16.gpu_ms;
                ctree = build_compact_tree(
                    t16, target_nodes, max_linear_drafts,
                    (scfg.draft_mode == DraftMode::Adapt) ? &adapt_policy : nullptr);
            }
        }

        // Submit target verify_batch (linear when is_linear, branching tree otherwise)
        std::array<int32_t, 32> v_pos {};
        for (int i = 0; i < ctree.num_nodes; ++i) {
            v_pos[static_cast<size_t>(i)] = base_pos + ctree.depth[static_cast<size_t>(i)];
        }
        inkling2::VerifyBatchRequest vreq{};
        vreq.tokens = ctree.token_ids.data();
        vreq.num_tokens = ctree.num_nodes;
        vreq.base_pos = base_pos;
        vreq.want_logits = false;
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
        out.sum_verify_gpu_ms += vres.gpu_ms;

        // Exact lossless greedy verification walk through tree / linear chain
        std::vector<int32_t> accepted_nodes;
        accepted_nodes.reserve(static_cast<size_t>(ctree.num_nodes));
        accepted_nodes.push_back(0);
        std::vector<int32_t> newly_emitted;
        newly_emitted.reserve(static_cast<size_t>(ctree.num_nodes));

        int cur = 0;
        int32_t next_anchor = vres.argmax_tokens[0];
        while (true) {
            const int32_t pred = vres.argmax_tokens[static_cast<size_t>(cur)];
            int matched_child = -1;
            for (int c = cur + 1; c < ctree.num_nodes; ++c) {
                if (ctree.parent[static_cast<size_t>(c)] == cur &&
                    ctree.token_ids[static_cast<size_t>(c)] == pred) {
                    matched_child = c;
                    break;
                }
            }
            newly_emitted.push_back(pred);
            if (matched_child >= 0) {
                accepted_nodes.push_back(matched_child);
                cur = matched_child;
                if (scfg.stop_eos && (pred == inkling2::kEosTokenId || pred == inkling2::kPadTokenId)) {
                    next_anchor = pred;
                    break;
                }
            } else {
                next_anchor = pred;
                break;
            }
        }

        const int accepted_rows = static_cast<int>(accepted_nodes.size());
        const int n_draft_acc = accepted_rows - 1;
        out.rounds += 1;
        out.sum_verify_rows += ctree.num_nodes;
        out.total_drafted += (ctree.num_nodes - 1);
        out.total_accepted_drafts += n_draft_acc;

        if (used_suffix) {
            suffix.record_verification(ctree.num_nodes - 1, n_draft_acc);
        } else if (scfg.draft_mode == DraftMode::Adapt) {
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
            adapt_policy.observe_round(ctree.num_nodes, v_wall, round_draft_ms, tp.data(), tok_ok.data(), nt);
        }

        // Commit KV cache & sconv4 rings + zero-copy DSpark target features
        const auto tc0 = std::chrono::steady_clock::now();
        if (ctree.is_linear) {
            eng.rollback_to(base_pos + accepted_rows);
        } else {
            if (!eng.commit_tree_accepted(accepted_nodes.data(), accepted_rows, err)) return false;
        }
        if (!commit_accepted_taps_gpu(*drafter, vres.taps, accepted_nodes, base_pos, err)) return false;
        const double c_wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tc0).count();
        out.sum_commit_ms += c_wall;

        // Append newly emitted tokens (clamped to max_tokens & optional EOS stop)
        bool hit_eos = false;
        for (int32_t t : newly_emitted) {
            if (static_cast<int>(out.generated_ids.size()) >= max_tokens) break;
            out.generated_ids.push_back(t);
            out.total_emitted_in_decode += 1;
            if (scfg.stream_output && tok) {
                std::printf("%s", tok->decode_token(t).c_str());
                std::fflush(stdout);
            }
            if (scfg.stop_eos && (t == inkling2::kEosTokenId || t == inkling2::kPadTokenId)) {
                hit_eos = true;
                break;
            }
        }
        if (scfg.use_suffix && !newly_emitted.empty()) {
            suffix.extend(newly_emitted);
        }
        anchor_tok = next_anchor;
        if (hit_eos) break;
    }

    out.decode_wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_dec0).count();
    out.decode_tok_s = out.total_emitted_in_decode > 0
        ? (static_cast<double>(out.total_emitted_in_decode) * 1000.0 / std::max(out.decode_wall_ms, 1e-6))
        : 0.0;
    out.tau = out.rounds > 0 ? (static_cast<double>(out.total_emitted_in_decode) / out.rounds) : 1.0;
    out.mean_verify_rows = out.rounds > 0 ? (static_cast<double>(out.sum_verify_rows) / out.rounds) : 1.0;
    out.mean_draft_ms = out.dspark_rounds > 0 ? (out.sum_draft_ms / out.dspark_rounds) : 0.0;
    out.mean_verify_ms = out.rounds > 0 ? (out.sum_verify_ms / out.rounds) : 0.0;
    out.mean_commit_ms = out.rounds > 0 ? (out.sum_commit_ms / out.rounds) : 0.0;
    return true;
}

// Realistic ~950-token structured JSON service manifest refactoring workload (edit/continuation regime)
std::string make_structured_edit_prompt() {
    std::ostringstream ss;
    ss << "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
       << "<|message_user|><|content_text|>"
       << "Update the JSON service registry below by adding \"timeout_ms\": 5000 and \"retry_attempts\": 3 "
       << "to every service object right after \"replicas\", keeping all other fields, keys, and ordering identical. "
       << "Output only the updated JSON.\n\n```json\n{\n  \"cluster\": \"prod-us-east-1\",\n  \"schema_version\": \"2.4.0\",\n  \"services\": [\n";
    struct Svc { const char* name; const char* ns; int port; int rep; const char* tier; const char* owner; };
    const Svc svcs[] = {
        {"auth-gateway", "edge", 8443, 6, "critical", "identity-team"},
        {"token-issuer", "edge", 8444, 4, "critical", "identity-team"},
        {"session-store", "core", 6379, 5, "critical", "platform-team"},
        {"billing-ledger", "finance", 9001, 4, "critical", "payments-team"},
        {"invoice-worker", "finance", 9002, 3, "high", "payments-team"},
        {"fraud-scorer", "risk", 9100, 8, "critical", "ml-risk-team"},
        {"catalog-search", "commerce", 8080, 10, "high", "search-team"},
        {"inventory-sync", "commerce", 8081, 4, "high", "supply-team"},
        {"order-router", "commerce", 8082, 6, "critical", "checkout-team"},
        {"shipping-quote", "logistics", 8090, 3, "medium", "fulfillment-team"},
        {"webhook-relay", "integrations", 8100, 4, "medium", "devex-team"},
        {"metrics-ingest", "observability", 9200, 8, "high", "sre-team"},
    };
    const int n = static_cast<int>(sizeof(svcs) / sizeof(svcs[0]));
    for (int i = 0; i < n; ++i) {
        ss << "    {\n"
           << "      \"name\": \"" << svcs[i].name << "\",\n"
           << "      \"namespace\": \"" << svcs[i].ns << "\",\n"
           << "      \"image\": \"registry.internal/prod/" << svcs[i].name << ":v2.14.0\",\n"
           << "      \"port\": " << svcs[i].port << ",\n"
           << "      \"replicas\": " << svcs[i].rep << ",\n"
           << "      \"tier\": \"" << svcs[i].tier << "\",\n"
           << "      \"owner\": \"" << svcs[i].owner << "\",\n"
           << "      \"health_path\": \"/healthz\",\n"
           << "      \"metrics_path\": \"/metrics\"\n"
           << "    }" << (i + 1 < n ? "," : "") << "\n";
    }
    ss << "  ]\n}\n```<|end_message|><|message_model|><|content_text|>```json\n{\n";
    return ss.str();
}

void print_usage() {
    std::printf(
        "Usage: inkling2-turbo <command> [options]\n"
        "Commands:\n"
        "  generate                 Speculative or M=1 greedy generation with live metrics\n"
        "  parity-check             Verify 100%% self-exact greedy parity (speculative vs M=1)\n"
        "  oracle-suite             Run all 4 W5-05 golden prompts + structured edit benchmark\n"
        "  prefill-bench            Benchmark 2K and 16K prefill (Pass 2 vs W5-07 MoE prefill)\n"
        "  verify-bench             Micro-benchmark M=1, M=8/tree8, M=16, DSpark draft & commit\n"
        "Options:\n"
        "  --checkpoint DIR         HuggingFace Inkling-2-Mini snapshot directory\n"
        "  --metallib PATH          Path to inkling2.metallib\n"
        "  --dspark-metallib PATH   Path to dspark_kernels.metallib\n"
        "  --moe-metallib PATH      Path to moe_nax_prefill.metallib\n"
        "  --q8-dense               Enable in-memory symmetric Q8G64 dense linears + unembed\n"
        "  --bf16-dense             Use exact BF16 dense linears + unembed (default)\n"
        "  --draft-mode MODE        off | block8 | tree8 | adapt | tree16 (default: tree8)\n"
        "  --dspark-mode MODE       fast-topk | fast-full | exact-bf16 (default: fast-topk)\n"
        "  --shortlist-k N          DSpark shortlist size: 640 or 1280 (default: 1280)\n"
        "  --suffix / --no-suffix   Enable/disable zero-cost SuffixLookupCache (default: on)\n"
        "  --suffix-min-match N     Minimum backward match length for suffix bypass (default: 4)\n"
        "  --suffix-max-draft N     Max long suffix draft tokens (default: 15)\n"
        "  --dspark-moe-prefill     Use W5-07 Inkling2MoePrefill for prefill (A/B compare)\n"
        "  --oracle-json PATH       Path to W5-05 ref_inkling2.json\n"
        "  --prompt TEXT            Input prompt text\n"
        "  --tokens CSV             Comma-separated token IDs\n"
        "  --max-tokens N           Generated tokens per prompt (default: 64)\n"
        "  --edit-tokens N          Generated tokens for structured edit benchmark (default: 256)\n"
        "  --max-context N          Max context length (default: 4096)\n"
        "  --chunk N                Prefill chunk size (default: 512)\n"
        "  --no-stop-eos            Do not stop early on EOS token\n"
        "  --include-tree16         Also include Tree-16 in oracle-suite comparison\n"
        "  --json-out PATH          Write structured JSON metrics\n"
        "  --chat                   Wrap --prompt in Inkling-2 chat template\n"
        "  --fp32-ctrl              Force FP32 controllers during prefill\n");
}

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }

    const std::string cmd = argv[1];
    std::string checkpoint = kDefaultCheckpoint;
    std::string metallib = kDefaultMetallib;
    std::string dspark_metallib = kDefaultDsparkMetallib;
    std::string moe_metallib = kDefaultMoeMetallib;
    std::string oracle_json = kDefaultOracleJson;
    std::string prompt = "Explain why Apple Silicon unified memory benefits Mixture-of-Experts LLM inference in three concise sentences.";
    std::string tokens_csv;
    std::string json_out;
    int max_tokens = 64;
    int edit_tokens = 256;
    int max_context = 4096;
    int chunk = 512;
    int shortlist_k = 1280;
    bool q8_dense = false;
    bool use_nax = true;
    bool fp32_ctrl = false;
    bool use_chat = false;
    bool use_dspark_moe_prefill = false;
    bool include_tree16 = false;
    DraftMode draft_mode = DraftMode::Tree8;
    inkling2::DSparkMode dspark_mode = inkling2::DSparkMode::FastQ6ScreenedTopK;
    SpecConfig scfg{};

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* flag) -> std::string {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", flag);
                std::exit(2);
            }
            return argv[++i];
        };
        if (a == "--checkpoint") checkpoint = need("--checkpoint");
        else if (a == "--metallib") metallib = need("--metallib");
        else if (a == "--dspark-metallib") dspark_metallib = need("--dspark-metallib");
        else if (a == "--moe-metallib") moe_metallib = need("--moe-metallib");
        else if (a == "--oracle-json") oracle_json = need("--oracle-json");
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--tokens") tokens_csv = need("--tokens");
        else if (a == "--max-tokens") max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--edit-tokens") edit_tokens = std::stoi(need("--edit-tokens"));
        else if (a == "--max-context") max_context = std::stoi(need("--max-context"));
        else if (a == "--chunk") chunk = std::stoi(need("--chunk"));
        else if (a == "--shortlist-k") shortlist_k = std::stoi(need("--shortlist-k"));
        else if (a == "--json-out") json_out = need("--json-out");
        else if (a == "--q8-dense") q8_dense = true;
        else if (a == "--bf16-dense") q8_dense = false;
        else if (a == "--no-nax") use_nax = false;
        else if (a == "--fp32-ctrl") fp32_ctrl = true;
        else if (a == "--chat") use_chat = true;
        else if (a == "--suffix") scfg.use_suffix = true;
        else if (a == "--no-suffix") scfg.use_suffix = false;
        else if (a == "--suffix-min-match") scfg.suffix_min_match = std::stoi(need("--suffix-min-match"));
        else if (a == "--suffix-max-draft") scfg.suffix_max_draft = std::stoi(need("--suffix-max-draft"));
        else if (a == "--no-stop-eos") scfg.stop_eos = false;
        else if (a == "--dspark-moe-prefill") use_dspark_moe_prefill = true;
        else if (a == "--include-tree16") include_tree16 = true;
        else if (a == "--draft-mode") {
            std::string m = need("--draft-mode");
            if (m == "off") draft_mode = DraftMode::Off;
            else if (m == "block8") draft_mode = DraftMode::Block8;
            else if (m == "tree8") draft_mode = DraftMode::Tree8;
            else if (m == "adapt") draft_mode = DraftMode::Adapt;
            else if (m == "tree16") draft_mode = DraftMode::Tree16;
            else { std::fprintf(stderr, "unknown --draft-mode: %s\n", m.c_str()); return 2; }
        } else if (a == "--dspark-mode") {
            std::string m = need("--dspark-mode");
            if (m == "fast-topk") dspark_mode = inkling2::DSparkMode::FastQ6ScreenedTopK;
            else if (m == "fast-full") dspark_mode = inkling2::DSparkMode::FastQ6ScreenedFull;
            else if (m == "exact-bf16") dspark_mode = inkling2::DSparkMode::ExactBF16;
            else { std::fprintf(stderr, "unknown --dspark-mode: %s\n", m.c_str()); return 2; }
        } else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }
    scfg.draft_mode = draft_mode;

    std::string err;
    inkling2::Tokenizer tok;
    const auto t_tok0 = std::chrono::steady_clock::now();
    if (!tok.load_from_checkpoint_dir(checkpoint, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    const double tok_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_tok0).count();

    inkling2::EngineOptions opts;
    opts.checkpoint_dir = checkpoint;
    opts.metallib_path = metallib;
    opts.max_context = max_context;
    opts.max_prefill_chunk = chunk;
    opts.use_nax_prefill = use_nax;
    opts.fp32_controllers = fp32_ctrl;
    opts.q8_dense = q8_dense;

    inkling2::Engine eng;
    const auto t_eng0 = std::chrono::steady_clock::now();
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    const double eng_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_eng0).count();

    // Optional W5-07 Inkling2MoePrefill wiring (shares Engine's zero-copy mmap weights_buf & Metal queue!)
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
            std::fprintf(stderr, "Inkling2MoePrefill init error: %s\n", err.c_str());
            return 1;
        }
        for (int l = 0; l < inkling2::kNumPhysicalLayers; ++l) {
            const auto lv = eng.layer_moe_weight_view(l);
            auto& mw = ext_moe_w[static_cast<size_t>(l)];
            mw.format = lv.mxfp8 ? inkling2::MoeWeightFormat::MXFP8 : inkling2::MoeWeightFormat::NVFP4;
            mw.gate_weight_buf = lv.weights_mtl_buffer;
            mw.gate_weight_off = static_cast<size_t>(lv.gate_weight_off);
            mw.gate_bias_buf = lv.gate_bias_mtl_buffer;
            mw.gate_bias_off = 0;
            mw.w13_weight_buf = lv.weights_mtl_buffer;
            mw.w13_weight_off = static_cast<size_t>(lv.w13_weight_off);
            mw.w13_scale_buf = lv.weights_mtl_buffer;
            mw.w13_scale_off = static_cast<size_t>(lv.w13_scale_off);
            mw.w2_weight_buf = lv.weights_mtl_buffer;
            mw.w2_weight_off = static_cast<size_t>(lv.w2_weight_off);
            mw.w2_scale_buf = lv.weights_mtl_buffer;
            mw.w2_scale_off = static_cast<size_t>(lv.w2_scale_off);
            mw.w13_outer_scale_buf = lv.w13_outer_scale_mtl_buffer;
            mw.w13_outer_scale_off = 0;
            mw.w2_outer_scale_buf = lv.w2_outer_scale_mtl_buffer;
            mw.w2_outer_scale_off = 0;
        }
        eng.set_external_moe_prefill_hook(
            [&](int phys_layer, void* x_bf16_buf, void* moe_sum_buf, int32_t rows, void* mtl_cb, std::string& herr) {
                return ext_moe->forward_gpu(ext_moe_w[static_cast<size_t>(phys_layer)],
                                            x_bf16_buf, 0, moe_sum_buf, 0,
                                            /*out_fp32=*/true, rows, mtl_cb, nullptr, herr);
            });
    }

    // Initialize W5-07 DSparkDrafter sharing Engine's MTLDevice & MTLCommandQueue (except prefill-bench)
    std::unique_ptr<inkling2::DSparkDrafter> drafter;
    double dspark_init_ms = 0.0;
    const bool need_drafter = (cmd != "prefill-bench") && (cmd != "generate" || draft_mode != DraftMode::Off);
    if (need_drafter) {
        drafter = std::make_unique<inkling2::DSparkDrafter>();
        inkling2::DSparkConfig dcfg{};
        dcfg.mtp_safetensors_path = checkpoint + "/mtp.safetensors";
        dcfg.target_safetensors_path = checkpoint + "/model-00001-of-00001.safetensors";
        dcfg.metallib_path = dspark_metallib;
        dcfg.max_context = max_context;
        dcfg.vocab_size = inkling2::DSparkGeometry::kVocabUnpadded;
        dcfg.shortlist_k = shortlist_k;
        dcfg.mode = dspark_mode;
        dcfg.mtl_device = eng.metal_device();
        dcfg.mtl_command_queue = eng.metal_command_queue();
        const auto td0 = std::chrono::steady_clock::now();
        if (!drafter->init(dcfg, err)) {
            std::fprintf(stderr, "DSparkDrafter init error: %s\n", err.c_str());
            return 1;
        }
        dspark_init_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
    }

    std::printf("[inkling2-turbo] device=%s (%u cores) eng_init=%.1f ms (q8_dense=%d: %.1f MiB / %.1f ms) "
                "dspark_init=%.1f ms (%.1f MiB) tok=%.1f ms ctx=%d chunk=%d moe_prefill=%s\n",
                eng.device_name().c_str(), eng.gpu_core_count(), eng_ms,
                q8_dense ? 1 : 0,
                static_cast<double>(eng.q8_weight_bytes()) / static_cast<double>(1ull << 20),
                eng.q8_quant_ms(),
                dspark_init_ms,
                drafter ? static_cast<double>(drafter->gpu_memory_bytes()) / static_cast<double>(1ull << 20) : 0.0,
                tok_ms, eng.max_context(), chunk,
                use_dspark_moe_prefill ? "W5-07-Inkling2MoePrefill" : "W5-06-Pass2-SingleEnc");

    auto make_prompt_ids = [&]() -> std::vector<int32_t> {
        if (!tokens_csv.empty()) return parse_csv_tokens(tokens_csv);
        if (use_chat) {
            std::string chat = "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
                               "<|message_user|><|content_text|>" + prompt + "<|end_message|>";
            return tok.encode(chat, true);
        }
        return tok.encode(prompt, true);
    };

    // -----------------------------------------------------------------------
    // Command 1: generate
    // -----------------------------------------------------------------------
    if (cmd == "generate") {
        std::vector<int32_t> ids = make_prompt_ids();
        scfg.stream_output = true;
        std::printf("Prompt tokens: %zu | draft_mode=%s | suffix=%d | q8_dense=%d\n--- Output ---\n",
                    ids.size(), draft_mode_name(scfg.draft_mode), scfg.use_suffix ? 1 : 0, q8_dense ? 1 : 0);
        DecodeStats st{};
        if (!run_decode_session(eng, drafter.get(), &tok, ids, max_tokens, scfg, st, err)) {
            std::fprintf(stderr, "\ngenerate error: %s\n", err.c_str());
            return 1;
        }
        std::printf("\n--- End (%zu tok) ---\n"
                    "  Prefill : %.2f ms (%.1f tok/s)\n"
                    "  Decode  : %.2f ms (%.2f tok/s) | rounds=%d (dspark=%d suffix=%d tree=%d) | tau=%.2f avgM=%.2f\n"
                    "  Latency : draft=%.2f ms | verify=%.2f ms | commit=%.2f ms\n",
                    st.generated_ids.size(), st.prefill_ms, st.prefill_tok_s,
                    st.decode_wall_ms, st.decode_tok_s, st.rounds, st.dspark_rounds, st.suffix_rounds,
                    st.tree_rounds, st.tau, st.mean_verify_rows, st.mean_draft_ms, st.mean_verify_ms, st.mean_commit_ms);
        return 0;
    }

    // -----------------------------------------------------------------------
    // Command 2: parity-check (100% self-exact greedy parity vs M=1!)
    // -----------------------------------------------------------------------
    if (cmd == "parity-check") {
        std::vector<int32_t> ids = make_prompt_ids();
        SpecConfig ref_cfg = scfg;
        ref_cfg.draft_mode = DraftMode::Off;
        ref_cfg.use_suffix = false;
        ref_cfg.stop_eos = false;

        DecodeStats ref_st{};
        if (!run_decode_session(eng, nullptr, &tok, ids, max_tokens, ref_cfg, ref_st, err)) {
            std::fprintf(stderr, "parity-check M=1 error: %s\n", err.c_str());
            return 1;
        }

        int failures = 0;
        for (DraftMode dm : {DraftMode::Block8, DraftMode::Tree8, DraftMode::Adapt}) {
            SpecConfig sp_cfg = scfg;
            sp_cfg.draft_mode = dm;
            sp_cfg.stop_eos = false;
            DecodeStats sp_st{};
            if (!run_decode_session(eng, drafter.get(), &tok, ids, max_tokens, sp_cfg, sp_st, err)) {
                std::fprintf(stderr, "parity-check %s error: %s\n", draft_mode_name(dm), err.c_str());
                return 1;
            }
            int exact = 0;
            int first_diff = -1;
            const size_t n = std::min(ref_st.generated_ids.size(), sp_st.generated_ids.size());
            for (size_t i = 0; i < n; ++i) {
                if (ref_st.generated_ids[i] == sp_st.generated_ids[i]) ++exact;
                else if (first_diff < 0) first_diff = static_cast<int>(i);
            }
            const bool ok = (exact == static_cast<int>(n) && ref_st.generated_ids.size() == sp_st.generated_ids.size());
            if (!ok) ++failures;
            std::printf("[parity-check %6s] match=%d/%zu (first_diff=%d) | M=1 %.2f tok/s -> Spec %.2f tok/s (%.2fx, tau=%.2f, d=%.2fms, v=%.2fms) -> %s\n",
                        draft_mode_name(dm), exact, n, first_diff, ref_st.decode_tok_s, sp_st.decode_tok_s,
                        sp_st.decode_tok_s / std::max(ref_st.decode_tok_s, 1e-6), sp_st.tau,
                        sp_st.mean_draft_ms, sp_st.mean_verify_ms, ok ? "PASS" : "FAIL");
        }
        return failures == 0 ? 0 : 1;
    }

    // -----------------------------------------------------------------------
    // Command 3: oracle-suite (All 4 W5-05 golden prompts + Structured Edit!)
    // -----------------------------------------------------------------------
    if (cmd == "oracle-suite") {
        std::ifstream jf(oracle_json);
        if (!jf) {
            std::fprintf(stderr, "failed to open oracle json: %s\n", oracle_json.c_str());
            return 1;
        }
        std::stringstream jbuf;
        jbuf << jf.rdbuf();
        JsonVal root = JsonParser(jbuf.str()).parse();
        const JsonVal& prompts_obj = root.at("prompts");

        const std::vector<std::string> golden_names = {"code_1k", "prose_1k", "structured_json", "chat_1k"};

        // Warmup GPU residency & pipelines once before timing!
        {
            std::vector<int32_t> warm = tok.encode("def warmup(x): return x + 1\n", false);
            SpecConfig wcfg = scfg;
            wcfg.draft_mode = DraftMode::Block8;
            wcfg.stop_eos = false;
            DecodeStats wst{};
            if (!run_decode_session(eng, drafter.get(), &tok, warm, 16, wcfg, wst, err)) {
                std::fprintf(stderr, "warmup error: %s\n", err.c_str());
                return 1;
            }
        }

        std::ostringstream out_json;
        out_json << std::fixed << std::setprecision(4);
        out_json << "{\n"
                 << "  \"device\": \"" << eng.device_name() << "\",\n"
                 << "  \"gpu_cores\": " << eng.gpu_core_count() << ",\n"
                 << "  \"q8_dense\": " << (q8_dense ? "true" : "false") << ",\n"
                 << "  \"q8_weight_mib\": " << (static_cast<double>(eng.q8_weight_bytes()) / static_cast<double>(1ull << 20)) << ",\n"
                 << "  \"q8_quant_ms\": " << eng.q8_quant_ms() << ",\n"
                 << "  \"suffix_enabled\": " << (scfg.use_suffix ? "true" : "false") << ",\n"
                 << "  \"suffix_min_match\": " << scfg.suffix_min_match << ",\n"
                 << "  \"chunk\": " << chunk << ",\n"
                 << "  \"prompts\": {\n";

        int self_exact_failures = 0;
        std::vector<DraftMode> test_modes = {DraftMode::Block8, DraftMode::Tree8, DraftMode::Adapt};
        if (include_tree16) test_modes.push_back(DraftMode::Tree16);

        auto run_one_prompt = [&](const std::string& name,
                                  const std::vector<int32_t>& p_ids,
                                  int n_gen,
                                  const JsonVal* oracle_entry,
                                  bool first_entry) -> bool {
            std::printf("\n=== [%s] prompt_tok=%zu gen_tok=%d (q8_dense=%d, suffix=%d) ===\n",
                        name.c_str(), p_ids.size(), n_gen, q8_dense ? 1 : 0, scfg.use_suffix ? 1 : 0);

            // A. Non-speculative M=1 reference (with prefill diagnostics)
            SpecConfig m1_cfg = scfg;
            m1_cfg.draft_mode = DraftMode::Off;
            m1_cfg.use_suffix = false;
            m1_cfg.stop_eos = false;
            m1_cfg.capture_prefill_diag = true;
            DecodeStats m1_st{};
            if (!run_decode_session(eng, nullptr, &tok, p_ids, n_gen, m1_cfg, m1_st, err)) {
                std::fprintf(stderr, "M=1 error on %s: %s\n", name.c_str(), err.c_str());
                return false;
            }

            int oracle_prefix = -1, oracle_total = -1, oracle_n = 0;
            bool step0_match = true;
            double step0_dlogit = 0.0, final_cos = 1.0;
            double mlx_dec_toks = 0.0, mlx_pf_toks = 0.0;
            if (oracle_entry) {
                const auto& ref_arr = oracle_entry->at("greedy_token_ids").arr;
                oracle_n = static_cast<int>(ref_arr.size());
                oracle_prefix = 0;
                oracle_total = 0;
                bool still_prefix = true;
                for (int i = 0; i < std::min(oracle_n, static_cast<int>(m1_st.generated_ids.size())); ++i) {
                    const int32_t rtok = static_cast<int32_t>(ref_arr[static_cast<size_t>(i)].nval);
                    if (rtok == m1_st.generated_ids[static_cast<size_t>(i)]) {
                        ++oracle_total;
                        if (still_prefix) ++oracle_prefix;
                    } else {
                        still_prefix = false;
                    }
                }
                const auto& s0 = oracle_entry->at("step0_top10").arr[0];
                const int32_t s0_id = static_cast<int32_t>(s0.at("token_id").nval);
                const double s0_lg = s0.at("logit").nval;
                step0_match = (m1_st.step0_top1_id == s0_id);
                step0_dlogit = std::fabs(static_cast<double>(m1_st.step0_top1_logit) - s0_lg);

                const auto& fn_arr = oracle_entry->at("prefill_end_hidden_states").at("final_normed").at("values").arr;
                std::vector<float> ref_fn(fn_arr.size());
                for (size_t i = 0; i < fn_arr.size(); ++i) ref_fn[i] = static_cast<float>(fn_arr[i].nval);
                final_cos = cosine_sim(ref_fn, m1_st.final_normed);

                mlx_dec_toks = oracle_entry->at("timings_ac").at("decode_tok_s").nval;
                mlx_pf_toks = oracle_entry->at("timings_ac").at("prefill_tok_s").nval;
                std::printf("  [M=1 Base ] prefill=%.1f tok/s | decode=%.2f tok/s | vs_oracle: prefix=%d/%d total=%d/%d step0=%s(|d|=%.4f) cos=%.6f\n",
                            m1_st.prefill_tok_s, m1_st.decode_tok_s, oracle_prefix, oracle_n, oracle_total, oracle_n,
                            step0_match ? "PASS" : "FAIL", step0_dlogit, final_cos);
            } else {
                std::printf("  [M=1 Base ] prefill=%.1f tok/s | decode=%.2f tok/s (%zu tok)\n",
                            m1_st.prefill_tok_s, m1_st.decode_tok_s, m1_st.generated_ids.size());
                std::string sample = tok.decode(std::vector<int32_t>(
                    m1_st.generated_ids.begin(),
                    m1_st.generated_ids.begin() + std::min<size_t>(m1_st.generated_ids.size(), 40u)));
                for (char& ch : sample) if (ch == '\n' || ch == '\r') ch = ' ';
                std::printf("  [Preview  ] %.140s\n", sample.c_str());
            }

            if (!first_entry) out_json << ",\n";
            out_json << "    \"" << name << "\": {\n"
                     << "      \"prompt_tokens\": " << p_ids.size() << ",\n"
                     << "      \"gen_tokens\": " << n_gen << ",\n"
                     << "      \"m1\": {\n"
                     << "        \"prefill_ms\": " << m1_st.prefill_ms << ",\n"
                     << "        \"prefill_tok_s\": " << m1_st.prefill_tok_s << ",\n"
                     << "        \"decode_ms\": " << m1_st.decode_wall_ms << ",\n"
                     << "        \"decode_tok_s\": " << m1_st.decode_tok_s << ",\n"
                     << "        \"oracle_prefix\": " << oracle_prefix << ",\n"
                     << "        \"oracle_total\": " << oracle_total << ",\n"
                     << "        \"oracle_n\": " << oracle_n << ",\n"
                     << "        \"step0_match\": " << (step0_match ? "true" : "false") << ",\n"
                     << "        \"step0_dlogit\": " << step0_dlogit << ",\n"
                     << "        \"final_normed_cos\": " << final_cos << ",\n"
                     << "        \"mlx_decode_tok_s\": " << mlx_dec_toks << ",\n"
                     << "        \"mlx_prefill_tok_s\": " << mlx_pf_toks << "\n"
                     << "      }";

            for (DraftMode dm : test_modes) {
                SpecConfig sp_cfg = scfg;
                sp_cfg.draft_mode = dm;
                sp_cfg.stop_eos = false;
                sp_cfg.capture_prefill_diag = false;
                DecodeStats sp_st{};
                if (!run_decode_session(eng, drafter.get(), &tok, p_ids, n_gen, sp_cfg, sp_st, err)) {
                    std::fprintf(stderr, "%s error on %s: %s\n", draft_mode_name(dm), name.c_str(), err.c_str());
                    return false;
                }
                int self_match = 0;
                int self_prefix = 0;
                bool sp_pref = true;
                const int cmp_n = static_cast<int>(std::min(m1_st.generated_ids.size(), sp_st.generated_ids.size()));
                for (int i = 0; i < cmp_n; ++i) {
                    if (m1_st.generated_ids[static_cast<size_t>(i)] == sp_st.generated_ids[static_cast<size_t>(i)]) {
                        ++self_match;
                        if (sp_pref) ++self_prefix;
                    } else {
                        sp_pref = false;
                    }
                }
                const bool self_exact = (self_match == cmp_n && m1_st.generated_ids.size() == sp_st.generated_ids.size());
                if (!self_exact) ++self_exact_failures;
                std::printf("  [%-9s] decode=%.2f tok/s (%.2fx M=1) | tau=%.2f avgM=%.2f | rounds=%d(ds=%d,sfx=%d,tree=%d) | d=%.2fms v=%.2fms c=%.2fms | self_exact=%d/%d (%s)\n",
                            draft_mode_name(dm), sp_st.decode_tok_s,
                            sp_st.decode_tok_s / std::max(m1_st.decode_tok_s, 1e-6),
                            sp_st.tau, sp_st.mean_verify_rows, sp_st.rounds, sp_st.dspark_rounds, sp_st.suffix_rounds, sp_st.tree_rounds,
                            sp_st.mean_draft_ms, sp_st.mean_verify_ms, sp_st.mean_commit_ms,
                            self_match, cmp_n, self_exact ? "100% EXACT" : "DIFF");

                out_json << ",\n      \"" << draft_mode_name(dm) << "\": {\n"
                         << "        \"prefill_ms\": " << sp_st.prefill_ms << ",\n"
                         << "        \"prefill_tok_s\": " << sp_st.prefill_tok_s << ",\n"
                         << "        \"decode_ms\": " << sp_st.decode_wall_ms << ",\n"
                         << "        \"decode_tok_s\": " << sp_st.decode_tok_s << ",\n"
                         << "        \"speedup_vs_m1\": " << (sp_st.decode_tok_s / std::max(m1_st.decode_tok_s, 1e-6)) << ",\n"
                         << "        \"tau\": " << sp_st.tau << ",\n"
                         << "        \"mean_verify_rows\": " << sp_st.mean_verify_rows << ",\n"
                         << "        \"rounds\": " << sp_st.rounds << ",\n"
                         << "        \"dspark_rounds\": " << sp_st.dspark_rounds << ",\n"
                         << "        \"suffix_rounds\": " << sp_st.suffix_rounds << ",\n"
                         << "        \"tree_rounds\": " << sp_st.tree_rounds << ",\n"
                         << "        \"mean_draft_ms\": " << sp_st.mean_draft_ms << ",\n"
                         << "        \"mean_verify_ms\": " << sp_st.mean_verify_ms << ",\n"
                         << "        \"mean_commit_ms\": " << sp_st.mean_commit_ms << ",\n"
                         << "        \"self_exact_match\": " << self_match << ",\n"
                         << "        \"self_exact_prefix\": " << self_prefix << ",\n"
                         << "        \"self_exact_total\": " << cmp_n << ",\n"
                         << "        \"self_exact\": " << (self_exact ? "true" : "false") << "\n"
                         << "      }";
            }
            out_json << "\n    }";
            return true;
        };

        bool first = true;
        for (const auto& name : golden_names) {
            const JsonVal& entry = prompts_obj.at(name);
            const auto& pids_arr = entry.at("prompt_token_ids").arr;
            std::vector<int32_t> p_ids(pids_arr.size());
            for (size_t i = 0; i < pids_arr.size(); ++i) p_ids[i] = static_cast<int32_t>(pids_arr[i].nval);
            const int n_gen = (max_tokens > 0) ? max_tokens : static_cast<int>(entry.at("greedy_token_ids").arr.size());
            if (!run_one_prompt(name, p_ids, n_gen, &entry, first)) return 1;
            first = false;
        }

        // Structured / Repetitive JSON Editing Continuation Workload
        {
            const std::string edit_prompt = make_structured_edit_prompt();
            std::vector<int32_t> edit_ids = tok.encode(edit_prompt, true);
            if (!run_one_prompt("structured_edit_256", edit_ids, edit_tokens, nullptr, first)) return 1;
        }

        out_json << "\n  },\n  \"self_exact_failures\": " << self_exact_failures << "\n}\n";
        if (!json_out.empty()) {
            std::ofstream f(json_out);
            f << out_json.str();
            std::printf("\nWrote oracle-suite JSON to %s\n", json_out.c_str());
        }
        std::printf("\n=== ORACLE SUITE COMPLETE (self_exact_failures=%d) ===\n", self_exact_failures);
        return self_exact_failures == 0 ? 0 : 1;
    }

    // -----------------------------------------------------------------------
    // Command 4: prefill-bench (2K and 16K prefill comparison)
    // -----------------------------------------------------------------------
    if (cmd == "prefill-bench") {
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

        int32_t nt = 0;
        inkling2::StepTiming t_pf{};
        double pf2k_ms = 0.0, pf2k_gpu = 0.0, pf2k_toks = 0.0;
        if (max_context >= 2048) {
            auto seq2k = make_seq(2048);
            eng.reset_cache();
            if (!eng.prefill(seq2k, nt, nullptr, &t_pf, err)) {
                std::fprintf(stderr, "2K warmup err: %s\n", err.c_str());
                return 1;
            }
            std::vector<double> wv, gv;
            for (int r = 0; r < 3; ++r) {
                eng.reset_cache();
                if (!eng.prefill(seq2k, nt, nullptr, &t_pf, err)) return 1;
                wv.push_back(t_pf.total_ms);
                gv.push_back(t_pf.gpu_ms);
            }
            pf2k_ms = median_of(wv);
            pf2k_gpu = median_of(gv);
            pf2k_toks = 2048.0 * 1000.0 / pf2k_ms;
            std::printf("[2K Prefill ] wall=%.2f ms (%.1f tok/s) | gpu=%.2f ms | chunk=%d | q8=%d | moe=%s | tok0=%d\n",
                        pf2k_ms, pf2k_toks, pf2k_gpu, chunk, q8_dense ? 1 : 0,
                        use_dspark_moe_prefill ? "W5-07" : "W5-06", nt);
        }

        double pf16k_ms = 0.0, pf16k_gpu = 0.0, pf16k_toks = 0.0;
        if (max_context >= 16384) {
            auto seq16k = make_seq(16384);
            eng.reset_cache();
            if (!eng.prefill(seq16k, nt, nullptr, &t_pf, err)) {
                std::fprintf(stderr, "16K prefill err: %s\n", err.c_str());
                return 1;
            }
            pf16k_ms = t_pf.total_ms;
            pf16k_gpu = t_pf.gpu_ms;
            pf16k_toks = 16384.0 * 1000.0 / pf16k_ms;
            std::printf("[16K Prefill] wall=%.2f ms (%.1f tok/s) | gpu=%.2f ms | chunk=%d | q8=%d | moe=%s | tok0=%d\n",
                        pf16k_ms, pf16k_toks, pf16k_gpu, chunk, q8_dense ? 1 : 0,
                        use_dspark_moe_prefill ? "W5-07" : "W5-06", nt);
        }

        if (!json_out.empty()) {
            std::ofstream f(json_out);
            f << std::fixed << std::setprecision(4)
              << "{\n"
              << "  \"q8_dense\": " << (q8_dense ? "true" : "false") << ",\n"
              << "  \"chunk\": " << chunk << ",\n"
              << "  \"moe_prefill\": \"" << (use_dspark_moe_prefill ? "W5-07-Inkling2MoePrefill" : "W5-06-Pass2") << "\",\n"
              << "  \"prefill_2k_ms\": " << pf2k_ms << ",\n"
              << "  \"prefill_2k_gpu_ms\": " << pf2k_gpu << ",\n"
              << "  \"prefill_2k_tok_s\": " << pf2k_toks << ",\n"
              << "  \"prefill_16k_ms\": " << pf16k_ms << ",\n"
              << "  \"prefill_16k_gpu_ms\": " << pf16k_gpu << ",\n"
              << "  \"prefill_16k_tok_s\": " << pf16k_toks << "\n"
              << "}\n";
            std::printf("Wrote prefill-bench JSON to %s\n", json_out.c_str());
        }
        return 0;
    }

    // -----------------------------------------------------------------------
    // Command 5: verify-bench (Micro-benchmarks of all decode/verify/draft stages)
    // -----------------------------------------------------------------------
    if (cmd == "verify-bench") {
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
        drafter->reset();
        if (!eng.prefill(ctx128, nt, nullptr, nullptr, err,
                         [&](int32_t bp, int32_t rows, const inkling2::DsparkTapBufferView& taps, std::string& cerr) {
                             void* bufs[4] = {taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer, taps.mtl_buffer};
                             size_t offs[4] = {
                                 size_t(taps.plane_byte_offsets[0]), size_t(taps.plane_byte_offsets[1]),
                                 size_t(taps.plane_byte_offsets[2]), size_t(taps.plane_byte_offsets[3]),
                             };
                             return drafter->commit_target_features_gpu(bufs, offs, false, bp, rows, nullptr, cerr);
                         })) {
            std::fprintf(stderr, "verify-bench prefill err: %s\n", err.c_str());
            return 1;
        }
        const int32_t base_p = eng.committed_pos();

        // M=1 Decode
        for (int w = 0; w < 6; ++w) {
            if (!eng.decode_step(nt, nt, nullptr, nullptr, err)) return 1;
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

        // DSpark draft_block & draft_tree16
        std::vector<double> db_w, db_g, dt_w, dt_g;
        for (int w = 0; w < 4; ++w) {
            inkling2::DSparkBlockResult b{};
            inkling2::DSparkTreeResult t{};
            if (!drafter->draft_block(nt, base_p, 7, b, err)) return 1;
            if (!drafter->draft_tree16(nt, base_p, 16, t, err)) return 1;
        }
        for (int it = 0; it < 20; ++it) {
            inkling2::DSparkBlockResult b{};
            if (!drafter->draft_block(nt, base_p, 7, b, err)) return 1;
            db_w.push_back(b.wall_ms); db_g.push_back(b.gpu_ms);
            inkling2::DSparkTreeResult t{};
            if (!drafter->draft_tree16(nt, base_p, 16, t, err)) return 1;
            dt_w.push_back(t.wall_ms); dt_g.push_back(t.gpu_ms);
        }
        std::printf("[DSpark Blk-8 ] wall=%.3f ms | gpu=%.3f ms\n", median_of(db_w), median_of(db_g));
        std::printf("[DSpark Tree16] wall=%.3f ms | gpu=%.3f ms\n", median_of(dt_w), median_of(dt_g));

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
              << "  \"m16_wall_ms\": " << r16.first << ", \"m16_gpu_ms\": " << r16.second << ",\n"
              << "  \"dspark_blk8_wall_ms\": " << median_of(db_w) << ", \"dspark_blk8_gpu_ms\": " << median_of(db_g) << ",\n"
              << "  \"dspark_tree16_wall_ms\": " << median_of(dt_w) << ", \"dspark_tree16_gpu_ms\": " << median_of(dt_g) << "\n"
              << "}\n";
            std::printf("Wrote verify-bench JSON to %s\n", json_out.c_str());
        }
        return 0;
    }

    print_usage();
    return 1;
}
