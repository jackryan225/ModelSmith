#include "inkling2/engine.hpp"
#include "inkling2/tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

namespace {

constexpr const char* kDefaultCheckpoint = "";
constexpr const char* kDefaultMetallib = "build/inkling2.metallib";

double median_of(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2 == 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

void print_top_k(const std::vector<float>& logits, const inkling2::Tokenizer& tok, int k) {
    std::vector<int32_t> idx(logits.size());
    std::iota(idx.begin(), idx.end(), 0);
    std::partial_sort(idx.begin(), idx.begin() + k, idx.end(),
                      [&](int32_t a, int32_t b) { return logits[static_cast<size_t>(a)] > logits[static_cast<size_t>(b)]; });
    for (int i = 0; i < k; ++i) {
        const int32_t id = idx[static_cast<size_t>(i)];
        std::string s = tok.decode_token(id);
        std::string escaped;
        for (unsigned char c : s) {
            if (c == '\n') escaped += "\\n";
            else if (c == '\r') escaped += "\\r";
            else if (c == '\t') escaped += "\\t";
            else if (c >= 32 && c < 127) escaped.push_back(static_cast<char>(c));
            else {
                char buf[8];
                std::snprintf(buf, sizeof(buf), "\\x%02x", c);
                escaped += buf;
            }
        }
        std::printf("    #%d id=%d logit=%.6f text=\"%s\"\n",
                    i + 1, id, logits[static_cast<size_t>(id)], escaped.c_str());
    }
}

void print_usage() {
    std::printf(
        "Usage: inkling2 <command> [options]\n"
        "Commands:\n"
        "  info                     Print model, device, and zero-copy mmap summary\n"
        "  generate                 Greedy text generation with tokenizer\n"
        "  bench                    Run M=1, M=8, M=16 verify & 2K/16K prefill benchmarks [AC]\n"
        "  parity-dump              Dump layer-0 hidden, final logits, and greedy tokens as JSON\n"
        "Options:\n"
        "  --checkpoint DIR         HuggingFace snapshot directory\n"
        "  --metallib PATH          Path to inkling2.metallib\n"
        "  --prompt TEXT            Input prompt text\n"
        "  --tokens CSV             Comma-separated token IDs (overrides --prompt)\n"
        "  --max-tokens N           Number of tokens to generate (default 64)\n"
        "  --max-context N          KV cache context size (default 4096)\n"
        "  --chunk N                Prefill chunk size (default 512)\n"
        "  --no-nax                 Disable Metal 4 NAX prefill path (A/B compare)\n"
        "  --q8-dense               Enable in-memory Q8G64 dense linear + unembed quantization\n"
        "  --bf16-dense             Use exact BF16 dense linear + unembed weights (default)\n"
        "  --json-out PATH          Write JSON results (for parity-dump or bench)\n"
        "  --chat                   Wrap --prompt in Inkling-2 chat template\n");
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

}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 1;
    }
    const std::string cmd = argv[1];
    std::string checkpoint = kDefaultCheckpoint;
    std::string metallib = kDefaultMetallib;
    std::string prompt = "Explain why Apple Silicon unified memory benefits Mixture-of-Experts LLM inference in three concise sentences.";
    std::string tokens_csv;
    std::string json_out;
    int max_tokens = 64;
    int max_context = 4096;
    int chunk = 512;
    bool use_nax = true;
    bool use_chat = false;
    bool split_encoders = false;
    bool fp32_ctrl = false;
    bool prefill_only = false;
    bool q8_dense = false;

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
        else if (a == "--prompt") prompt = need("--prompt");
        else if (a == "--tokens") tokens_csv = need("--tokens");
        else if (a == "--max-tokens") max_tokens = std::stoi(need("--max-tokens"));
        else if (a == "--max-context") max_context = std::stoi(need("--max-context"));
        else if (a == "--chunk") chunk = std::stoi(need("--chunk"));
        else if (a == "--json-out") json_out = need("--json-out");
        else if (a == "--no-nax") use_nax = false;
        else if (a == "--split-encoders") split_encoders = true;
        else if (a == "--fp32-ctrl") fp32_ctrl = true;
        else if (a == "--prefill-only") prefill_only = true;
        else if (a == "--q8-dense") q8_dense = true;
        else if (a == "--bf16-dense") q8_dense = false;
        else if (a == "--chat") use_chat = true;
        else {
            std::fprintf(stderr, "unknown option: %s\n", a.c_str());
            return 2;
        }
    }

    std::string err;
    inkling2::Tokenizer tok;
    const auto t_tok0 = std::chrono::steady_clock::now();
    if (!tok.load_from_checkpoint_dir(checkpoint, err)) {
        std::fprintf(stderr, "tokenizer error: %s\n", err.c_str());
        return 1;
    }
    const auto t_tok1 = std::chrono::steady_clock::now();
    const double tok_ms = std::chrono::duration<double, std::milli>(t_tok1 - t_tok0).count();

    if (cmd == "tokenize-only") {
        std::vector<int32_t> ids = tok.encode(prompt, true);
        for (size_t i = 0; i < ids.size(); ++i) std::printf("%s%d", i ? "," : "", ids[i]);
        std::printf("\n");
        return 0;
    }

    inkling2::EngineOptions opts;
    opts.checkpoint_dir = checkpoint;
    opts.metallib_path = metallib;
    opts.max_context = max_context;
    opts.max_prefill_chunk = chunk;
    opts.use_nax_prefill = use_nax;
    opts.split_encoders = split_encoders;
    opts.fp32_controllers = fp32_ctrl;
    opts.q8_dense = q8_dense;

    inkling2::Engine eng;
    const auto t_init0 = std::chrono::steady_clock::now();
    if (!eng.init(opts, err)) {
        std::fprintf(stderr, "engine init error: %s\n", err.c_str());
        return 1;
    }
    const auto t_init1 = std::chrono::steady_clock::now();
    const double init_ms = std::chrono::duration<double, std::milli>(t_init1 - t_init0).count();

    std::printf("[inkling2-metal] device=%s (%u cores) init=%.1f ms tok=%.1f ms (vocab=%zu) "
                "mmap_weights=%.3f GiB aux_f32=%.2f MiB q8_dense=%d (%.2f MiB, %.1f ms) "
                "kv_cache=%.2f MiB (ctx=%d) nax=%d\n",
                eng.device_name().c_str(), eng.gpu_core_count(), init_ms, tok_ms, tok.vocab_size(),
                static_cast<double>(eng.zero_copy_weight_bytes()) / static_cast<double>(1ull << 30),
                static_cast<double>(eng.aux_weight_bytes()) / static_cast<double>(1ull << 20),
                q8_dense ? 1 : 0,
                static_cast<double>(eng.q8_weight_bytes()) / static_cast<double>(1ull << 20),
                eng.q8_quant_ms(),
                static_cast<double>(eng.kv_cache_bytes()) / static_cast<double>(1ull << 20),
                eng.max_context(), use_nax ? 1 : 0);

    if (cmd == "info") {
        return 0;
    }

    if (cmd == "profile") {
        // Hardware Metal GPU stage breakdown for M=1, M=8, M=16, and M=512 prefill chunk!
        std::vector<int32_t> seed_ids = tok.encode(
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
            "    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n"
            "    middle = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + middle + quicksort(right)\n\n", false);
        if (seed_ids.empty()) seed_ids = {100, 200, 300, 400};
        auto make_seq = [&](int n) {
            std::vector<int32_t> s(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) s[static_cast<size_t>(i)] = seed_ids[static_cast<size_t>(i) % seed_ids.size()];
            return s;
        };

        auto run_prof = [&](int M, bool compute_head, const char* label) {
            eng.reset_cache();
            int32_t nt = 0;
            if (M < 64) {
                auto ctx128 = make_seq(128);
                if (!eng.prefill(ctx128, nt, nullptr, nullptr, err)) {
                    std::fprintf(stderr, "profile prefill err: %s\n", err.c_str());
                    std::exit(1);
                }
            }
            const int32_t bp = eng.committed_pos();
            auto batch = make_seq(M);
            inkling2::StageProfile warmup{};
            if (!eng.profile_forward(batch, bp, compute_head, warmup, err)) {
                std::fprintf(stderr, "profile warmup err: %s\n", err.c_str());
                std::exit(1);
            }
            const int reps = (M <= 16) ? 5 : 2;
            inkling2::StageProfile acc{};
            for (int r = 0; r < reps; ++r) {
                inkling2::StageProfile p{};
                if (!eng.profile_forward(batch, bp, compute_head, p, err)) {
                    std::fprintf(stderr, "profile err: %s\n", err.c_str());
                    std::exit(1);
                }
                acc.embed_attnres_ms += p.embed_attnres_ms / reps;
                acc.controllers_ms += p.controllers_ms / reps;
                acc.dense_bf16_ms += p.dense_bf16_ms / reps;
                acc.attention_ms += p.attention_ms / reps;
                acc.sconv_glue_ms += p.sconv_glue_ms / reps;
                acc.router_plan_ms += p.router_plan_ms / reps;
                acc.moe_nvfp4_ms += p.moe_nvfp4_ms / reps;
                acc.moe_mxfp8_ms += p.moe_mxfp8_ms / reps;
                acc.unembed_ms += p.unembed_ms / reps;
            }
            const double tot = acc.sum_gpu_ms();
            std::printf("\n[STAGE PROFILE %s (M=%d, ctx=%d)] sum_gpu=%.2f ms\n", label, M, bp, tot);
            std::printf("  dense_bf16 (48x QKV/O) : %6.2f ms (%4.1f%%)\n", acc.dense_bf16_ms, 100.0 * acc.dense_bf16_ms / tot);
            std::printf("  moe_nvfp4  (44x top-8) : %6.2f ms (%4.1f%%)\n", acc.moe_nvfp4_ms, 100.0 * acc.moe_nvfp4_ms / tot);
            std::printf("  moe_mxfp8  ( 4x top-8) : %6.2f ms (%4.1f%%)\n", acc.moe_mxfp8_ms, 100.0 * acc.moe_mxfp8_ms / tot);
            std::printf("  unembed    (922 MB)    : %6.2f ms (%4.1f%%)\n", acc.unembed_ms, 100.0 * acc.unembed_ms / tot);
            std::printf("  controllers(24x r=64)  : %6.2f ms (%4.1f%%)\n", acc.controllers_ms, 100.0 * acc.controllers_ms / tot);
            std::printf("  attention  (48x GQA)   : %6.2f ms (%4.1f%%)\n", acc.attention_ms, 100.0 * acc.attention_ms / tot);
            std::printf("  router_plan(48x)       : %6.2f ms (%4.1f%%)\n", acc.router_plan_ms, 100.0 * acc.router_plan_ms / tot);
            std::printf("  sconv_glue (48x)       : %6.2f ms (%4.1f%%)\n", acc.sconv_glue_ms, 100.0 * acc.sconv_glue_ms / tot);
            std::printf("  embed_res  (48x)       : %6.2f ms (%4.1f%%)\n", acc.embed_attnres_ms, 100.0 * acc.embed_attnres_ms / tot);
        };

        run_prof(1, true, "M=1 Decode");
        run_prof(8, true, "M=8 Verify");
        run_prof(16, true, "M=16 Verify");
        run_prof(std::min(chunk, 512), false, "Prefill Chunk");
        return 0;
    }

    if (cmd == "verify-check") {
        // Verify exact parity of M=8 linear verify_batch AND branching tree verify_batch + commit_tree_accepted
        // against sequential M=1 decode_step!
        std::vector<int32_t> prefix = tok.encode("def fibonacci(n):\n    if n <= 1:\n        return n\n", false);
        std::vector<int32_t> branch_a = tok.encode("    return fibonacci(n - 1) + fibonacci(n - 2)\n", false);
        if (branch_a.size() < 8) branch_a.resize(8, 100);
        branch_a.resize(8);
        std::vector<int32_t> branch_b = {branch_a[0], branch_a[1], branch_a[2], 13, 220, 42};  // forks at depth 3

        // 1. Reference sequential decode_step along branch_a (8 steps) + 2 follow-up steps
        eng.reset_cache();
        int32_t t_next = 0;
        if (!eng.prefill(prefix, t_next, nullptr, nullptr, err)) {
            std::fprintf(stderr, "verify-check prefill err: %s\n", err.c_str());
            return 1;
        }
        const int32_t base_p = eng.committed_pos();
        std::vector<int32_t> ref_a_tok(8);
        std::vector<float> ref_a_logit(8);
        for (int i = 0; i < 8; ++i) {
            std::vector<float> lg;
            if (!eng.decode_step(branch_a[static_cast<size_t>(i)], ref_a_tok[static_cast<size_t>(i)], &lg, nullptr, err)) {
                std::fprintf(stderr, "verify-check ref step err: %s\n", err.c_str());
                return 1;
            }
            ref_a_logit[static_cast<size_t>(i)] = lg[static_cast<size_t>(ref_a_tok[static_cast<size_t>(i)])];
        }
        int32_t ref_follow1 = 0, ref_follow2 = 0;
        if (!eng.decode_step(ref_a_tok[7], ref_follow1, nullptr, nullptr, err) ||
            !eng.decode_step(ref_follow1, ref_follow2, nullptr, nullptr, err)) {
            std::fprintf(stderr, "verify-check ref follow err: %s\n", err.c_str());
            return 1;
        }

        // 2. Linear verify_batch (M=8)
        eng.reset_cache();
        if (!eng.prefill(prefix, t_next, nullptr, nullptr, err)) return 1;
        inkling2::VerifyBatchRequest lreq{};
        lreq.tokens = branch_a.data();
        lreq.num_tokens = 8;
        lreq.base_pos = base_p;
        lreq.want_logits = false;
        lreq.capture_dspark_taps = true;
        lreq.auto_commit_linear = true;
        inkling2::VerifyBatchResult lres;
        if (!eng.verify_batch(lreq, lres, err)) {
            std::fprintf(stderr, "verify-check linear err: %s\n", err.c_str());
            return 1;
        }
        int lin_match = 0;
        float lin_max_d = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (lres.argmax_tokens[static_cast<size_t>(i)] == ref_a_tok[static_cast<size_t>(i)]) ++lin_match;
            lin_max_d = std::max(lin_max_d, std::fabs(lres.argmax_logits[static_cast<size_t>(i)] - ref_a_logit[static_cast<size_t>(i)]));
        }
        int32_t lin_follow1 = 0, lin_follow2 = 0;
        if (!eng.decode_step(lres.argmax_tokens[7], lin_follow1, nullptr, nullptr, err) ||
            !eng.decode_step(lin_follow1, lin_follow2, nullptr, nullptr, err)) return 1;

        // 3. Branching tree verify_batch (11 nodes: 8-node spine A + 3-node alt branch B off node 2) + commit_tree_accepted
        eng.reset_cache();
        if (!eng.prefill(prefix, t_next, nullptr, nullptr, err)) return 1;
        std::vector<int32_t> t_tok(11), t_pos(11), t_par(11);
        std::vector<uint64_t> t_mask(11, 0ull);
        for (int i = 0; i < 8; ++i) {
            t_tok[static_cast<size_t>(i)] = branch_a[static_cast<size_t>(i)];
            t_pos[static_cast<size_t>(i)] = base_p + i;
            t_par[static_cast<size_t>(i)] = i - 1;
            t_mask[static_cast<size_t>(i)] = (1ull << (i + 1)) - 1ull;
        }
        // Alt branch nodes 8, 9, 10 attached to parent 2 (pos base_p+3, +4, +5)
        for (int k = 0; k < 3; ++k) {
            const int n = 8 + k;
            t_tok[static_cast<size_t>(n)] = branch_b[static_cast<size_t>(3 + k)];
            t_pos[static_cast<size_t>(n)] = base_p + 3 + k;
            t_par[static_cast<size_t>(n)] = (k == 0) ? 2 : (n - 1);
            uint64_t m = t_mask[static_cast<size_t>(t_par[static_cast<size_t>(n)])] | (1ull << n);
            t_mask[static_cast<size_t>(n)] = m;
        }
        inkling2::VerifyBatchRequest treq{};
        treq.tokens = t_tok.data();
        treq.num_tokens = 11;
        treq.base_pos = base_p;
        treq.positions = t_pos.data();
        treq.parent_row = t_par.data();
        treq.tree_mask = t_mask.data();
        treq.want_logits = false;
        treq.capture_dspark_taps = true;
        inkling2::VerifyBatchResult tres;
        if (!eng.verify_batch(treq, tres, err)) {
            std::fprintf(stderr, "verify-check tree err: %s\n", err.c_str());
            return 1;
        }
        int tree_match = 0;
        float tree_max_d = 0.0f;
        for (int i = 0; i < 8; ++i) {
            if (tres.argmax_tokens[static_cast<size_t>(i)] == ref_a_tok[static_cast<size_t>(i)]) ++tree_match;
            tree_max_d = std::max(tree_max_d, std::fabs(tres.argmax_logits[static_cast<size_t>(i)] - ref_a_logit[static_cast<size_t>(i)]));
        }
        int32_t accept_nodes[8] = {0, 1, 2, 3, 4, 5, 6, 7};
        if (!eng.commit_tree_accepted(accept_nodes, 8, err)) {
            std::fprintf(stderr, "verify-check tree commit err: %s\n", err.c_str());
            return 1;
        }
        int32_t tree_follow1 = 0, tree_follow2 = 0;
        if (!eng.decode_step(tres.argmax_tokens[7], tree_follow1, nullptr, nullptr, err) ||
            !eng.decode_step(tree_follow1, tree_follow2, nullptr, nullptr, err)) return 1;

        const bool lin_ok = (lin_match == 8 && lin_follow1 == ref_follow1 && lin_follow2 == ref_follow2 && lin_max_d < 0.25f);
        const bool tree_ok = (tree_match == 8 && tree_follow1 == ref_follow1 && tree_follow2 == ref_follow2 && tree_max_d < 0.25f);
        float lin_vs_tree = 0.0f;
        for (int i = 0; i < 8; ++i) {
            lin_vs_tree = std::max(lin_vs_tree, std::fabs(lres.argmax_logits[static_cast<size_t>(i)] - tres.argmax_logits[static_cast<size_t>(i)]));
        }
        std::printf("[verify-check] linear M=8: %d/8 match, follow=(%d,%d vs %d,%d), max|dlogit|=%.6f -> %s\n",
                    lin_match, lin_follow1, lin_follow2, ref_follow1, ref_follow2, lin_max_d, lin_ok ? "PASS" : "FAIL");
        std::printf("[verify-check] tree  M=11: %d/8 match, follow=(%d,%d vs %d,%d), max|dlogit|=%.6f (vs_linear=%.7f) -> %s\n",
                    tree_match, tree_follow1, tree_follow2, ref_follow1, ref_follow2, tree_max_d, lin_vs_tree,
                    (tree_ok && lin_vs_tree < 0.25f) ? "PASS" : "FAIL");
        return (lin_ok && tree_ok && lin_vs_tree < 0.25f) ? 0 : 1;
    }

    auto make_prompt_ids = [&]() -> std::vector<int32_t> {
        if (!tokens_csv.empty()) return parse_csv_tokens(tokens_csv);
        if (use_chat) {
            std::string chat = "<|begin_of_text|><|message_user|><|content_text|>" + prompt +
                               "<|end_message|><|message_model|><|content_text|>";
            return tok.encode(chat, true);
        }
        return tok.encode(prompt, true);
    };

    if (cmd == "generate") {
        std::vector<int32_t> ids = make_prompt_ids();
        std::printf("Prompt tokens (%zu):", ids.size());
        for (size_t i = 0; i < std::min<size_t>(ids.size(), 16); ++i) std::printf(" %d", ids[i]);
        if (ids.size() > 16) std::printf(" ...");
        std::printf("\n");

        int32_t next_tok = 0;
        std::vector<float> logits;
        inkling2::StepTiming pf_t{};
        if (!eng.prefill(ids, next_tok, &logits, &pf_t, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }
        std::printf("Prefill %d tok: total=%.2f ms gpu=%.2f ms (%.1f tok/s)\n",
                    pf_t.rows, pf_t.total_ms, pf_t.gpu_ms,
                    static_cast<double>(pf_t.rows) * 1000.0 / pf_t.total_ms);
        std::printf("First-step top-5:\n");
        print_top_k(logits, tok, 5);

        std::vector<int32_t> gen_ids;
        gen_ids.push_back(next_tok);
        std::printf("\n--- Output ---\n%s", tok.decode_token(next_tok).c_str());
        std::fflush(stdout);

        std::vector<double> step_ms;
        for (int step = 1; step < max_tokens; ++step) {
            if (next_tok == inkling2::kEosTokenId || next_tok == inkling2::kPadTokenId) break;
            inkling2::StepTiming dt{};
            if (!eng.decode_step(next_tok, next_tok, nullptr, &dt, err)) {
                std::fprintf(stderr, "\ndecode error at step %d: %s\n", step, err.c_str());
                return 1;
            }
            step_ms.push_back(dt.total_ms);
            gen_ids.push_back(next_tok);
            std::printf("%s", tok.decode_token(next_tok).c_str());
            std::fflush(stdout);
        }
        const double med = median_of(step_ms);
        std::printf("\n--- End (%zu generated tokens, median M=1 decode=%.2f ms/tok, %.2f tok/s) ---\n",
                    gen_ids.size(), med, med > 0.0 ? (1000.0 / med) : 0.0);
        return 0;
    }

    if (cmd == "parity-dump") {
        std::vector<int32_t> ids = make_prompt_ids();
        eng.reset_cache();
        int32_t next_tok = 0;
        std::vector<float> first_logits;
        inkling2::StepTiming pf_t{};
        if (!eng.prefill(ids, next_tok, &first_logits, &pf_t, err)) {
            std::fprintf(stderr, "prefill error: %s\n", err.c_str());
            return 1;
        }

        // Capture prefill-end DSpark taps [5, 23, 41, 48] for last prompt token
        auto tap = eng.dspark_tap_view();
        double tap_l2[4] = {0, 0, 0, 0};
        std::vector<float> tap_first16[4];
        std::vector<float> final_normed(tap.hidden_size);
        for (int s = 0; s < 4; ++s) {
            const float* row_ptr = tap.cpu_ptr + (static_cast<size_t>(s) * tap.max_rows + (tap.valid_rows - 1)) * tap.hidden_size;
            double ss = 0.0;
            for (uint32_t c = 0; c < tap.hidden_size; ++c) ss += static_cast<double>(row_ptr[c]) * row_ptr[c];
            tap_l2[s] = std::sqrt(ss);
            tap_first16[s].assign(row_ptr, row_ptr + 16);
            if (s == 3) std::memcpy(final_normed.data(), row_ptr, tap.hidden_size * sizeof(float));
        }

        // Generate greedy tokens (total max_tokens, first token already predicted by prefill)
        std::vector<int32_t> gen_ids;
        gen_ids.push_back(next_tok);
        std::vector<float> step1_logits;
        std::vector<double> dec_ms;
        for (int s = 1; s < max_tokens; ++s) {
            inkling2::StepTiming dt{};
            if (!eng.decode_step(next_tok, next_tok, (s == 1) ? &step1_logits : nullptr, &dt, err)) {
                std::fprintf(stderr, "decode error: %s\n", err.c_str());
                return 1;
            }
            dec_ms.push_back(dt.total_ms);
            gen_ids.push_back(next_tok);
        }

        auto top10_of = [](const std::vector<float>& lg) {
            std::vector<int32_t> idx(lg.size());
            std::iota(idx.begin(), idx.end(), 0);
            std::partial_sort(idx.begin(), idx.begin() + 10, idx.end(),
                              [&](int32_t a, int32_t b) { return lg[static_cast<size_t>(a)] > lg[static_cast<size_t>(b)]; });
            idx.resize(10);
            return idx;
        };
        auto top0 = top10_of(first_logits);
        std::vector<int32_t> top1;
        if (!step1_logits.empty()) top1 = top10_of(step1_logits);

        const double dec_med = median_of(dec_ms);
        std::printf("Parity dump (%zu prompt tok, pf=%.1f ms [%.1f tok/s], dec_med=%.2f ms [%.1f tok/s]):\n",
                    ids.size(), pf_t.total_ms, static_cast<double>(ids.size()) * 1000.0 / pf_t.total_ms,
                    dec_med, dec_med > 0 ? 1000.0 / dec_med : 0.0);
        std::printf("  DSpark tap L2 norms [5, 23, 41, 48]: %.4f %.4f %.4f %.4f\n",
                    tap_l2[0], tap_l2[1], tap_l2[2], tap_l2[3]);
        std::printf("  Step-0 top-5 logits:\n");
        print_top_k(first_logits, tok, 5);

        if (!json_out.empty()) {
            std::ofstream f(json_out);
            f << "{\n  \"num_prompt_tokens\": " << ids.size()
              << ",\n  \"prefill_ms\": " << pf_t.total_ms
              << ",\n  \"prefill_tok_s\": " << (static_cast<double>(ids.size()) * 1000.0 / pf_t.total_ms)
              << ",\n  \"decode_med_ms\": " << dec_med
              << ",\n  \"decode_tok_s\": " << (dec_med > 0 ? 1000.0 / dec_med : 0.0)
              << ",\n  \"generated_ids\": [";
            for (size_t i = 0; i < gen_ids.size(); ++i) f << (i ? ", " : "") << gen_ids[i];
            f << "],\n  \"dspark_tap_l2\": [" << tap_l2[0] << ", " << tap_l2[1] << ", " << tap_l2[2] << ", " << tap_l2[3] << "],\n";
            const char* tkeys[4] = {"tap_5", "tap_23", "tap_41", "tap_48"};
            f << "  \"dspark_tap_first16\": {";
            for (int s = 0; s < 4; ++s) {
                f << (s ? ", " : "") << "\"" << tkeys[s] << "\": [";
                for (int i = 0; i < 16; ++i) f << (i ? ", " : "") << tap_first16[s][static_cast<size_t>(i)];
                f << "]";
            }
            f << "},\n  \"final_normed\": [";
            for (size_t i = 0; i < final_normed.size(); ++i) f << (i ? ", " : "") << final_normed[i];
            f << "],\n  \"step0_top10_ids\": [";
            for (size_t i = 0; i < top0.size(); ++i) f << (i ? ", " : "") << top0[i];
            f << "],\n  \"step0_top10_logits\": [";
            for (size_t i = 0; i < top0.size(); ++i) f << (i ? ", " : "") << first_logits[static_cast<size_t>(top0[i])];
            f << "]";
            if (!top1.empty()) {
                f << ",\n  \"step1_top10_ids\": [";
                for (size_t i = 0; i < top1.size(); ++i) f << (i ? ", " : "") << top1[i];
                f << "],\n  \"step1_top10_logits\": [";
                for (size_t i = 0; i < top1.size(); ++i) f << (i ? ", " : "") << step1_logits[static_cast<size_t>(top1[i])];
                f << "]";
            }
            f << "\n}\n";
            std::printf("Wrote parity JSON to %s\n", json_out.c_str());
        }
        return 0;
    }

    if (cmd == "bench") {
        // Authoritative [AC] benchmark suite:
        //   1. M=1 single-token decode (ctx ~ 128, warmup 8 + 32 measured steps)
        //   2. M=8 multi-row verify (linear & tree-masked, warmup 4 + 16 measured steps)
        //   3. M=16 multi-row verify (warmup 4 + 16 measured steps)
        //   4. 2K prefill (2048 tokens)
        //   5. 16K prefill (16384 tokens, if max_context >= 16384)
        std::printf("\n=== INKLING-2-MINI METAL 4 BENCHMARK [AC] ===\n");

        // Build deterministic realistic token sequence from prompt repeated
        std::vector<int32_t> seed_ids = tok.encode(
            "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n"
            "    pivot = arr[len(arr) // 2]\n    left = [x for x in arr if x < pivot]\n"
            "    middle = [x for x in arr if x == pivot]\n"
            "    right = [x for x in arr if x > pivot]\n"
            "    return quicksort(left) + middle + quicksort(right)\n\n", false);
        if (seed_ids.empty()) seed_ids = {100, 200, 300, 400};

        auto make_seq = [&](int n) {
            std::vector<int32_t> s(static_cast<size_t>(n));
            for (int i = 0; i < n; ++i) s[static_cast<size_t>(i)] = seed_ids[static_cast<size_t>(i) % seed_ids.size()];
            return s;
        };

        double m1_wall_med = 0.0, m1_gpu_med = 0.0, m1_enc_med = 0.0, m1_toks = 0.0, m1_gbps = 0.0;
        double m8_wall = 0.0, m8_gpu = 0.0, m8t_wall = 0.0, m8t_gpu = 0.0, m16_wall = 0.0, m16_gpu = 0.0;
        int32_t next_t = 0;
        inkling2::StepTiming t_pf{};

        if (!prefill_only) {
            // 1. M=1 Decode
            eng.reset_cache();
            auto ctx128 = make_seq(128);
            if (!eng.prefill(ctx128, next_t, nullptr, &t_pf, err)) {
                std::fprintf(stderr, "bench prefill128 error: %s\n", err.c_str());
                return 1;
            }
            for (int i = 0; i < 8; ++i) {
                if (!eng.decode_step(next_t, next_t, nullptr, nullptr, err)) return 1;
            }
            std::vector<double> m1_wall, m1_gpu, m1_enc;
            for (int i = 0; i < 32; ++i) {
                inkling2::StepTiming dt{};
                if (!eng.decode_step(next_t, next_t, nullptr, &dt, err)) return 1;
                m1_wall.push_back(dt.total_ms);
                m1_gpu.push_back(dt.gpu_ms);
                m1_enc.push_back(dt.encode_ms);
            }
            m1_wall_med = median_of(m1_wall);
            m1_gpu_med = median_of(m1_gpu);
            m1_enc_med = median_of(m1_enc);
            // Active bytes per M=1 step = 5.457 GB (48x attn BF16 + 24x ctrl + 44x NVFP4 + 4x MXFP8 + unembed BF16)
            constexpr double kActiveBytesM1 = 5.457e9;
            m1_toks = 1000.0 / m1_wall_med;
            m1_gbps = kActiveBytesM1 / (m1_gpu_med * 1e6);
            std::printf("[M=1 Decode]    wall=%.2f ms/step (%.2f tok/s) | gpu=%.2f ms | enc=%.2f ms | eff_BW=%.1f GB/s\n",
                        m1_wall_med, m1_toks, m1_gpu_med, m1_enc_med, m1_gbps);

            // 2. M=8 Verify (linear block-8 DSpark verify + tap capture)
            auto bench_verify = [&](int M, bool tree_mode, const char* label) -> std::pair<double, double> {
                eng.reset_cache();
                if (!eng.prefill(ctx128, next_t, nullptr, nullptr, err)) {
                    std::fprintf(stderr, "bench verify prefill error: %s\n", err.c_str());
                    std::exit(1);
                }
                const int32_t base_p = eng.committed_pos();
                std::vector<int32_t> cand = make_seq(M);
                std::vector<int32_t> pos_v(static_cast<size_t>(M));
                std::vector<int32_t> par_v(static_cast<size_t>(M));
                std::vector<uint64_t> mask_v(static_cast<size_t>(M));
                for (int i = 0; i < M; ++i) {
                    pos_v[static_cast<size_t>(i)] = base_p + i;
                    par_v[static_cast<size_t>(i)] = i - 1;
                    mask_v[static_cast<size_t>(i)] = (1ull << (i + 1)) - 1ull;
                }
                inkling2::VerifyBatchRequest req{};
                req.tokens = cand.data();
                req.num_tokens = M;
                req.base_pos = base_p;
                if (tree_mode) {
                    req.positions = pos_v.data();
                    req.parent_row = par_v.data();
                    req.tree_mask = mask_v.data();
                }
                req.want_logits = false;
                req.capture_dspark_taps = true;
                req.auto_commit_linear = false;  // Keep base_pos fixed for repeatable timing!

                inkling2::VerifyBatchResult res;
                for (int w = 0; w < 4; ++w) {
                    if (!eng.verify_batch(req, res, err)) {
                        std::fprintf(stderr, "bench %s warmup error: %s\n", label, err.c_str());
                        std::exit(1);
                    }
                }
                std::vector<double> wall_v, gpu_v;
                for (int it = 0; it < 16; ++it) {
                    const auto tv0 = std::chrono::steady_clock::now();
                    if (!eng.verify_batch(req, res, err)) {
                        std::fprintf(stderr, "bench %s error: %s\n", label, err.c_str());
                        std::exit(1);
                    }
                    const auto tv1 = std::chrono::steady_clock::now();
                    wall_v.push_back(std::chrono::duration<double, std::milli>(tv1 - tv0).count());
                    gpu_v.push_back(res.gpu_ms);
                }
                const double wmed = median_of(wall_v);
                const double gmed = median_of(gpu_v);
                std::printf("[%-13s] wall=%.2f ms/step | gpu=%.2f ms | enc=%.2f ms | proj_tok/s (tau=4.06,d=1.17ms)=%.1f\n",
                            label, wmed, gmed, res.cpu_encode_ms, 4.06 * 1000.0 / (1.17 + wmed));
                return {wmed, gmed};
            };

            auto r8 = bench_verify(8, false, "M=8 Verify");
            m8_wall = r8.first; m8_gpu = r8.second;
            auto r8t = bench_verify(8, true, "M=8 Tree");
            m8t_wall = r8t.first; m8t_gpu = r8t.second;
            auto r16 = bench_verify(16, false, "M=16 Verify");
            m16_wall = r16.first; m16_gpu = r16.second;
        }

        // 3. 2K Prefill
        double pf2k_ms = 0.0, pf2k_toks = 0.0;
        if (max_context >= 2048) {
            auto seq2k = make_seq(2048);
            // 1 warmup + 3 measured
            eng.reset_cache();
            if (!eng.prefill(seq2k, next_t, nullptr, &t_pf, err)) {
                std::fprintf(stderr, "2K prefill warmup error: %s\n", err.c_str());
                return 1;
            }
            std::vector<double> pf_v;
            for (int r = 0; r < 3; ++r) {
                eng.reset_cache();
                if (!eng.prefill(seq2k, next_t, nullptr, &t_pf, err)) return 1;
                pf_v.push_back(t_pf.total_ms);
            }
            pf2k_ms = median_of(pf_v);
            pf2k_toks = 2048.0 * 1000.0 / pf2k_ms;
            std::printf("[2K Prefill]    wall=%.2f ms (%.1f tok/s, chunk=%d)\n", pf2k_ms, pf2k_toks, chunk);
        }

        // 4. 16K Prefill (only if max_context >= 16384)
        double pf16k_ms = 0.0, pf16k_toks = 0.0;
        if (max_context >= 16384) {
            auto seq16k = make_seq(16384);
            eng.reset_cache();
            if (!eng.prefill(seq16k, next_t, nullptr, &t_pf, err)) {
                std::fprintf(stderr, "16K prefill error: %s\n", err.c_str());
                return 1;
            }
            pf16k_ms = t_pf.total_ms;
            pf16k_toks = 16384.0 * 1000.0 / pf16k_ms;
            std::printf("[16K Prefill]   wall=%.2f ms (%.1f tok/s, chunk=%d)\n", pf16k_ms, pf16k_toks, chunk);
        }

        if (!json_out.empty()) {
            std::ofstream f(json_out);
            f << "{\n"
              << "  \"power\": \"AC\",\n"
              << "  \"device\": \"" << eng.device_name() << "\",\n"
              << "  \"gpu_cores\": " << eng.gpu_core_count() << ",\n"
              << "  \"use_nax\": " << (use_nax ? "true" : "false") << ",\n"
              << "  \"m1_wall_ms\": " << m1_wall_med << ",\n"
              << "  \"m1_gpu_ms\": " << m1_gpu_med << ",\n"
              << "  \"m1_enc_ms\": " << m1_enc_med << ",\n"
              << "  \"m1_tok_s\": " << m1_toks << ",\n"
              << "  \"m1_eff_bw_gbs\": " << m1_gbps << ",\n"
              << "  \"m8_wall_ms\": " << m8_wall << ",\n"
              << "  \"m8_gpu_ms\": " << m8_gpu << ",\n"
              << "  \"m8_tree_wall_ms\": " << m8t_wall << ",\n"
              << "  \"m8_tree_gpu_ms\": " << m8t_gpu << ",\n"
              << "  \"m16_wall_ms\": " << m16_wall << ",\n"
              << "  \"m16_gpu_ms\": " << m16_gpu << ",\n"
              << "  \"prefill_2k_ms\": " << pf2k_ms << ",\n"
              << "  \"prefill_2k_tok_s\": " << pf2k_toks << ",\n"
              << "  \"prefill_16k_ms\": " << pf16k_ms << ",\n"
              << "  \"prefill_16k_tok_s\": " << pf16k_toks << "\n"
              << "}\n";
            std::printf("Wrote bench JSON to %s\n", json_out.c_str());
        }
        return 0;
    }

    print_usage();
    return 1;
}
