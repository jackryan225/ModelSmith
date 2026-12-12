#pragma once

#include "inkling2/config.hpp"
#include "inkling2/dspark_hook.hpp"
#include "inkling2/safetensors.hpp"

#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace inkling2 {

struct EngineOptions {
    std::string checkpoint_dir;
    std::string metallib_path;
    int32_t max_context = 4096;          // Maximum sequence length (full-attention KV capacity)
    int32_t max_prefill_chunk = 512;     // Chunk size for long prompt prefill
    int32_t max_verify_rows = 32;        // Max speculative batch rows (<= 32)
    bool use_nax_prefill = true;         // Enable Metal 4 MPP matmul2d NAX kernels for M >= 8
    bool split_encoders = false;         // Optional per-layer MTLComputeCommandEncoder inside 1 CB
    bool fp32_controllers = false;       // Force FP32 controllers during prefill (parity diagnostic)
    bool q8_dense = false;               // Opt-in in-memory symmetric Q8G64 for dense BF16 linears + unembed
    bool force_metal3 = false;           // Force Metal 3.2 simdgroup_matrix metallib even on Metal 4 GPUs
};

// Non-owning view of one physical layer's zero-copy MoE weight buffers for external MoE prefill modules.
struct LayerMoeWeightView {
    bool mxfp8 = false;
    void* weights_mtl_buffer = nullptr;
    uint64_t gate_weight_off = 0;
    void* gate_bias_mtl_buffer = nullptr;
    uint64_t w13_weight_off = 0;
    uint64_t w13_scale_off = 0;
    uint64_t w2_weight_off = 0;
    uint64_t w2_scale_off = 0;
    void* w13_outer_scale_mtl_buffer = nullptr;
    void* w2_outer_scale_mtl_buffer = nullptr;
};

struct StepTiming {
    double total_ms = 0.0;
    double encode_ms = 0.0;
    double gpu_ms = 0.0;
    int32_t rows = 0;
    int32_t pos = 0;
};

struct StageProfile {
    double embed_attnres_ms = 0.0;
    double controllers_ms = 0.0;
    double dense_bf16_ms = 0.0;
    double attention_ms = 0.0;
    double sconv_glue_ms = 0.0;
    double router_plan_ms = 0.0;
    double moe_nvfp4_ms = 0.0;
    double moe_mxfp8_ms = 0.0;
    double unembed_ms = 0.0;
    double sum_gpu_ms() const noexcept {
        return embed_attnres_ms + controllers_ms + dense_bf16_ms + attention_ms +
               sconv_glue_ms + router_plan_ms + moe_nvfp4_ms + moe_mxfp8_ms + unembed_ms;
    }
};

class Engine {
public:
    Engine();
    ~Engine();

    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    static bool supports_metal4() noexcept;
    bool init(const EngineOptions& opts, std::string& err);
    void reset_cache();

    int32_t committed_pos() const noexcept;
    int32_t max_context() const noexcept;
    std::string device_name() const;
    uint32_t gpu_core_count() const;
    uint64_t zero_copy_weight_bytes() const;
    uint64_t kv_cache_bytes() const;
    uint64_t aux_weight_bytes() const;
    uint64_t q8_weight_bytes() const;
    double q8_quant_ms() const;
    bool is_q8_dense() const noexcept;

    // Zero-copy view of one physical layer's MoE weights (for optional external NAX MoE prefill).
    LayerMoeWeightView layer_moe_weight_view(int phys_layer) const;
    using ExternalMoePrefillHook = std::function<bool(
        int phys_layer, void* x_bf16_mtl_buf, void* moe_sum_f32_mtl_buf,
        int32_t rows, void* mtl_cmd_buf, std::string& err)>;
    void set_external_moe_prefill_hook(ExternalMoePrefillHook hook);

    // Single-token decode step at committed_pos(), advances committed_pos by 1.
    bool decode_step(int32_t token_id, int32_t& next_token, std::vector<float>* out_logits,
                     StepTiming* timing, std::string& err);

    // Multi-row prefill for arbitrary prompt lengths (chunked internally).
    // Optionally computes logits/argmax for the final prompt token.
    // Optional chunk_tap_cb receives (chunk_base_pos, chunk_rows, taps) after each chunk for Wave 5B DSpark commit.
    using ChunkTapCallback = std::function<bool(int32_t base_pos, int32_t rows, const DsparkTapBufferView& taps, std::string& err)>;
    bool prefill(const std::vector<int32_t>& tokens, int32_t& next_token,
                 std::vector<float>* last_logits, StepTiming* timing, std::string& err,
                 const ChunkTapCallback& chunk_tap_cb = nullptr);

    // First-class speculative verification & DSpark tap interface (M = 1..32, linear or tree).
    bool verify_batch(const VerifyBatchRequest& req, VerifyBatchResult& out, std::string& err);

    // Roll back linear committed position (O(1), zero copy for linear verify).
    void rollback_to(int32_t pos);

    // Commit accepted nodes from a tree verify_batch into contiguous KV cache & sconv4 rings.
    bool commit_tree_accepted(const int32_t* accepted_node_indices, int32_t count, std::string& err);

    // Direct access to persistent Metal DSpark tap buffer and command queue for Wave 5B co-execution.
    DsparkTapBufferView dspark_tap_view() const;
    void* metal_device() const;
    void* metal_command_queue() const;

    // Optional debug hook: dump hidden state after visit 0 (layer 0) on next single-step forward.
    bool debug_layer0_hidden(std::vector<float>& out, std::string& err) const;

    // Hardware per-stage GPU profiler across all 48 virtual visits (for M=1, M=8, M=16, prefill chunk).
    bool profile_forward(const std::vector<int32_t>& tokens, int32_t base_pos,
                         bool compute_head, StageProfile& out_prof, std::string& err);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace inkling2
