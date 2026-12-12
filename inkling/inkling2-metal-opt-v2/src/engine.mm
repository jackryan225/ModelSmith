#import "inkling2/engine.hpp"
#import "metal_runtime.hpp"

#include "abi/kernel_abi.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace inkling2 {
namespace {

inline float bf16_bits_to_f32(uint16_t bits) noexcept {
    uint32_t u = static_cast<uint32_t>(bits) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

std::vector<float> load_f32_vector(const SafetensorsFile& sf, const std::string& name, size_t expected_elems) {
    const TensorInfo& t = sf.require(name);
    const uint8_t* raw = sf.tensor_bytes(t);
    std::vector<float> out(expected_elems);
    if (t.dtype == TensorDType::F32) {
        if (t.byte_size != expected_elems * 4u) {
            throw std::runtime_error(name + ": unexpected F32 byte size");
        }
        std::memcpy(out.data(), raw, t.byte_size);
    } else if (t.dtype == TensorDType::BF16) {
        if (t.byte_size != expected_elems * 2u) {
            throw std::runtime_error(name + ": unexpected BF16 byte size");
        }
        const uint16_t* src = reinterpret_cast<const uint16_t*>(raw);
        for (size_t i = 0; i < expected_elems; ++i) out[i] = bf16_bits_to_f32(src[i]);
    } else {
        throw std::runtime_error(name + ": expected F32 or BF16");
    }
    return out;
}

uint64_t require_bf16_aligned_offset(const SafetensorsFile& sf, const std::string& name,
                                     uint64_t expected_rows, uint64_t expected_cols) {
    const TensorInfo& t = sf.require(name);
    if (t.dtype != TensorDType::BF16) {
        throw std::runtime_error(name + ": expected BF16");
    }
    const uint64_t expected_bytes = expected_rows * expected_cols * 2u;
    if (t.byte_size != expected_bytes) {
        throw std::runtime_error(name + ": byte size mismatch (" + std::to_string(t.byte_size) +
                                 " vs " + std::to_string(expected_bytes) + ")");
    }
    if ((t.file_offset % 16u) != 0u) {
        throw std::runtime_error(name + ": offset not 16-byte aligned");
    }
    return t.file_offset;
}

struct LayerMeta {
    bool full = false;
    bool looped = false;
    bool mxfp8 = false;

    // Zero-copy byte offsets inside mmap'd weights_buf
    uint64_t wq_off = 0, wr_off = 0, wgate_off = 0, wsink_off = 0;
    uint64_t wk_off = 0, wv_off = 0, wo_off = 0;
    uint64_t k_conv_proj_off = 0, v_conv_proj_off = 0;
    uint64_t router_w_off = 0;
    uint64_t ctrl_down_off[4] = {};
    uint64_t ctrl_gain_off[4] = {};
    uint64_t ctrl_forget_off[4] = {};
    uint64_t w13_w_off = 0, w13_s_off = 0;
    uint64_t w2_w_off = 0, w2_s_off = 0;

    // Opt-in in-memory symmetric Q8G64 byte offsets (populated only when opts.q8_dense == true)
    uint64_t wq_q8_off = 0, wq_sc_off = 0;
    uint64_t wr_q8_off = 0, wr_sc_off = 0;
    uint64_t wgate_q8_off = 0, wgate_sc_off = 0;
    uint64_t wsink_q8_off = 0, wsink_sc_off = 0;
    uint64_t wk_q8_off = 0, wk_sc_off = 0;
    uint64_t wv_q8_off = 0, wv_sc_off = 0;
    uint64_t wo_q8_off = 0, wo_sc_off = 0;
    uint64_t k_conv_proj_q8_off = 0, k_conv_proj_sc_off = 0;
    uint64_t v_conv_proj_q8_off = 0, v_conv_proj_sc_off = 0;

    // Tiny pre-converted FP32 device buffers (< 200 KB per layer)
    id<MTLBuffer> attn_norm_buf = nil;   // local: [2304]; full: [3 * 2304] (q, k, v)
    id<MTLBuffer> mlp_norm_buf = nil;    // [2304]
    id<MTLBuffer> attn_query_buf = nil;  // l==0: nil; local: [2304]; full: [3 * 2304]
    id<MTLBuffer> mlp_query_buf = nil;   // [2304]
    id<MTLBuffer> q_clip_buf = nil;      // [24 * 128]
    id<MTLBuffer> r_clip_buf = nil;      // [24 * 16]
    id<MTLBuffer> rel_table_buf = nil;   // [16 * 1024]
    id<MTLBuffer> k_conv_buf = nil;      // [1024 * 4] lag-ordered
    id<MTLBuffer> v_conv_buf = nil;      // [1024 * 4] lag-ordered
    id<MTLBuffer> attn_sconv_buf = nil;  // [2304 * 4] lag-ordered
    id<MTLBuffer> mlp_sconv_buf = nil;   // [2304 * 4] lag-ordered
    id<MTLBuffer> gate_bias_buf = nil;   // [128]
    id<MTLBuffer> w13_oscale_buf = nil;  // [128] (NVFP4 only)
    id<MTLBuffer> w2_oscale_buf = nil;   // [128] (NVFP4 only)
};

struct VisitState {
    bool is_ring = true;
    int32_t cap = 0;
    id<MTLBuffer> k_cache = nil;
    id<MTLBuffer> v_cache = nil;
    id<MTLBuffer> k_ring = nil;
    id<MTLBuffer> v_ring = nil;
    id<MTLBuffer> a_ring = nil;
    id<MTLBuffer> m_ring = nil;
    // Tree speculative scratch (32 nodes)
    id<MTLBuffer> tree_k = nil;
    id<MTLBuffer> tree_v = nil;
    id<MTLBuffer> tree_kr = nil;
    id<MTLBuffer> tree_vr = nil;
    id<MTLBuffer> tree_ar = nil;
    id<MTLBuffer> tree_mr = nil;
};

}  // namespace

struct Engine::Impl {
    EngineOptions opts;
    SafetensorsFile sf;
    MetalRuntime rt;
    WalkPlan walk;

    id<MTLBuffer> weights_buf = nil;
    uint64_t embed_off = 0;
    uint64_t unembed_off = 0;

    // Opt-in in-memory symmetric Q8G64 dense & unembed buffers (zero disk duplication)
    id<MTLBuffer> q8_weights_buf = nil;
    id<MTLBuffer> q8_scales_buf = nil;
    uint64_t unembed_q8_off = 0;
    uint64_t unembed_sc_off = 0;
    uint64_t q8_bytes_total = 0;
    double q8_quant_ms = 0.0;

    // Optional external NAX MoE prefill hook (e.g. W5-07 Inkling2MoePrefill for A/B selection)
    Engine::ExternalMoePrefillHook external_moe_prefill_hook;

    id<MTLBuffer> embed_norm_buf = nil;
    id<MTLBuffer> output_norm_buf = nil;
    id<MTLBuffer> output_query_buf = nil;
    id<MTLBuffer> msg_queries_buf = nil;  // [48][2304]

    LayerMeta layers[kNumPhysicalLayers];
    VisitState visits[kNumVirtualLayers];

    // Activation & workspace buffers sized for max_rows = max(max_prefill_chunk, max_verify_rows)
    int32_t max_rows = 512;
    int32_t committed_pos = 0;
    int32_t last_tree_base_pos = 0;
    int32_t last_tree_nodes = 0;

    uint64_t kv_bytes_total = 0;
    uint64_t aux_bytes_total = 0;

    id<MTLBuffer> role_buf = nil;         // [8][max_rows][2304] FP32
    id<MTLBuffer> mix_buf = nil;          // [3][max_rows][2304] FP32
    id<MTLBuffer> msg_buf = nil;          // [48][max_rows][2304] FP32
    id<MTLBuffer> ctrl_hid_buf = nil;     // [4][max_rows][64] FP32
    id<MTLBuffer> ctrl_blend_buf = nil;   // [3][max_rows][2304] FP32
    id<MTLBuffer> ctrl_pair_bf16 = nil;   // [3][(max_rows + 16)][4608] BF16
    id<MTLBuffer> router_logits_buf = nil;// [max_rows][128] FP32
    id<MTLBuffer> x_bf16[3] = {nil, nil, nil};  // [(max_rows + 16)][2304] BF16
    id<MTLBuffer> x_f32 = nil;            // [max_rows][2304] FP32
    id<MTLBuffer> yq_buf = nil;           // [max_rows][6552] FP32
    id<MTLBuffer> yk_buf = nil;           // [max_rows][1056] FP32
    id<MTLBuffer> yv_buf = nil;           // [max_rows][1056] FP32
    id<MTLBuffer> q_buf = nil;            // [(max_rows + 32)][24][128] FP32
    id<MTLBuffer> q_half_buf = nil;       // [24][(max_rows + 63) & ~63][128] FP16 (NAX FlashAttn prefill)
    id<MTLBuffer> r_buf = nil;            // [max_rows][24][16] FP32
    id<MTLBuffer> sink_buf = nil;         // [max_rows][24] FP32
    id<MTLBuffer> attn_part_ml = nil;     // [32][24][32][2] FP32
    id<MTLBuffer> attn_part_acc = nil;    // [32][24][32][128] FP32
    id<MTLBuffer> attn_out_bf16 = nil;    // [(max_rows + 16)][3072] BF16
    id<MTLBuffer> o_buf = nil;            // [max_rows][2304] FP32
    id<MTLBuffer> resid_buf = nil;        // [max_rows][2304] FP32

    id<MTLBuffer> route_ids = nil;        // [max_rows * 8] int32
    id<MTLBuffer> route_w = nil;          // [max_rows * 8] FP32
    id<MTLBuffer> grp_expert = nil;       // [128] int32
    id<MTLBuffer> grp_start = nil;        // [128] int32
    id<MTLBuffer> grp_end = nil;          // [128] int32
    id<MTLBuffer> ent_tok = nil;          // [max_rows * 8] int32
    id<MTLBuffer> ent_dst = nil;          // [max_rows * 8] int32
    id<MTLBuffer> indirect_args = nil;    // [48 * 64] bytes (1 independent 64B slot per virtual layer!)
    id<MTLBuffer> moe_tiles = nil;        // [128 + max_rows * 8 / 64 + 16] MoeTileDesc
    id<MTLBuffer> x_sorted_bf16 = nil;    // [(max_rows * 8 + 32)][2304] BF16
    id<MTLBuffer> expert_h = nil;         // [(max_rows * 8 + 32)][1152] BF16
    id<MTLBuffer> expert_out = nil;       // [max_rows * 8][2304] FP32
    id<MTLBuffer> moe_sum_buf = nil;      // [max_rows][2304] FP32

    // DSpark tap buffer: [4][max_rows][2304] FP32
    id<MTLBuffer> dspark_tap_buf = nil;
    uint32_t last_tap_valid_rows = 0;

    // Debug layer-0 output buffer [2304] FP32
    id<MTLBuffer> debug_l0_buf = nil;

    // Host/GPU step inputs & logits/argmax outputs
    id<MTLBuffer> tok_buf = nil;          // [max_rows] int32
    id<MTLBuffer> pos_buf = nil;          // [max_rows] int32
    id<MTLBuffer> parent_buf = nil;       // [max_rows] int32
    id<MTLBuffer> tree_mask_buf = nil;    // [64] uint64
    id<MTLBuffer> accept_nodes_buf = nil; // [64] int32
    id<MTLBuffer> logits_buf = nil;       // [32][200058] FP32
    id<MTLBuffer> argmax_part_val = nil;  // [32][12504] FP32
    id<MTLBuffer> argmax_part_idx = nil;  // [32][12504] int32
    id<MTLBuffer> argmax_out_val = nil;   // [32] FP32
    id<MTLBuffer> argmax_out_idx = nil;   // [32] int32
    static constexpr uint32_t kMaxSparseLogitsPerRow = 2048u;
    id<MTLBuffer> sparse_ids_buf = nil;   // [32][2048] int32
    id<MTLBuffer> sparse_vals_buf = nil;  // [32][2048] FP32
    id<MTLBuffer> sparse_cnt_buf = nil;   // [32] uint32

    // Cached compute pipelines
    id<MTLComputePipelineState> pso_embed_norm = nil;
    id<MTLComputePipelineState> pso_attnres_mix_norm = nil;
    id<MTLComputePipelineState> pso_cross_pass_msg = nil;
    id<MTLComputePipelineState> pso_ctrl_down = nil;
    id<MTLComputePipelineState> pso_ctrl_up_blend_coalesced = nil;
    id<MTLComputePipelineState> pso_ctrl_pair_norm_bf16 = nil;
    id<MTLComputePipelineState> pso_ctrl_rms_norms_f32 = nil;
    id<MTLComputePipelineState> pso_ctrl_down_f32_m4_sk2 = nil;
    id<MTLComputePipelineState> pso_ctrl_up_blend_f32_m4_sk2 = nil;
    id<MTLComputePipelineState> pso_ctrl_up_blend_nax = nil;
    id<MTLComputePipelineState> pso_rmsnorm_streams = nil;
    id<MTLComputePipelineState> pso_bf16_single_m1 = nil;
    id<MTLComputePipelineState> pso_bf16_single_m8 = nil;
    id<MTLComputePipelineState> pso_bf16_single_nax = nil;
    id<MTLComputePipelineState> pso_bf16_single_nax_m16 = nil;
    id<MTLComputePipelineState> pso_bf16_mseg_m1 = nil;
    id<MTLComputePipelineState> pso_bf16_mseg_m8 = nil;
    id<MTLComputePipelineState> pso_bf16_mseg_nax = nil;
    id<MTLComputePipelineState> pso_bf16_mseg_nax_m16 = nil;
    id<MTLComputePipelineState> pso_attn_prepare = nil;
    id<MTLComputePipelineState> pso_attn_split_decode = nil;
    id<MTLComputePipelineState> pso_attn_split_decode_m8 = nil;
    id<MTLComputePipelineState> pso_attn_split_decode_m16 = nil;
    id<MTLComputePipelineState> pso_attn_combine_gate = nil;
    id<MTLComputePipelineState> pso_attn_prefill_flash = nil;
    id<MTLComputePipelineState> pso_attn_pack_q_half = nil;
    id<MTLComputePipelineState> pso_attn_prefill_flash_nax = nil;
    id<MTLComputePipelineState> pso_post_attn = nil;
    id<MTLComputePipelineState> pso_router_gemv_f32 = nil;
    id<MTLComputePipelineState> pso_router_topk = nil;
    id<MTLComputePipelineState> pso_router_topk_from_logits = nil;
    id<MTLComputePipelineState> pso_router_topk_plan_fused = nil;
    id<MTLComputePipelineState> pso_moe_plan = nil;
    id<MTLComputePipelineState> pso_moe_gather_x = nil;
    id<MTLComputePipelineState> pso_nvfp4_w13 = nil;
    id<MTLComputePipelineState> pso_nvfp4_w2 = nil;
    id<MTLComputePipelineState> pso_nvfp4_w13_nax = nil;
    id<MTLComputePipelineState> pso_nvfp4_w2_nax = nil;
    id<MTLComputePipelineState> pso_nvfp4_w13_nax_m32 = nil;
    id<MTLComputePipelineState> pso_nvfp4_w2_nax_m32 = nil;
    id<MTLComputePipelineState> pso_nvfp4_w13_nax_m64 = nil;
    id<MTLComputePipelineState> pso_nvfp4_w2_nax_m64 = nil;
    id<MTLComputePipelineState> pso_mxfp8_w13 = nil;
    id<MTLComputePipelineState> pso_mxfp8_w2 = nil;
    id<MTLComputePipelineState> pso_mxfp8_w13_nax = nil;
    id<MTLComputePipelineState> pso_mxfp8_w2_nax = nil;
    id<MTLComputePipelineState> pso_moe_finish = nil;
    id<MTLComputePipelineState> pso_moe_finish_tg = nil;
    id<MTLComputePipelineState> pso_moe_combine = nil;
    id<MTLComputePipelineState> pso_mlp_post_sconv = nil;
    id<MTLComputePipelineState> pso_ring_store_tail = nil;
    id<MTLComputePipelineState> pso_copy_f32 = nil;
    id<MTLComputePipelineState> pso_tree_commit = nil;
    id<MTLComputePipelineState> pso_unembed_m1 = nil;
    id<MTLComputePipelineState> pso_unembed_m8 = nil;
    id<MTLComputePipelineState> pso_unembed_nax_m16 = nil;
    id<MTLComputePipelineState> pso_argmax_finalize = nil;
    // Q8G64 pipelines
    id<MTLComputePipelineState> pso_q8_pack = nil;
    id<MTLComputePipelineState> pso_q8_single_m1 = nil;
    id<MTLComputePipelineState> pso_q8_single_m4 = nil;
    id<MTLComputePipelineState> pso_q8_single_m8 = nil;
    id<MTLComputePipelineState> pso_q8_single_sk_m8 = nil;
    id<MTLComputePipelineState> pso_q8_single_sk_m16 = nil;
    id<MTLComputePipelineState> pso_q8_single_nax_m16 = nil;
    id<MTLComputePipelineState> pso_q8_single_nax = nil;
    id<MTLComputePipelineState> pso_q8_mseg_m1 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_m4 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_m8 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_sk_m8 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_sk_m16 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_nax_m16 = nil;
    id<MTLComputePipelineState> pso_q8_mseg_nax = nil;
    id<MTLComputePipelineState> pso_q8_unembed_m1 = nil;
    id<MTLComputePipelineState> pso_q8_unembed_nax_m16 = nil;
    id<MTLComputePipelineState> pso_sparse_zero = nil;
    id<MTLComputePipelineState> pso_sparse_extract = nil;

    id<MTLBuffer> upload_f32(const std::vector<float>& vec, const char* label, std::string& err) {
        const uint64_t bytes = static_cast<uint64_t>(vec.size()) * sizeof(float);
        id<MTLBuffer> b = rt.alloc_shared(bytes, label, err);
        if (!b) return nil;
        std::memcpy(b.contents, vec.data(), static_cast<size_t>(bytes));
        aux_bytes_total += bytes;
        return b;
    }

    bool load_all_pipelines(std::string& err) {
        auto get = [&](const char* name, __strong id<MTLComputePipelineState>& dst) -> bool {
            dst = rt.pipeline(name, err);
            return dst != nil;
        };
        return get("embed_norm_kernel", pso_embed_norm) &&
               get("attnres_mix_norm_kernel", pso_attnres_mix_norm) &&
               get("cross_pass_msg_kernel", pso_cross_pass_msg) &&
               get("ctrl_down_fused_kernel", pso_ctrl_down) &&
               get("ctrl_up_blend_coalesced_kernel", pso_ctrl_up_blend_coalesced) &&
               get("ctrl_pair_norm_bf16_kernel", pso_ctrl_pair_norm_bf16) &&
               get("ctrl_rms_norms_f32_kernel", pso_ctrl_rms_norms_f32) &&
               get("ctrl_down_f32_m4_sk2_kernel", pso_ctrl_down_f32_m4_sk2) &&
               get("ctrl_up_blend_f32_m4_sk2_kernel", pso_ctrl_up_blend_f32_m4_sk2) &&
               get("ctrl_up_blend_nax_kernel", pso_ctrl_up_blend_nax) &&
               get("rmsnorm_streams_kernel", pso_rmsnorm_streams) &&
               get("bf16_gemv_single_m1", pso_bf16_single_m1) &&
               get("bf16_gemv_single_m8", pso_bf16_single_m8) &&
               get("bf16_gemm_nax_single", pso_bf16_single_nax) &&
               get("bf16_gemm_nax_single_m16", pso_bf16_single_nax_m16) &&
               get("bf16_gemv_multiseg_m1", pso_bf16_mseg_m1) &&
               get("bf16_gemv_multiseg_m8", pso_bf16_mseg_m8) &&
               get("bf16_gemm_nax_multiseg", pso_bf16_mseg_nax) &&
               get("bf16_gemm_nax_multiseg_m16", pso_bf16_mseg_nax_m16) &&
               get("attn_prepare_kernel", pso_attn_prepare) &&
               get("attn_split_decode_kernel", pso_attn_split_decode) &&
               get("attn_split_decode_shared_m8_kernel", pso_attn_split_decode_m8) &&
               get("attn_split_decode_shared_m16_kernel", pso_attn_split_decode_m16) &&
               get("attn_combine_gate_kernel", pso_attn_combine_gate) &&
               get("attn_prefill_flash_kernel", pso_attn_prefill_flash) &&
               get("attn_pack_q_half_kernel", pso_attn_pack_q_half) &&
               get("attn_prefill_flash_nax_kernel", pso_attn_prefill_flash_nax) &&
               get("post_attn_sconv_mix_kernel", pso_post_attn) &&
               get("moe_router_gemv_f32_m4_kernel", pso_router_gemv_f32) &&
               get("moe_router_topk_kernel", pso_router_topk) &&
               get("moe_router_topk_from_logits_kernel", pso_router_topk_from_logits) &&
               get("moe_router_topk_plan_fused_kernel", pso_router_topk_plan_fused) &&
               get("moe_plan_indirect_kernel", pso_moe_plan) &&
               get("moe_gather_x_bf16_kernel", pso_moe_gather_x) &&
               get("moe_nvfp4_w13_swiglu_grouped", pso_nvfp4_w13) &&
               get("moe_nvfp4_w2_grouped", pso_nvfp4_w2) &&
               get("moe_nvfp4_w13_swiglu_nax", pso_nvfp4_w13_nax) &&
               get("moe_nvfp4_w2_nax", pso_nvfp4_w2_nax) &&
               get("moe_nvfp4_w13_swiglu_nax_m32", pso_nvfp4_w13_nax_m32) &&
               get("moe_nvfp4_w2_nax_m32", pso_nvfp4_w2_nax_m32) &&
               get("moe_nvfp4_w13_swiglu_nax_m64", pso_nvfp4_w13_nax_m64) &&
               get("moe_nvfp4_w2_nax_m64", pso_nvfp4_w2_nax_m64) &&
               get("moe_mxfp8_w13_swiglu_grouped", pso_mxfp8_w13) &&
               get("moe_mxfp8_w2_grouped", pso_mxfp8_w2) &&
               get("moe_mxfp8_w13_swiglu_nax", pso_mxfp8_w13_nax) &&
               get("moe_mxfp8_w2_nax", pso_mxfp8_w2_nax) &&
               get("moe_finish_fused_kernel", pso_moe_finish) &&
               get("moe_finish_fused_tg_kernel", pso_moe_finish_tg) &&
               get("moe_combine_kernel", pso_moe_combine) &&
               get("mlp_post_sconv_prefill_kernel", pso_mlp_post_sconv) &&
               get("ring_store_tail_kernel", pso_ring_store_tail) &&
               get("copy_f32_rows_kernel", pso_copy_f32) &&
               get("tree_commit_visit_kernel", pso_tree_commit) &&
               get("unembed_softcap_partial_m1", pso_unembed_m1) &&
               get("unembed_softcap_partial_m8", pso_unembed_m8) &&
               get("unembed_softcap_partial_nax_m16", pso_unembed_nax_m16) &&
               get("argmax_finalize_kernel", pso_argmax_finalize) &&
               get("pack_bf16_to_q8g64_tiled", pso_q8_pack) &&
               get("q8_gemv_single_m1", pso_q8_single_m1) &&
               get("q8_gemv_single_m4", pso_q8_single_m4) &&
               get("q8_gemv_single_m8", pso_q8_single_m8) &&
               get("q8_gemm_nax_single_sk_m8", pso_q8_single_sk_m8) &&
               get("q8_gemm_nax_single_sk_m16", pso_q8_single_sk_m16) &&
               get("q8_gemm_nax_single_m16", pso_q8_single_nax_m16) &&
               get("q8_gemm_nax_single", pso_q8_single_nax) &&
               get("q8_gemv_multiseg_m1", pso_q8_mseg_m1) &&
               get("q8_gemv_multiseg_m4", pso_q8_mseg_m4) &&
               get("q8_gemv_multiseg_m8", pso_q8_mseg_m8) &&
               get("q8_gemm_nax_multiseg_sk_m8", pso_q8_mseg_sk_m8) &&
               get("q8_gemm_nax_multiseg_sk_m16", pso_q8_mseg_sk_m16) &&
               get("q8_gemm_nax_multiseg_m16", pso_q8_mseg_nax_m16) &&
               get("q8_gemm_nax_multiseg", pso_q8_mseg_nax) &&
               get("unembed_q8_softcap_partial_m1", pso_q8_unembed_m1) &&
               get("unembed_q8_softcap_partial_nax_m16", pso_q8_unembed_nax_m16) &&
               get("sparse_logits_zero_counts", pso_sparse_zero) &&
               get("sparse_logits_extract_kernel", pso_sparse_extract);
    }

    bool build_q8_weights(std::string& err) {
        struct PackJob {
            uint32_t N;
            uint32_t K;
            uint64_t src_off;
            uint64_t* dst_q8_off;
            uint64_t* dst_sc_off;
        };
        std::vector<PackJob> jobs;
        jobs.reserve(kNumPhysicalLayers * 9 + 1);
        for (int l = 0; l < kNumPhysicalLayers; ++l) {
            LayerMeta& lm = layers[l];
            jobs.push_back({3072u, kHiddenSize, lm.wq_off, &lm.wq_q8_off, &lm.wq_sc_off});
            jobs.push_back({384u, kHiddenSize, lm.wr_off, &lm.wr_q8_off, &lm.wr_sc_off});
            jobs.push_back({3072u, kHiddenSize, lm.wgate_off, &lm.wgate_q8_off, &lm.wgate_sc_off});
            jobs.push_back({24u, kHiddenSize, lm.wsink_off, &lm.wsink_q8_off, &lm.wsink_sc_off});
            jobs.push_back({1024u, kHiddenSize, lm.wk_off, &lm.wk_q8_off, &lm.wk_sc_off});
            jobs.push_back({1024u, kHiddenSize, lm.wv_off, &lm.wv_q8_off, &lm.wv_sc_off});
            jobs.push_back({kHiddenSize, 3072u, lm.wo_off, &lm.wo_q8_off, &lm.wo_sc_off});
            if (lm.full) {
                jobs.push_back({32u, kHiddenSize, lm.k_conv_proj_off, &lm.k_conv_proj_q8_off, &lm.k_conv_proj_sc_off});
                jobs.push_back({32u, kHiddenSize, lm.v_conv_proj_off, &lm.v_conv_proj_q8_off, &lm.v_conv_proj_sc_off});
            }
        }
        jobs.push_back({static_cast<uint32_t>(kVocabSize), kHiddenSize, unembed_off, &unembed_q8_off, &unembed_sc_off});

        uint64_t q8_cursor = 0ull;
        uint64_t sc_cursor = 0ull;
        for (const auto& j : jobs) {
            const uint32_t n_tiles = (j.N + 31u) / 32u;
            const uint32_t n_groups = j.K / 64u;
            *j.dst_q8_off = q8_cursor;
            *j.dst_sc_off = sc_cursor;
            q8_cursor += static_cast<uint64_t>(n_tiles) * n_groups * 2048ull;
            sc_cursor += static_cast<uint64_t>(n_tiles) * n_groups * 64ull;
        }

        q8_weights_buf = rt.alloc_shared(q8_cursor, "inkling2-q8-weights", err);
        q8_scales_buf = rt.alloc_shared(sc_cursor, "inkling2-q8-scales", err);
        if (!q8_weights_buf || !q8_scales_buf) return false;
        q8_bytes_total = q8_cursor + sc_cursor;
        if (!rt.commit_residency(err)) return false;

        const auto t0 = std::chrono::steady_clock::now();
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        if (!cb) {
            err = "failed to create command buffer for Q8 quantization";
            return false;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pso_q8_pack];
        [enc setBuffer:weights_buf offset:0 atIndex:0];
        [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
        [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
        for (const auto& j : jobs) {
            Q8PackParams pk{};
            pk.N = j.N;
            pk.K = j.K;
            pk.src_byte_off = j.src_off;
            pk.dst_q8_byte_off = *j.dst_q8_off;
            pk.dst_sc_byte_off = *j.dst_sc_off;
            [enc setBytes:&pk length:sizeof(pk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((j.N + 31u) / 32u, j.K / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = "Q8G64 weight quantization command buffer failed";
            return false;
        }
        q8_quant_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    void encode_q8_multiseg(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                            const Q8MultiSegParams& base_p, uint32_t rows) {
        Q8MultiSegParams p = base_p;
        p.M = rows;
        uint32_t cursor = 0u;
        for (uint32_t s = 0u; s < p.n_segs; ++s) {
            p.seg_tile_start[s] = cursor;
            cursor += (p.seg_rows[s] + 31u) / 32u;
        }
        p.total_n_tiles = cursor;

        if (rows == 1u) {
            [enc setComputePipelineState:pso_q8_mseg_m1];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:yq_buf offset:0 atIndex:3];
            [enc setBuffer:yk_buf offset:0 atIndex:4];
            [enc setBuffer:yv_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(cursor, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (rows <= 32u) {
            [enc setComputePipelineState:pso_q8_mseg_sk_m16];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:yq_buf offset:0 atIndex:3];
            [enc setBuffer:yk_buf offset:0 atIndex:4];
            [enc setBuffer:yv_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(cursor, (rows + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_q8_mseg_nax];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:yq_buf offset:0 atIndex:3];
            [enc setBuffer:yk_buf offset:0 atIndex:4];
            [enc setBuffer:yv_buf offset:0 atIndex:5];
            [enc setBytes:&p length:sizeof(p) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake((cursor + 1u) / 2u, (rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_q8_single(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                          uint64_t q8_off, uint64_t sc_off, id<MTLBuffer> y_out,
                          uint32_t rows, uint32_t N, uint32_t K, uint32_t out_stride,
                          uint32_t out_col_off = 0u) {
        Q8LinearParams p{};
        p.M = rows;
        p.N = N;
        p.K = K;
        p.out_stride = out_stride;
        p.out_col_off = out_col_off;
        p.q8_byte_off = q8_off;
        p.sc_byte_off = sc_off;

        if (rows == 1u) {
            [enc setComputePipelineState:pso_q8_single_m1];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:y_out offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (rows <= 32u) {
            [enc setComputePipelineState:pso_q8_single_sk_m16];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:y_out offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 31u) / 32u, (rows + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_q8_single_nax];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
            [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
            [enc setBuffer:y_out offset:0 atIndex:3];
            [enc setBytes:&p length:sizeof(p) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_bf16_multiseg(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                              const Bf16MultiSegParams& base_p, uint32_t rows) {
        const bool use_nax = (rows >= 2u) && opts.use_nax_prefill;
        Bf16MultiSegParams p = base_p;
        p.M = rows;
        const uint32_t tile_n = use_nax ? 32u : (rows == 1u ? 8u : 4u);
        uint32_t cursor = 0u;
        for (uint32_t s = 0u; s < p.n_segs; ++s) {
            p.seg_tile_start[s] = cursor;
            cursor += (p.seg_rows[s] + tile_n - 1u) / tile_n;
        }
        p.total_n_tiles = cursor;

        if (rows == 1u) {
            [enc setComputePipelineState:pso_bf16_mseg_m1];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:yq_buf offset:0 atIndex:2];
            [enc setBuffer:yk_buf offset:0 atIndex:3];
            [enc setBuffer:yv_buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cursor, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (!use_nax) {
            [enc setComputePipelineState:pso_bf16_mseg_m8];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:yq_buf offset:0 atIndex:2];
            [enc setBuffer:yk_buf offset:0 atIndex:3];
            [enc setBuffer:yv_buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(cursor, (rows + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (rows <= 32u) {
            if (p.n_segs == 1u && (p.seg_rows[0] % 32u) == 0u && p.seg_out_col_off[0] == 0u) {
                // Single-segment K/V (1024 rows = 32 tiles): 2 SGs/TG doubles TG count (16 TGs vs 8)!
                id<MTLBuffer> y_dst = (p.seg_out_buf[0] == 0u) ? yq_buf : (p.seg_out_buf[0] == 1u ? yk_buf : yv_buf);
                encode_bf16_single(enc, x_in, p.weight_off[0], y_dst, rows,
                                   p.seg_rows[0], p.K, p.ld_out[p.seg_out_buf[0]]);
                return;
            }
            [enc setComputePipelineState:pso_bf16_mseg_nax_m16];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:yq_buf offset:0 atIndex:2];
            [enc setBuffer:yk_buf offset:0 atIndex:3];
            [enc setBuffer:yv_buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((cursor + 3u) / 4u, (rows + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_bf16_mseg_nax];
            [enc setBuffer:x_in offset:0 atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:yq_buf offset:0 atIndex:2];
            [enc setBuffer:yk_buf offset:0 atIndex:3];
            [enc setBuffer:yv_buf offset:0 atIndex:4];
            [enc setBytes:&p length:sizeof(p) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((cursor + 1u) / 2u, (rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_bf16_single(id<MTLComputeCommandEncoder> enc, id<MTLBuffer> x_in,
                            uint64_t weight_off, id<MTLBuffer> y_out,
                            uint32_t rows, uint32_t N, uint32_t K, uint32_t out_stride,
                            uint64_t x_byte_off = 0u, uint64_t y_byte_off = 0u) {
        Bf16LinearParams p{};
        p.M = rows;
        p.N = N;
        p.K = K;
        p.out_stride = out_stride;
        p.out_col_off = 0u;
        p.weight_byte_offset = weight_off;

        const bool use_nax = (rows >= 2u) && opts.use_nax_prefill;
        if (rows == 1u) {
            [enc setComputePipelineState:pso_bf16_single_m1];
            [enc setBuffer:x_in offset:x_byte_off atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:y_out offset:y_byte_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 7u) / 8u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (!use_nax) {
            [enc setComputePipelineState:pso_bf16_single_m8];
            [enc setBuffer:x_in offset:x_byte_off atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:y_out offset:y_byte_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 3u) / 4u, (rows + 7u) / 8u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (rows <= 32u && (N % 32u) == 0u) {
            [enc setComputePipelineState:pso_bf16_single_nax_m16];
            [enc setBuffer:x_in offset:x_byte_off atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:y_out offset:y_byte_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (rows + 15u) / 16u, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        } else {
            [enc setComputePipelineState:pso_bf16_single_nax];
            [enc setBuffer:x_in offset:x_byte_off atIndex:0];
            [enc setBuffer:weights_buf offset:0 atIndex:1];
            [enc setBuffer:y_out offset:y_byte_off atIndex:2];
            [enc setBytes:&p length:sizeof(p) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    void encode_controllers(id<MTLComputeCommandEncoder> enc, uint64_t msg_byte_off,
                            const LayerMeta& lm, uint32_t n_streams, bool is_mlp,
                            uint32_t urows) {
        const bool full_l = is_mlp ? false : lm.full;
        CtrlDownParams cdp{};
        cdp.rows = urows;
        cdp.hidden = kHiddenSize;
        cdp.rank = kGateRank;
        cdp.n_streams = n_streams;
        cdp.eps = kRmsNormEps;
        cdp.full_layer = full_l ? 1u : 0u;
        if (is_mlp) {
            cdp.down_off[0] = lm.ctrl_down_off[3];
        } else {
            for (uint32_t s = 0u; s < n_streams; ++s) cdp.down_off[s] = lm.ctrl_down_off[s];
        }

        CtrlUpBlendNormParams cup{};
        cup.rows = urows;
        cup.hidden = kHiddenSize;
        cup.rank = kGateRank;
        cup.n_streams = n_streams;
        cup.eps = kRmsNormEps;
        cup.full_layer = full_l ? 1u : 0u;
        cup.write_f32_s0 = is_mlp ? 1u : 0u;
        if (is_mlp) {
            cup.gain_off[0] = lm.ctrl_gain_off[3];
            cup.forget_off[0] = lm.ctrl_forget_off[3];
        } else {
            for (uint32_t s = 0u; s < n_streams; ++s) {
                cup.gain_off[s] = lm.ctrl_gain_off[s];
                cup.forget_off[s] = lm.ctrl_forget_off[s];
            }
        }

        if (urows == 1u) {
            [enc setComputePipelineState:pso_ctrl_down];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:weights_buf offset:0 atIndex:2];
            [enc setBuffer:ctrl_hid_buf offset:0 atIndex:3];
            [enc setBytes:&cdp length:sizeof(cdp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(kGateRank / 4u, 1u, n_streams)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_ctrl_up_blend_coalesced];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_hid_buf offset:0 atIndex:2];
            [enc setBuffer:weights_buf offset:0 atIndex:3];
            [enc setBuffer:ctrl_blend_buf offset:0 atIndex:4];
            [enc setBytes:&cup length:sizeof(cup) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 31u) / 32u, 1u, n_streams)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else if (urows <= 32u || !opts.use_nax_prefill || opts.fp32_controllers) {
            // 100% Exact-FP32 High-Occupancy Split-K2 Controllers (ZERO BF16 truncation, ZERO spills!)
            const uint32_t n_row_tiles = (urows + 3u) / 4u;
            [enc setComputePipelineState:pso_ctrl_rms_norms_f32];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_pair_bf16 offset:0 atIndex:2];
            [enc setBytes:&cdp length:sizeof(cdp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(urows, n_streams, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:pso_ctrl_down_f32_m4_sk2];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_pair_bf16 offset:0 atIndex:2];
            [enc setBuffer:weights_buf offset:0 atIndex:3];
            [enc setBuffer:ctrl_hid_buf offset:0 atIndex:4];
            [enc setBytes:&cdp length:sizeof(cdp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(kGateRank / 4u, 2u, n_row_tiles * n_streams)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pso_ctrl_up_blend_f32_m4_sk2];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_hid_buf offset:0 atIndex:2];
            [enc setBuffer:weights_buf offset:0 atIndex:3];
            [enc setBuffer:ctrl_blend_buf offset:0 atIndex:4];
            [enc setBytes:&cup length:sizeof(cup) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 31u) / 32u, n_row_tiles, n_streams)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        } else {
            const uint32_t rows_pad = static_cast<uint32_t>(max_rows) + 32u;
            [enc setComputePipelineState:pso_ctrl_pair_norm_bf16];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_pair_bf16 offset:0 atIndex:2];
            [enc setBytes:&cdp length:sizeof(cdp) atIndex:3];
            [enc setBytes:&rows_pad length:sizeof(rows_pad) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(urows, n_streams, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            for (uint32_t s = 0u; s < n_streams; ++s) {
                const uint64_t x_off = static_cast<uint64_t>(s) * rows_pad * (2u * kHiddenSize) * 2u;
                const uint64_t y_off = static_cast<uint64_t>(s) * urows * kGateRank * 4u;
                encode_bf16_single(enc, ctrl_pair_bf16, cdp.down_off[s], ctrl_hid_buf,
                                   urows, kGateRank, 2u * kHiddenSize, kGateRank, x_off, y_off);
            }

            [enc setComputePipelineState:pso_ctrl_up_blend_nax];
            [enc setBuffer:mix_buf offset:0 atIndex:0];
            [enc setBuffer:msg_buf offset:msg_byte_off atIndex:1];
            [enc setBuffer:ctrl_hid_buf offset:0 atIndex:2];
            [enc setBuffer:weights_buf offset:0 atIndex:3];
            [enc setBuffer:ctrl_blend_buf offset:0 atIndex:4];
            [enc setBytes:&cup length:sizeof(cup) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 31u) / 32u, (urows + 63u) / 64u, n_streams)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }

        uint32_t noffs[4] = {0u, full_l ? kHiddenSize : 0u, full_l ? (2u * kHiddenSize) : 0u, 0u};
        [enc setComputePipelineState:pso_rmsnorm_streams];
        [enc setBuffer:ctrl_blend_buf offset:0 atIndex:0];
        [enc setBuffer:(is_mlp ? lm.mlp_norm_buf : lm.attn_norm_buf) offset:0 atIndex:1];
        [enc setBuffer:x_bf16[0] offset:0 atIndex:2];
        [enc setBuffer:x_bf16[1] offset:0 atIndex:3];
        [enc setBuffer:x_bf16[2] offset:0 atIndex:4];
        [enc setBuffer:x_f32 offset:0 atIndex:5];
        [enc setBytes:&cup length:sizeof(cup) atIndex:6];
        [enc setBytes:noffs length:sizeof(noffs) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(urows, n_streams, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    // Encode full 48-virtual-layer forward pass into ONE single Metal command buffer!
    // When `prof != nullptr`, splits command buffers at stage boundaries to measure exact hardware GPU ms per stage.
    bool forward_chunk(const int32_t* tokens, const int32_t* positions, const int32_t* parents,
                       const uint64_t* tree_masks, int32_t rows, int32_t base_pos, bool tree_mode,
                       int32_t head_first_row, int32_t head_rows, bool write_logits,
                       bool capture_taps, double& encode_ms, double& gpu_ms, std::string& err,
                       StageProfile* prof = nullptr, float sparse_window = 0.0f) {
        @autoreleasepool {
            const auto t_enc0 = std::chrono::steady_clock::now();

            std::memcpy(tok_buf.contents, tokens, static_cast<size_t>(rows) * sizeof(int32_t));
            std::memcpy(pos_buf.contents, positions, static_cast<size_t>(rows) * sizeof(int32_t));
            std::memcpy(parent_buf.contents, parents, static_cast<size_t>(rows) * sizeof(int32_t));
            if (tree_mode && tree_masks) {
                std::memcpy(tree_mask_buf.contents, tree_masks, static_cast<size_t>(rows) * sizeof(uint64_t));
            }
            int32_t max_pos = base_pos;
            for (int32_t i = 0; i < rows; ++i) max_pos = std::max(max_pos, positions[i]);

            const uint32_t urows = static_cast<uint32_t>(rows);
            const uint32_t role_plane_floats = static_cast<uint32_t>(max_rows) * static_cast<uint32_t>(kHiddenSize);
            const uint64_t role_plane_bytes = static_cast<uint64_t>(role_plane_floats) * sizeof(float);
            const uint64_t tap_plane_bytes = static_cast<uint64_t>(max_rows) * static_cast<uint64_t>(kHiddenSize) * sizeof(float);

            id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
            if (!cb) {
                err = "failed to create MTLCommandBuffer";
                return false;
            }
            id<MTLCommandBuffer> cb_first = cb;
            const bool split_long_prefill_cb = (!prof && rows > 32 && max_pos >= 16384);
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (!enc) {
                err = "failed to create MTLComputeCommandEncoder";
                return false;
            }

            auto flush_stage = [&](double* bucket) -> bool {
                if (!prof) return true;
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    err = "Metal profile command buffer failed";
                    return false;
                }
                if (bucket && cb.GPUEndTime > cb.GPUStartTime) {
                    *bucket += (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                }
                cb = [rt.queue() commandBuffer];
                enc = [cb computeCommandEncoder];
                return cb != nil && enc != nil;
            };

            // 1. Embedding gather + RMSNorm -> role_buf[X0]
            {
                EmbedNormParams ep{};
                ep.rows = urows;
                ep.hidden = kHiddenSize;
                ep.eps = kRmsNormEps;
                ep.embed_byte_offset = embed_off;
                [enc setComputePipelineState:pso_embed_norm];
                [enc setBuffer:tok_buf offset:0 atIndex:0];
                [enc setBuffer:weights_buf offset:0 atIndex:1];
                [enc setBuffer:embed_norm_buf offset:0 atIndex:2];
                [enc setBuffer:role_buf offset:static_cast<uint64_t>(RoleBuf::X0) * role_plane_bytes atIndex:3];
                [enc setBytes:&ep length:sizeof(ep) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(urows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 2. All 48 virtual layers in walk order (ZERO intermediate CPU syncs!)
            bool prev_fused_tap = false;
            for (size_t si = 0; si < walk.steps.size(); ++si) {
                const VirtualStep& st = walk.steps[si];
                const LayerMeta& lm = layers[st.layer];
                const VisitState& vs = visits[st.slot];

                // Cross-pass message mix at entry to core passes 1 and 2 (layer 6)
                if (st.has_msgs && st.layer == kLoopStart) {
                    CrossPassMsgParams mp{};
                    mp.rows = urows;
                    mp.hidden = kHiddenSize;
                    mp.n_queries = kLoopCoreLayers * 4u;  // 48
                    mp.eps = kRmsNormEps;
                    [enc setComputePipelineState:pso_cross_pass_msg];
                    [enc setBuffer:role_buf offset:static_cast<uint64_t>(st.bank[0]) * role_plane_bytes atIndex:0];
                    [enc setBuffer:role_buf offset:static_cast<uint64_t>(st.bank[1]) * role_plane_bytes atIndex:1];
                    [enc setBuffer:msg_queries_buf offset:0 atIndex:2];
                    [enc setBuffer:msg_buf offset:0 atIndex:3];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:4];
                    [enc dispatchThreadgroups:MTLSizeMake(urows, mp.n_queries, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // DSpark input tap if not already fused by previous layer's moe_finish
                if (capture_taps && st.tap_slot >= 0 && !prev_fused_tap) {
                    const uint32_t total_f = urows * kHiddenSize;
                    const uint32_t dst_off = static_cast<uint32_t>(st.tap_slot) * static_cast<uint32_t>(max_rows) * kHiddenSize;
                    uint32_t cp[2] = {total_f, dst_off};
                    [enc setComputePipelineState:pso_copy_f32];
                    [enc setBuffer:role_buf offset:static_cast<uint64_t>(st.hid) * role_plane_bytes atIndex:0];
                    [enc setBuffer:dspark_tap_buf offset:0 atIndex:1];
                    [enc setBytes:cp length:sizeof(cp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(total_f, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                // 2a. Attention input mix (+ RMSNorm if !has_msgs; else raw mix -> 3-stream controllers)
                const uint32_t n_in = lm.full ? 3u : 1u;
                {
                    AttnResMixNormParams mp{};
                    mp.rows = urows;
                    mp.hidden = kHiddenSize;
                    mp.n_states = static_cast<uint32_t>(st.n_blocks + 1);
                    mp.n_queries = n_in;
                    mp.eps = kRmsNormEps;
                    mp.has_query = (st.layer == 0) ? 0u : 1u;
                    mp.write_mix = st.has_msgs ? 1u : 0u;
                    mp.write_f32 = 0u;
                    mp.state_stride_floats = kHiddenSize;
                    mp.out_q_stride_floats = urows * kHiddenSize;
                    mp.query_row_offset = 0u;

                    MixSlotTable mst{};
                    for (int b = 0; b < st.n_blocks; ++b) mst.slots[b] = static_cast<uint32_t>(st.blocks[b]);
                    mst.slots[st.n_blocks] = static_cast<uint32_t>(st.hid);
                    mst.role_plane_floats = role_plane_floats;
                    mst.norm_offsets[0] = 0u;
                    mst.norm_offsets[1] = lm.full ? kHiddenSize : 0u;
                    mst.norm_offsets[2] = lm.full ? (2u * kHiddenSize) : 0u;

                    [enc setComputePipelineState:pso_attnres_mix_norm];
                    [enc setBuffer:role_buf offset:0 atIndex:0];
                    [enc setBuffer:(lm.attn_query_buf ? lm.attn_query_buf : output_query_buf) offset:0 atIndex:1];
                    [enc setBuffer:lm.attn_norm_buf offset:0 atIndex:2];
                    [enc setBuffer:mix_buf offset:0 atIndex:3];
                    [enc setBuffer:x_bf16[0] offset:0 atIndex:4];
                    [enc setBuffer:x_bf16[1] offset:0 atIndex:5];
                    [enc setBuffer:x_bf16[2] offset:0 atIndex:6];
                    [enc setBuffer:x_f32 offset:0 atIndex:7];
                    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                    [enc setBytes:&mst length:sizeof(mst) atIndex:9];
                    [enc dispatchThreadgroups:MTLSizeMake(urows, n_in, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }

                const uint64_t layer_msg_bytes = st.has_msgs
                    ? static_cast<uint64_t>(st.layer - kLoopStart) * 4u * urows * kHiddenSize * sizeof(float)
                    : 0u;
                if (!flush_stage(prof ? &prof->embed_attnres_ms : nullptr)) return false;

                if (st.has_msgs) {
                    encode_controllers(enc, layer_msg_bytes, lm, 3u, false, urows);
                    if (!flush_stage(prof ? &prof->controllers_ms : nullptr)) return false;
                }

                // 2b. Zero-copy BF16 or In-Memory Q8G64 Attention Projections
                if (opts.q8_dense) {
                    if (!lm.full && !st.has_msgs) {
                        Q8MultiSegParams ms{};
                        ms.K = kHiddenSize;
                        ms.n_segs = 6u;
                        ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                        ms.q8_off[0] = lm.wq_q8_off;    ms.sc_off[0] = lm.wq_sc_off;    ms.seg_rows[0] = 3072u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 0u;
                        ms.q8_off[1] = lm.wr_q8_off;    ms.sc_off[1] = lm.wr_sc_off;    ms.seg_rows[1] = 384u;  ms.seg_out_col_off[1] = 3072u; ms.seg_out_buf[1] = 0u;
                        ms.q8_off[2] = lm.wgate_q8_off; ms.sc_off[2] = lm.wgate_sc_off; ms.seg_rows[2] = 3072u; ms.seg_out_col_off[2] = 3456u; ms.seg_out_buf[2] = 0u;
                        ms.q8_off[3] = lm.wsink_q8_off; ms.sc_off[3] = lm.wsink_sc_off; ms.seg_rows[3] = 24u;   ms.seg_out_col_off[3] = 6528u; ms.seg_out_buf[3] = 0u;
                        ms.q8_off[4] = lm.wk_q8_off;    ms.sc_off[4] = lm.wk_sc_off;    ms.seg_rows[4] = 1024u; ms.seg_out_col_off[4] = 0u;    ms.seg_out_buf[4] = 1u;
                        ms.q8_off[5] = lm.wv_q8_off;    ms.sc_off[5] = lm.wv_sc_off;    ms.seg_rows[5] = 1024u; ms.seg_out_col_off[5] = 0u;    ms.seg_out_buf[5] = 2u;
                        encode_q8_multiseg(enc, x_bf16[0], ms, urows);
                    } else {
                        {
                            Q8MultiSegParams ms{};
                            ms.K = kHiddenSize;
                            ms.n_segs = 4u;
                            ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                            ms.q8_off[0] = lm.wq_q8_off;    ms.sc_off[0] = lm.wq_sc_off;    ms.seg_rows[0] = 3072u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 0u;
                            ms.q8_off[1] = lm.wr_q8_off;    ms.sc_off[1] = lm.wr_sc_off;    ms.seg_rows[1] = 384u;  ms.seg_out_col_off[1] = 3072u; ms.seg_out_buf[1] = 0u;
                            ms.q8_off[2] = lm.wgate_q8_off; ms.sc_off[2] = lm.wgate_sc_off; ms.seg_rows[2] = 3072u; ms.seg_out_col_off[2] = 3456u; ms.seg_out_buf[2] = 0u;
                            ms.q8_off[3] = lm.wsink_q8_off; ms.sc_off[3] = lm.wsink_sc_off; ms.seg_rows[3] = 24u;   ms.seg_out_col_off[3] = 6528u; ms.seg_out_buf[3] = 0u;
                            encode_q8_multiseg(enc, x_bf16[0], ms, urows);
                        }
                        {
                            Q8MultiSegParams ms{};
                            ms.K = kHiddenSize;
                            ms.n_segs = lm.full ? 2u : 1u;
                            ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                            ms.q8_off[0] = lm.wk_q8_off;          ms.sc_off[0] = lm.wk_sc_off;          ms.seg_rows[0] = 1024u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 1u;
                            ms.q8_off[1] = lm.k_conv_proj_q8_off; ms.sc_off[1] = lm.k_conv_proj_sc_off; ms.seg_rows[1] = 32u;   ms.seg_out_col_off[1] = 1024u; ms.seg_out_buf[1] = 1u;
                            encode_q8_multiseg(enc, x_bf16[1], ms, urows);
                        }
                        {
                            Q8MultiSegParams ms{};
                            ms.K = kHiddenSize;
                            ms.n_segs = lm.full ? 2u : 1u;
                            ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                            ms.q8_off[0] = lm.wv_q8_off;          ms.sc_off[0] = lm.wv_sc_off;          ms.seg_rows[0] = 1024u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 2u;
                            ms.q8_off[1] = lm.v_conv_proj_q8_off; ms.sc_off[1] = lm.v_conv_proj_sc_off; ms.seg_rows[1] = 32u;   ms.seg_out_col_off[1] = 1024u; ms.seg_out_buf[1] = 2u;
                            encode_q8_multiseg(enc, x_bf16[2], ms, urows);
                        }
                    }
                } else if (!lm.full && !st.has_msgs) {
                    // All 6 projections share x_bf16[0] -> 1 single fused dispatch!
                    Bf16MultiSegParams ms{};
                    ms.K = kHiddenSize;
                    ms.n_segs = 6u;
                    ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                    ms.weight_off[0] = lm.wq_off;    ms.seg_rows[0] = 3072u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 0u;
                    ms.weight_off[1] = lm.wr_off;    ms.seg_rows[1] = 384u;  ms.seg_out_col_off[1] = 3072u; ms.seg_out_buf[1] = 0u;
                    ms.weight_off[2] = lm.wgate_off; ms.seg_rows[2] = 3072u; ms.seg_out_col_off[2] = 3456u; ms.seg_out_buf[2] = 0u;
                    ms.weight_off[3] = lm.wsink_off; ms.seg_rows[3] = 24u;   ms.seg_out_col_off[3] = 6528u; ms.seg_out_buf[3] = 0u;
                    ms.weight_off[4] = lm.wk_off;    ms.seg_rows[4] = 1024u; ms.seg_out_col_off[4] = 0u;    ms.seg_out_buf[4] = 1u;
                    ms.weight_off[5] = lm.wv_off;    ms.seg_rows[5] = 1024u; ms.seg_out_col_off[5] = 0u;    ms.seg_out_buf[5] = 2u;
                    encode_bf16_multiseg(enc, x_bf16[0], ms, urows);
                } else {
                    // Distinct inputs x_bf16[0] (Q/R/Gate/Sink), x_bf16[1] (K+taps), x_bf16[2] (V+taps)
                    {
                        Bf16MultiSegParams ms{};
                        ms.K = kHiddenSize;
                        ms.n_segs = 4u;
                        ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                        ms.weight_off[0] = lm.wq_off;    ms.seg_rows[0] = 3072u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 0u;
                        ms.weight_off[1] = lm.wr_off;    ms.seg_rows[1] = 384u;  ms.seg_out_col_off[1] = 3072u; ms.seg_out_buf[1] = 0u;
                        ms.weight_off[2] = lm.wgate_off; ms.seg_rows[2] = 3072u; ms.seg_out_col_off[2] = 3456u; ms.seg_out_buf[2] = 0u;
                        ms.weight_off[3] = lm.wsink_off; ms.seg_rows[3] = 24u;   ms.seg_out_col_off[3] = 6528u; ms.seg_out_buf[3] = 0u;
                        encode_bf16_multiseg(enc, x_bf16[0], ms, urows);
                    }
                    {
                        Bf16MultiSegParams ms{};
                        ms.K = kHiddenSize;
                        ms.n_segs = lm.full ? 2u : 1u;
                        ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                        ms.weight_off[0] = lm.wk_off;          ms.seg_rows[0] = 1024u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 1u;
                        ms.weight_off[1] = lm.k_conv_proj_off; ms.seg_rows[1] = 32u;   ms.seg_out_col_off[1] = 1024u; ms.seg_out_buf[1] = 1u;
                        encode_bf16_multiseg(enc, x_bf16[1], ms, urows);
                    }
                    {
                        Bf16MultiSegParams ms{};
                        ms.K = kHiddenSize;
                        ms.n_segs = lm.full ? 2u : 1u;
                        ms.ld_out[0] = 6552u; ms.ld_out[1] = 1056u; ms.ld_out[2] = 1056u;
                        ms.weight_off[0] = lm.wv_off;          ms.seg_rows[0] = 1024u; ms.seg_out_col_off[0] = 0u;    ms.seg_out_buf[0] = 2u;
                        ms.weight_off[1] = lm.v_conv_proj_off; ms.seg_rows[1] = 32u;   ms.seg_out_col_off[1] = 1024u; ms.seg_out_buf[1] = 2u;
                        encode_bf16_multiseg(enc, x_bf16[2], ms, urows);
                    }
                }
                if (!flush_stage(prof ? &prof->dense_bf16_ms : nullptr)) return false;

                // 2c. Attention Prepare (sconv4, L2 clip, V RMSNorm, log-scale, KV cache store)
                {
                    AttnPrepareParams ap{};
                    ap.rows = urows;
                    ap.full = lm.full ? 1u : 0u;
                    ap.tree_mode = tree_mode ? 1u : 0u;
                    ap.base_pos = static_cast<uint32_t>(base_pos);
                    ap.cap = static_cast<uint32_t>(vs.cap);
                    ap.ldq = 6552u;
                    ap.ldk = 1056u;
                    ap.ldv = 1056u;
                    ap.qk_clip = kQkL2Clip;
                    ap.rel_clip = kRelL2Clip;
                    ap.eps = kRmsNormEps;
                    ap.log_floor = kLogScaleFloor;
                    ap.log_alpha = kLogScaleAlpha;

                    [enc setComputePipelineState:pso_attn_prepare];
                    [enc setBuffer:yq_buf offset:0 atIndex:0];
                    [enc setBuffer:yk_buf offset:0 atIndex:1];
                    [enc setBuffer:yv_buf offset:0 atIndex:2];
                    [enc setBuffer:pos_buf offset:0 atIndex:3];
                    [enc setBuffer:parent_buf offset:0 atIndex:4];
                    [enc setBuffer:lm.k_conv_buf offset:0 atIndex:5];
                    [enc setBuffer:lm.v_conv_buf offset:0 atIndex:6];
                    [enc setBuffer:lm.q_clip_buf offset:0 atIndex:7];
                    [enc setBuffer:lm.r_clip_buf offset:0 atIndex:8];
                    [enc setBuffer:vs.k_ring offset:0 atIndex:9];
                    [enc setBuffer:vs.v_ring offset:0 atIndex:10];
                    [enc setBuffer:vs.k_cache offset:0 atIndex:11];
                    [enc setBuffer:vs.v_cache offset:0 atIndex:12];
                    [enc setBuffer:vs.tree_k offset:0 atIndex:13];
                    [enc setBuffer:vs.tree_v offset:0 atIndex:14];
                    [enc setBuffer:vs.tree_kr offset:0 atIndex:15];
                    [enc setBuffer:vs.tree_vr offset:0 atIndex:16];
                    [enc setBuffer:q_buf offset:0 atIndex:17];
                    [enc setBuffer:r_buf offset:0 atIndex:18];
                    [enc setBuffer:sink_buf offset:0 atIndex:19];
                    [enc setBytes:&ap length:sizeof(ap) atIndex:20];
                    [enc dispatchThreadgroups:MTLSizeMake(urows, kNumKvHeads, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    if (rows > 32 && !tree_mode) {
                        uint32_t rp[4] = {urows, kNumKvHeads * kHeadDim, 1056u, 0u};
                        const uint32_t keep = std::min<uint32_t>(urows, kSConvK);
                        [enc setComputePipelineState:pso_ring_store_tail];
                        [enc setBuffer:yk_buf offset:0 atIndex:0];
                        [enc setBuffer:pos_buf offset:0 atIndex:1];
                        [enc setBuffer:vs.k_ring offset:0 atIndex:2];
                        [enc setBytes:rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(4, keep, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                        [enc setBuffer:yv_buf offset:0 atIndex:0];
                        [enc setBuffer:vs.v_ring offset:0 atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake(4, keep, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                // 2d. Attention + RelBias + Sink + Sigmoid Output Gate -> attn_out_bf16
                {
                    const uint32_t max_keys = lm.full ? static_cast<uint32_t>(max_pos + 1)
                                                      : std::min<uint32_t>(static_cast<uint32_t>(max_pos + 1), kSlidingWindow);
                    AttnDecodeParams adp{};
                    adp.rows = urows;
                    adp.window = lm.full ? 0u : static_cast<uint32_t>(kSlidingWindow);
                    adp.cap = static_cast<uint32_t>(vs.cap);
                    adp.tree_mode = tree_mode ? 1u : 0u;
                    adp.base_pos = static_cast<uint32_t>(base_pos);
                    adp.gate_ld = 6552u;
                    adp.gate_off = 3456u;
                    adp.scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));
                    adp.max_keys_hint = max_keys;

                    if (rows <= 32 || tree_mode) {
                        uint32_t splits = 1u;
                        if (rows == 1) {
                            if (max_keys >= 4096u) splits = 32u;
                            else if (max_keys >= 1024u) splits = 16u;
                            else if (max_keys >= 256u) splits = 8u;
                            else if (max_keys >= 64u) splits = 4u;
                        } else {
                            if (max_keys >= 2048u) splits = 32u;
                            else if (max_keys >= 512u) splits = 16u;
                            else if (max_keys >= 128u) splits = 8u;
                            else if (max_keys >= 32u) splits = 4u;
                        }
                        adp.splits = splits;

                        if (rows == 1 || (rows <= 8 && max_keys <= 256u)) {
                            [enc setComputePipelineState:pso_attn_split_decode];
                            [enc setBuffer:q_buf offset:0 atIndex:0];
                            [enc setBuffer:r_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.rel_table_buf offset:0 atIndex:2];
                            [enc setBuffer:pos_buf offset:0 atIndex:3];
                            [enc setBuffer:tree_mask_buf offset:0 atIndex:4];
                            [enc setBuffer:vs.k_cache offset:0 atIndex:5];
                            [enc setBuffer:vs.v_cache offset:0 atIndex:6];
                            [enc setBuffer:vs.tree_k offset:0 atIndex:7];
                            [enc setBuffer:vs.tree_v offset:0 atIndex:8];
                            [enc setBuffer:attn_part_ml offset:0 atIndex:9];
                            [enc setBuffer:attn_part_acc offset:0 atIndex:10];
                            [enc setBytes:&adp length:sizeof(adp) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(urows, kNumKvHeads, splits)
                                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else if (rows <= 8) {
                            [enc setComputePipelineState:pso_attn_split_decode_m8];
                            [enc setBuffer:q_buf offset:0 atIndex:0];
                            [enc setBuffer:r_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.rel_table_buf offset:0 atIndex:2];
                            [enc setBuffer:pos_buf offset:0 atIndex:3];
                            [enc setBuffer:tree_mask_buf offset:0 atIndex:4];
                            [enc setBuffer:vs.k_cache offset:0 atIndex:5];
                            [enc setBuffer:vs.v_cache offset:0 atIndex:6];
                            [enc setBuffer:vs.tree_k offset:0 atIndex:7];
                            [enc setBuffer:vs.tree_v offset:0 atIndex:8];
                            [enc setBuffer:attn_part_ml offset:0 atIndex:9];
                            [enc setBuffer:attn_part_acc offset:0 atIndex:10];
                            [enc setBytes:&adp length:sizeof(adp) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(1, kNumKvHeads, splits)
                                threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_attn_split_decode_m16];
                            [enc setBuffer:q_buf offset:0 atIndex:0];
                            [enc setBuffer:r_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.rel_table_buf offset:0 atIndex:2];
                            [enc setBuffer:pos_buf offset:0 atIndex:3];
                            [enc setBuffer:tree_mask_buf offset:0 atIndex:4];
                            [enc setBuffer:vs.k_cache offset:0 atIndex:5];
                            [enc setBuffer:vs.v_cache offset:0 atIndex:6];
                            [enc setBuffer:vs.tree_k offset:0 atIndex:7];
                            [enc setBuffer:vs.tree_v offset:0 atIndex:8];
                            [enc setBuffer:attn_part_ml offset:0 atIndex:9];
                            [enc setBuffer:attn_part_acc offset:0 atIndex:10];
                            [enc setBytes:&adp length:sizeof(adp) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake((urows + 15u) / 16u, kNumKvHeads, splits)
                                threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
                        }

                        [enc setComputePipelineState:pso_attn_combine_gate];
                        [enc setBuffer:attn_part_ml offset:0 atIndex:0];
                        [enc setBuffer:attn_part_acc offset:0 atIndex:1];
                        [enc setBuffer:sink_buf offset:0 atIndex:2];
                        [enc setBuffer:yq_buf offset:0 atIndex:3];
                        [enc setBuffer:attn_out_bf16 offset:0 atIndex:4];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(urows, kNumHeads, 1)
                            threadsPerThreadgroup:MTLSizeMake(kHeadDim, 1, 1)];
                    } else if (opts.use_nax_prefill) {
                        const uint32_t rpad = (urows + 63u) & ~63u;
                        adp.splits = 1u;
                        adp.pad0 = rpad;
                        [enc setComputePipelineState:pso_attn_pack_q_half];
                        [enc setBuffer:q_buf offset:0 atIndex:0];
                        [enc setBuffer:q_half_buf offset:0 atIndex:1];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:2];
                        [enc dispatchThreadgroups:MTLSizeMake((rpad + 3u) / 4u, kNumHeads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_attn_prefill_flash_nax];
                        [enc setBuffer:q_half_buf offset:0 atIndex:0];
                        [enc setBuffer:r_buf offset:0 atIndex:1];
                        [enc setBuffer:sink_buf offset:0 atIndex:2];
                        [enc setBuffer:lm.rel_table_buf offset:0 atIndex:3];
                        [enc setBuffer:pos_buf offset:0 atIndex:4];
                        [enc setBuffer:yq_buf offset:0 atIndex:5];
                        [enc setBuffer:vs.k_cache offset:0 atIndex:6];
                        [enc setBuffer:vs.v_cache offset:0 atIndex:7];
                        [enc setBuffer:attn_out_bf16 offset:0 atIndex:8];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(kNumHeads, rpad / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        adp.splits = 1u;
                        [enc setComputePipelineState:pso_attn_prefill_flash];
                        [enc setBuffer:q_buf offset:0 atIndex:0];
                        [enc setBuffer:r_buf offset:0 atIndex:1];
                        [enc setBuffer:sink_buf offset:0 atIndex:2];
                        [enc setBuffer:lm.rel_table_buf offset:0 atIndex:3];
                        [enc setBuffer:pos_buf offset:0 atIndex:4];
                        [enc setBuffer:yq_buf offset:0 atIndex:5];
                        [enc setBuffer:vs.k_cache offset:0 atIndex:6];
                        [enc setBuffer:vs.v_cache offset:0 atIndex:7];
                        [enc setBuffer:attn_out_bf16 offset:0 atIndex:8];
                        [enc setBytes:&adp length:sizeof(adp) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake((urows + 3u) / 4u, kNumKvHeads, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }
                if (!flush_stage(prof ? &prof->attention_ms : nullptr)) return false;

                // 2e. Output projection wo_ud [2304, 3072] -> o_buf
                if (opts.q8_dense) {
                    encode_q8_single(enc, attn_out_bf16, lm.wo_q8_off, lm.wo_sc_off, o_buf,
                                     urows, kHiddenSize, 3072u, kHiddenSize);
                } else {
                    encode_bf16_single(enc, attn_out_bf16, lm.wo_off, o_buf, urows, kHiddenSize, 3072u, kHiddenSize);
                }
                if (!flush_stage(prof ? &prof->dense_bf16_ms : nullptr)) return false;

                // 2f. Post-Attention sconv4 + Residual + MLP attn_res Mix (+ RMSNorm if !has_msgs)
                {
                    PostAttnParams pp{};
                    pp.rows = urows;
                    pp.hidden = kHiddenSize;
                    pp.boundary = is_attn_res_boundary(st.layer) ? 1u : 0u;
                    pp.n_blocks = static_cast<uint32_t>(st.n_blocks);
                    pp.has_msgs = st.has_msgs ? 1u : 0u;
                    pp.tree_mode = tree_mode ? 1u : 0u;
                    pp.base_pos = static_cast<uint32_t>(base_pos);
                    pp.eps = kRmsNormEps;

                    PostAttnSlots ps{};
                    for (int b = 0; b < st.n_blocks; ++b) ps.block_slots[b] = static_cast<uint32_t>(st.blocks[b]);
                    ps.hid_slot = static_cast<uint32_t>(st.hid);
                    ps.role_plane_floats = role_plane_floats;

                    [enc setComputePipelineState:pso_post_attn];
                    [enc setBuffer:o_buf offset:0 atIndex:0];
                    [enc setBuffer:role_buf offset:0 atIndex:1];
                    [enc setBuffer:pos_buf offset:0 atIndex:2];
                    [enc setBuffer:parent_buf offset:0 atIndex:3];
                    [enc setBuffer:lm.attn_sconv_buf offset:0 atIndex:4];
                    [enc setBuffer:vs.a_ring offset:0 atIndex:5];
                    [enc setBuffer:vs.tree_ar offset:0 atIndex:6];
                    [enc setBuffer:resid_buf offset:0 atIndex:7];
                    [enc setBuffer:lm.mlp_query_buf offset:0 atIndex:8];
                    [enc setBuffer:lm.mlp_norm_buf offset:0 atIndex:9];
                    [enc setBuffer:mix_buf offset:0 atIndex:10];
                    [enc setBuffer:x_bf16[0] offset:0 atIndex:11];
                    [enc setBuffer:x_f32 offset:0 atIndex:12];
                    [enc setBytes:&pp length:sizeof(pp) atIndex:13];
                    [enc setBytes:&ps length:sizeof(ps) atIndex:14];
                    [enc dispatchThreadgroups:MTLSizeMake(urows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (rows > 32 && !tree_mode) {
                        uint32_t rp[4] = {urows, kHiddenSize, kHiddenSize, 0u};
                        const uint32_t keep = std::min<uint32_t>(urows, kSConvK);
                        [enc setComputePipelineState:pso_ring_store_tail];
                        [enc setBuffer:o_buf offset:0 atIndex:0];
                        [enc setBuffer:pos_buf offset:0 atIndex:1];
                        [enc setBuffer:vs.a_ring offset:0 atIndex:2];
                        [enc setBytes:rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 255u) / 256u, keep, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                if (!flush_stage(prof ? &prof->sconv_glue_ms : nullptr)) return false;

                // 2g. MLP Loop Controller (passes 1 & 2 of core layers)
                if (st.has_msgs) {
                    const uint64_t mlp_msg_bytes = layer_msg_bytes + 3u * urows * kHiddenSize * sizeof(float);
                    encode_controllers(enc, mlp_msg_bytes, lm, 1u, true, urows);
                    if (!flush_stage(prof ? &prof->controllers_ms : nullptr)) return false;
                }

                // 2h-2i. MoE Router + Expert Execution (Built-in Pass 2 OR Optional External W5-07 NAX MoE Prefill)
                const bool use_nax_moe = (rows >= 32) && opts.use_nax_prefill;
                const bool use_ext_moe = use_nax_moe && (rows > 32) && !tree_mode && static_cast<bool>(external_moe_prefill_hook);
                const uint64_t ind_off = static_cast<uint64_t>(si) * 64u;
                if (use_ext_moe) {
                    [enc endEncoding];
                    if (!external_moe_prefill_hook(st.layer, (__bridge void*)x_bf16[0],
                                                   (__bridge void*)moe_sum_buf, rows,
                                                   (__bridge void*)cb, err)) {
                        return false;
                    }
                    enc = [cb computeCommandEncoder];
                    if (!enc) {
                        err = "failed to recreate compute encoder after external MoE prefill";
                        return false;
                    }
                    if (!flush_stage(prof ? (lm.mxfp8 ? &prof->moe_mxfp8_ms : &prof->moe_nvfp4_ms) : nullptr)) return false;
                } else {
                {
                    RouterParams rp{};
                    rp.rows = urows;
                    rp.hidden = kHiddenSize;
                    rp.n_experts = kNumExperts;
                    rp.top_k = kTopK;
                    rp.route_scale = kRouteScale;
                    rp.gate_weight_off = lm.router_w_off;

                    // High-occupancy FP32-exact router for ALL M (32 TGs at M=1, 64 TGs at M=8, 128 TGs at M=16)!
                    [enc setComputePipelineState:pso_router_gemv_f32];
                    [enc setBuffer:x_f32 offset:0 atIndex:0];
                    [enc setBuffer:weights_buf offset:0 atIndex:1];
                    [enc setBuffer:router_logits_buf offset:0 atIndex:2];
                    [enc setBytes:&rp length:sizeof(rp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake((kNumExperts + 3u) / 4u, (urows + 3u) / 4u, 1)
                        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                    const bool use_nvfp4_2x2 = use_nax_moe && !lm.mxfp8;
                    const uint32_t nvfp4_tile_m = (rows <= 256) ? 32u : 64u;
                    MoePlanParams mp{};
                    mp.rows = urows;
                    mp.top_k = kTopK;
                    mp.n_experts = kNumExperts;
                    mp.w13_grid_x = use_nvfp4_2x2
                        ? ((kIntermediateSize + 31u) / 32u)
                        : (use_nax_moe ? ((kIntermediateSize + 15u) / 16u) : ((kIntermediateSize + 7u) / 8u));
                    mp.w2_grid_x = use_nvfp4_2x2
                        ? ((kHiddenSize + 63u) / 64u)
                        : (use_nax_moe ? ((kHiddenSize + 31u) / 32u) : ((kHiddenSize + 15u) / 16u));
                    mp.tile_m = use_nax_moe ? (use_nvfp4_2x2 ? nvfp4_tile_m : 64u) : 0u;

                    if (rows <= 32 && !use_nax_moe) {
                        [enc setComputePipelineState:pso_router_topk_plan_fused];
                        [enc setBuffer:router_logits_buf offset:0 atIndex:0];
                        [enc setBuffer:lm.gate_bias_buf offset:0 atIndex:1];
                        [enc setBuffer:route_ids offset:0 atIndex:2];
                        [enc setBuffer:route_w offset:0 atIndex:3];
                        [enc setBuffer:grp_expert offset:0 atIndex:4];
                        [enc setBuffer:grp_start offset:0 atIndex:5];
                        [enc setBuffer:grp_end offset:0 atIndex:6];
                        [enc setBuffer:ent_tok offset:0 atIndex:7];
                        [enc setBuffer:ent_dst offset:0 atIndex:8];
                        [enc setBuffer:indirect_args offset:ind_off atIndex:9];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:10];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:11];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_router_topk_from_logits];
                        [enc setBuffer:router_logits_buf offset:0 atIndex:0];
                        [enc setBuffer:lm.gate_bias_buf offset:0 atIndex:1];
                        [enc setBuffer:route_ids offset:0 atIndex:2];
                        [enc setBuffer:route_w offset:0 atIndex:3];
                        [enc setBytes:&rp length:sizeof(rp) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(urows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                        [enc setComputePipelineState:pso_moe_plan];
                        [enc setBuffer:route_ids offset:0 atIndex:0];
                        [enc setBuffer:grp_expert offset:0 atIndex:1];
                        [enc setBuffer:grp_start offset:0 atIndex:2];
                        [enc setBuffer:grp_end offset:0 atIndex:3];
                        [enc setBuffer:ent_tok offset:0 atIndex:4];
                        [enc setBuffer:ent_dst offset:0 atIndex:5];
                        [enc setBuffer:indirect_args offset:ind_off atIndex:6];
                        [enc setBuffer:moe_tiles offset:0 atIndex:7];
                        [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }

                    if (use_nax_moe) {
                        const uint32_t n_pairs = urows * kTopK;
                        uint32_t gdims[2] = {n_pairs, kHiddenSize};
                        [enc setComputePipelineState:pso_moe_gather_x];
                        [enc setBuffer:x_bf16[0] offset:0 atIndex:0];
                        [enc setBuffer:ent_tok offset:0 atIndex:1];
                        [enc setBuffer:x_sorted_bf16 offset:0 atIndex:2];
                        [enc setBytes:gdims length:sizeof(gdims) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((n_pairs + 3u) / 4u, ((kHiddenSize >> 3u) + 255u) / 256u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }
                if (!flush_stage(prof ? &prof->router_plan_ms : nullptr)) return false;

                // 2i. Indirect Grouped Expert Dispatch (NVFP4 layers 0..19, MXFP8 layers 20..23)
                {
                    MoeExpertParams ep13{};
                    ep13.rows = urows;
                    ep13.hidden = kHiddenSize;
                    ep13.intermediate = kIntermediateSize;
                    ep13.top_k = kTopK;
                    ep13.gate_softcap = kMlpGateSoftcap;
                    ep13.up_softcap = kMlpUpSoftcap;
                    ep13.weight_off = lm.w13_w_off;
                    ep13.scale_off = lm.w13_s_off;

                    MoeExpertParams ep2 = ep13;
                    ep2.weight_off = lm.w2_w_off;
                    ep2.scale_off = lm.w2_s_off;

                    if (!lm.mxfp8) {
                        if (use_nax_moe) {
                            id<MTLComputePipelineState> p_w13 = (rows <= 256) ? pso_nvfp4_w13_nax_m32 : pso_nvfp4_w13_nax_m64;
                            id<MTLComputePipelineState> p_w2 = (rows <= 256) ? pso_nvfp4_w2_nax_m32 : pso_nvfp4_w2_nax_m64;
                            [enc setComputePipelineState:p_w13];
                            [enc setBuffer:x_sorted_bf16 offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.w13_oscale_buf offset:0 atIndex:2];
                            [enc setBuffer:moe_tiles offset:0 atIndex:3];
                            [enc setBuffer:expert_h offset:0 atIndex:4];
                            [enc setBytes:&ep13 length:sizeof(ep13) atIndex:5];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:p_w2];
                            [enc setBuffer:expert_h offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.w2_oscale_buf offset:0 atIndex:2];
                            [enc setBuffer:moe_tiles offset:0 atIndex:3];
                            [enc setBuffer:ent_dst offset:0 atIndex:4];
                            [enc setBuffer:expert_out offset:0 atIndex:5];
                            [enc setBytes:&ep2 length:sizeof(ep2) atIndex:6];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off + 3u * sizeof(uint32_t)
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_nvfp4_w13];
                            [enc setBuffer:x_bf16[0] offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.w13_oscale_buf offset:0 atIndex:2];
                            [enc setBuffer:grp_expert offset:0 atIndex:3];
                            [enc setBuffer:grp_start offset:0 atIndex:4];
                            [enc setBuffer:grp_end offset:0 atIndex:5];
                            [enc setBuffer:ent_tok offset:0 atIndex:6];
                            [enc setBuffer:expert_h offset:0 atIndex:7];
                            [enc setBytes:&ep13 length:sizeof(ep13) atIndex:8];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:pso_nvfp4_w2];
                            [enc setBuffer:expert_h offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:lm.w2_oscale_buf offset:0 atIndex:2];
                            [enc setBuffer:grp_expert offset:0 atIndex:3];
                            [enc setBuffer:grp_start offset:0 atIndex:4];
                            [enc setBuffer:grp_end offset:0 atIndex:5];
                            [enc setBuffer:ent_dst offset:0 atIndex:6];
                            [enc setBuffer:expert_out offset:0 atIndex:7];
                            [enc setBytes:&ep2 length:sizeof(ep2) atIndex:8];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off + 3u * sizeof(uint32_t)
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    } else {
                        if (use_nax_moe) {
                            [enc setComputePipelineState:pso_mxfp8_w13_nax];
                            [enc setBuffer:x_sorted_bf16 offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:moe_tiles offset:0 atIndex:2];
                            [enc setBuffer:expert_h offset:0 atIndex:3];
                            [enc setBytes:&ep13 length:sizeof(ep13) atIndex:4];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:pso_mxfp8_w2_nax];
                            [enc setBuffer:expert_h offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:moe_tiles offset:0 atIndex:2];
                            [enc setBuffer:ent_dst offset:0 atIndex:3];
                            [enc setBuffer:expert_out offset:0 atIndex:4];
                            [enc setBytes:&ep2 length:sizeof(ep2) atIndex:5];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off + 3u * sizeof(uint32_t)
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        } else {
                            [enc setComputePipelineState:pso_mxfp8_w13];
                            [enc setBuffer:x_bf16[0] offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:grp_expert offset:0 atIndex:2];
                            [enc setBuffer:grp_start offset:0 atIndex:3];
                            [enc setBuffer:grp_end offset:0 atIndex:4];
                            [enc setBuffer:ent_tok offset:0 atIndex:5];
                            [enc setBuffer:expert_h offset:0 atIndex:6];
                            [enc setBytes:&ep13 length:sizeof(ep13) atIndex:7];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                            [enc setComputePipelineState:pso_mxfp8_w2];
                            [enc setBuffer:expert_h offset:0 atIndex:0];
                            [enc setBuffer:weights_buf offset:0 atIndex:1];
                            [enc setBuffer:grp_expert offset:0 atIndex:2];
                            [enc setBuffer:grp_start offset:0 atIndex:3];
                            [enc setBuffer:grp_end offset:0 atIndex:4];
                            [enc setBuffer:ent_dst offset:0 atIndex:5];
                            [enc setBuffer:expert_out offset:0 atIndex:6];
                            [enc setBytes:&ep2 length:sizeof(ep2) atIndex:7];
                            [enc dispatchThreadgroupsWithIndirectBuffer:indirect_args
                                                   indirectBufferOffset:ind_off + 3u * sizeof(uint32_t)
                                                  threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                        }
                    }
                }
                if (!flush_stage(prof ? (lm.mxfp8 ? &prof->moe_mxfp8_ms : &prof->moe_nvfp4_ms) : nullptr)) return false;
                }  // end !use_ext_moe

                // 2j. MoE Finish: Weighted Combine + mlp_sconv4 + Residual + Optional Next-Step DSpark Tap
                int next_tap_slot = -1;
                if (capture_taps && si + 1 < walk.steps.size()) {
                    const VirtualStep& nx = walk.steps[si + 1];
                    if (nx.tap_slot >= 0 && nx.hid == st.out) {
                        next_tap_slot = nx.tap_slot;
                    }
                }
                prev_fused_tap = (next_tap_slot >= 0);

                MoeFinishParams mfp{};
                mfp.rows = urows;
                mfp.hidden = kHiddenSize;
                mfp.top_k = kTopK;
                mfp.has_tap = (next_tap_slot >= 0) ? 1u : 0u;
                mfp.tree_mode = tree_mode ? 1u : 0u;
                mfp.base_pos = static_cast<uint32_t>(base_pos);
                mfp.tap_byte_offset = (next_tap_slot >= 0)
                    ? static_cast<uint64_t>(next_tap_slot) * tap_plane_bytes
                    : 0u;

                const uint64_t out_role_off = static_cast<uint64_t>(st.out) * role_plane_bytes;
                if (rows <= 32) {
                    if (rows == 1) {
                        [enc setComputePipelineState:pso_moe_finish];
                        [enc setBuffer:expert_out offset:0 atIndex:0];
                        [enc setBuffer:route_w offset:0 atIndex:1];
                        [enc setBuffer:pos_buf offset:0 atIndex:2];
                        [enc setBuffer:parent_buf offset:0 atIndex:3];
                        [enc setBuffer:lm.mlp_sconv_buf offset:0 atIndex:4];
                        [enc setBuffer:vs.m_ring offset:0 atIndex:5];
                        [enc setBuffer:vs.tree_mr offset:0 atIndex:6];
                        [enc setBuffer:resid_buf offset:0 atIndex:7];
                        [enc setBuffer:role_buf offset:out_role_off atIndex:8];
                        [enc setBuffer:dspark_tap_buf offset:0 atIndex:9];
                        [enc setBytes:&mfp length:sizeof(mfp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake(urows, (kHiddenSize + 255u) / 256u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_moe_finish_tg];
                        [enc setBuffer:expert_out offset:0 atIndex:0];
                        [enc setBuffer:route_w offset:0 atIndex:1];
                        [enc setBuffer:pos_buf offset:0 atIndex:2];
                        [enc setBuffer:parent_buf offset:0 atIndex:3];
                        [enc setBuffer:lm.mlp_sconv_buf offset:0 atIndex:4];
                        [enc setBuffer:vs.m_ring offset:0 atIndex:5];
                        [enc setBuffer:vs.tree_mr offset:0 atIndex:6];
                        [enc setBuffer:resid_buf offset:0 atIndex:7];
                        [enc setBuffer:role_buf offset:out_role_off atIndex:8];
                        [enc setBuffer:dspark_tap_buf offset:0 atIndex:9];
                        [enc setBytes:&mfp length:sizeof(mfp) atIndex:10];
                        [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 63u) / 64u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                } else {
                    if (!use_ext_moe) {
                        uint32_t dims[3] = {urows, kHiddenSize, kTopK};
                        [enc setComputePipelineState:pso_moe_combine];
                        [enc setBuffer:expert_out offset:0 atIndex:0];
                        [enc setBuffer:route_w offset:0 atIndex:1];
                        [enc setBuffer:moe_sum_buf offset:0 atIndex:2];
                        [enc setBytes:dims length:sizeof(dims) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake(urows, (kHiddenSize + 255u) / 256u, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }

                    [enc setComputePipelineState:pso_mlp_post_sconv];
                    [enc setBuffer:moe_sum_buf offset:0 atIndex:0];
                    [enc setBuffer:pos_buf offset:0 atIndex:1];
                    [enc setBuffer:parent_buf offset:0 atIndex:2];
                    [enc setBuffer:lm.mlp_sconv_buf offset:0 atIndex:3];
                    [enc setBuffer:vs.m_ring offset:0 atIndex:4];
                    [enc setBuffer:resid_buf offset:0 atIndex:5];
                    [enc setBuffer:role_buf offset:out_role_off atIndex:6];
                    [enc setBuffer:dspark_tap_buf offset:0 atIndex:7];
                    [enc setBytes:&mfp length:sizeof(mfp) atIndex:8];
                    [enc dispatchThreadgroups:MTLSizeMake(urows, (kHiddenSize + 255u) / 256u, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                    if (!tree_mode) {
                        uint32_t rp[4] = {urows, kHiddenSize, kHiddenSize, 0u};
                        const uint32_t keep = std::min<uint32_t>(urows, kSConvK);
                        [enc setComputePipelineState:pso_ring_store_tail];
                        [enc setBuffer:moe_sum_buf offset:0 atIndex:0];
                        [enc setBuffer:pos_buf offset:0 atIndex:1];
                        [enc setBuffer:vs.m_ring offset:0 atIndex:2];
                        [enc setBytes:rp length:sizeof(rp) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((kHiddenSize + 255u) / 256u, keep, 1)
                            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                    }
                }

                // Capture layer-0 output for row 0 into debug buffer (cost: 2304 floats)
                if (si == 0 && rows == 1) {
                    uint32_t cp[2] = {kHiddenSize, 0u};
                    [enc setComputePipelineState:pso_copy_f32];
                    [enc setBuffer:role_buf offset:out_role_off atIndex:0];
                    [enc setBuffer:debug_l0_buf offset:0 atIndex:1];
                    [enc setBytes:cp length:sizeof(cp) atIndex:2];
                    [enc dispatchThreads:MTLSizeMake(kHiddenSize, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
                if (!flush_stage(prof ? &prof->sconv_glue_ms : nullptr)) return false;
                if (split_long_prefill_cb && (((si + 1u) % 12u) == 0u) && (si + 1u < walk.steps.size())) {
                    // Split 48-layer long-context prefill across 4 async CBs on the same serial queue
                    // so macOS's GPU command-buffer watchdog is never triggered at 64K–128K!
                    [enc endEncoding];
                    [cb commit];
                    cb = [rt.queue() commandBuffer];
                    enc = [cb computeCommandEncoder];
                    if (!cb || !enc) {
                        err = "failed to create watchdog-safe prefill command buffer";
                        return false;
                    }
                } else if (!prof && opts.split_encoders) {
                    [enc endEncoding];
                    enc = [cb computeCommandEncoder];
                    if (!enc) {
                        err = "failed to recreate split compute encoder";
                        return false;
                    }
                }
            }

            // 3. Final Output AttnRes Mix + RMSNorm + Optional LM Head / Softcap(30) / Argmax
            if (head_rows > 0 || capture_taps) {
                AttnResMixNormParams mp{};
                mp.rows = urows;
                mp.hidden = kHiddenSize;
                mp.n_states = static_cast<uint32_t>(walk.n_blocks + 1);
                mp.n_queries = 1u;
                mp.eps = kRmsNormEps;
                mp.has_query = 1u;
                mp.write_mix = 0u;
                mp.write_f32 = capture_taps ? 1u : 0u;
                mp.state_stride_floats = kHiddenSize;
                mp.out_q_stride_floats = urows * kHiddenSize;
                mp.query_row_offset = 0u;

                MixSlotTable mst{};
                for (int b = 0; b < walk.n_blocks; ++b) mst.slots[b] = static_cast<uint32_t>(walk.blocks[b]);
                mst.slots[walk.n_blocks] = static_cast<uint32_t>(walk.final_hid);
                mst.role_plane_floats = role_plane_floats;
                mst.norm_offsets[0] = 0u;

                [enc setComputePipelineState:pso_attnres_mix_norm];
                [enc setBuffer:role_buf offset:0 atIndex:0];
                [enc setBuffer:output_query_buf offset:0 atIndex:1];
                [enc setBuffer:output_norm_buf offset:0 atIndex:2];
                [enc setBuffer:mix_buf offset:0 atIndex:3];
                [enc setBuffer:x_bf16[0] offset:0 atIndex:4];
                [enc setBuffer:x_bf16[1] offset:0 atIndex:5];
                [enc setBuffer:x_bf16[2] offset:0 atIndex:6];
                [enc setBuffer:dspark_tap_buf offset:3u * tap_plane_bytes atIndex:7];
                [enc setBytes:&mp length:sizeof(mp) atIndex:8];
                [enc setBytes:&mst length:sizeof(mst) atIndex:9];
                [enc dispatchThreadgroups:MTLSizeMake(urows, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            if (head_rows > 0) {
                const uint32_t hrows = static_cast<uint32_t>(head_rows);
                const uint64_t x_head_byte_off = static_cast<uint64_t>(head_first_row) * kHiddenSize * 2u;
                uint32_t num_tiles = 0u;

                if (opts.q8_dense) {
                    num_tiles = (static_cast<uint32_t>(kVocabSize) + 127u) / 128u;
                    Q8UnembedArgmaxParams up{};
                    up.rows = hrows;
                    up.vocab = kVocabSize;
                    up.hidden = kHiddenSize;
                    up.softcap = kFinalLogitSoftcap;
                    up.write_logits = write_logits ? 1u : 0u;
                    up.q8_byte_off = unembed_q8_off;
                    up.sc_byte_off = unembed_sc_off;

                    if (hrows == 1u) {
                        [enc setComputePipelineState:pso_q8_unembed_m1];
                        [enc setBuffer:x_bf16[0] offset:x_head_byte_off atIndex:0];
                        [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
                        [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
                        [enc setBuffer:logits_buf offset:0 atIndex:3];
                        [enc setBuffer:argmax_part_val offset:0 atIndex:4];
                        [enc setBuffer:argmax_part_idx offset:0 atIndex:5];
                        [enc setBytes:&up length:sizeof(up) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_q8_unembed_nax_m16];
                        [enc setBuffer:x_bf16[0] offset:x_head_byte_off atIndex:0];
                        [enc setBuffer:q8_weights_buf offset:0 atIndex:1];
                        [enc setBuffer:q8_scales_buf offset:0 atIndex:2];
                        [enc setBuffer:logits_buf offset:0 atIndex:3];
                        [enc setBuffer:argmax_part_val offset:0 atIndex:4];
                        [enc setBuffer:argmax_part_idx offset:0 atIndex:5];
                        [enc setBytes:&up length:sizeof(up) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, (hrows + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                } else {
                    const bool use_nax_head = (hrows >= 2u) && opts.use_nax_prefill;
                    num_tiles = use_nax_head
                        ? ((static_cast<uint32_t>(kVocabSize) + 127u) / 128u)
                        : ((static_cast<uint32_t>(kVocabSize) + 15u) / 16u);

                    UnembedArgmaxParams up{};
                    up.rows = hrows;
                    up.vocab = kVocabSize;
                    up.hidden = kHiddenSize;
                    up.softcap = kFinalLogitSoftcap;
                    up.write_logits = write_logits ? 1u : 0u;
                    up.weight_byte_offset = unembed_off;

                    if (hrows == 1u) {
                        [enc setComputePipelineState:pso_unembed_m1];
                        [enc setBuffer:x_bf16[0] offset:x_head_byte_off atIndex:0];
                        [enc setBuffer:weights_buf offset:0 atIndex:1];
                        [enc setBuffer:logits_buf offset:0 atIndex:2];
                        [enc setBuffer:argmax_part_val offset:0 atIndex:3];
                        [enc setBuffer:argmax_part_idx offset:0 atIndex:4];
                        [enc setBytes:&up length:sizeof(up) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else if (use_nax_head) {
                        [enc setComputePipelineState:pso_unembed_nax_m16];
                        [enc setBuffer:x_bf16[0] offset:x_head_byte_off atIndex:0];
                        [enc setBuffer:weights_buf offset:0 atIndex:1];
                        [enc setBuffer:logits_buf offset:0 atIndex:2];
                        [enc setBuffer:argmax_part_val offset:0 atIndex:3];
                        [enc setBuffer:argmax_part_idx offset:0 atIndex:4];
                        [enc setBytes:&up length:sizeof(up) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, (hrows + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    } else {
                        [enc setComputePipelineState:pso_unembed_m8];
                        [enc setBuffer:x_bf16[0] offset:x_head_byte_off atIndex:0];
                        [enc setBuffer:weights_buf offset:0 atIndex:1];
                        [enc setBuffer:logits_buf offset:0 atIndex:2];
                        [enc setBuffer:argmax_part_val offset:0 atIndex:3];
                        [enc setBuffer:argmax_part_idx offset:0 atIndex:4];
                        [enc setBytes:&up length:sizeof(up) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(num_tiles, (hrows + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    }
                }

                [enc setComputePipelineState:pso_argmax_finalize];
                [enc setBuffer:argmax_part_val offset:0 atIndex:0];
                [enc setBuffer:argmax_part_idx offset:0 atIndex:1];
                [enc setBuffer:argmax_out_val offset:0 atIndex:2];
                [enc setBuffer:argmax_out_idx offset:0 atIndex:3];
                [enc setBytes:&num_tiles length:sizeof(num_tiles) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(hrows, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

                if (write_logits && sparse_window > 0.0f) {
                    [enc setComputePipelineState:pso_sparse_zero];
                    [enc setBuffer:sparse_cnt_buf offset:0 atIndex:0];
                    [enc setBytes:&hrows length:sizeof(hrows) atIndex:1];
                    [enc dispatchThreads:MTLSizeMake(hrows, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

                    SparseLogitsParams sp{};
                    sp.rows = hrows;
                    sp.vocab = kVocabSize;
                    sp.max_out_per_row = kMaxSparseLogitsPerRow;
                    sp.window = sparse_window;
                    [enc setComputePipelineState:pso_sparse_extract];
                    [enc setBuffer:logits_buf offset:0 atIndex:0];
                    [enc setBuffer:argmax_out_val offset:0 atIndex:1];
                    [enc setBuffer:sparse_ids_buf offset:0 atIndex:2];
                    [enc setBuffer:sparse_vals_buf offset:0 atIndex:3];
                    [enc setBuffer:sparse_cnt_buf offset:0 atIndex:4];
                    [enc setBytes:&sp length:sizeof(sp) atIndex:5];
                    [enc dispatchThreadgroups:MTLSizeMake(64, hrows, 1)
                        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
                }
            }

            [enc endEncoding];
            const auto t_enc1 = std::chrono::steady_clock::now();
            encode_ms = std::chrono::duration<double, std::milli>(t_enc1 - t_enc0).count();

            [cb commit];
            [cb waitUntilCompleted];
            const auto t_done = std::chrono::steady_clock::now();

            if (cb.status != MTLCommandBufferStatusCompleted) {
                err = "Metal command buffer failed: " +
                      std::string(cb.error && cb.error.localizedDescription
                                      ? cb.error.localizedDescription.UTF8String
                                      : "unknown error");
                return false;
            }
            const double metal_gpu_ms = (!prof && cb.GPUEndTime > cb_first.GPUStartTime && cb_first.GPUStartTime > 0.0)
                ? (cb.GPUEndTime - cb_first.GPUStartTime) * 1000.0
                : ((cb.GPUEndTime > cb.GPUStartTime)
                       ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0
                       : std::chrono::duration<double, std::milli>(t_done - t_enc1).count());
            if (prof) {
                prof->unembed_ms += metal_gpu_ms;
                gpu_ms = prof->sum_gpu_ms();
            } else {
                gpu_ms = metal_gpu_ms;
            }
            if (capture_taps) last_tap_valid_rows = urows;
            return true;
        }
    }
};

Engine::Engine() : impl_(std::make_unique<Impl>()) {}
Engine::~Engine() = default;

bool Engine::supports_metal4() noexcept {
    return MetalRuntime::device_supports_metal4();
}

bool Engine::init(const EngineOptions& opts, std::string& err) {
    @autoreleasepool {
        impl_->opts = opts;
        impl_->walk = build_inkling2_walk();
        impl_->max_rows = std::max(opts.max_prefill_chunk, std::max(opts.max_verify_rows, 32));

        std::string resolved_metallib = opts.metallib_path;
        if (opts.force_metal3 || !MetalRuntime::device_supports_metal4()) {
            const std::string suffix = "inkling2.metallib";
            if (resolved_metallib.size() >= suffix.size() &&
                resolved_metallib.compare(resolved_metallib.size() - suffix.size(), suffix.size(), suffix) == 0) {
                std::string candidate = resolved_metallib.substr(0, resolved_metallib.size() - suffix.size()) + "inkling2_m3.metallib";
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec)) {
                    resolved_metallib = std::move(candidate);
                }
            }
        }
        impl_->opts.metallib_path = resolved_metallib;

        const std::string st_path = opts.checkpoint_dir + "/model-00001-of-00001.safetensors";
        if (!impl_->sf.open(st_path, err)) return false;
        if (!impl_->rt.init(resolved_metallib, err)) return false;
        if (!impl_->load_all_pipelines(err)) return false;

        // Zero-copy mmap buffer for ALL 19.5 GB checkpoint weights!
        impl_->weights_buf = impl_->rt.wrap_nocopy(
            const_cast<uint8_t*>(impl_->sf.data()), impl_->sf.mapped_size(), "inkling2-weights-mmap", err);
        if (!impl_->weights_buf) return false;

        try {
            const SafetensorsFile& sf = impl_->sf;
            impl_->embed_off = require_bf16_aligned_offset(sf, "model.llm.embed.weight", kVocabSizePadded, kHiddenSize);
            impl_->unembed_off = require_bf16_aligned_offset(sf, "model.llm.unembed.weight", kVocabSizePadded, kHiddenSize);

            impl_->embed_norm_buf = impl_->upload_f32(load_f32_vector(sf, "model.llm.embed_norm.weight", kHiddenSize), "embed_norm", err);
            impl_->output_norm_buf = impl_->upload_f32(load_f32_vector(sf, "model.llm.norm.weight", kHiddenSize), "output_norm", err);
            impl_->output_query_buf = impl_->upload_f32(load_f32_vector(sf, "model.llm.attn_res.output_query", kHiddenSize), "output_query", err);
            if (!impl_->embed_norm_buf || !impl_->output_norm_buf || !impl_->output_query_buf) return false;

            // Stack cross-pass queries into [48][2304] (for core layer i: q, k, v, mlp)
            {
                const auto q = load_f32_vector(sf, "model.llm.middle_cycle_cross_pass_queries", 2 * kLoopCoreLayers * kHiddenSize);
                const auto kv = load_f32_vector(sf, "model.llm.middle_cycle_cross_pass_kv_queries", 2 * kLoopCoreLayers * kHiddenSize);
                std::vector<float> stacked(kLoopCoreLayers * 4 * kHiddenSize);
                for (int i = 0; i < kLoopCoreLayers; ++i) {
                    const size_t dst = static_cast<size_t>(i) * 4u * kHiddenSize;
                    std::memcpy(&stacked[dst + 0u * kHiddenSize], &q[static_cast<size_t>(2 * i) * kHiddenSize], kHiddenSize * 4u);
                    std::memcpy(&stacked[dst + 1u * kHiddenSize], &kv[static_cast<size_t>(2 * i) * kHiddenSize], kHiddenSize * 4u);
                    std::memcpy(&stacked[dst + 2u * kHiddenSize], &kv[static_cast<size_t>(2 * i + 1) * kHiddenSize], kHiddenSize * 4u);
                    std::memcpy(&stacked[dst + 3u * kHiddenSize], &q[static_cast<size_t>(2 * i + 1) * kHiddenSize], kHiddenSize * 4u);
                }
                impl_->msg_queries_buf = impl_->upload_f32(stacked, "msg_queries", err);
                if (!impl_->msg_queries_buf) return false;
            }

            // Per physical layer metadata & small FP32 tables
            for (int l = 0; l < kNumPhysicalLayers; ++l) {
                LayerMeta& lm = impl_->layers[l];
                lm.full = is_full_attention_layer(l);
                lm.looped = is_loop_core_layer(l);
                lm.mxfp8 = is_mxfp8_expert_layer(l);
                const std::string p = "model.llm.layers." + std::to_string(l) + ".";

                lm.wq_off = require_bf16_aligned_offset(sf, p + "attn.wq_du.weight", 3072, kHiddenSize);
                lm.wr_off = require_bf16_aligned_offset(sf, p + "attn.wr_du.weight", 384, kHiddenSize);
                lm.wgate_off = require_bf16_aligned_offset(sf, p + "attn.gate_attn.weight", 3072, kHiddenSize);
                lm.wsink_off = require_bf16_aligned_offset(sf, p + "attn.attn_sink_proj.weight", 24, kHiddenSize);
                lm.wk_off = require_bf16_aligned_offset(sf, p + "attn.wk_dv.weight", 1024, kHiddenSize);
                lm.wv_off = require_bf16_aligned_offset(sf, p + "attn.wv_dv.weight", 1024, kHiddenSize);
                lm.wo_off = require_bf16_aligned_offset(sf, p + "attn.wo_ud.weight", kHiddenSize, 3072);
                lm.router_w_off = require_bf16_aligned_offset(sf, p + "mlp.gate.weight", kNumExperts, kHiddenSize);

                if (lm.full) {
                    lm.k_conv_proj_off = require_bf16_aligned_offset(sf, p + "attn.k_sconv.weight_proj", 32, kHiddenSize);
                    lm.v_conv_proj_off = require_bf16_aligned_offset(sf, p + "attn.v_sconv.weight_proj", 32, kHiddenSize);
                    std::vector<float> qkv_norm(3 * kHiddenSize);
                    auto qn = load_f32_vector(sf, p + "q_input_norm.weight", kHiddenSize);
                    auto kn = load_f32_vector(sf, p + "k_input_norm.weight", kHiddenSize);
                    auto vn = load_f32_vector(sf, p + "v_input_norm.weight", kHiddenSize);
                    std::memcpy(&qkv_norm[0], qn.data(), kHiddenSize * 4u);
                    std::memcpy(&qkv_norm[kHiddenSize], kn.data(), kHiddenSize * 4u);
                    std::memcpy(&qkv_norm[2 * kHiddenSize], vn.data(), kHiddenSize * 4u);
                    lm.attn_norm_buf = impl_->upload_f32(qkv_norm, "qkv_norm", err);
                } else {
                    lm.attn_norm_buf = impl_->upload_f32(load_f32_vector(sf, p + "attn_norm.weight", kHiddenSize), "attn_norm", err);
                }
                lm.mlp_norm_buf = impl_->upload_f32(load_f32_vector(sf, p + "mlp_norm.weight", kHiddenSize), "mlp_norm", err);

                if (l > 0) {
                    const std::string aq_name = "model.llm.attn_res.attn_queries." + std::to_string(l - 1);
                    lm.attn_query_buf = impl_->upload_f32(
                        load_f32_vector(sf, aq_name, static_cast<size_t>(lm.full ? 3 : 1) * kHiddenSize), "attn_query", err);
                }
                lm.mlp_query_buf = impl_->upload_f32(
                    load_f32_vector(sf, "model.llm.attn_res.mlp_queries." + std::to_string(l), kHiddenSize), "mlp_query", err);

                lm.q_clip_buf = impl_->upload_f32(load_f32_vector(sf, p + "attn.q_l2_clip.scale", kNumHeads * kHeadDim), "q_clip", err);
                lm.r_clip_buf = impl_->upload_f32(load_f32_vector(sf, p + "attn.rel_l2_clip.scale", kNumHeads * kDRel), "r_clip", err);
                lm.rel_table_buf = impl_->upload_f32(load_f32_vector(sf, p + "attn.rel_logits_proj.proj", kDRel * kRelExtent), "rel_table", err);

                // Normalize K/V sconv4 static taps to [1024][4] with tap[c * 4 + lag] (lag = 0..3)
                auto load_kv_conv = [&](const std::string& suffix) -> std::vector<float> {
                    std::vector<float> out(1024 * kSConvK);
                    if (lm.full) {
                        auto raw = load_f32_vector(sf, p + "attn." + suffix + ".static_w", kSConvK * 1024);
                        for (int c = 0; c < 1024; ++c) {
                            for (int lag = 0; lag < kSConvK; ++lag) {
                                out[static_cast<size_t>(c * kSConvK + lag)] = raw[static_cast<size_t>(lag * 1024 + c)];
                            }
                        }
                    } else {
                        auto raw = load_f32_vector(sf, p + "attn." + suffix + ".weight", 1024 * kSConvK);
                        for (int c = 0; c < 1024; ++c) {
                            for (int lag = 0; lag < kSConvK; ++lag) {
                                out[static_cast<size_t>(c * kSConvK + lag)] = raw[static_cast<size_t>(c * kSConvK + (kSConvK - 1 - lag))];
                            }
                        }
                    }
                    return out;
                };
                lm.k_conv_buf = impl_->upload_f32(load_kv_conv("k_sconv"), "k_conv", err);
                lm.v_conv_buf = impl_->upload_f32(load_kv_conv("v_sconv"), "v_conv", err);

                auto load_post_conv = [&](const std::string& tname) -> std::vector<float> {
                    auto raw = load_f32_vector(sf, tname, kHiddenSize * kSConvK);
                    std::vector<float> out(kHiddenSize * kSConvK);
                    for (int c = 0; c < kHiddenSize; ++c) {
                        for (int lag = 0; lag < kSConvK; ++lag) {
                            out[static_cast<size_t>(c * kSConvK + lag)] = raw[static_cast<size_t>(c * kSConvK + (kSConvK - 1 - lag))];
                        }
                    }
                    return out;
                };
                lm.attn_sconv_buf = impl_->upload_f32(load_post_conv(p + "attn_sconv.weight"), "attn_sconv", err);
                lm.mlp_sconv_buf = impl_->upload_f32(load_post_conv(p + "mlp_sconv.weight"), "mlp_sconv", err);
                lm.gate_bias_buf = impl_->upload_f32(load_f32_vector(sf, p + "mlp.gate.bias", kNumExperts), "gate_bias", err);

                if (lm.looped) {
                    const char* sname[4] = {"attn", "k", "v", "mlp"};
                    for (int s = 0; s < 4; ++s) {
                        const std::string cp = p + "controllers." + sname[s] + ".";
                        lm.ctrl_down_off[s] = require_bf16_aligned_offset(sf, cp + "down_weight", kGateRank, 2 * kHiddenSize);
                        lm.ctrl_gain_off[s] = require_bf16_aligned_offset(sf, cp + "gain_weight", kHiddenSize, kGateRank);
                        lm.ctrl_forget_off[s] = require_bf16_aligned_offset(sf, cp + "forget_weight", kHiddenSize, kGateRank);
                    }
                }

                // Experts zero-copy offsets
                const std::string ep = p + "mlp.experts.";
                const TensorInfo& w13 = sf.require(ep + "w13_weight");
                const TensorInfo& s13 = sf.require(ep + "w13_weight_scale");
                const TensorInfo& w2 = sf.require(ep + "w2_weight");
                const TensorInfo& s2 = sf.require(ep + "w2_weight_scale");
                lm.w13_w_off = w13.file_offset;
                lm.w13_s_off = s13.file_offset;
                lm.w2_w_off = w2.file_offset;
                lm.w2_s_off = s2.file_offset;

                if (!lm.mxfp8) {
                    auto am13 = load_f32_vector(sf, ep + "w13_weight_amax", kNumExperts);
                    auto dn13 = load_f32_vector(sf, ep + "w13_weight_outer_scale_denominator", 1);
                    auto am2 = load_f32_vector(sf, ep + "w2_weight_amax", kNumExperts);
                    auto dn2 = load_f32_vector(sf, ep + "w2_weight_outer_scale_denominator", 1);
                    std::vector<float> os13(kNumExperts), os2(kNumExperts);
                    for (int e = 0; e < kNumExperts; ++e) {
                        os13[static_cast<size_t>(e)] = am13[static_cast<size_t>(e)] / dn13[0];
                        os2[static_cast<size_t>(e)] = am2[static_cast<size_t>(e)] / dn2[0];
                    }
                    lm.w13_oscale_buf = impl_->upload_f32(os13, "w13_oscale", err);
                    lm.w2_oscale_buf = impl_->upload_f32(os2, "w2_oscale", err);
                    if (!lm.w13_oscale_buf || !lm.w2_oscale_buf) return false;
                }
                if (!lm.attn_norm_buf || !lm.mlp_norm_buf || !lm.mlp_query_buf || !lm.q_clip_buf ||
                    !lm.r_clip_buf || !lm.rel_table_buf || !lm.k_conv_buf || !lm.v_conv_buf ||
                    !lm.attn_sconv_buf || !lm.mlp_sconv_buf || !lm.gate_bias_buf) {
                    return false;
                }
            }
        } catch (const std::exception& ex) {
            err = ex.what();
            return false;
        }

        // Allocate per-visit KV caches, sconv4 rings, and 32-node tree scratch
        impl_->kv_bytes_total = 0;
        const uint64_t kv_dim = static_cast<uint64_t>(kNumKvHeads * kHeadDim);
        for (const VirtualStep& st : impl_->walk.steps) {
            VisitState& vs = impl_->visits[st.slot];
            vs.is_ring = !is_full_attention_layer(st.layer);
            // Local sliding-window ring must hold [base_pos - (W-1), base_pos + chunk - 1] simultaneously
            // during prefill chunks of up to max_rows tokens so attn_prepare never clobbers live keys.
            vs.cap = vs.is_ring ? (kSlidingWindow + impl_->max_rows + 32) : opts.max_context;
            const uint64_t kv_bytes = static_cast<uint64_t>(vs.cap) * kv_dim * sizeof(uint16_t);
            const uint64_t kv_ring_bytes = static_cast<uint64_t>(kConvRing) * kv_dim * sizeof(float);
            const uint64_t h_ring_bytes = static_cast<uint64_t>(kConvRing) * kHiddenSize * sizeof(float);
            const uint64_t tree_kv_bytes = 32u * kv_dim * sizeof(uint16_t);
            const uint64_t tree_kvr_bytes = 32u * kv_dim * sizeof(float);
            const uint64_t tree_hr_bytes = 32u * kHiddenSize * sizeof(float);

            vs.k_cache = impl_->rt.alloc_shared(kv_bytes, "k_cache", err);
            vs.v_cache = impl_->rt.alloc_shared(kv_bytes, "v_cache", err);
            vs.k_ring = impl_->rt.alloc_shared(kv_ring_bytes, "k_ring", err);
            vs.v_ring = impl_->rt.alloc_shared(kv_ring_bytes, "v_ring", err);
            vs.a_ring = impl_->rt.alloc_shared(h_ring_bytes, "a_ring", err);
            vs.m_ring = impl_->rt.alloc_shared(h_ring_bytes, "m_ring", err);
            vs.tree_k = impl_->rt.alloc_shared(tree_kv_bytes, "tree_k", err);
            vs.tree_v = impl_->rt.alloc_shared(tree_kv_bytes, "tree_v", err);
            vs.tree_kr = impl_->rt.alloc_shared(tree_kvr_bytes, "tree_kr", err);
            vs.tree_vr = impl_->rt.alloc_shared(tree_kvr_bytes, "tree_vr", err);
            vs.tree_ar = impl_->rt.alloc_shared(tree_hr_bytes, "tree_ar", err);
            vs.tree_mr = impl_->rt.alloc_shared(tree_hr_bytes, "tree_mr", err);
            if (!vs.k_cache || !vs.v_cache || !vs.k_ring || !vs.v_ring || !vs.a_ring || !vs.m_ring ||
                !vs.tree_k || !vs.tree_v || !vs.tree_kr || !vs.tree_vr || !vs.tree_ar || !vs.tree_mr) {
                return false;
            }
            impl_->kv_bytes_total += 2u * kv_bytes + 2u * kv_ring_bytes + 2u * h_ring_bytes;
        }

        // Allocate shared workspace buffers
        const uint64_t R = static_cast<uint64_t>(impl_->max_rows);
        const uint64_t R_pad = R + 32u;
        const uint64_t R_pad64 = (R + 63u) & ~63ull;
        const uint64_t H = static_cast<uint64_t>(kHiddenSize);
        const uint64_t pairs = R * kTopK;
        const uint64_t max_tiles = static_cast<uint64_t>(kNumExperts) + (pairs + 31u) / 32u + 16u;

        auto alloc_ws = [&](__strong id<MTLBuffer>& dst, uint64_t bytes, const char* lbl) -> bool {
            dst = impl_->rt.alloc_shared(bytes, lbl, err);
            return dst != nil;
        };

        if (!alloc_ws(impl_->role_buf, 8u * R * H * 4u, "role_buf") ||
            !alloc_ws(impl_->mix_buf, 3u * R * H * 4u, "mix_buf") ||
            !alloc_ws(impl_->msg_buf, 48u * R * H * 4u, "msg_buf") ||
            !alloc_ws(impl_->ctrl_hid_buf, std::max<uint64_t>(4u * R, 4u * 6u * 32u) * kGateRank * 4u, "ctrl_hid") ||
            !alloc_ws(impl_->ctrl_blend_buf, 3u * R * H * 4u, "ctrl_blend") ||
            !alloc_ws(impl_->ctrl_pair_bf16, 3u * R_pad * (2u * H) * 2u, "ctrl_pair_bf16") ||
            !alloc_ws(impl_->router_logits_buf, R * kNumExperts * 4u, "router_logits") ||
            !alloc_ws(impl_->x_bf16[0], R_pad * H * 2u, "x_bf16_0") ||
            !alloc_ws(impl_->x_bf16[1], R_pad * H * 2u, "x_bf16_1") ||
            !alloc_ws(impl_->x_bf16[2], R_pad * H * 2u, "x_bf16_2") ||
            !alloc_ws(impl_->x_f32, R * H * 4u, "x_f32") ||
            !alloc_ws(impl_->yq_buf, R * 6552u * 4u, "yq_buf") ||
            !alloc_ws(impl_->yk_buf, R * 1056u * 4u, "yk_buf") ||
            !alloc_ws(impl_->yv_buf, R * 1056u * 4u, "yv_buf") ||
            !alloc_ws(impl_->q_buf, R_pad * kNumHeads * kHeadDim * 4u, "q_buf") ||
            !alloc_ws(impl_->q_half_buf, kNumHeads * R_pad64 * kHeadDim * 2u, "q_half_buf") ||
            !alloc_ws(impl_->r_buf, R * kNumHeads * kDRel * 4u, "r_buf") ||
            !alloc_ws(impl_->sink_buf, R * kNumHeads * 4u, "sink_buf") ||
            !alloc_ws(impl_->attn_part_ml, 32u * kNumHeads * 32u * 2u * 4u, "attn_part_ml") ||
            !alloc_ws(impl_->attn_part_acc, 32u * kNumHeads * 32u * kHeadDim * 4u, "attn_part_acc") ||
            !alloc_ws(impl_->attn_out_bf16, R_pad * 3072u * 2u, "attn_out_bf16") ||
            !alloc_ws(impl_->o_buf, R * H * 4u, "o_buf") ||
            !alloc_ws(impl_->resid_buf, R * H * 4u, "resid_buf") ||
            !alloc_ws(impl_->route_ids, pairs * 4u, "route_ids") ||
            !alloc_ws(impl_->route_w, pairs * 4u, "route_w") ||
            !alloc_ws(impl_->grp_expert, kNumExperts * 4u, "grp_expert") ||
            !alloc_ws(impl_->grp_start, kNumExperts * 4u, "grp_start") ||
            !alloc_ws(impl_->grp_end, kNumExperts * 4u, "grp_end") ||
            !alloc_ws(impl_->ent_tok, pairs * 4u, "ent_tok") ||
            !alloc_ws(impl_->ent_dst, pairs * 4u, "ent_dst") ||
            !alloc_ws(impl_->indirect_args, static_cast<uint64_t>(kNumVirtualLayers) * 64u, "indirect_args") ||
            !alloc_ws(impl_->moe_tiles, max_tiles * sizeof(MoeTileDesc), "moe_tiles") ||
            !alloc_ws(impl_->x_sorted_bf16, (pairs + 64u) * H * 2u, "x_sorted_bf16") ||
            !alloc_ws(impl_->expert_h, (pairs + 64u) * kIntermediateSize * 2u, "expert_h") ||
            !alloc_ws(impl_->expert_out, pairs * H * 4u, "expert_out") ||
            !alloc_ws(impl_->moe_sum_buf, R * H * 4u, "moe_sum_buf") ||
            !alloc_ws(impl_->dspark_tap_buf, 4u * R * H * 4u, "dspark_taps") ||
            !alloc_ws(impl_->debug_l0_buf, H * 4u, "debug_l0") ||
            !alloc_ws(impl_->tok_buf, R * 4u, "tok_buf") ||
            !alloc_ws(impl_->pos_buf, R * 4u, "pos_buf") ||
            !alloc_ws(impl_->parent_buf, R * 4u, "parent_buf") ||
            !alloc_ws(impl_->tree_mask_buf, 64u * 8u, "tree_mask_buf") ||
            !alloc_ws(impl_->accept_nodes_buf, 64u * 4u, "accept_nodes") ||
            !alloc_ws(impl_->logits_buf, 32u * kVocabSize * 4u, "logits_buf") ||
            !alloc_ws(impl_->argmax_part_val, 32u * ((kVocabSize + 15u) / 16u) * 4u, "argmax_part_val") ||
            !alloc_ws(impl_->argmax_part_idx, 32u * ((kVocabSize + 15u) / 16u) * 4u, "argmax_part_idx") ||
            !alloc_ws(impl_->argmax_out_val, 32u * 4u, "argmax_out_val") ||
            !alloc_ws(impl_->argmax_out_idx, 32u * 4u, "argmax_out_idx") ||
            !alloc_ws(impl_->sparse_ids_buf, 32u * Impl::kMaxSparseLogitsPerRow * 4u, "sparse_ids") ||
            !alloc_ws(impl_->sparse_vals_buf, 32u * Impl::kMaxSparseLogitsPerRow * 4u, "sparse_vals") ||
            !alloc_ws(impl_->sparse_cnt_buf, 32u * 4u, "sparse_cnt")) {
            return false;
        }

        if (!impl_->rt.commit_residency(err)) return false;
        if (opts.q8_dense) {
            if (!impl_->build_q8_weights(err)) return false;
        }
        reset_cache();
        return true;
    }
}

void Engine::reset_cache() {
    impl_->committed_pos = 0;
    impl_->last_tree_base_pos = 0;
    impl_->last_tree_nodes = 0;
    impl_->last_tap_valid_rows = 0;
    const size_t kv_ring_bytes = static_cast<size_t>(kConvRing) * kNumKvHeads * kHeadDim * sizeof(float);
    const size_t h_ring_bytes = static_cast<size_t>(kConvRing) * kHiddenSize * sizeof(float);
    for (int s = 0; s < kNumVirtualLayers; ++s) {
        VisitState& vs = impl_->visits[s];
        if (vs.k_ring) std::memset(vs.k_ring.contents, 0, kv_ring_bytes);
        if (vs.v_ring) std::memset(vs.v_ring.contents, 0, kv_ring_bytes);
        if (vs.a_ring) std::memset(vs.a_ring.contents, 0, h_ring_bytes);
        if (vs.m_ring) std::memset(vs.m_ring.contents, 0, h_ring_bytes);
    }
}

int32_t Engine::committed_pos() const noexcept { return impl_->committed_pos; }
int32_t Engine::max_context() const noexcept { return impl_->opts.max_context; }
std::string Engine::device_name() const { return impl_->rt.device_name(); }
uint32_t Engine::gpu_core_count() const { return impl_->rt.gpu_core_count(); }
uint64_t Engine::zero_copy_weight_bytes() const { return impl_->sf.file_size(); }
uint64_t Engine::kv_cache_bytes() const { return impl_->kv_bytes_total; }
uint64_t Engine::aux_weight_bytes() const { return impl_->aux_bytes_total; }
uint64_t Engine::q8_weight_bytes() const { return impl_->q8_bytes_total; }
double Engine::q8_quant_ms() const { return impl_->q8_quant_ms; }
bool Engine::is_q8_dense() const noexcept { return impl_->opts.q8_dense; }
void* Engine::metal_device() const { return (__bridge void*)impl_->rt.device(); }
void* Engine::metal_command_queue() const { return (__bridge void*)impl_->rt.queue(); }

LayerMoeWeightView Engine::layer_moe_weight_view(int phys_layer) const {
    LayerMoeWeightView v{};
    if (phys_layer < 0 || phys_layer >= kNumPhysicalLayers) return v;
    const LayerMeta& lm = impl_->layers[phys_layer];
    v.mxfp8 = lm.mxfp8;
    v.weights_mtl_buffer = (__bridge void*)impl_->weights_buf;
    v.gate_weight_off = lm.router_w_off;
    v.gate_bias_mtl_buffer = (__bridge void*)lm.gate_bias_buf;
    v.w13_weight_off = lm.w13_w_off;
    v.w13_scale_off = lm.w13_s_off;
    v.w2_weight_off = lm.w2_w_off;
    v.w2_scale_off = lm.w2_s_off;
    v.w13_outer_scale_mtl_buffer = (__bridge void*)lm.w13_oscale_buf;
    v.w2_outer_scale_mtl_buffer = (__bridge void*)lm.w2_oscale_buf;
    return v;
}

void Engine::set_external_moe_prefill_hook(ExternalMoePrefillHook hook) {
    impl_->external_moe_prefill_hook = std::move(hook);
}

DsparkTapBufferView Engine::dspark_tap_view() const {
    DsparkTapBufferView view;
    view.mtl_buffer = (__bridge void*)impl_->dspark_tap_buf;
    view.cpu_ptr = static_cast<float*>(impl_->dspark_tap_buf.contents);
    view.max_rows = static_cast<uint32_t>(impl_->max_rows);
    view.hidden_size = kHiddenSize;
    view.valid_rows = impl_->last_tap_valid_rows;
    const uint64_t plane_bytes = static_cast<uint64_t>(impl_->max_rows) * kHiddenSize * sizeof(float);
    for (size_t i = 0; i < 4; ++i) view.plane_byte_offsets[i] = i * plane_bytes;
    return view;
}

void Engine::rollback_to(int32_t pos) {
    if (pos >= 0 && pos <= impl_->committed_pos) {
        impl_->committed_pos = pos;
    }
}

bool Engine::decode_step(int32_t token_id, int32_t& next_token, std::vector<float>* out_logits,
                         StepTiming* timing, std::string& err) {
    if (impl_->committed_pos + 1 > impl_->opts.max_context) {
        err = "context length exceeded";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    const int32_t pos = impl_->committed_pos;
    const int32_t parent = -1;
    double enc_ms = 0.0, gpu_ms = 0.0;
    if (!impl_->forward_chunk(&token_id, &pos, &parent, nullptr, 1, pos, false, 0, 1,
                              out_logits != nullptr, true, enc_ms, gpu_ms, err)) {
        return false;
    }
    impl_->committed_pos = pos + 1;
    next_token = static_cast<const int32_t*>(impl_->argmax_out_idx.contents)[0];
    if (out_logits) {
        out_logits->resize(kVocabSize);
        std::memcpy(out_logits->data(), impl_->logits_buf.contents, static_cast<size_t>(kVocabSize) * sizeof(float));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (timing) {
        timing->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->encode_ms = enc_ms;
        timing->gpu_ms = gpu_ms;
        timing->rows = 1;
        timing->pos = pos;
    }
    return true;
}

bool Engine::prefill(const std::vector<int32_t>& tokens, int32_t& next_token,
                     std::vector<float>* last_logits, StepTiming* timing, std::string& err,
                     const ChunkTapCallback& chunk_tap_cb) {
    if (tokens.empty()) {
        err = "empty prompt";
        return false;
    }
    const int32_t n_total = static_cast<int32_t>(tokens.size());
    if (impl_->committed_pos + n_total > impl_->opts.max_context) {
        err = "prompt exceeds max_context (" + std::to_string(impl_->opts.max_context) + ")";
        return false;
    }
    const auto t0 = std::chrono::steady_clock::now();
    double sum_enc = 0.0, sum_gpu = 0.0;
    const int32_t chunk_cap = std::min(impl_->opts.max_prefill_chunk, impl_->max_rows);
    std::vector<int32_t> pos_v(static_cast<size_t>(chunk_cap));
    std::vector<int32_t> par_v(static_cast<size_t>(chunk_cap));

    int32_t offset = 0;
    while (offset < n_total) {
        const int32_t chunk = std::min(chunk_cap, n_total - offset);
        const bool is_last = (offset + chunk == n_total);
        const int32_t base_pos = impl_->committed_pos;
        for (int32_t i = 0; i < chunk; ++i) {
            pos_v[static_cast<size_t>(i)] = base_pos + i;
            par_v[static_cast<size_t>(i)] = i - 1;  // -1 for i==0, linear chain for i>0
        }
        double enc_ms = 0.0, gpu_ms = 0.0;
        if (!impl_->forward_chunk(tokens.data() + offset, pos_v.data(), par_v.data(), nullptr,
                                  chunk, base_pos, false,
                                  is_last ? (chunk - 1) : 0, is_last ? 1 : 0,
                                  is_last && (last_logits != nullptr),
                                  is_last || static_cast<bool>(chunk_tap_cb), enc_ms, gpu_ms, err)) {
            return false;
        }
        sum_enc += enc_ms;
        sum_gpu += gpu_ms;
        impl_->committed_pos = base_pos + chunk;
        if (chunk_tap_cb) {
            if (!chunk_tap_cb(base_pos, chunk, dspark_tap_view(), err)) return false;
        }
        offset += chunk;
    }

    next_token = static_cast<const int32_t*>(impl_->argmax_out_idx.contents)[0];
    if (last_logits) {
        last_logits->resize(kVocabSize);
        std::memcpy(last_logits->data(), impl_->logits_buf.contents, static_cast<size_t>(kVocabSize) * sizeof(float));
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (timing) {
        timing->total_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        timing->encode_ms = sum_enc;
        timing->gpu_ms = sum_gpu;
        timing->rows = n_total;
        timing->pos = impl_->committed_pos;
    }
    return true;
}

bool Engine::verify_batch(const VerifyBatchRequest& req, VerifyBatchResult& out, std::string& err) {
    if (!req.tokens || req.num_tokens < 1 || req.num_tokens > 32) {
        err = "verify_batch requires 1 <= num_tokens <= 32";
        return false;
    }
    const bool tree_mode = (req.tree_mask != nullptr);
    std::vector<int32_t> pos_v(static_cast<size_t>(req.num_tokens));
    std::vector<int32_t> par_v(static_cast<size_t>(req.num_tokens));
    for (int32_t i = 0; i < req.num_tokens; ++i) {
        pos_v[static_cast<size_t>(i)] = req.positions ? req.positions[i] : (req.base_pos + i);
        par_v[static_cast<size_t>(i)] = req.parent_row ? req.parent_row[i] : (i - 1);
        if (pos_v[static_cast<size_t>(i)] >= impl_->opts.max_context) {
            err = "verify_batch position exceeds max_context";
            return false;
        }
    }

    double enc_ms = 0.0, gpu_ms = 0.0;
    const float sp_win = req.want_logits ? req.sparse_logit_window : 0.0f;
    if (!impl_->forward_chunk(req.tokens, pos_v.data(), par_v.data(), req.tree_mask,
                              req.num_tokens, req.base_pos, tree_mode,
                              0, req.num_tokens, req.want_logits, req.capture_dspark_taps,
                              enc_ms, gpu_ms, err, nullptr, sp_win)) {
        return false;
    }

    if (tree_mode) {
        impl_->last_tree_base_pos = req.base_pos;
        impl_->last_tree_nodes = req.num_tokens;
    } else if (req.auto_commit_linear) {
        impl_->committed_pos = req.base_pos + req.num_tokens;
    }

    out.argmax_tokens.resize(static_cast<size_t>(req.num_tokens));
    out.argmax_logits.resize(static_cast<size_t>(req.num_tokens));
    std::memcpy(out.argmax_tokens.data(), impl_->argmax_out_idx.contents,
                static_cast<size_t>(req.num_tokens) * sizeof(int32_t));
    std::memcpy(out.argmax_logits.data(), impl_->argmax_out_val.contents,
                static_cast<size_t>(req.num_tokens) * sizeof(float));
    if (req.want_logits) {
        out.logits_ptr = static_cast<const float*>(impl_->logits_buf.contents);
        if (!req.zero_copy_logits) {
            out.logits.resize(static_cast<size_t>(req.num_tokens) * kVocabSize);
            std::memcpy(out.logits.data(), impl_->logits_buf.contents,
                        static_cast<size_t>(req.num_tokens) * kVocabSize * sizeof(float));
        } else {
            out.logits.clear();
        }
        if (sp_win > 0.0f) {
            out.sparse_logits.ids = static_cast<const int32_t*>(impl_->sparse_ids_buf.contents);
            out.sparse_logits.vals = static_cast<const float*>(impl_->sparse_vals_buf.contents);
            out.sparse_logits.counts = static_cast<const uint32_t*>(impl_->sparse_cnt_buf.contents);
            out.sparse_logits.max_per_row = Impl::kMaxSparseLogitsPerRow;
        } else {
            out.sparse_logits = SparseLogitsView{};
        }
    } else {
        out.logits.clear();
        out.logits_ptr = nullptr;
        out.sparse_logits = SparseLogitsView{};
    }
    if (req.capture_dspark_taps) {
        out.taps = dspark_tap_view();
    }
    out.gpu_ms = gpu_ms;
    out.cpu_encode_ms = enc_ms;
    return true;
}

bool Engine::commit_tree_accepted(const int32_t* accepted_node_indices, int32_t count, std::string& err) {
    if (count <= 0) return true;
    if (!accepted_node_indices || count > impl_->last_tree_nodes) {
        err = "invalid tree commit count";
        return false;
    }
    @autoreleasepool {
        std::memcpy(impl_->accept_nodes_buf.contents, accepted_node_indices,
                    static_cast<size_t>(count) * sizeof(int32_t));
        id<MTLCommandBuffer> cb = [impl_->rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:impl_->pso_tree_commit];
        for (int s = 0; s < kNumVirtualLayers; ++s) {
            VisitState& vs = impl_->visits[s];
            TreeCommitParams tp{};
            tp.count = static_cast<uint32_t>(count);
            tp.base_pos = static_cast<uint32_t>(impl_->last_tree_base_pos);
            tp.cap = static_cast<uint32_t>(vs.cap);
            tp.hidden = kHiddenSize;
            [enc setBuffer:impl_->accept_nodes_buf offset:0 atIndex:0];
            [enc setBuffer:vs.tree_k offset:0 atIndex:1];
            [enc setBuffer:vs.tree_v offset:0 atIndex:2];
            [enc setBuffer:vs.k_cache offset:0 atIndex:3];
            [enc setBuffer:vs.v_cache offset:0 atIndex:4];
            [enc setBuffer:vs.tree_kr offset:0 atIndex:5];
            [enc setBuffer:vs.tree_vr offset:0 atIndex:6];
            [enc setBuffer:vs.tree_ar offset:0 atIndex:7];
            [enc setBuffer:vs.tree_mr offset:0 atIndex:8];
            [enc setBuffer:vs.k_ring offset:0 atIndex:9];
            [enc setBuffer:vs.v_ring offset:0 atIndex:10];
            [enc setBuffer:vs.a_ring offset:0 atIndex:11];
            [enc setBuffer:vs.m_ring offset:0 atIndex:12];
            [enc setBytes:&tp length:sizeof(tp) atIndex:13];
            [enc dispatchThreadgroups:MTLSizeMake(static_cast<NSUInteger>(count), 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = "tree commit command buffer failed";
            return false;
        }
        impl_->committed_pos = impl_->last_tree_base_pos + count;
        return true;
    }
}

bool Engine::debug_layer0_hidden(std::vector<float>& out, std::string& err) const {
    if (!impl_->debug_l0_buf) {
        err = "debug_l0_buf not initialized";
        return false;
    }
    out.resize(kHiddenSize);
    std::memcpy(out.data(), impl_->debug_l0_buf.contents, static_cast<size_t>(kHiddenSize) * sizeof(float));
    return true;
}

bool Engine::profile_forward(const std::vector<int32_t>& tokens, int32_t base_pos,
                             bool compute_head, StageProfile& out_prof, std::string& err) {
    if (tokens.empty() || static_cast<int32_t>(tokens.size()) > impl_->max_rows) {
        err = "profile_forward invalid token count";
        return false;
    }
    const int32_t rows = static_cast<int32_t>(tokens.size());
    std::vector<int32_t> pos_v(static_cast<size_t>(rows)), par_v(static_cast<size_t>(rows));
    for (int32_t i = 0; i < rows; ++i) {
        pos_v[static_cast<size_t>(i)] = base_pos + i;
        par_v[static_cast<size_t>(i)] = i - 1;
    }
    out_prof = StageProfile{};
    double enc_ms = 0.0, gpu_ms = 0.0;
    const int32_t hrows = compute_head ? std::min<int32_t>(rows, 32) : 0;
    const int32_t hfirst = compute_head ? (rows > 32 ? (rows - 1) : 0) : 0;
    const int32_t hcnt = compute_head ? (rows > 32 ? 1 : hrows) : 0;
    return impl_->forward_chunk(tokens.data(), pos_v.data(), par_v.data(), nullptr,
                                rows, base_pos, false, hfirst, hcnt, false, true,
                                enc_ms, gpu_ms, err, &out_prof);
}

}  // namespace inkling2
