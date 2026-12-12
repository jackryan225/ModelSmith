#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include "dflash2_drafter.hpp"
#include "dflash2_abi.h"
#include "safetensors_mmap.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <filesystem>
#include <queue>
#include <unistd.h>

namespace inkling2 {
namespace {

struct BufSlice {
    id<MTLBuffer> buf = nil;
    size_t offset = 0;
    size_t nbytes = 0;
};

size_t align_up(size_t v, size_t a) { return (v + a - 1) & ~(a - 1); }

BufSlice wrap_tensor(id<MTLDevice> dev,
                     const SafetensorsMmap& mm,
                     const std::string& name,
                     std::string& err,
                     size_t override_bytes = 0) {
    const SafetensorEntry* ent = mm.find(name);
    if (!ent) {
        err = "missing tensor " + name + " in " + mm.path();
        return {};
    }
    const size_t nbytes = override_bytes ? std::min<size_t>(override_bytes, ent->nbytes)
                                         : static_cast<size_t>(ent->nbytes);
    const size_t page_sz = static_cast<size_t>(getpagesize());
    const size_t file_mapped = align_up(mm.file_size(), page_sz);
    const size_t page_off = static_cast<size_t>(ent->data_offset) & ~(page_sz - 1);
    const size_t sub_off = static_cast<size_t>(ent->data_offset) - page_off;
    const size_t map_len = align_up(sub_off + nbytes, page_sz);

    if (page_off + map_len <= file_mapped) {
        void* ptr = const_cast<uint8_t*>(mm.raw_base() + page_off);
        id<MTLBuffer> b = [dev newBufferWithBytesNoCopy:ptr
                                                 length:map_len
                                                options:MTLResourceStorageModeShared
                                            deallocator:nil];
        if (b != nil) return {b, sub_off, nbytes};
    }
    id<MTLBuffer> b = [dev newBufferWithBytes:(mm.raw_base() + ent->data_offset)
                                       length:nbytes
                                      options:MTLResourceStorageModeShared];
    if (!b) {
        err = "failed to allocate MTLBuffer for " + name;
        return {};
    }
    return {b, 0, nbytes};
}

id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes, size_t& tracker) {
    bytes = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b) tracker += bytes;
    return b;
}

id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes, size_t& tracker) {
    bytes = std::max<size_t>(bytes, 16);
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    if (b) tracker += bytes;
    return b;
}

id<MTLComputePipelineState> make_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name, std::string& err) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        err = std::string("missing Metal function: ") + name;
        return nil;
    }
    NSError* nserr = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&nserr];
    if (!pso) {
        err = std::string("pipeline error for ") + name + ": " +
              (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
        return nil;
    }
    return pso;
}

struct Q6Weight {
    id<MTLBuffer> q6 = nil;
    id<MTLBuffer> sc = nil;
    bool is_q4 = false;
};

struct Df2Layer {
    BufSlice input_ln;
    BufSlice post_ln;
    BufSlice q_norm;
    BufSlice k_norm;
    BufSlice attn_conv_base;
    BufSlice mlp_conv_base;
    BufSlice attn_conv_proj;
    BufSlice mlp_conv_proj;
    BufSlice q_proj;
    BufSlice k_proj;
    BufSlice v_proj;
    BufSlice o_proj;
    BufSlice gate_proj;
    BufSlice up_proj;
    BufSlice down_proj;

    Q6Weight attn_conv_q6;  // [576, 2304]
    Q6Weight mlp_conv_q6;   // [576, 2304]
    Q6Weight qkv_q6;        // fused [6144, 2304]
    Q6Weight o_q6;          // [2304, 4096]
    Q6Weight gate_q6;       // [6912, 2304]
    Q6Weight up_q6;         // [6912, 2304]
    Q6Weight down_q6;       // [2304, 6912]
};

}  // namespace

struct DFlash2Drafter::Impl {
    DFlash2Config cfg;
    SafetensorsMmap df2_mm;
    SafetensorsMmap tgt_mm;

    id<MTLDevice> dev = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> lib = nil;

    // Pipelines
    id<MTLComputePipelineState> p_pack_q6 = nil;
    id<MTLComputePipelineState> p_pack_q4 = nil;
    id<MTLComputePipelineState> p_pack_scr2b = nil;
    id<MTLComputePipelineState> p_q6_gemm = nil;
    id<MTLComputePipelineState> p_q6_gemm_sk = nil;
    id<MTLComputePipelineState> p_q4_gemm = nil;
    id<MTLComputePipelineState> p_q4_gemm_sk = nil;
    id<MTLComputePipelineState> p_splitk_reduce = nil;
    id<MTLComputePipelineState> p_q6_swiglu = nil;
    id<MTLComputePipelineState> p_q6_swiglu_q8 = nil;
    id<MTLComputePipelineState> p_q4_swiglu_q8 = nil;
    id<MTLComputePipelineState> p_swiglu_reduce = nil;
    id<MTLComputePipelineState> p_gather_taps = nil;
    id<MTLComputePipelineState> p_rms_norm = nil;
    id<MTLComputePipelineState> p_ctx_commit = nil;
    id<MTLComputePipelineState> p_block_inputs = nil;
    id<MTLComputePipelineState> p_conv_prep = nil;
    id<MTLComputePipelineState> p_conv_fin = nil;
    id<MTLComputePipelineState> p_qk_rope = nil;
    id<MTLComputePipelineState> p_attn_split = nil;
    id<MTLComputePipelineState> p_attn_reduce = nil;
    id<MTLComputePipelineState> p_head_scr2b = nil;
    id<MTLComputePipelineState> p_rescore_bf16 = nil;
    id<MTLComputePipelineState> p_head_exact = nil;
    id<MTLComputePipelineState> p_top16 = nil;
    id<MTLComputePipelineState> p_sel_proj = nil;
    id<MTLComputePipelineState> p_sel_lattice = nil;

    // Weights
    std::array<Df2Layer, DF2_LAYERS> layers;
    BufSlice fc_raw;
    BufSlice hidden_norm;
    BufSlice final_norm;
    BufSlice sel_hidden_proj;
    BufSlice sel_cb_pred;
    BufSlice sel_cb_succ;
    BufSlice tgt_embed;
    BufSlice tgt_embed_norm;
    BufSlice tgt_unembed;

    Q6Weight fc_q6;         // [2304, 9216]
    Q6Weight all_kv_q6;     // stacked [5 * 2048 = 10240, 2304] for 1-dispatch context commit!
    id<MTLBuffer> kn_all_buf = nil;   // BF16 [5, 128]
    id<MTLBuffer> head_q2 = nil;      // uint4 [n_tiles, 36, 32]
    id<MTLBuffer> head_sc = nil;      // half  [n_tiles, 36, 32]

    // Sliding-window KV ring [5 layers][8 kv heads][2048 slots][128] BF16
    id<MTLBuffer> ring_k = nil;
    id<MTLBuffer> ring_v = nil;
    int valid_lo = 0;

    // Commit scratch (chunks of up to 64 rows) + fused commit-into-draft staging buffer
    static constexpr int kCommitChunk = 64;
    id<MTLBuffer> staged_taps = nil;   // float [4][64][2304] (shared, for zero-CB-overhead fusion with draft_block!)
    int pending_start_pos = 0;
    int pending_rows = 0;
    id<MTLBuffer> row_idx_buf = nil;   // int32 [64]
    id<MTLBuffer> tap_q8 = nil;        // char  [64, 9216]
    id<MTLBuffer> tap_sc = nil;        // float [64, 144]
    id<MTLBuffer> ctx_fc = nil;        // float [64, 2304]
    id<MTLBuffer> ctx_norm_f = nil;    // float [64, 2304]
    id<MTLBuffer> ctx_q8 = nil;        // char  [64, 2304]
    id<MTLBuffer> ctx_sc = nil;        // float [64, 36]
    id<MTLBuffer> ctx_kv = nil;        // float [64, 10240]

    // Draft block-8 scratch
    id<MTLBuffer> h_buf = nil;         // float [8, 2304]
    id<MTLBuffer> n_buf = nil;         // float [8, 2304]
    id<MTLBuffer> n_q8 = nil;          // char  [8, 2304]
    id<MTLBuffer> n_sc = nil;          // float [8, 36]
    id<MTLBuffer> dyn_buf = nil;       // float [8, 576]
    id<MTLBuffer> a_q8 = nil;          // char  [8, 2304]
    id<MTLBuffer> a_sc = nil;          // float [8, 36]
    id<MTLBuffer> qkv_buf = nil;       // float [8, 6144]
    id<MTLBuffer> Q_buf = nil;         // float [32, 8, 128]
    id<MTLBuffer> Kb_buf = nil;        // float [8, 8, 128]
    id<MTLBuffer> Vb_buf = nil;        // float [8, 8, 128]
    id<MTLBuffer> part_o = nil;        // float [8, 32, 8, 128]
    id<MTLBuffer> part_ml = nil;       // float [8, 32, 8, 2]
    id<MTLBuffer> attn_q8 = nil;       // char  [8, 4096]
    id<MTLBuffer> attn_sc = nil;       // float [8, 64]
    id<MTLBuffer> u_buf = nil;         // float [8, 2304]
    id<MTLBuffer> mlp_q8 = nil;        // char  [8, 6912]
    id<MTLBuffer> mlp_sc = nil;        // float [8, 108]
    id<MTLBuffer> splitk_p0 = nil;     // float [4 * 64 * 10240] (also used for gate partials & commit split-k)
    id<MTLBuffer> splitk_p1 = nil;     // float [4 * 8 * 6912]   (up partials)

    // Head & Selector scratch
    uint32_t n_vocab = DF2_VOCAB_VALID;
    uint32_t n_tiles = (DF2_VOCAB_VALID + 31u) / 32u;
    uint32_t shortlist_k = 1280u;
    id<MTLBuffer> sl_ids = nil;        // uint32 [7, 1280]
    id<MTLBuffer> sl_vals = nil;       // float  [7, 1280]
    id<MTLBuffer> exact_logits = nil;  // float  [7, 200058] (allocated only if exact_head_bf16)
    id<MTLBuffer> cand_ids = nil;      // int32  [7, 16] (shared)
    id<MTLBuffer> cand_vals = nil;     // float  [7, 16] (shared)
    id<MTLBuffer> sel_buf = nil;       // float  [7, 256]
    id<MTLBuffer> edge_scores = nil;   // float  [7, 16, 16] (shared)

    size_t gpu_bytes = 0;
    double init_time_ms = 0.0;
    double last_commit_time_ms = 0.0;

    void encode_q_gemm(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> x_q8, id<MTLBuffer> x_sc,
                       const Q6Weight& w, id<MTLBuffer> out_f32,
                       uint32_t rows, uint32_t n_out, uint32_t k_in,
                       uint32_t out_stride, uint32_t splits) {
        // Use zero-reduce In-TG 4-SG Split-K whenever rows <= 8 and splits > 1 (both Q4 and Q6!)
        if (rows <= 8u && splits > 1u) {
            Df2GemmParams gp {rows, n_out, k_in, out_stride, 0u, 1u, 0u, 0u};
            [enc setComputePipelineState:(w.is_q4 ? p_q4_gemm_sk : p_q6_gemm_sk)];
            [enc setBuffer:x_q8 offset:0 atIndex:0];
            [enc setBuffer:x_sc offset:0 atIndex:1];
            [enc setBuffer:w.q6 offset:0 atIndex:2];
            [enc setBuffer:w.sc offset:0 atIndex:3];
            [enc setBuffer:out_f32 offset:0 atIndex:4];
            [enc setBytes:&gp length:sizeof(gp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((n_out + 31u) / 32u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            return;
        }
        Df2GemmParams gp {rows, n_out, k_in, out_stride, 0u, splits, 0u, 0u};
        [enc setComputePipelineState:(w.is_q4 ? p_q4_gemm : p_q6_gemm)];
        [enc setBuffer:x_q8 offset:0 atIndex:0];
        [enc setBuffer:x_sc offset:0 atIndex:1];
        [enc setBuffer:w.q6 offset:0 atIndex:2];
        [enc setBuffer:w.sc offset:0 atIndex:3];
        [enc setBuffer:out_f32 offset:0 atIndex:4];
        [enc setBuffer:splitk_p0 offset:0 atIndex:5];
        [enc setBytes:&gp length:sizeof(gp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((n_out + 127u) / 128u, splits, (rows + 15u) / 16u)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        if (splits > 1u) {
            [enc setComputePipelineState:p_splitk_reduce];
            [enc setBuffer:splitk_p0 offset:0 atIndex:0];
            [enc setBuffer:out_f32 offset:0 atIndex:1];
            [enc setBytes:&gp length:sizeof(gp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((rows * n_out + 255u) / 256u, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }
    }

    void encode_commit_chunk(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> tap_mtl,
                             uint32_t tap_stride_floats,
                             uint32_t use_indices,
                             int start_pos,
                             uint32_t uchunk) {
        // 1. Gather 4 tap planes -> Q8G64 [chunk, 9216]
        {
            Df2GatherTapsParams gp {uchunk, tap_stride_floats, use_indices, 0u};
            [enc setComputePipelineState:p_gather_taps];
            [enc setBuffer:tap_mtl offset:0 atIndex:0];
            [enc setBuffer:row_idx_buf offset:0 atIndex:1];
            [enc setBuffer:tap_q8 offset:0 atIndex:2];
            [enc setBuffer:tap_sc offset:0 atIndex:3];
            [enc setBytes:&gp length:sizeof(gp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(144, uchunk, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        // 2. fc: [chunk, 9216] -> [chunk, 2304]
        const uint32_t fc_splits = (uchunk <= 16u) ? 4u : 2u;
        encode_q_gemm(enc, tap_q8, tap_sc, fc_q6, ctx_fc,
                      uchunk, DF2_HIDDEN, DF2_FC_IN, DF2_HIDDEN, fc_splits);

        // 3. hidden_norm -> Q8G64 [chunk, 2304]
        {
            Df2RmsNormParams rp {uchunk, DF2_HIDDEN, 1e-6f, 1u};
            [enc setComputePipelineState:p_rms_norm];
            [enc setBuffer:ctx_fc offset:0 atIndex:0];
            [enc setBuffer:hidden_norm.buf offset:hidden_norm.offset atIndex:1];
            [enc setBuffer:ctx_norm_f offset:0 atIndex:2];
            [enc setBuffer:ctx_q8 offset:0 atIndex:3];
            [enc setBuffer:ctx_sc offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(uchunk, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 4. Stacked all-5-layer KV projection: [chunk, 2304] -> [chunk, 10240] in ONE dispatch!
        encode_q_gemm(enc, ctx_q8, ctx_sc, all_kv_q6, ctx_kv,
                      uchunk, DF2_ALL_KV_DIM, DF2_HIDDEN, DF2_ALL_KV_DIM, 1u);

        // 5. Per-head k_norm + NeoX RoPE (theta=10000) -> BF16 ringK/ringV
        {
            Df2CtxCommitParams cp {uchunk, uint32_t(start_pos), DF2_ALL_KV_DIM, 1e-6f, 10000.0f, 0u, 0u, 0u};
            [enc setComputePipelineState:p_ctx_commit];
            [enc setBuffer:ctx_kv offset:0 atIndex:0];
            [enc setBuffer:kn_all_buf offset:0 atIndex:1];
            [enc setBuffer:ring_k offset:0 atIndex:2];
            [enc setBuffer:ring_v offset:0 atIndex:3];
            [enc setBytes:&cp length:sizeof(cp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(uchunk, DF2_LAYERS * DF2_KV_HEADS, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        }
    }

    bool flush_pending_commits(std::string& err) {
        if (pending_rows <= 0) return true;
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            const uint32_t staged_stride = uint32_t(kCommitChunk) * DF2_HIDDEN;
            encode_commit_chunk(enc, staged_taps, staged_stride, 0u, pending_start_pos, uint32_t(pending_rows));
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            pending_rows = 0;
            if (cb.status != MTLCommandBufferStatusCompleted) {
                err = "DFlash2 pending context commit command buffer failed";
                return false;
            }
        }
        return true;
    }
};

DFlash2Drafter::DFlash2Drafter() : impl_(std::make_unique<Impl>()) {}
DFlash2Drafter::~DFlash2Drafter() = default;

bool DFlash2Drafter::init(const DFlash2Config& cfg, std::string& err) {
    const auto t0 = std::chrono::steady_clock::now();
    auto& d = *impl_;
    d.cfg = cfg;
    d.shortlist_k = (cfg.shortlist_k <= 320) ? 320u : ((cfg.shortlist_k <= 640) ? 640u : 1280u);

    const std::string df2_st = cfg.dflash2_dir + "/model.safetensors";
    if (!d.df2_mm.open(df2_st, err)) return false;
    if (!d.tgt_mm.open(cfg.target_safetensors_path, err)) return false;

    @autoreleasepool {
        d.dev = cfg.mtl_device ? (__bridge id<MTLDevice>)cfg.mtl_device : MTLCreateSystemDefaultDevice();
        if (!d.dev) { err = "failed to acquire Metal device"; return false; }
        d.queue = cfg.mtl_command_queue ? (__bridge id<MTLCommandQueue>)cfg.mtl_command_queue : [d.dev newCommandQueue];
        if (!d.queue) { err = "failed to acquire Metal command queue"; return false; }

        std::string resolved_metallib = cfg.metallib_path;
        bool dev_supports_metal4 = false;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            dev_supports_metal4 = [d.dev supportsFamily:MTLGPUFamilyMetal4];
        }
#endif
        if (cfg.force_metal3 || !dev_supports_metal4) {
            const std::string suffix = "dflash2_kernels.metallib";
            if (resolved_metallib.size() >= suffix.size() &&
                resolved_metallib.compare(resolved_metallib.size() - suffix.size(), suffix.size(), suffix) == 0) {
                std::string candidate = resolved_metallib.substr(0, resolved_metallib.size() - suffix.size()) + "dflash2_kernels_m3.metallib";
                std::error_code ec;
                if (std::filesystem::exists(candidate, ec)) {
                    resolved_metallib = std::move(candidate);
                }
            }
        }

        NSError* nserr = nil;
        NSURL* lib_url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:resolved_metallib.c_str()]];
        d.lib = [d.dev newLibraryWithURL:lib_url error:&nserr];
        if (!d.lib) {
            err = "failed to load DFlash2 metallib " + resolved_metallib + ": " +
                  (nserr ? [[nserr localizedDescription] UTF8String] : "unknown");
            return false;
        }

        if (!(d.p_pack_q6 = make_pso(d.dev, d.lib, "df2_pack_q6g64", err))) return false;
        if (!(d.p_pack_q4 = make_pso(d.dev, d.lib, "df2_pack_q4g64", err))) return false;
        if (!(d.p_pack_scr2b = make_pso(d.dev, d.lib, "df2_pack_screen2b", err))) return false;
        if (!(d.p_q6_gemm = make_pso(d.dev, d.lib, "df2_q6_nax_gemm", err))) return false;
        if (!(d.p_q6_gemm_sk = make_pso(d.dev, d.lib, "df2_q6_nax_gemm_sk_m8", err))) return false;
        if (!(d.p_q4_gemm = make_pso(d.dev, d.lib, "df2_q4_nax_gemm", err))) return false;
        if (!(d.p_q4_gemm_sk = make_pso(d.dev, d.lib, "df2_q4_nax_gemm_sk_m8", err))) return false;
        if (!(d.p_splitk_reduce = make_pso(d.dev, d.lib, "df2_splitk_reduce_f32", err))) return false;
        if (!(d.p_q6_swiglu = make_pso(d.dev, d.lib, "df2_q6_nax_swiglu_m8", err))) return false;
        if (!(d.p_q6_swiglu_q8 = make_pso(d.dev, d.lib, "df2_q6_nax_swiglu_q8_m8", err))) return false;
        if (!(d.p_q4_swiglu_q8 = make_pso(d.dev, d.lib, "df2_q4_nax_swiglu_q8_m8", err))) return false;
        if (!(d.p_swiglu_reduce = make_pso(d.dev, d.lib, "df2_swiglu_reduce_q8", err))) return false;
        if (!(d.p_gather_taps = make_pso(d.dev, d.lib, "df2_gather_taps_q8", err))) return false;
        if (!(d.p_rms_norm = make_pso(d.dev, d.lib, "df2_rms_norm_f32_q8", err))) return false;
        if (!(d.p_ctx_commit = make_pso(d.dev, d.lib, "df2_ctx_commit_kv", err))) return false;
        if (!(d.p_block_inputs = make_pso(d.dev, d.lib, "df2_block_inputs", err))) return false;
        if (!(d.p_conv_prep = make_pso(d.dev, d.lib, "df2_conv_prep_q8", err))) return false;
        if (!(d.p_conv_fin = make_pso(d.dev, d.lib, "df2_conv_fin_res_norm_q8", err))) return false;
        if (!(d.p_qk_rope = make_pso(d.dev, d.lib, "df2_qk_rope_prep", err))) return false;
        if (!(d.p_attn_split = make_pso(d.dev, d.lib, "df2_attn_split", err))) return false;
        if (!(d.p_attn_reduce = make_pso(d.dev, d.lib, "df2_attn_reduce_q8", err))) return false;
        if (!(d.p_head_scr2b = make_pso(d.dev, d.lib, "df2_head_screen2b", err))) return false;
        if (!(d.p_rescore_bf16 = make_pso(d.dev, d.lib, "df2_rescore_bf16", err))) return false;
        if (!(d.p_head_exact = make_pso(d.dev, d.lib, "df2_head_exact_bf16", err))) return false;
        if (!(d.p_top16 = make_pso(d.dev, d.lib, "df2_top16_extract", err))) return false;
        if (!(d.p_sel_proj = make_pso(d.dev, d.lib, "df2_sel_hidden_proj", err))) return false;
        if (!(d.p_sel_lattice = make_pso(d.dev, d.lib, "df2_selector_lattice", err))) return false;

        // Wrap DFlash2 safetensors zero-copy
        if (!(d.fc_raw = wrap_tensor(d.dev, d.df2_mm, "fc.weight", err)).buf) return false;
        if (!(d.hidden_norm = wrap_tensor(d.dev, d.df2_mm, "hidden_norm.weight", err)).buf) return false;
        if (!(d.final_norm = wrap_tensor(d.dev, d.df2_mm, "norm.weight", err)).buf) return false;
        if (!(d.sel_hidden_proj = wrap_tensor(d.dev, d.df2_mm, "candidate_selector.hidden_projection.weight", err)).buf) return false;
        if (!(d.sel_cb_pred = wrap_tensor(d.dev, d.df2_mm, "candidate_selector.predecessor_codebook", err)).buf) return false;
        if (!(d.sel_cb_succ = wrap_tensor(d.dev, d.df2_mm, "candidate_selector.successor_codebook", err)).buf) return false;

        std::vector<uint16_t> kn_stacked(DF2_LAYERS * DF2_HEAD_DIM);
        for (uint32_t l = 0; l < DF2_LAYERS; ++l) {
            auto& L = d.layers[l];
            const std::string p = "layers." + std::to_string(l) + ".";
            if (!(L.input_ln = wrap_tensor(d.dev, d.df2_mm, p + "input_layernorm.weight", err)).buf) return false;
            if (!(L.post_ln = wrap_tensor(d.dev, d.df2_mm, p + "post_attention_layernorm.weight", err)).buf) return false;
            if (!(L.q_norm = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.q_norm.weight", err)).buf) return false;
            if (!(L.k_norm = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.k_norm.weight", err)).buf) return false;
            if (!(L.attn_conv_base = wrap_tensor(d.dev, d.df2_mm, p + "attention_conv.base_kernel", err)).buf) return false;
            if (!(L.mlp_conv_base = wrap_tensor(d.dev, d.df2_mm, p + "mlp_conv.base_kernel", err)).buf) return false;
            if (!(L.attn_conv_proj = wrap_tensor(d.dev, d.df2_mm, p + "attention_conv.kernel_projection.weight", err)).buf) return false;
            if (!(L.mlp_conv_proj = wrap_tensor(d.dev, d.df2_mm, p + "mlp_conv.kernel_projection.weight", err)).buf) return false;
            if (!(L.q_proj = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.q_proj.weight", err)).buf) return false;
            if (!(L.k_proj = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.k_proj.weight", err)).buf) return false;
            if (!(L.v_proj = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.v_proj.weight", err)).buf) return false;
            if (!(L.o_proj = wrap_tensor(d.dev, d.df2_mm, p + "self_attn.o_proj.weight", err)).buf) return false;
            if (!(L.gate_proj = wrap_tensor(d.dev, d.df2_mm, p + "mlp.gate_proj.weight", err)).buf) return false;
            if (!(L.up_proj = wrap_tensor(d.dev, d.df2_mm, p + "mlp.up_proj.weight", err)).buf) return false;
            if (!(L.down_proj = wrap_tensor(d.dev, d.df2_mm, p + "mlp.down_proj.weight", err)).buf) return false;
            const uint8_t* kn_ptr = d.df2_mm.tensor_ptr(p + "self_attn.k_norm.weight");
            std::memcpy(&kn_stacked[l * DF2_HEAD_DIM], kn_ptr, DF2_HEAD_DIM * 2u);
        }
        d.kn_all_buf = [d.dev newBufferWithBytes:kn_stacked.data()
                                          length:kn_stacked.size() * 2u
                                         options:MTLResourceStorageModeShared];
        d.gpu_bytes += kn_stacked.size() * 2u;

        // Wrap target embed, embed_norm, unembed zero-copy (embed needs up to mask_token=200056!)
        const size_t emb_bytes = size_t(DF2_VOCAB_PADDED) * DF2_HIDDEN * 2u;
        const size_t unemb_bytes = size_t(DF2_VOCAB_VALID) * DF2_HIDDEN * 2u;
        if (!(d.tgt_embed = wrap_tensor(d.dev, d.tgt_mm, "model.llm.embed.weight", err, emb_bytes)).buf) return false;
        if (!(d.tgt_embed_norm = wrap_tensor(d.dev, d.tgt_mm, "model.llm.embed_norm.weight", err)).buf) return false;
        if (!(d.tgt_unembed = wrap_tensor(d.dev, d.tgt_mm, "model.llm.unembed.weight", err, unemb_bytes)).buf) return false;

        // Per-matrix Q4G64 vs Q6G64 selection based on quant_mode:
        //   0 = Q6G64 all
        //   1 = Hybrid MLP Q4G64 (Q4 gate/up/down, Q6 attn/fc/kv/conv)
        //   2 = Backbone Q4G64   (Q4 qkv/o/gate/up/down, Q6 fc/kv/conv)
        //   3 = Full Q4G64 all
        const bool q4_ctx  = (cfg.quant_mode >= 3);
        const bool q4_conv = (cfg.quant_mode >= 3);
        const bool q4_attn = (cfg.quant_mode >= 2);
        const bool q4_mlp  = (cfg.quant_mode >= 1);
        auto make_q = [&](uint32_t n_rows, uint32_t k_in, bool is_q4) -> Q6Weight {
            Q6Weight q;
            q.is_q4 = is_q4;
            const size_t nt = n_rows / 32u;
            const size_t ng = k_in / 64u;
            const size_t u4_per_tile = is_q4 ? 64u : 96u;
            q.q6 = alloc_private(d.dev, nt * ng * u4_per_tile * 16u, d.gpu_bytes);
            q.sc = alloc_private(d.dev, nt * ng * 32u * 2u, d.gpu_bytes);
            return q;
        };
        d.fc_q6 = make_q(DF2_HIDDEN, DF2_FC_IN, q4_ctx);
        d.all_kv_q6 = make_q(DF2_ALL_KV_DIM, DF2_HIDDEN, q4_ctx);
        for (uint32_t l = 0; l < DF2_LAYERS; ++l) {
            auto& L = d.layers[l];
            L.attn_conv_q6 = make_q(DF2_CONV_DIM, DF2_HIDDEN, q4_conv);
            L.mlp_conv_q6 = make_q(DF2_CONV_DIM, DF2_HIDDEN, q4_conv);
            L.qkv_q6 = make_q(DF2_QKV_DIM, DF2_HIDDEN, q4_attn);
            L.o_q6 = make_q(DF2_HIDDEN, DF2_Q_DIM, q4_attn);
            L.gate_q6 = make_q(DF2_INTERMEDIATE, DF2_HIDDEN, q4_mlp);
            L.up_q6 = make_q(DF2_INTERMEDIATE, DF2_HIDDEN, q4_mlp);
            L.down_q6 = make_q(DF2_HIDDEN, DF2_INTERMEDIATE, q4_mlp);
        }
        const size_t h_groups = DF2_HIDDEN / 64u;
        d.head_q2 = alloc_private(d.dev, size_t(d.n_tiles) * h_groups * 32u * 16u, d.gpu_bytes);
        d.head_sc = alloc_private(d.dev, size_t(d.n_tiles) * h_groups * 32u * 2u, d.gpu_bytes);

        // Allocate KV ring & workspaces
        const size_t ring_bytes = size_t(DF2_LAYERS) * DF2_KV_HEADS * DF2_RING_CAP * DF2_HEAD_DIM * 2u;
        d.ring_k = alloc_private(d.dev, ring_bytes, d.gpu_bytes);
        d.ring_v = alloc_private(d.dev, ring_bytes, d.gpu_bytes);

        d.staged_taps = alloc_shared(d.dev, size_t(DF2_TAPS) * Impl::kCommitChunk * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.pending_start_pos = 0;
        d.pending_rows = 0;
        d.row_idx_buf = alloc_shared(d.dev, Impl::kCommitChunk * 4u, d.gpu_bytes);
        d.tap_q8 = alloc_private(d.dev, size_t(Impl::kCommitChunk) * DF2_FC_IN, d.gpu_bytes);
        d.tap_sc = alloc_private(d.dev, size_t(Impl::kCommitChunk) * (DF2_FC_IN / 64u) * 4u, d.gpu_bytes);
        d.ctx_fc = alloc_private(d.dev, size_t(Impl::kCommitChunk) * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.ctx_norm_f = alloc_private(d.dev, size_t(Impl::kCommitChunk) * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.ctx_q8 = alloc_private(d.dev, size_t(Impl::kCommitChunk) * DF2_HIDDEN, d.gpu_bytes);
        d.ctx_sc = alloc_private(d.dev, size_t(Impl::kCommitChunk) * 36u * 4u, d.gpu_bytes);
        d.ctx_kv = alloc_private(d.dev, size_t(Impl::kCommitChunk) * DF2_ALL_KV_DIM * 4u, d.gpu_bytes);

        d.h_buf = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.n_buf = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.n_q8 = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_HIDDEN, d.gpu_bytes);
        d.n_sc = alloc_private(d.dev, DF2_BLOCK_SIZE * 36u * 4u, d.gpu_bytes);
        d.dyn_buf = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_CONV_DIM * 4u, d.gpu_bytes);
        d.a_q8 = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_HIDDEN, d.gpu_bytes);
        d.a_sc = alloc_private(d.dev, DF2_BLOCK_SIZE * 36u * 4u, d.gpu_bytes);
        d.qkv_buf = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_QKV_DIM * 4u, d.gpu_bytes);
        d.Q_buf = alloc_private(d.dev, DF2_Q_HEADS * DF2_BLOCK_SIZE * DF2_HEAD_DIM * 4u, d.gpu_bytes);
        d.Kb_buf = alloc_private(d.dev, DF2_KV_HEADS * DF2_BLOCK_SIZE * DF2_HEAD_DIM * 4u, d.gpu_bytes);
        d.Vb_buf = alloc_private(d.dev, DF2_KV_HEADS * DF2_BLOCK_SIZE * DF2_HEAD_DIM * 4u, d.gpu_bytes);
        d.part_o = alloc_private(d.dev, DF2_ATTN_SPLITS * DF2_Q_HEADS * DF2_BLOCK_SIZE * DF2_HEAD_DIM * 4u, d.gpu_bytes);
        d.part_ml = alloc_private(d.dev, DF2_ATTN_SPLITS * DF2_Q_HEADS * DF2_BLOCK_SIZE * 2u * 4u, d.gpu_bytes);
        d.attn_q8 = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_Q_DIM, d.gpu_bytes);
        d.attn_sc = alloc_private(d.dev, DF2_BLOCK_SIZE * 64u * 4u, d.gpu_bytes);
        d.u_buf = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_HIDDEN * 4u, d.gpu_bytes);
        d.mlp_q8 = alloc_private(d.dev, DF2_BLOCK_SIZE * DF2_INTERMEDIATE, d.gpu_bytes);
        d.mlp_sc = alloc_private(d.dev, DF2_BLOCK_SIZE * 108u * 4u, d.gpu_bytes);
        d.splitk_p0 = alloc_private(d.dev, 4u * size_t(Impl::kCommitChunk) * DF2_ALL_KV_DIM * 4u, d.gpu_bytes);
        d.splitk_p1 = alloc_private(d.dev, 4u * DF2_BLOCK_SIZE * DF2_INTERMEDIATE * 4u, d.gpu_bytes);

        d.sl_ids = alloc_private(d.dev, DF2_DRAFTS * size_t(d.shortlist_k) * 4u, d.gpu_bytes);
        d.sl_vals = alloc_private(d.dev, DF2_DRAFTS * size_t(d.shortlist_k) * 4u, d.gpu_bytes);
        if (cfg.exact_head_bf16) {
            d.exact_logits = alloc_private(d.dev, DF2_DRAFTS * size_t(d.n_vocab) * 4u, d.gpu_bytes);
        }
        d.cand_ids = alloc_shared(d.dev, DF2_DRAFTS * DF2_SEL_TOPK * 4u, d.gpu_bytes);
        d.cand_vals = alloc_shared(d.dev, DF2_DRAFTS * DF2_SEL_TOPK * 4u, d.gpu_bytes);
        d.sel_buf = alloc_private(d.dev, DF2_DRAFTS * DF2_SEL_RANK * 4u, d.gpu_bytes);
        d.edge_scores = alloc_shared(d.dev, DF2_DRAFTS * DF2_SEL_TOPK * DF2_SEL_TOPK * 4u, d.gpu_bytes);

        // Pack all Q4G64/Q6G64 weights + 2-bit LM head screen in ONE GPU command buffer!
        id<MTLCommandBuffer> cb = [d.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        auto pack_q = [&](const BufSlice& src, id<MTLBuffer> qbuf, size_t q_off,
                          id<MTLBuffer> sc, size_t sc_off, uint32_t n_rows, uint32_t k_in, bool is_q4) {
            Df2QuantPackParams pp {n_rows, k_in, 0u, 0u};
            [enc setComputePipelineState:(is_q4 ? d.p_pack_q4 : d.p_pack_q6)];
            [enc setBuffer:src.buf offset:src.offset atIndex:0];
            [enc setBuffer:qbuf offset:q_off atIndex:1];
            [enc setBuffer:sc offset:sc_off atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n_rows / 32u, k_in / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        };

        pack_q(d.fc_raw, d.fc_q6.q6, 0, d.fc_q6.sc, 0, DF2_HIDDEN, DF2_FC_IN, q4_ctx);

        const size_t attn_u4 = q4_attn ? 64u : 96u;
        const size_t ctx_u4  = q4_ctx ? 64u : 96u;
        const size_t q_q_b = (DF2_Q_DIM / 32u) * h_groups * attn_u4 * 16u;
        const size_t q_sc_b = (DF2_Q_DIM / 32u) * h_groups * 32u * 2u;
        const size_t kv_q_b = (DF2_KV_DIM / 32u) * h_groups * attn_u4 * 16u;
        const size_t kv_ctx_q_b = (DF2_KV_DIM / 32u) * h_groups * ctx_u4 * 16u;
        const size_t kv_sc_b = (DF2_KV_DIM / 32u) * h_groups * 32u * 2u;

        for (uint32_t l = 0; l < DF2_LAYERS; ++l) {
            const auto& L = d.layers[l];
            pack_q(L.attn_conv_proj, L.attn_conv_q6.q6, 0, L.attn_conv_q6.sc, 0, DF2_CONV_DIM, DF2_HIDDEN, q4_conv);
            pack_q(L.mlp_conv_proj, L.mlp_conv_q6.q6, 0, L.mlp_conv_q6.sc, 0, DF2_CONV_DIM, DF2_HIDDEN, q4_conv);
            pack_q(L.q_proj, L.qkv_q6.q6, 0, L.qkv_q6.sc, 0, DF2_Q_DIM, DF2_HIDDEN, q4_attn);
            pack_q(L.k_proj, L.qkv_q6.q6, q_q_b, L.qkv_q6.sc, q_sc_b, DF2_KV_DIM, DF2_HIDDEN, q4_attn);
            pack_q(L.v_proj, L.qkv_q6.q6, q_q_b + kv_q_b, L.qkv_q6.sc, q_sc_b + kv_sc_b, DF2_KV_DIM, DF2_HIDDEN, q4_attn);
            pack_q(L.o_proj, L.o_q6.q6, 0, L.o_q6.sc, 0, DF2_HIDDEN, DF2_Q_DIM, q4_attn);
            pack_q(L.gate_proj, L.gate_q6.q6, 0, L.gate_q6.sc, 0, DF2_INTERMEDIATE, DF2_HIDDEN, q4_mlp);
            pack_q(L.up_proj, L.up_q6.q6, 0, L.up_q6.sc, 0, DF2_INTERMEDIATE, DF2_HIDDEN, q4_mlp);
            pack_q(L.down_proj, L.down_q6.q6, 0, L.down_q6.sc, 0, DF2_HIDDEN, DF2_INTERMEDIATE, q4_mlp);

            // Also pack stacked k_proj + v_proj into all_kv_q6 for 1-dispatch context commit!
            pack_q(L.k_proj, d.all_kv_q6.q6, size_t(l) * 2u * kv_ctx_q_b,
                   d.all_kv_q6.sc, size_t(l) * 2u * kv_sc_b, DF2_KV_DIM, DF2_HIDDEN, q4_ctx);
            pack_q(L.v_proj, d.all_kv_q6.q6, (size_t(l) * 2u + 1u) * kv_ctx_q_b,
                   d.all_kv_q6.sc, (size_t(l) * 2u + 1u) * kv_sc_b, DF2_KV_DIM, DF2_HIDDEN, q4_ctx);
        }

        // Pack 2-bit LM head screen over valid vocab 200058
        {
            Df2QuantPackParams pp {d.n_vocab, DF2_HIDDEN, d.n_tiles, 1u};
            [enc setComputePipelineState:d.p_pack_scr2b];
            [enc setBuffer:d.tgt_unembed.buf offset:d.tgt_unembed.offset atIndex:0];
            [enc setBuffer:d.head_q2 offset:0 atIndex:1];
            [enc setBuffer:d.head_sc offset:0 atIndex:2];
            [enc setBytes:&pp length:sizeof(pp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(d.n_tiles, h_groups, 1)
                threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = "DFlash2 GPU weight packing failed";
            return false;
        }
    }

    d.valid_lo = 0;
    // Warm up one draft_block pass during init so Metal wires mmap buffers (embed/unembed/codebooks)
    // and pipeline states before the first timed decode round (eliminates ~70 ms round-1 spike).
    {
        DFlash2DraftResult warm{};
        std::string werr;
        (void)draft_block(0, 0, warm, werr, 1.0f);
        reset();
    }
    d.init_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

void DFlash2Drafter::reset() {
    impl_->valid_lo = 0;
    impl_->pending_rows = 0;
    impl_->pending_start_pos = 0;
}

bool DFlash2Drafter::commit_target_features_gpu(const DsparkTapBufferView& taps,
                                                int start_pos,
                                                int num_rows,
                                                const int* row_indices,
                                                std::string& err) {
    if (num_rows <= 0) return true;
    auto& d = *impl_;
    const auto t0 = std::chrono::steady_clock::now();

    // Fast path for decode/verify commits (num_rows <= kCommitChunk): stage the tiny tap rows
    // into shared memory (~150 KB, <5 us CPU copy) so they fuse directly into the next
    // draft_block() Metal command buffer & compute encoder (zero separate CB/sync!).
    if (num_rows <= Impl::kCommitChunk && taps.cpu_ptr != nullptr) {
        const bool can_append = (d.pending_rows > 0) &&
                                (start_pos == d.pending_start_pos + d.pending_rows) &&
                                (d.pending_rows + num_rows <= Impl::kCommitChunk);
        if (d.pending_rows > 0 && !can_append) {
            if (!d.flush_pending_commits(err)) return false;
        }
        if (d.pending_rows == 0) {
            d.pending_start_pos = start_pos;
        }
        const uint32_t src_plane_floats = taps.max_rows * taps.hidden_size;
        const uint32_t dst_plane_floats = uint32_t(Impl::kCommitChunk) * DF2_HIDDEN;
        float* dst_base = static_cast<float*>(d.staged_taps.contents);
        const float* src_base = taps.cpu_ptr;
        const size_t row_bytes = size_t(DF2_HIDDEN) * sizeof(float);
        for (uint32_t p = 0u; p < DF2_TAPS; ++p) {
            const float* src_p = src_base + size_t(p) * src_plane_floats;
            float* dst_p = dst_base + size_t(p) * dst_plane_floats + size_t(d.pending_rows) * DF2_HIDDEN;
            if (!row_indices) {
                std::memcpy(dst_p, src_p, size_t(num_rows) * row_bytes);
            } else {
                for (int i = 0; i < num_rows; ++i) {
                    std::memcpy(dst_p + size_t(i) * DF2_HIDDEN,
                                src_p + size_t(row_indices[i]) * DF2_HIDDEN,
                                row_bytes);
                }
            }
        }
        d.pending_rows += num_rows;
        d.last_commit_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return true;
    }

    // Large prefill chunks (num_rows > 64) or device-only tap buffers: flush pending then commit immediately.
    if (!d.flush_pending_commits(err)) return false;

    id<MTLBuffer> tap_mtl = (__bridge id<MTLBuffer>)taps.mtl_buffer;
    if (!tap_mtl) { err = "DFlash2 commit: null tap MTLBuffer"; return false; }

    const uint32_t tap_stride_floats = taps.max_rows * taps.hidden_size;

    @autoreleasepool {
        int offset = 0;
        while (offset < num_rows) {
            const int chunk = std::min(Impl::kCommitChunk, num_rows - offset);
            const uint32_t uchunk = static_cast<uint32_t>(chunk);
            int32_t* idx_ptr = static_cast<int32_t*>(d.row_idx_buf.contents);
            if (row_indices) {
                std::memcpy(idx_ptr, row_indices + offset, size_t(chunk) * sizeof(int32_t));
            } else {
                for (int i = 0; i < chunk; ++i) idx_ptr[i] = offset + i;
            }

            id<MTLCommandBuffer> cb = [d.queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            d.encode_commit_chunk(enc, tap_mtl, tap_stride_floats, 1u, start_pos + offset, uchunk);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                err = "DFlash2 context commit command buffer failed";
                return false;
            }
            offset += chunk;
        }
    }
    d.last_commit_time_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

bool DFlash2Drafter::draft_block(int anchor_token,
                                 int anchor_pos,
                                 DFlash2DraftResult& out,
                                 std::string& err,
                                 float sel_temp) {
    auto& d = *impl_;
    const auto t0 = std::chrono::steady_clock::now();

    @autoreleasepool {
        id<MTLCommandBuffer> cb = [d.queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        // 0. Fused commit of pending target features inside the SAME command buffer & encoder!
        if (d.pending_rows > 0) {
            const uint32_t staged_stride = uint32_t(Impl::kCommitChunk) * DF2_HIDDEN;
            d.encode_commit_chunk(enc, d.staged_taps, staged_stride, 0u, d.pending_start_pos, uint32_t(d.pending_rows));
            d.pending_rows = 0;
        }

        // 1. Block inputs: [anchor, mask x 7] -> h_buf [8, 2304]
        {
            Df2BlockInputParams bp {
                uint32_t(anchor_token), DF2_MASK_TOKEN,
                d.cfg.use_embed_norm ? 1u : 0u, 1e-6f
            };
            [enc setComputePipelineState:d.p_block_inputs];
            [enc setBuffer:d.tgt_embed.buf offset:d.tgt_embed.offset atIndex:0];
            [enc setBuffer:d.tgt_embed_norm.buf offset:d.tgt_embed_norm.offset atIndex:1];
            [enc setBuffer:d.h_buf offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 2. Initial input_layernorm for layer 0 -> n_buf, n_q8, n_sc
        {
            Df2RmsNormParams rp {DF2_BLOCK_SIZE, DF2_HIDDEN, 1e-6f, 1u};
            [enc setComputePipelineState:d.p_rms_norm];
            [enc setBuffer:d.h_buf offset:0 atIndex:0];
            [enc setBuffer:d.layers[0].input_ln.buf offset:d.layers[0].input_ln.offset atIndex:1];
            [enc setBuffer:d.n_buf offset:0 atIndex:2];
            [enc setBuffer:d.n_q8 offset:0 atIndex:3];
            [enc setBuffer:d.n_sc offset:0 atIndex:4];
            [enc setBytes:&rp length:sizeof(rp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        const uint32_t lo = (anchor_pos > int(DF2_RING_CAP - 1u))
            ? std::max<uint32_t>(uint32_t(d.valid_lo), uint32_t(anchor_pos) - (DF2_RING_CAP - 1u))
            : uint32_t(d.valid_lo);
        const size_t layer_ring_stride = size_t(DF2_KV_HEADS) * DF2_RING_CAP * DF2_HEAD_DIM * 2u;
        const Df2ConvParams cp {DF2_BLOCK_SIZE, DF2_HIDDEN, DF2_CONV_GROUPS, 1e-6f};
        const Df2QkRopeParams qkp {uint32_t(anchor_pos), 1e-6f, 10000.0f, 0u};
        const Df2AttnParams ap {uint32_t(anchor_pos), lo, DF2_ATTN_SPLITS, 1.0f / std::sqrt(128.0f)};

        // 3. Five DFlash2 layers
        for (uint32_t l = 0; l < DF2_LAYERS; ++l) {
            const auto& L = d.layers[l];

            // 3a. Attention 2-tap dynamic conv proj + prep -> a_q8, a_sc
            d.encode_q_gemm(enc, d.n_q8, d.n_sc, L.attn_conv_q6, d.dyn_buf,
                            DF2_BLOCK_SIZE, DF2_CONV_DIM, DF2_HIDDEN, DF2_CONV_DIM, 2u);
            {
                [enc setComputePipelineState:d.p_conv_prep];
                [enc setBuffer:d.n_buf offset:0 atIndex:0];
                [enc setBuffer:d.dyn_buf offset:0 atIndex:1];
                [enc setBuffer:L.attn_conv_base.buf offset:L.attn_conv_base.offset atIndex:2];
                [enc setBuffer:d.a_q8 offset:0 atIndex:3];
                [enc setBuffer:d.a_sc offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3b. Fused QKV projection [8, 6144] (48 TGs -> splits=1 avoids reduce!)
            d.encode_q_gemm(enc, d.a_q8, d.a_sc, L.qkv_q6, d.qkv_buf,
                            DF2_BLOCK_SIZE, DF2_QKV_DIM, DF2_HIDDEN, DF2_QKV_DIM, 1u);

            // 3c. Per-head q_norm/k_norm + NeoX RoPE (theta=10000)
            {
                [enc setComputePipelineState:d.p_qk_rope];
                [enc setBuffer:d.qkv_buf offset:0 atIndex:0];
                [enc setBuffer:L.q_norm.buf offset:L.q_norm.offset atIndex:1];
                [enc setBuffer:L.k_norm.buf offset:L.k_norm.offset atIndex:2];
                [enc setBuffer:d.Q_buf offset:0 atIndex:3];
                [enc setBuffer:d.Kb_buf offset:0 atIndex:4];
                [enc setBuffer:d.Vb_buf offset:0 atIndex:5];
                [enc setBytes:&qkp length:sizeof(qkp) atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_Q_HEADS + DF2_KV_HEADS, DF2_BLOCK_SIZE, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 3d. Bidirectional sliding-window attention + reduce to Q8G64
            {
                [enc setComputePipelineState:d.p_attn_split];
                [enc setBuffer:d.Q_buf offset:0 atIndex:0];
                [enc setBuffer:d.ring_k offset:l * layer_ring_stride atIndex:1];
                [enc setBuffer:d.ring_v offset:l * layer_ring_stride atIndex:2];
                [enc setBuffer:d.Kb_buf offset:0 atIndex:3];
                [enc setBuffer:d.Vb_buf offset:0 atIndex:4];
                [enc setBuffer:d.part_o offset:0 atIndex:5];
                [enc setBuffer:d.part_ml offset:0 atIndex:6];
                [enc setBytes:&ap length:sizeof(ap) atIndex:7];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_ATTN_SPLITS, DF2_KV_HEADS, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:d.p_attn_reduce];
                [enc setBuffer:d.part_o offset:0 atIndex:0];
                [enc setBuffer:d.part_ml offset:0 atIndex:1];
                [enc setBuffer:d.attn_q8 offset:0 atIndex:2];
                [enc setBuffer:d.attn_sc offset:0 atIndex:3];
                [enc setBytes:&ap length:sizeof(ap) atIndex:4];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_Q_HEADS, DF2_BLOCK_SIZE, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            }

            // 3e. O projection [8, 2304] + conv finish + residual + post_attention_layernorm
            d.encode_q_gemm(enc, d.attn_q8, d.attn_sc, L.o_q6, d.u_buf,
                            DF2_BLOCK_SIZE, DF2_HIDDEN, DF2_Q_DIM, DF2_HIDDEN, 2u);
            {
                [enc setComputePipelineState:d.p_conv_fin];
                [enc setBuffer:d.h_buf offset:0 atIndex:0];
                [enc setBuffer:d.u_buf offset:0 atIndex:1];
                [enc setBuffer:d.dyn_buf offset:0 atIndex:2];
                [enc setBuffer:L.attn_conv_base.buf offset:L.attn_conv_base.offset atIndex:3];
                [enc setBuffer:L.post_ln.buf offset:L.post_ln.offset atIndex:4];
                [enc setBuffer:d.n_buf offset:0 atIndex:5];
                [enc setBuffer:d.n_q8 offset:0 atIndex:6];
                [enc setBuffer:d.n_sc offset:0 atIndex:7];
                [enc setBytes:&cp length:sizeof(cp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3f. MLP 2-tap dynamic conv proj + prep -> a_q8, a_sc
            d.encode_q_gemm(enc, d.n_q8, d.n_sc, L.mlp_conv_q6, d.dyn_buf,
                            DF2_BLOCK_SIZE, DF2_CONV_DIM, DF2_HIDDEN, DF2_CONV_DIM, 2u);
            {
                [enc setComputePipelineState:d.p_conv_prep];
                [enc setBuffer:d.n_buf offset:0 atIndex:0];
                [enc setBuffer:d.dyn_buf offset:0 atIndex:1];
                [enc setBuffer:L.mlp_conv_base.buf offset:L.mlp_conv_base.offset atIndex:2];
                [enc setBuffer:d.a_q8 offset:0 atIndex:3];
                [enc setBuffer:d.a_sc offset:0 atIndex:4];
                [enc setBytes:&cp length:sizeof(cp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }

            // 3g. Fused Gate+Up SwiGLU -> mlp_q8, mlp_sc (54 TGs -> ZERO DRAM intermediates for BOTH Q4 & Q6!)
            {
                Df2GemmParams gp {DF2_BLOCK_SIZE, DF2_INTERMEDIATE, DF2_HIDDEN, DF2_INTERMEDIATE, 0u, 1u, 0u, 0u};
                [enc setComputePipelineState:(L.gate_q6.is_q4 ? d.p_q4_swiglu_q8 : d.p_q6_swiglu_q8)];
                [enc setBuffer:d.a_q8 offset:0 atIndex:0];
                [enc setBuffer:d.a_sc offset:0 atIndex:1];
                [enc setBuffer:L.gate_q6.q6 offset:0 atIndex:2];
                [enc setBuffer:L.gate_q6.sc offset:0 atIndex:3];
                [enc setBuffer:L.up_q6.q6 offset:0 atIndex:4];
                [enc setBuffer:L.up_q6.sc offset:0 atIndex:5];
                [enc setBuffer:d.mlp_q8 offset:0 atIndex:6];
                [enc setBuffer:d.mlp_sc offset:0 atIndex:7];
                [enc setBytes:&gp length:sizeof(gp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_INTERMEDIATE / 128u, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }

            // 3h. Down projection [8, 2304] + conv finish + residual + next norm (or final norm!)
            d.encode_q_gemm(enc, d.mlp_q8, d.mlp_sc, L.down_q6, d.u_buf,
                            DF2_BLOCK_SIZE, DF2_HIDDEN, DF2_INTERMEDIATE, DF2_HIDDEN, 2u);
            {
                const BufSlice& next_nw = (l + 1u < DF2_LAYERS) ? d.layers[l + 1u].input_ln : d.final_norm;
                [enc setComputePipelineState:d.p_conv_fin];
                [enc setBuffer:d.h_buf offset:0 atIndex:0];
                [enc setBuffer:d.u_buf offset:0 atIndex:1];
                [enc setBuffer:d.dyn_buf offset:0 atIndex:2];
                [enc setBuffer:L.mlp_conv_base.buf offset:L.mlp_conv_base.offset atIndex:3];
                [enc setBuffer:next_nw.buf offset:next_nw.offset atIndex:4];
                [enc setBuffer:d.n_buf offset:0 atIndex:5];
                [enc setBuffer:d.n_q8 offset:0 atIndex:6];
                [enc setBuffer:d.n_sc offset:0 atIndex:7];
                [enc setBytes:&cp length:sizeof(cp) atIndex:8];
                [enc dispatchThreadgroups:MTLSizeMake(DF2_BLOCK_SIZE, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            }
        }

        // 4. Target LM Head Top-16 (over valid vocab 200058, UNSOFTCAPPED!)
        if (d.cfg.exact_head_bf16) {
            Df2RescoreParams rp {d.n_vocab, d.n_vocab, DF2_HIDDEN, 0u};
            [enc setComputePipelineState:d.p_head_exact];
            [enc setBuffer:d.n_buf offset:0 atIndex:0];
            [enc setBuffer:d.tgt_unembed.buf offset:d.tgt_unembed.offset atIndex:1];
            [enc setBuffer:d.exact_logits offset:0 atIndex:2];
            [enc setBytes:&rp length:sizeof(rp) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake((d.n_vocab + 7u) / 8u, DF2_DRAFTS, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:d.p_top16];
            [enc setBuffer:d.exact_logits offset:0 atIndex:0];
            [enc setBuffer:d.sl_ids offset:0 atIndex:1];
            [enc setBuffer:d.cand_ids offset:0 atIndex:2];
            [enc setBuffer:d.cand_vals offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_DRAFTS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        } else {
            const uint32_t screen_groups = (d.shortlist_k <= 320u) ? 80u : DF2_SCREEN_GROUPS;
            Df2HeadScreenParams sp {d.n_vocab, d.n_tiles, screen_groups, d.shortlist_k};
            [enc setComputePipelineState:d.p_head_scr2b];
            [enc setBuffer:d.n_q8 offset:0 atIndex:0];
            [enc setBuffer:d.n_sc offset:0 atIndex:1];
            [enc setBuffer:d.head_q2 offset:0 atIndex:2];
            [enc setBuffer:d.head_sc offset:0 atIndex:3];
            [enc setBuffer:d.sl_ids offset:0 atIndex:4];
            [enc setBytes:&sp length:sizeof(sp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(screen_groups, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            Df2RescoreParams rp {d.n_vocab, d.shortlist_k, DF2_HIDDEN, 1u};
            [enc setComputePipelineState:d.p_rescore_bf16];
            [enc setBuffer:d.n_buf offset:0 atIndex:0];
            [enc setBuffer:d.tgt_unembed.buf offset:d.tgt_unembed.offset atIndex:1];
            [enc setBuffer:d.sl_ids offset:0 atIndex:2];
            [enc setBuffer:d.sl_vals offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake((d.shortlist_k + 7u) / 8u, DF2_DRAFTS, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            [enc setComputePipelineState:d.p_top16];
            [enc setBuffer:d.sl_vals offset:0 atIndex:0];
            [enc setBuffer:d.sl_ids offset:0 atIndex:1];
            [enc setBuffer:d.cand_ids offset:0 atIndex:2];
            [enc setBuffer:d.cand_vals offset:0 atIndex:3];
            [enc setBytes:&rp length:sizeof(rp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_DRAFTS, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        // 5. Candidate Path Selector: hidden_projection + 7x16x16 bilinear lattice with post_softcap=30.0
        {
            [enc setComputePipelineState:d.p_sel_proj];
            [enc setBuffer:d.n_buf offset:0 atIndex:0];
            [enc setBuffer:d.sel_hidden_proj.buf offset:d.sel_hidden_proj.offset atIndex:1];
            [enc setBuffer:d.sel_buf offset:0 atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_SEL_RANK / 8u, DF2_DRAFTS, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

            Df2LatticeParams lp {uint32_t(anchor_token), 30.0f, 0u, 0u};
            [enc setComputePipelineState:d.p_sel_lattice];
            [enc setBuffer:d.cand_ids offset:0 atIndex:0];
            [enc setBuffer:d.cand_vals offset:0 atIndex:1];
            [enc setBuffer:d.sel_buf offset:0 atIndex:2];
            [enc setBuffer:d.sel_cb_pred.buf offset:d.sel_cb_pred.offset atIndex:3];
            [enc setBuffer:d.sel_cb_succ.buf offset:d.sel_cb_succ.offset atIndex:4];
            [enc setBuffer:d.edge_scores offset:0 atIndex:5];
            [enc setBytes:&lp length:sizeof(lp) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(DF2_DRAFTS, 8, 1)
                threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        }

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            err = "DFlash2 draft command buffer failed";
            return false;
        }
        out.gpu_ms = (cb.GPUEndTime > cb.GPUStartTime) ? (cb.GPUEndTime - cb.GPUStartTime) * 1000.0 : 0.0;
    }

    // Copy tiny cand_ids (448 B) & edge_scores (7168 B) and run greedy path walk
    std::memcpy(out.cand_ids, d.cand_ids.contents, sizeof(out.cand_ids));
    std::memcpy(out.edge_scores, d.edge_scores.contents, sizeof(out.edge_scores));

    const float inv_t = (sel_temp > 1e-4f) ? (1.0f / sel_temp) : 1.0f;
    int jp = 0;
    for (int pp = 0; pp < 7; ++pp) {
        const float* sc = out.edge_scores[pp][pp == 0 ? 0 : jp];
        int best_k = 0;
        float mx = sc[0];
        for (int k = 1; k < 16; ++k) {
            if (sc[k] > mx) { mx = sc[k]; best_k = k; }
        }
        double z = 0.0;
        for (int k = 0; k < 16; ++k) z += std::exp(double((sc[k] - mx) * inv_t));
        out.tokens[size_t(pp)] = out.cand_ids[pp][best_k];
        out.probs[size_t(pp)] = static_cast<float>(1.0 / std::max(z, 1e-12));
        jp = best_k;
    }

    out.wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return true;
}

DFlash2TreeResult DFlash2Drafter::build_tree_from_lattice(int anchor_token,
                                                          int anchor_pos,
                                                          const DFlash2DraftResult& draft,
                                                          int max_nodes,
                                                          float temp,
                                                          int max_branch) {
    max_nodes = std::clamp(max_nodes, 2, 32);
    max_branch = std::clamp(max_branch, 1, 16);
    const float inv_t = (temp > 1e-4f) ? (1.0f / temp) : 1.0f;

    // Precompute transition log-probabilities log_p[pp][j][k] = log softmax_k(S[pp][j][k] / temp)
    float log_p[7][16][16];
    for (int pp = 0; pp < 7; ++pp) {
        const int j_max = (pp == 0) ? 1 : 16;
        for (int j = 0; j < j_max; ++j) {
            const float* sc = draft.edge_scores[pp][j];
            float mx = sc[0];
            for (int k = 1; k < 16; ++k) mx = std::max(mx, sc[k]);
            double z = 0.0;
            for (int k = 0; k < 16; ++k) z += std::exp(double((sc[k] - mx) * inv_t));
            const float log_z = mx * inv_t + static_cast<float>(std::log(std::max(z, 1e-30)));
            for (int k = 0; k < 16; ++k) log_p[pp][j][k] = sc[k] * inv_t - log_z;
        }
    }

    struct Cand {
        float score;       // cumulative log-probability from root
        int parent_node;
        int depth;         // 1..7
        int cand_k;        // 0..15 index in draft.cand_ids[depth - 1]
        bool operator<(const Cand& o) const { return score < o.score; }
    };

    DFlash2TreeResult tr;
    tr.gpu_ms = draft.gpu_ms;
    tr.wall_ms = draft.wall_ms;
    tr.tokens.push_back(anchor_token);
    tr.positions.push_back(anchor_pos);
    tr.parent_row.push_back(-1);
    tr.tree_mask.push_back(1ull);
    tr.depth.push_back(0);
    tr.node_prob.push_back(1.0f);

    std::priority_queue<Cand> pq;
    // Push top-max_branch children of root (depth=1, pp=0, j=0)
    auto push_children = [&](int parent_idx, int parent_depth, int parent_k, float parent_logp) {
        if (parent_depth >= 7) return;
        const int pp = parent_depth;
        const int j = (pp == 0) ? 0 : parent_k;
        std::array<int, 16> ord;
        for (int k = 0; k < 16; ++k) ord[size_t(k)] = k;
        std::partial_sort(ord.begin(), ord.begin() + max_branch, ord.end(),
                          [&](int a, int b) { return log_p[pp][j][a] > log_p[pp][j][b]; });
        for (int bi = 0; bi < max_branch; ++bi) {
            const int k = ord[size_t(bi)];
            pq.push(Cand{parent_logp + log_p[pp][j][k], parent_idx, parent_depth + 1, k});
        }
    };

    push_children(0, 0, 0, 0.0f);

    while (static_cast<int>(tr.tokens.size()) < max_nodes && !pq.empty()) {
        const Cand c = pq.top();
        pq.pop();
        const int my_idx = static_cast<int>(tr.tokens.size());
        tr.tokens.push_back(draft.cand_ids[c.depth - 1][c.cand_k]);
        tr.positions.push_back(anchor_pos + c.depth);
        tr.parent_row.push_back(c.parent_node);
        tr.tree_mask.push_back(tr.tree_mask[size_t(c.parent_node)] | (1ull << my_idx));
        tr.depth.push_back(c.depth);
        tr.node_prob.push_back(std::exp(c.score));
        push_children(my_idx, c.depth, c.cand_k, c.score);
    }

    tr.num_nodes = static_cast<int>(tr.tokens.size());
    return tr;
}

size_t DFlash2Drafter::gpu_memory_bytes() const noexcept { return impl_->gpu_bytes; }
double DFlash2Drafter::init_ms() const noexcept { return impl_->init_time_ms; }
double DFlash2Drafter::last_commit_ms() const noexcept { return impl_->last_commit_time_ms; }

}  // namespace inkling2
