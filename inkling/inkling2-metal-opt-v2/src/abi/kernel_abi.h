#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
#endif

// Shared host/Metal ABI structs for Inkling-2-Mini Metal 4 engine.

struct EmbedNormParams {
    uint32_t rows;
    uint32_t hidden;
    float eps;
    uint32_t pad;
    uint64_t embed_byte_offset;
};

struct AttnResMixNormParams {
    uint32_t rows;
    uint32_t hidden;
    uint32_t n_states;    // 1..6
    uint32_t n_queries;   // 1, 3, or 48
    float eps;
    uint32_t has_query;   // 0 for layer 0 attention (passthrough last state)
    uint32_t write_mix;   // 1 => write raw FP32 mix to out_mix (skip RMSNorm)
    uint32_t write_f32;   // 1 => also write normed FP32 to out_f32
    uint32_t state_stride_floats;  // stride between rows in each state (hidden)
    uint32_t out_q_stride_floats;  // stride between query outputs in out_mix (rows * hidden)
    uint32_t query_row_offset;     // starting query row index
    uint32_t pad;
};

struct CrossPassMsgParams {
    uint32_t rows;
    uint32_t hidden;
    uint32_t n_queries;   // 48 (12 core layers * 4 streams)
    float eps;
};

struct CtrlDownParams {
    uint32_t rows;
    uint32_t hidden;      // 2304
    uint32_t rank;        // 64
    uint32_t n_streams;   // 3 (q, k, v) or 1 (mlp)
    float eps;
    uint32_t full_layer;  // 1 => dest[s] distinct per stream; 0 => all 3 share dest[0]
    uint64_t down_off[4]; // byte offset into mmap weights buffer for BF16 [64, 4608]
};

struct CtrlUpBlendNormParams {
    uint32_t rows;
    uint32_t hidden;      // 2304
    uint32_t rank;        // 64
    uint32_t n_streams;   // 3 or 1
    float eps;
    uint32_t full_layer;
    uint32_t write_f32_s0; // 1 => write stream 0 normed FP32 (for MoE router)
    uint32_t pad;
    uint64_t gain_off[4];   // byte offset into mmap weights for BF16 [2304, 64]
    uint64_t forget_off[4]; // byte offset into mmap weights for BF16 [2304, 64]
};

struct Bf16LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_stride;   // row stride of output buffer (>= N)
    uint32_t out_col_off;  // column offset inside output row
    uint32_t pad;
    uint64_t weight_byte_offset;
};

// Multi-segment fused BF16 projection sharing ONE input x [M, K].
// Up to 6 segments (e.g., local !msgs: wq, wr, gate, sink, wk, wv).
struct Bf16MultiSegParams {
    uint32_t M;
    uint32_t K;
    uint32_t n_segs;
    uint32_t total_n_tiles;
    uint64_t weight_off[6];
    uint32_t seg_rows[6];
    uint32_t seg_tile_start[6];
    uint32_t seg_out_col_off[6];  // column offset in target output buffer (0..2)
    uint32_t seg_out_buf[6];      // 0 = yq, 1 = yk, 2 = yv
    uint32_t ld_out[3];           // row strides for yq, yk, yv
    uint32_t pad;
};

struct AttnPrepareParams {
    uint32_t rows;
    uint32_t full;         // 1 = global attention layer (dynamic sconv, inv_k=1/3, log-scaling)
    uint32_t tree_mode;    // 1 = write KV to tree_kv_scratch instead of main KV cache & do not overwrite rings
    uint32_t base_pos;     // committed_pos prior to this batch
    uint32_t cap;          // KV cache capacity (ring cap or max_context)
    uint32_t ldq;          // 6552
    uint32_t ldk;          // 1056
    uint32_t ldv;          // 1056
    float qk_clip;
    float rel_clip;
    float eps;
    float log_floor;
    float log_alpha;
    uint32_t pad;
};

struct AttnDecodeParams {
    uint32_t rows;
    uint32_t window;       // 0 = full attention, 1024 = sliding window
    uint32_t cap;          // KV cache capacity
    uint32_t splits;       // Split-KV partitions
    uint32_t tree_mode;    // 1 = attend committed [lo..base_pos-1] + tree_kv_scratch masked by tree_mask
    uint32_t base_pos;     // committed_pos prior to this batch
    uint32_t gate_ld;      // ldq (6552)
    uint32_t gate_off;     // 3456
    float scale;           // 1 / sqrt(128)
    uint32_t max_keys_hint;
    uint32_t pad0;
    uint32_t pad1;
};

struct PostAttnParams {
    uint32_t rows;
    uint32_t hidden;       // 2304
    uint32_t boundary;     // 1 if layer % 6 == 0
    uint32_t n_blocks;     // finished blocks BEFORE this layer (not counting hid)
    uint32_t has_msgs;     // 1 => write raw mix to mix_out (skip norm)
    uint32_t tree_mode;    // 1 => do not overwrite a_ring, store raw o in tree_a_scratch
    uint32_t base_pos;
    float eps;
};

struct RouterParams {
    uint32_t rows;
    uint32_t hidden;       // 2304
    uint32_t n_experts;    // 128
    uint32_t top_k;        // 8
    float route_scale;     // 8.0f
    uint32_t pad;
    uint64_t gate_weight_off;  // BF16 [128, 2304] in mmap weights
};

struct MoePlanParams {
    uint32_t rows;
    uint32_t top_k;        // 8
    uint32_t n_experts;    // 128
    uint32_t w13_grid_x;   // tiles along intermediate_size (1152)
    uint32_t w2_grid_x;    // tiles along hidden_size (2304)
    uint32_t tile_m;       // 0 => 1 group/expert (decode/verify); 64 => 64-row NAX tiles (prefill)
};

struct MoeTileDesc {
    uint32_t expert_id;
    uint32_t first_row;
    uint32_t row_count;
    uint32_t pad;
};

struct MoeExpertParams {
    uint32_t rows;
    uint32_t hidden;         // 2304
    uint32_t intermediate;   // 1152
    uint32_t top_k;          // 8
    float gate_softcap;      // 4.0f
    float up_softcap;        // 25.0f
    uint64_t weight_off;     // byte offset in mmap weights
    uint64_t scale_off;      // byte offset in mmap weights
};

struct MoeFinishParams {
    uint32_t rows;
    uint32_t hidden;         // 2304
    uint32_t top_k;          // 8
    uint32_t has_tap;        // 1 => also write out to tap_dst
    uint32_t tree_mode;      // 1 => do not overwrite m_ring, store raw moe_sum in tree_m_scratch
    uint32_t base_pos;
    uint64_t tap_byte_offset;
};

struct TreeCommitParams {
    uint32_t count;          // number of accepted tree nodes
    uint32_t base_pos;       // destination start pos
    uint32_t cap;            // KV cache capacity
    uint32_t hidden;         // 2304
};

struct UnembedArgmaxParams {
    uint32_t rows;
    uint32_t vocab;          // 200058
    uint32_t hidden;         // 2304
    float softcap;           // 30.0f
    uint32_t write_logits;   // 1 => store all FP32 logits; 0 => only compute argmax
    uint32_t pad;
    uint64_t weight_byte_offset;
};

struct MixSlotTable {
    uint32_t slots[8];
    uint32_t role_plane_floats;
    uint32_t norm_offsets[4];  // float offsets into norm_table for query 0..2
};

struct PostAttnSlots {
    uint32_t block_slots[6];
    uint32_t hid_slot;
    uint32_t role_plane_floats;
};

// Symmetric Q8G64 tiled weight quantization & linear/unembed ABI.
// Layout per matrix [N, K] (K % 64 == 0, n_tiles = ceil(N / 32), n_groups = K / 64):
//   q8: int8_t [n_tiles][n_groups][2 (k_half)][32 (row)][32 (k)]  (2048 B / tile-group)
//   sc: half   [n_tiles][n_groups][32 (row)]                     (  64 B / tile-group)
struct Q8PackParams {
    uint32_t N;
    uint32_t K;
    uint64_t src_byte_off;
    uint64_t dst_q8_byte_off;
    uint64_t dst_sc_byte_off;
};

struct Q8LinearParams {
    uint32_t M;
    uint32_t N;
    uint32_t K;
    uint32_t out_stride;
    uint32_t out_col_off;
    uint32_t pad;
    uint64_t q8_byte_off;
    uint64_t sc_byte_off;
};

struct Q8MultiSegParams {
    uint32_t M;
    uint32_t K;
    uint32_t n_segs;
    uint32_t total_n_tiles;
    uint64_t q8_off[6];
    uint64_t sc_off[6];
    uint32_t seg_rows[6];
    uint32_t seg_tile_start[6];
    uint32_t seg_out_col_off[6];
    uint32_t seg_out_buf[6];
    uint32_t ld_out[3];
    uint32_t pad;
};

struct Q8UnembedArgmaxParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t hidden;
    float softcap;
    uint32_t write_logits;
    uint32_t pad;
    uint64_t q8_byte_off;
    uint64_t sc_byte_off;
};

struct SparseLogitsParams {
    uint32_t rows;
    uint32_t vocab;
    uint32_t max_out_per_row;
    float window;  // keep logits >= argmax_val[row] - window
};
