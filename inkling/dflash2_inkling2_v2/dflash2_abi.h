#pragma once

#ifdef __METAL_VERSION__
#include <metal_stdlib>
using namespace metal;
#else
#include <cstdint>
#endif

// Shared host/Metal ABI for Inkling-2-Mini DFlash2 drafter (incoai/Inkling-2-Mini-DFlash2)
// Architecture: 5 Qwen3-style sliding-window layers with 2-tap grouped dynamic convolutions,
// shared target embed/unembed, target taps [5, 23, 41, 48], and rank-256 candidate path selector
// with post-correction softcap (30.0).

#define DF2_HIDDEN 2304u
#define DF2_INTERMEDIATE 6912u
#define DF2_LAYERS 5u
#define DF2_Q_HEADS 32u
#define DF2_KV_HEADS 8u
#define DF2_HEAD_DIM 128u
#define DF2_Q_DIM 4096u
#define DF2_KV_DIM 1024u
#define DF2_QKV_DIM 6144u
#define DF2_ALL_KV_DIM (DF2_LAYERS * 2u * DF2_KV_DIM)  // 10240
#define DF2_TAPS 4u
#define DF2_FC_IN (DF2_TAPS * DF2_HIDDEN)              // 9216
#define DF2_BLOCK_SIZE 8u
#define DF2_DRAFTS 7u
#define DF2_MASK_TOKEN 200056u
#define DF2_CONV_GROUP_SIZE 16u
#define DF2_CONV_GROUPS (DF2_HIDDEN / DF2_CONV_GROUP_SIZE)  // 144
#define DF2_CONV_DIM (4u * DF2_CONV_GROUPS)                 // 576
#define DF2_SEL_RANK 256u
#define DF2_SEL_TOPK 16u
#define DF2_RING_CAP 2048u
#define DF2_VOCAB_VALID 200058u
#define DF2_VOCAB_PADDED 201024u
#define DF2_Q_GROUP 64u
#define DF2_ATTN_SPLITS 32u
#define DF2_SCREEN_GROUPS 160u  // 160 * 4 SGs * top-2 = 1280 shortlist candidates/row

struct Df2QuantPackParams {
    uint32_t n_rows;
    uint32_t k_in;
    uint32_t n_tiles;
    uint32_t unshrink;
};

struct Df2GatherTapsParams {
    uint32_t num_rows;
    uint32_t tap_stride_floats;  // max_rows * 2304 (stride between tap planes)
    uint32_t use_indices;        // 1 => gather row = row_indices[r]; 0 => row = r
    uint32_t pad;
};

struct Df2GemmParams {
    uint32_t rows;
    uint32_t n_out;
    uint32_t k_in;
    uint32_t out_stride;
    uint32_t out_offset;
    uint32_t splits;
    uint32_t pad0;
    uint32_t pad1;
};

struct Df2RmsNormParams {
    uint32_t rows;
    uint32_t hidden;
    float eps;
    uint32_t write_q8;
};

struct Df2CtxCommitParams {
    uint32_t rows;
    uint32_t start_pos;
    uint32_t kv_stride;  // DF2_ALL_KV_DIM = 10240
    float eps;
    float rope_theta;
    uint32_t pad0;
    uint32_t pad1;
    uint32_t pad2;
};

struct Df2BlockInputParams {
    uint32_t anchor;
    uint32_t mask_token;
    uint32_t use_embed_norm;
    float eps;
};

struct Df2ConvParams {
    uint32_t rows;    // 8
    uint32_t hidden;  // 2304
    uint32_t groups;  // 144
    float eps;
};

struct Df2QkRopeParams {
    uint32_t anchor_pos;
    float eps;
    float rope_theta;
    uint32_t pad;
};

struct Df2AttnParams {
    uint32_t anchor_pos;  // block row 0 position; context is [lo, anchor_pos)
    uint32_t lo;          // max(valid_lo, anchor_pos > 2047 ? anchor_pos - 2047 : 0)
    uint32_t splits;      // DF2_ATTN_SPLITS
    float scale;          // 1 / sqrt(128)
};

struct Df2HeadScreenParams {
    uint32_t n_vocab;       // 200058
    uint32_t n_tiles;       // ceil(n_vocab / 32)
    uint32_t total_groups;  // 160
    uint32_t shortlist_k;   // 1280
};

struct Df2RescoreParams {
    uint32_t n_vocab;
    uint32_t shortlist_k;
    uint32_t hidden;
    uint32_t pad;
};

struct Df2LatticeParams {
    uint32_t anchor;
    float softcap;
    uint32_t pad0;
    uint32_t pad1;
};
