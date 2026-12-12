#pragma clang fp reassociate(off)
#include "dflash2_abi.h"

#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

namespace {

constant constexpr int kFragM = 16;
constant constexpr int kFragN = 32;
constant constexpr int kFragK = 16;
constant constexpr int kElems = 16;

inline short2 nax_i8_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

inline float block_sum_256(float v, threadgroup float* red, ushort lane, ushort sg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = red[0] + red[1] + red[2] + red[3] + red[4] + red[5] + red[6] + red[7];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float block_sum_128(float v, threadgroup float* red, ushort lane, ushort sg) {
    v = simd_sum(v);
    if (lane == 0) red[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = red[0] + red[1] + red[2] + red[3];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

inline float siluf(float x) { return x / (1.0f + exp(-x)); }

inline uint screen_token_of(uint row, uint n_tiles) {
    return (row & 31u) * n_tiles + (row >> 5);
}

inline float rope_inv_freq(uint pair_idx, float theta) {
    return pow(theta, -float(2u * pair_idx) / float(DF2_HEAD_DIM));
}

inline void sg_quantize64_q8(float v0, float v1, device char* q8_dst, device float* sc_dst, ushort lane) {
    float amax = simd_max(max(fabs(v0), fabs(v1)));
    const float sc = (amax > 1e-12f) ? (amax / 127.0f) : 0.0f;
    const float inv = (sc > 0.0f) ? (1.0f / sc) : 0.0f;
    q8_dst[2u * lane] = char(clamp(int(rint(v0 * inv)), -127, 127));
    q8_dst[2u * lane + 1u] = char(clamp(int(rint(v1 * inv)), -127, 127));
    if (lane == 0) *sc_dst = sc;
}

}  // namespace

// ============================================================================
// 1. Load-Time Weight Packing (Q6G64 INT8-NAX + 2-bit LM Head Screen)
// ============================================================================

kernel void df2_pack_q6g64(device const bfloat* src [[buffer(0)]],
                           device uint4* q6_out [[buffer(1)]],
                           device half* sc_out [[buffer(2)]],
                           constant Df2QuantPackParams& p [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint tile_n = tg.x;
    const uint g = tg.y;
    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint col_base = tile_n * 32u;

    threadgroup uchar s_q6[32][64];
    const uint my_row = col_base + lane;
    device const bfloat* row_ptr = src + ulong(my_row) * p.k_in + ulong(g) * 64u;
    float vals[64];
    float amax = 0.0f;
    for (uint k = 0; k < 64u; ++k) {
        float v = (my_row < p.n_rows) ? float(row_ptr[k]) : 0.0f;
        vals[k] = v;
        amax = max(amax, fabs(v));
    }
    const float scale = amax / 31.0f;
    const float inv_s = (scale > 1e-12f) ? (1.0f / scale) : 0.0f;
    sc_out[(ulong(tile_n) * n_groups + g) * 32u + lane] = half(scale);
    for (uint k = 0; k < 64u; ++k) {
        int q = clamp(int(rint(vals[k] * inv_s)), -32, 31);
        s_q6[lane][k] = uchar(q + 32);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const short2 coord = nax_i8_coord(lane);
    uint4 w0 = uint4(0u), w1 = uint4(0u), w2 = uint4(0u);
    for (uint q = 0; q < 4u; ++q) {
        const uint r = uint(coord.y) + 8u * q;
        uint p01 = 0u, p23 = 0u, hi = 0u;
        for (uint b = 0; b < 4u; ++b) {
            const uint c = uint(coord.x) + b;
            const uint u0 = uint(s_q6[r][0u + c]) & 0x3Fu;
            const uint u1 = uint(s_q6[r][16u + c]) & 0x3Fu;
            const uint u2 = uint(s_q6[r][32u + c]) & 0x3Fu;
            const uint u3 = uint(s_q6[r][48u + c]) & 0x3Fu;
            p01 |= (((u0 & 0xFu) | ((u1 & 0xFu) << 4u)) << (8u * b));
            p23 |= (((u2 & 0xFu) | ((u3 & 0xFu) << 4u)) << (8u * b));
            const uint hbyte = (u0 >> 4u) | ((u1 >> 4u) << 2u) | ((u2 >> 4u) << 4u) | ((u3 >> 4u) << 6u);
            hi |= (hbyte << (8u * b));
        }
        w0[q] = p01;
        w1[q] = p23;
        w2[q] = hi;
    }
    const ulong dst_base = (ulong(tile_n) * n_groups + g) * 96u;
    q6_out[dst_base + lane] = w0;
    q6_out[dst_base + 32u + lane] = w1;
    q6_out[dst_base + 64u + lane] = w2;
}

// Q4G64 symmetric 4-bit [-8, 7] packing with 5-step MSE-optimal scale search (load-time only).
// Layout: 64 uint4s per (32 rows x 64 K) tile (33.3% smaller & faster than Q6G64!).
kernel void df2_pack_q4g64(device const bfloat* src [[buffer(0)]],
                           device uint4* q4_out [[buffer(1)]],
                           device half* sc_out [[buffer(2)]],
                           constant Df2QuantPackParams& p [[buffer(3)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort lane [[thread_index_in_simdgroup]]) {
    const uint tile_n = tg.x;
    const uint g = tg.y;
    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint col_base = tile_n * 32u;

    threadgroup uchar s_q4[32][64];
    const uint my_row = col_base + lane;
    device const bfloat* row_ptr = src + ulong(my_row) * p.k_in + ulong(g) * 64u;
    float vals[64];
    float amax = 0.0f;
    for (uint k = 0; k < 64u; ++k) {
        float v = (my_row < p.n_rows) ? float(row_ptr[k]) : 0.0f;
        vals[k] = v;
        amax = max(amax, fabs(v));
    }

    float best_s = amax / 7.0f;
    if (amax > 1e-12f) {
        float best_e = INFINITY;
        for (int t = 0; t < 5; ++t) {
            const float cand = (amax / 7.0f) * (1.0f - 0.05f * float(t));
            const float sh = float(half(cand));
            const float inv = (sh > 1e-12f) ? (1.0f / sh) : 0.0f;
            float e = 0.0f;
            for (uint k = 0; k < 64u; ++k) {
                const int q = clamp(int(rint(vals[k] * inv)), -8, 7);
                const float r = float(q) * sh - vals[k];
                e = fma(r, r, e);
            }
            if (e < best_e) { best_e = e; best_s = sh; }
        }
    }
    const float inv_s = (best_s > 1e-12f) ? (1.0f / best_s) : 0.0f;
    sc_out[(ulong(tile_n) * n_groups + g) * 32u + lane] = half(best_s);
    for (uint k = 0; k < 64u; ++k) {
        const int q = clamp(int(rint(vals[k] * inv_s)), -8, 7);
        s_q4[lane][k] = uchar(q + 8);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const short2 coord = nax_i8_coord(lane);
    uint4 w0 = uint4(0u), w1 = uint4(0u);
    for (uint q = 0; q < 4u; ++q) {
        const uint r = uint(coord.y) + 8u * q;
        uint p01 = 0u, p23 = 0u;
        for (uint b = 0; b < 4u; ++b) {
            const uint c = uint(coord.x) + b;
            const uint u0 = uint(s_q4[r][0u + c]) & 0xFu;
            const uint u1 = uint(s_q4[r][16u + c]) & 0xFu;
            const uint u2 = uint(s_q4[r][32u + c]) & 0xFu;
            const uint u3 = uint(s_q4[r][48u + c]) & 0xFu;
            p01 |= ((u0 | (u1 << 4u)) << (8u * b));
            p23 |= ((u2 | (u3 << 4u)) << (8u * b));
        }
        w0[q] = p01;
        w1[q] = p23;
    }
    const ulong dst_base = (ulong(tile_n) * n_groups + g) * 64u;
    q4_out[dst_base + lane] = w0;
    q4_out[dst_base + 32u + lane] = w1;
}

kernel void df2_pack_screen2b(device const bfloat* src [[buffer(0)]],
                              device uint4* q2_out [[buffer(1)]],
                              device half* sc_out [[buffer(2)]],
                              constant Df2QuantPackParams& p [[buffer(3)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]]) {
    const uint tile = tg.x;
    const uint g = tg.y;
    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint copy_row = tile * 32u + lane;
    const uint tok = screen_token_of(copy_row, p.n_tiles);

    threadgroup uchar s_q2[32][64];
    float w[64];
    float amax = 1e-9f;
    if (tok < p.n_rows) {
        device const bfloat* rp = src + ulong(tok) * p.k_in + ulong(g) * 64u;
        for (uint k = 0; k < 64u; ++k) {
            float v = float(rp[k]);
            w[k] = v;
            amax = max(amax, fabs(v));
        }
    } else {
        for (uint k = 0; k < 64u; ++k) w[k] = 0.0f;
    }

    float best_s = amax / 1.5f;
    float best_e = INFINITY;
    for (int t = 0; t < 6; ++t) {
        const float cand = amax / 1.5f * (1.0f - 0.1f * float(t));
        const float sh = float(half(cand));
        const float inv = sh > 1e-12f ? (1.0f / sh) : 0.0f;
        float e = 0.0f;
        for (uint k = 0; k < 64u; ++k) {
            int lv = clamp(int(floor(w[k] * inv + 2.0f)), 0, 3);
            float r = (float(lv) - 1.5f) * sh - w[k];
            e = fma(r, r, e);
        }
        if (e < best_e) { best_e = e; best_s = cand; }
    }
    const float sh = float(half(best_s));
    const float inv = sh > 1e-12f ? (1.0f / sh) : 0.0f;
    float ww = 0.0f, wr = 0.0f;
    for (uint k = 0; k < 64u; ++k) {
        int lv = clamp(int(floor(w[k] * inv + 2.0f)), 0, 3);
        s_q2[lane][k] = uchar(lv);
        if (p.unshrink) {
            float r = (float(lv) - 1.5f) * sh;
            ww = fma(w[k], w[k], ww);
            wr = fma(w[k], r, wr);
        }
    }
    float stored_s = sh;
    if (p.unshrink && wr > 0.0f) stored_s = sh * sqrt(ww / wr);
    sc_out[(ulong(tile) * n_groups + g) * 32u + lane] = (tok < p.n_rows) ? half(0.5f * stored_s) : half(0.0h);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const short2 coord = nax_i8_coord(lane);
    uint4 pack = uint4(0u);
    for (uint q = 0; q < 4u; ++q) {
        const uint r = uint(coord.y) + 8u * q;
        uint word = 0u;
        for (uint b = 0; b < 4u; ++b) {
            const uint c = uint(coord.x) + b;
            const uint lv0 = uint(s_q2[r][0u + c]) & 3u;
            const uint lv1 = uint(s_q2[r][16u + c]) & 3u;
            const uint lv2 = uint(s_q2[r][32u + c]) & 3u;
            const uint lv3 = uint(s_q2[r][48u + c]) & 3u;
            word |= ((lv0 | (lv1 << 2u) | (lv2 << 4u) | (lv3 << 6u)) << (8u * b));
        }
        pack[q] = word;
    }
    q2_out[(ulong(tile) * n_groups + g) * 32u + lane] = pack;
}

// ============================================================================
// 2. General Q6G64 INT8-NAX GEMM & SwiGLU (Supports M=1..64 & Split-K)
// ============================================================================

kernel void df2_q6_nax_gemm(device const char* x_q8 [[buffer(0)]],
                            device const float* x_sc [[buffer(1)]],
                            device const uint4* w_q6 [[buffer(2)]],
                            device const half* w_sc [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            device float* partials [[buffer(5)]],
                            constant Df2GemmParams& p [[buffer(6)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg.x * 4u + sg;
    const uint split = tg.y;
    const uint row_base = tg.z * 16u;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out || row_base >= p.rows) return;

    const uint mb = min(16u, p.rows - row_base);
    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint g_begin = (split * n_groups) / p.splits;
    const uint g_end = ((split + 1u) * n_groups) / p.splits;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float cf[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) cf[e] = 0.0f;

    const uint m0 = row_base + min(uint(coord.y), mb - 1u);
    const uint m1 = row_base + min(uint(coord.y) + 8u, mb - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = g_begin; g < g_end; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 w0 = w_q6[goff + lane];
        const uint4 w1 = w_q6[goff + 32u + lane];
        const uint4 w2 = w_q6[goff + 64u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((w2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x;
                ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z;
                ct_b[q * 4u + 3u] = quad.w;
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            if (mb > 8u) {
                const char4 a1 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m1) * p.k_in + k_off)));
                ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            } else {
                ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc);
            else op_acc.run(ct_a, ct_b, acc);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        const float sa1 = (mb > 8u) ? x_sc[ulong(m1) * n_groups + g] : 0.0f;
        device const half* sp = w_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 sw0 = *((device const half4*)(sp));
        const half4 sw1 = *((device const half4*)(sp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float sw = float((c < 4) ? sw0[c] : sw1[c - 4]);
            const int e0 = ((c & 4) << 1) | (c & 3);
            const int e1 = e0 | 4;
            cf[e0] = fma(sa0 * sw, float(acc[e0]), cf[e0]);
            if (mb > 8u) cf[e1] = fma(sa1 * sw, float(acc[e1]), cf[e1]);
        }
    }

    if (p.splits == 1u) {
        const uint n_run = p.out_offset + col_base + uint(coord.x);
        for (int e = 0; e < kElems; ++e) {
            const uint m_loc = uint(coord.y) + uint(((e & 7) >> 2) * 8);
            if (m_loc >= mb) continue;
            const ulong o = ulong(row_base + m_loc) * p.out_stride + n_run + uint((e & 3) + 16 * (e >> 3));
            out[o] = cf[e];
        }
    } else {
        const ulong split_base = ulong(split) * p.rows * p.n_out;
        const uint n_run = col_base + uint(coord.x);
        for (int e = 0; e < kElems; ++e) {
            const uint m_loc = uint(coord.y) + uint(((e & 7) >> 2) * 8);
            if (m_loc >= mb) continue;
            const ulong o = split_base + ulong(row_base + m_loc) * p.n_out + n_run + uint((e & 3) + 16 * (e >> 3));
            partials[o] = cf[e];
        }
    }
}

kernel void df2_splitk_reduce_f32(device const float* partials [[buffer(0)]],
                                  device float* out [[buffer(1)]],
                                  constant Df2GemmParams& p [[buffer(2)]],
                                  uint tid [[thread_position_in_grid]]) {
    const uint total = p.rows * p.n_out;
    if (tid >= total) return;
    const uint m = tid / p.n_out;
    const uint n = tid % p.n_out;
    float s = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) {
        s += partials[ulong(sp) * total + tid];
    }
    out[ulong(m) * p.out_stride + p.out_offset + n] = s;
}

kernel void df2_q6_nax_swiglu_m8(device const char* x_q8 [[buffer(0)]],
                                 device const float* x_sc [[buffer(1)]],
                                 device const uint4* gate_q6 [[buffer(2)]],
                                 device const half* gate_sc [[buffer(3)]],
                                 device const uint4* up_q6 [[buffer(4)]],
                                 device const half* up_sc [[buffer(5)]],
                                 device float* p_gate [[buffer(6)]],
                                 device float* p_up [[buffer(7)]],
                                 constant Df2GemmParams& p [[buffer(8)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg.x * 4u + sg;
    const uint split = tg.y;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out) return;

    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint g_begin = (split * n_groups) / p.splits;
    const uint g_end = ((split + 1u) * n_groups) / p.splits;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc_g = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
    auto acc_u = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float fg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = g_begin; g < g_end; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 gw0 = gate_q6[goff + lane];
        const uint4 gw1 = gate_q6[goff + 32u + lane];
        const uint4 gw2 = gate_q6[goff + 64u + lane];
        const uint4 uw0 = up_q6[goff + lane];
        const uint4 uw1 = up_q6[goff + 32u + lane];
        const uint4 uw2 = up_q6[goff + 64u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;

            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((gw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_g);
            else op_acc.run(ct_a, ct_b, acc_g);

#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((uw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_u);
            else op_acc.run(ct_a, ct_b, acc_u);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        device const half* gsp = gate_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 gsw0 = *((device const half4*)(gsp));
        const half4 gsw1 = *((device const half4*)(gsp + 16u));
        device const half* usp = up_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 usw0 = *((device const half4*)(usp));
        const half4 usw1 = *((device const half4*)(usp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e0 = ((c & 4) << 1) | (c & 3);
            const float gsw = float((c < 4) ? gsw0[c] : gsw1[c - 4]);
            const float usw = float((c < 4) ? usw0[c] : usw1[c - 4]);
            fg[c] = fma(sa0 * gsw, float(acc_g[e0]), fg[c]);
            fu[c] = fma(sa0 * usw, float(acc_u[e0]), fu[c]);
        }
    }

    const ulong split_base = ulong(split) * p.rows * p.n_out;
    const uint n_run = col_base + uint(coord.x);
    if (uint(coord.y) < p.rows) {
#pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            const ulong o = split_base + ulong(coord.y) * p.n_out + n_run + (c & 3u) + 16u * (c >> 2u);
            p_gate[o] = fg[c];
            p_up[o] = fu[c];
        }
    }
}

kernel void df2_swiglu_reduce_q8(device const float* p_gate [[buffer(0)]],
                                 device const float* p_up [[buffer(1)]],
                                 device char* mlp_q8 [[buffer(2)]],
                                 device float* mlp_sc [[buffer(3)]],
                                 constant Df2GemmParams& p [[buffer(4)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.x;
    const uint r = tg.y;
    const uint total = p.rows * p.n_out;
    const uint c0 = g * 64u + 2u * lane;
    float g0 = 0.0f, u0 = 0.0f, g1 = 0.0f, u1 = 0.0f;
    for (uint sp = 0; sp < p.splits; ++sp) {
        const ulong base = ulong(sp) * total + ulong(r) * p.n_out + c0;
        g0 += p_gate[base];     u0 += p_up[base];
        g1 += p_gate[base + 1]; u1 += p_up[base + 1];
    }
    const float v0 = siluf(g0) * u0;
    const float v1 = siluf(g1) * u1;
    sg_quantize64_q8(v0, v1, mlp_q8 + ulong(r) * p.n_out + g * 64u,
                     mlp_sc + ulong(r) * (p.n_out / 64u) + g, lane);
}

// ============================================================================
// 2B. Q4G64 INT8-NAX GEMM, In-TG 4-SG Split-K (Zero Reduce Launch!) & Fused SwiGLU-Q8
// ============================================================================

kernel void df2_q4_nax_gemm(device const char* x_q8 [[buffer(0)]],
                            device const float* x_sc [[buffer(1)]],
                            device const uint4* w_q4 [[buffer(2)]],
                            device const half* w_sc [[buffer(3)]],
                            device float* out [[buffer(4)]],
                            device float* partials [[buffer(5)]],
                            constant Df2GemmParams& p [[buffer(6)]],
                            uint3 tg [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg.x * 4u + sg;
    const uint split = tg.y;
    const uint row_base = tg.z * 16u;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out || row_base >= p.rows) return;

    const uint mb = min(16u, p.rows - row_base);
    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const uint g_begin = (split * n_groups) / p.splits;
    const uint g_end = ((split + 1u) * n_groups) / p.splits;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float cf[kElems];
#pragma unroll
    for (int e = 0; e < kElems; ++e) cf[e] = 0.0f;

    const uint m0 = row_base + min(uint(coord.y), mb - 1u);
    const uint m1 = row_base + min(uint(coord.y) + 8u, mb - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 64u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = g_begin; g < g_end; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 64u;
        const uint4 w0 = w_q4[goff + lane];
        const uint4 w1 = w_q4[goff + 32u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                ct_b[q * 4u + 0u] = quad.x;
                ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z;
                ct_b[q * 4u + 3u] = quad.w;
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            if (mb > 8u) {
                const char4 a1 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m1) * p.k_in + k_off)));
                ct_a[4] = a1.x; ct_a[5] = a1.y; ct_a[6] = a1.z; ct_a[7] = a1.w;
            } else {
                ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc);
            else op_acc.run(ct_a, ct_b, acc);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        const float sa1 = (mb > 8u) ? x_sc[ulong(m1) * n_groups + g] : 0.0f;
        device const half* sp = w_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 sw0 = *((device const half4*)(sp));
        const half4 sw1 = *((device const half4*)(sp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const float sw = float((c < 4) ? sw0[c] : sw1[c - 4]);
            const int e0 = ((c & 4) << 1) | (c & 3);
            const int e1 = e0 | 4;
            cf[e0] = fma(sa0 * sw, float(acc[e0]), cf[e0]);
            if (mb > 8u) cf[e1] = fma(sa1 * sw, float(acc[e1]), cf[e1]);
        }
    }

    if (p.splits == 1u) {
        const uint n_run = p.out_offset + col_base + uint(coord.x);
        for (int e = 0; e < kElems; ++e) {
            const uint m_loc = uint(coord.y) + uint(((e & 7) >> 2) * 8);
            if (m_loc >= mb) continue;
            const ulong o = ulong(row_base + m_loc) * p.out_stride + n_run + uint((e & 3) + 16 * (e >> 3));
            out[o] = cf[e];
        }
    } else {
        const ulong split_base = ulong(split) * p.rows * p.n_out;
        const uint n_run = col_base + uint(coord.x);
        for (int e = 0; e < kElems; ++e) {
            const uint m_loc = uint(coord.y) + uint(((e & 7) >> 2) * 8);
            if (m_loc >= mb) continue;
            const ulong o = split_base + ulong(row_base + m_loc) * p.n_out + n_run + uint((e & 3) + 16 * (e >> 3));
            partials[o] = cf[e];
        }
    }
}

// High-occupancy In-TG 4-SG Split-K Q4G64 INT8-NAX for M <= 8 (conv/o/down/fc -> 18..72 TGs, ZERO reduce launch!).
kernel void df2_q4_nax_gemm_sk_m8(device const char* x_q8 [[buffer(0)]],
                                  device const float* x_sc [[buffer(1)]],
                                  device const uint4* w_q4 [[buffer(2)]],
                                  device const half* w_sc [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant Df2GemmParams& p [[buffer(5)]],
                                  uint tg_x [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg_x;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out) return;

    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float cf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 64u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong goff = w_tile_base + ulong(g) * 64u;
        const uint4 w0 = w_q4[goff + lane];
        const uint4 w1 = w_q4[goff + 32u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                ct_b[q * 4u + 0u] = quad.x;
                ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z;
                ct_b[q * 4u + 3u] = quad.w;
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;
            if (t == 0u) op_set.run(ct_a, ct_b, acc);
            else op_acc.run(ct_a, ct_b, acc);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        device const half* sp = w_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 sw0 = *((device const half4*)(sp));
        const half4 sw1 = *((device const half4*)(sp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e0 = ((c & 4) << 1) | (c & 3);
            const float sw = float((c < 4) ? sw0[c] : sw1[c - 4]);
            cf[c] = fma(sa0 * sw, float(acc[e0]), cf[c]);
        }
    }

    threadgroup float red[4][8][32];
    if (uint(coord.y) < p.rows) {
#pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            const uint lc = uint(coord.x) + (c & 3u) + 16u * (c >> 2u);
            red[sg][uint(coord.y)][lc] = cf[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_base + lane < p.n_out) {
        for (uint r = sg; r < p.rows; r += 4u) {
            const float s = red[0][r][lane] + red[1][r][lane] + red[2][r][lane] + red[3][r][lane];
            out[ulong(r) * p.out_stride + p.out_offset + col_base + lane] = s;
        }
    }
}

// Fused Q4G64 Gate+Up SwiGLU -> Direct Q8G64 Quantize (ZERO DRAM intermediates, ZERO reduce launch!).
// Grid: (DF2_INTERMEDIATE / 128 = 54, 1, 1), 128 threads (4 SGs = 128 cols = 2 exact Q8G64 groups).
kernel void df2_q4_nax_swiglu_q8_m8(device const char* x_q8 [[buffer(0)]],
                                    device const float* x_sc [[buffer(1)]],
                                    device const uint4* gate_q4 [[buffer(2)]],
                                    device const half* gate_sc [[buffer(3)]],
                                    device const uint4* up_q4 [[buffer(4)]],
                                    device const half* up_sc [[buffer(5)]],
                                    device char* mlp_q8 [[buffer(6)]],
                                    device float* mlp_sc [[buffer(7)]],
                                    constant Df2GemmParams& p [[buffer(8)]],
                                    uint tg_x [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg_x * 4u + sg;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out) return;

    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc_g = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
    auto acc_u = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float fg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 64u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 64u;
        const uint4 gw0 = gate_q4[goff + lane];
        const uint4 gw1 = gate_q4[goff + 32u + lane];
        const uint4 uw0 = up_q4[goff + lane];
        const uint4 uw1 = up_q4[goff + 32u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;

            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_g);
            else op_acc.run(ct_a, ct_b, acc_g);

#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_u);
            else op_acc.run(ct_a, ct_b, acc_u);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        device const half* gsp = gate_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 gsw0 = *((device const half4*)(gsp));
        const half4 gsw1 = *((device const half4*)(gsp + 16u));
        device const half* usp = up_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 usw0 = *((device const half4*)(usp));
        const half4 usw1 = *((device const half4*)(usp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e0 = ((c & 4) << 1) | (c & 3);
            const float gsw = float((c < 4) ? gsw0[c] : gsw1[c - 4]);
            const float usw = float((c < 4) ? usw0[c] : usw1[c - 4]);
            fg[c] = fma(sa0 * gsw, float(acc_g[e0]), fg[c]);
            fu[c] = fma(sa0 * usw, float(acc_u[e0]), fu[c]);
        }
    }

    threadgroup float s_act[8][128];
    if (uint(coord.y) < p.rows) {
#pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            const uint lc = sg * 32u + uint(coord.x) + (c & 3u) + 16u * (c >> 2u);
            s_act[uint(coord.y)][lc] = siluf(fg[c]) * fu[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = sg; idx < p.rows * 2u; idx += 4u) {
        const uint r = idx >> 1u;
        const uint subg = idx & 1u;
        const uint g_abs = tg_x * 2u + subg;
        const uint c0 = subg * 64u + 2u * lane;
        sg_quantize64_q8(s_act[r][c0], s_act[r][c0 + 1u],
                         mlp_q8 + ulong(r) * p.n_out + g_abs * 64u,
                         mlp_sc + ulong(r) * (p.n_out / 64u) + g_abs, lane);
    }
}

// High-occupancy In-TG 4-SG Split-K Q6G64 INT8-NAX for M <= 8 (ZERO reduce launch!).
kernel void df2_q6_nax_gemm_sk_m8(device const char* x_q8 [[buffer(0)]],
                                  device const float* x_sc [[buffer(1)]],
                                  device const uint4* w_q6 [[buffer(2)]],
                                  device const half* w_sc [[buffer(3)]],
                                  device float* out [[buffer(4)]],
                                  constant Df2GemmParams& p [[buffer(5)]],
                                  uint tg_x [[threadgroup_position_in_grid]],
                                  ushort lane [[thread_index_in_simdgroup]],
                                  ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg_x;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out) return;

    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float cf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 w0 = w_q6[goff + lane];
        const uint4 w1 = w_q6[goff + 32u + lane];
        const uint4 w2 = w_q6[goff + 64u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((w2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;
            if (t == 0u) op_set.run(ct_a, ct_b, acc);
            else op_acc.run(ct_a, ct_b, acc);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        device const half* sp = w_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 sw0 = *((device const half4*)(sp));
        const half4 sw1 = *((device const half4*)(sp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e0 = ((c & 4) << 1) | (c & 3);
            const float sw = float((c < 4) ? sw0[c] : sw1[c - 4]);
            cf[c] = fma(sa0 * sw, float(acc[e0]), cf[c]);
        }
    }

    threadgroup float red[4][8][32];
    if (uint(coord.y) < p.rows) {
#pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            const uint lc = uint(coord.x) + (c & 3u) + 16u * (c >> 2u);
            red[sg][uint(coord.y)][lc] = cf[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_base + lane < p.n_out) {
        for (uint r = sg; r < p.rows; r += 4u) {
            const float s = red[0][r][lane] + red[1][r][lane] + red[2][r][lane] + red[3][r][lane];
            out[ulong(r) * p.out_stride + p.out_offset + col_base + lane] = s;
        }
    }
}

// Fused Q6G64 Gate+Up SwiGLU -> Direct Q8G64 Quantize (ZERO DRAM intermediates, ZERO reduce launch!).
kernel void df2_q6_nax_swiglu_q8_m8(device const char* x_q8 [[buffer(0)]],
                                    device const float* x_sc [[buffer(1)]],
                                    device const uint4* gate_q6 [[buffer(2)]],
                                    device const half* gate_sc [[buffer(3)]],
                                    device const uint4* up_q6 [[buffer(4)]],
                                    device const half* up_sc [[buffer(5)]],
                                    device char* mlp_q8 [[buffer(6)]],
                                    device float* mlp_sc [[buffer(7)]],
                                    constant Df2GemmParams& p [[buffer(8)]],
                                    uint tg_x [[threadgroup_position_in_grid]],
                                    ushort lane [[thread_index_in_simdgroup]],
                                    ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg_x * 4u + sg;
    const uint col_base = tile_n * 32u;
    if (col_base >= p.n_out) return;

    const uint n_groups = p.k_in / DF2_Q_GROUP;
    const short2 coord = nax_i8_coord(lane);

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc_g = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();
    auto acc_u = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float fg[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float fu[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 gw0 = gate_q6[goff + lane];
        const uint4 gw1 = gate_q6[goff + 32u + lane];
        const uint4 gw2 = gate_q6[goff + 64u + lane];
        const uint4 uw0 = up_q6[goff + lane];
        const uint4 uw1 = up_q6[goff + 32u + lane];
        const uint4 uw2 = up_q6[goff + 64u + lane];

#pragma unroll
        for (uint t = 0; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
            ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;

            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((gw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_g);
            else op_acc.run(ct_a, ct_b, acc_g);

#pragma unroll
            for (uint q = 0; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((uw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
            }
            if (t == 0u) op_set.run(ct_a, ct_b, acc_u);
            else op_acc.run(ct_a, ct_b, acc_u);
        }

        const float sa0 = x_sc[ulong(m0) * n_groups + g];
        device const half* gsp = gate_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 gsw0 = *((device const half4*)(gsp));
        const half4 gsw1 = *((device const half4*)(gsp + 16u));
        device const half* usp = up_sc + s_tile_base + ulong(g) * 32u + uint(coord.x);
        const half4 usw0 = *((device const half4*)(usp));
        const half4 usw1 = *((device const half4*)(usp + 16u));

#pragma unroll
        for (int c = 0; c < 8; ++c) {
            const int e0 = ((c & 4) << 1) | (c & 3);
            const float gsw = float((c < 4) ? gsw0[c] : gsw1[c - 4]);
            const float usw = float((c < 4) ? usw0[c] : usw1[c - 4]);
            fg[c] = fma(sa0 * gsw, float(acc_g[e0]), fg[c]);
            fu[c] = fma(sa0 * usw, float(acc_u[e0]), fu[c]);
        }
    }

    threadgroup float s_act[8][128];
    if (uint(coord.y) < p.rows) {
#pragma unroll
        for (uint c = 0; c < 8u; ++c) {
            const uint lc = sg * 32u + uint(coord.x) + (c & 3u) + 16u * (c >> 2u);
            s_act[uint(coord.y)][lc] = siluf(fg[c]) * fu[c];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = sg; idx < p.rows * 2u; idx += 4u) {
        const uint r = idx >> 1u;
        const uint subg = idx & 1u;
        const uint g_abs = tg_x * 2u + subg;
        const uint c0 = subg * 64u + 2u * lane;
        sg_quantize64_q8(s_act[r][c0], s_act[r][c0 + 1u],
                         mlp_q8 + ulong(r) * p.n_out + g_abs * 64u,
                         mlp_sc + ulong(r) * (p.n_out / 64u) + g_abs, lane);
    }
}

// ============================================================================
// 3. Context Commit Kernels (Taps [5,23,41,48] -> fc -> hidden_norm -> KV Ring)
// ============================================================================

kernel void df2_gather_taps_q8(device const float* tap_buf [[buffer(0)]],
                               device const int* row_indices [[buffer(1)]],
                               device char* out_q8 [[buffer(2)]],
                               device float* out_sc [[buffer(3)]],
                               constant Df2GatherTapsParams& p [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]]) {
    const uint g = tg.x;
    const uint r = tg.y;
    if (r >= p.num_rows) return;
    const uint src_r = p.use_indices ? uint(row_indices[r]) : r;
    const uint plane = g / 36u;
    const uint c = (g % 36u) * 64u + 2u * lane;
    device const float* src = tap_buf + ulong(plane) * p.tap_stride_floats + ulong(src_r) * DF2_HIDDEN + c;
    sg_quantize64_q8(src[0], src[1], out_q8 + ulong(r) * DF2_FC_IN + g * 64u,
                     out_sc + ulong(r) * 144u + g, lane);
}

kernel void df2_rms_norm_f32_q8(device const float* x [[buffer(0)]],
                                device const bfloat* w [[buffer(1)]],
                                device float* n_out [[buffer(2)]],
                                device char* q8_out [[buffer(3)]],
                                device float* sc_out [[buffer(4)]],
                                constant Df2RmsNormParams& p [[buffer(5)]],
                                uint r [[threadgroup_position_in_grid]],
                                ushort tid [[thread_index_in_threadgroup]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (r >= p.rows) return;
    device const float* xr = x + ulong(r) * DF2_HIDDEN;
    float ss = 0.0f;
    for (uint c = tid; c < DF2_HIDDEN; c += 256u) {
        const float v = xr[c];
        ss = fma(v, v, ss);
    }
    threadgroup float red[8];
    const float inv = rsqrt(block_sum_256(ss, red, lane, sg) / float(DF2_HIDDEN) + p.eps);

    device float* nr = n_out + ulong(r) * DF2_HIDDEN;
    device char* qr = q8_out + ulong(r) * DF2_HIDDEN;
    device float* sr = sc_out + ulong(r) * 36u;
    for (uint g = sg; g < 36u; g += 8u) {
        const uint c = g * 64u + 2u * lane;
        const float v0 = xr[c] * inv * float(w[c]);
        const float v1 = xr[c + 1u] * inv * float(w[c + 1u]);
        nr[c] = v0;
        nr[c + 1u] = v1;
        if (p.write_q8) {
            sg_quantize64_q8(v0, v1, qr + g * 64u, sr + g, lane);
        }
    }
}

kernel void df2_ctx_commit_kv(device const float* kv [[buffer(0)]],
                              device const bfloat* kn_all [[buffer(1)]],
                              device bfloat* ring_k [[buffer(2)]],
                              device bfloat* ring_v [[buffer(3)]],
                              constant Df2CtxCommitParams& p [[buffer(4)]],
                              uint2 tg [[threadgroup_position_in_grid]],
                              ushort d [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg.x;
    const uint l = tg.y / DF2_KV_HEADS;
    const uint h = tg.y % DF2_KV_HEADS;
    if (r >= p.rows) return;

    device const float* src = kv + ulong(r) * p.kv_stride + ulong(l) * 2048u + ulong(h) * 128u;
    const float kx = src[d];
    threadgroup float red[4];
    threadgroup float t[128];
    const float inv = rsqrt(block_sum_128(kx * kx, red, lane, sg) / 128.0f + p.eps);
    t[d] = kx * inv * float(kn_all[l * 128u + d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint pos = p.start_pos + r;
    const float ang = float(pos) * rope_inv_freq(d & 63u, p.rope_theta);
    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    const float kr = (d < 64u) ? (t[d] * c - t[d + 64u] * s) : (t[d] * c + t[d - 64u] * s);

    const ulong dst = (ulong(l * DF2_KV_HEADS + h) * DF2_RING_CAP + ulong(pos & (DF2_RING_CAP - 1u))) * 128u + d;
    ring_k[dst] = bfloat(kr);
    ring_v[dst] = bfloat(src[1024u + d]);
}

// ============================================================================
// 4. DFlash2 Block-8 Backbone Kernels (Embed, 2-Tap Dynamic Conv, Attention)
// ============================================================================

kernel void df2_block_inputs(device const bfloat* tgt_embed [[buffer(0)]],
                             device const bfloat* tgt_embed_norm [[buffer(1)]],
                             device float* h_out [[buffer(2)]],
                             constant Df2BlockInputParams& p [[buffer(3)]],
                             uint r [[threadgroup_position_in_grid]],
                             ushort tid [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tok = (r == 0u) ? p.anchor : p.mask_token;
    device const bfloat* erow = tgt_embed + ulong(tok) * DF2_HIDDEN;
    device float* dst = h_out + ulong(r) * DF2_HIDDEN;
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (uint i = 0; i < 9u; ++i) {
        const float x = float(erow[tid + i * 256u]);
        v[i] = x;
        ss = fma(x, x, ss);
    }
    if (p.use_embed_norm) {
        threadgroup float red[8];
        const float inv = rsqrt(block_sum_256(ss, red, lane, sg) / float(DF2_HIDDEN) + p.eps);
#pragma unroll
        for (uint i = 0; i < 9u; ++i) {
            const uint c = tid + i * 256u;
            dst[c] = v[i] * inv * float(tgt_embed_norm[c]);
        }
    } else {
#pragma unroll
        for (uint i = 0; i < 9u; ++i) {
            dst[tid + i * 256u] = v[i];
        }
    }
}

kernel void df2_conv_prep_q8(device const float* n_in [[buffer(0)]],
                             device const float* D_in [[buffer(1)]],
                             device const bfloat* base [[buffer(2)]],
                             device char* a_q8 [[buffer(3)]],
                             device float* a_sc [[buffer(4)]],
                             constant Df2ConvParams& p [[buffer(5)]],
                             uint r [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint H = p.hidden;
    const uint G = p.groups;
    device const float* Dr = D_in + ulong(r) * 4u * G;
    device char* qr = a_q8 + ulong(r) * H;
    device float* sr = a_sc + ulong(r) * 36u;

    for (uint g = sg; g < 36u; g += 8u) {
        const uint c = g * 64u + 2u * lane;
        const uint cg = c / DF2_CONV_GROUP_SIZE;
        const float d0 = Dr[cg];
        const float d1 = Dr[G + cg];
        const float xc0 = n_in[ulong(r) * H + c];
        const float xc1 = n_in[ulong(r) * H + c + 1u];
        const float xp0 = (r > 0u) ? n_in[ulong(r - 1u) * H + c] : 0.0f;
        const float xp1 = (r > 0u) ? n_in[ulong(r - 1u) * H + c + 1u] : 0.0f;
        const float a0 = (float(base[c]) + d0) * xc0 + (float(base[H + c]) + d1) * xp0;
        const float a1 = (float(base[c + 1u]) + d0) * xc1 + (float(base[H + c + 1u]) + d1) * xp1;
        sg_quantize64_q8(a0, a1, qr + g * 64u, sr + g, lane);
    }
}

kernel void df2_conv_fin_res_norm_q8(device float* h [[buffer(0)]],
                                     device const float* u [[buffer(1)]],
                                     device const float* D_in [[buffer(2)]],
                                     device const bfloat* base [[buffer(3)]],
                                     device const bfloat* norm_w [[buffer(4)]],
                                     device float* n_out [[buffer(5)]],
                                     device char* n_q8 [[buffer(6)]],
                                     device float* n_sc [[buffer(7)]],
                                     constant Df2ConvParams& p [[buffer(8)]],
                                     uint r [[threadgroup_position_in_grid]],
                                     ushort lane [[thread_index_in_simdgroup]],
                                     ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint H = p.hidden;
    const uint G = p.groups;
    device const float* Dr = D_in + ulong(r) * 4u * G;
    device float* hr = h + ulong(r) * H;
    float ss = 0.0f;
    for (uint g = sg; g < 36u; g += 8u) {
        const uint c = g * 64u + 2u * lane;
        const uint cg = c / DF2_CONV_GROUP_SIZE;
        const float d0 = Dr[2u * G + cg];
        const float d1 = Dr[3u * G + cg];
        const float uc0 = u[ulong(r) * H + c];
        const float uc1 = u[ulong(r) * H + c + 1u];
        const float up0 = (r > 0u) ? u[ulong(r - 1u) * H + c] : 0.0f;
        const float up1 = (r > 0u) ? u[ulong(r - 1u) * H + c + 1u] : 0.0f;
        const float v0 = hr[c] + (float(base[2u * H + c]) + d0) * uc0 + (float(base[3u * H + c]) + d1) * up0;
        const float v1 = hr[c + 1u] + (float(base[2u * H + c + 1u]) + d0) * uc1 + (float(base[3u * H + c + 1u]) + d1) * up1;
        hr[c] = v0;
        hr[c + 1u] = v1;
        ss = fma(v0, v0, fma(v1, v1, ss));
    }
    threadgroup float red[8];
    const float inv = rsqrt(block_sum_256(ss, red, lane, sg) / float(H) + p.eps);

    device float* nr = n_out + ulong(r) * H;
    device char* qr = n_q8 + ulong(r) * H;
    device float* sr = n_sc + ulong(r) * 36u;
    for (uint g = sg; g < 36u; g += 8u) {
        const uint c = g * 64u + 2u * lane;
        const float o0 = hr[c] * inv * float(norm_w[c]);
        const float o1 = hr[c + 1u] * inv * float(norm_w[c + 1u]);
        nr[c] = o0;
        nr[c + 1u] = o1;
        sg_quantize64_q8(o0, o1, qr + g * 64u, sr + g, lane);
    }
}

kernel void df2_qk_rope_prep(device const float* qkv [[buffer(0)]],
                             device const bfloat* q_norm [[buffer(1)]],
                             device const bfloat* k_norm [[buffer(2)]],
                             device float* Q_out [[buffer(3)]],
                             device float* Kb_out [[buffer(4)]],
                             device float* Vb_out [[buffer(5)]],
                             constant Df2QkRopeParams& p [[buffer(6)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort d [[thread_index_in_threadgroup]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint hh = tg.x;
    const uint r = tg.y;
    const bool is_q = (hh < DF2_Q_HEADS);
    const uint h = is_q ? hh : (hh - DF2_Q_HEADS);

    const float x = is_q ? qkv[ulong(r) * DF2_QKV_DIM + ulong(h) * 128u + d]
                         : qkv[ulong(r) * DF2_QKV_DIM + DF2_Q_DIM + ulong(h) * 128u + d];
    threadgroup float red[4];
    threadgroup float t[128];
    const float inv = rsqrt(block_sum_128(x * x, red, lane, sg) / 128.0f + p.eps);
    t[d] = x * inv * float((is_q ? q_norm : k_norm)[d]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float ang = float(p.anchor_pos + r) * rope_inv_freq(d & 63u, p.rope_theta);
    const float c = metal::precise::cos(ang), s = metal::precise::sin(ang);
    const float rot = (d < 64u) ? (t[d] * c - t[d + 64u] * s) : (t[d] * c + t[d - 64u] * s);

    if (is_q) {
        Q_out[(ulong(h) * 8u + r) * 128u + d] = rot;
    } else {
        Kb_out[(ulong(h) * 8u + r) * 128u + d] = rot;
        Vb_out[(ulong(h) * 8u + r) * 128u + d] = qkv[ulong(r) * DF2_QKV_DIM + DF2_Q_DIM + DF2_KV_DIM + ulong(h) * 128u + d];
    }
}

kernel void df2_attn_split(device const float* Q [[buffer(0)]],
                           device const bfloat* ring_k [[buffer(1)]],
                           device const bfloat* ring_v [[buffer(2)]],
                           device const float* Kb [[buffer(3)]],
                           device const float* Vb [[buffer(4)]],
                           device float* part_o [[buffer(5)]],
                           device float* part_ml [[buffer(6)]],
                           constant Df2AttnParams& p [[buffer(7)]],
                           uint2 tg [[threadgroup_position_in_grid]],
                           ushort tid [[thread_index_in_threadgroup]],
                           ushort lane [[thread_index_in_simdgroup]],
                           ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 8;
    constexpr int kKTile = 16;
    constexpr int kTileK = 32;
    constexpr float kLog2E = 1.4426950408889634f;
    constexpr float kLn2 = 0.6931471805599453f;

    // 18 KiB TG memory (vs 26.5 KiB previously) -> high occupancy across 40 cores!
    threadgroup bfloat sq[4u * 8u * 128u];      // 8 KiB
    threadgroup bfloat sk[16u * 128u];          // 4 KiB
    threadgroup bfloat sv[16u * 128u];          // 4 KiB
    threadgroup float s_buf[4u * 8u * 16u];     // 2 KiB (in-place bfloat P in first half)

    const uint split = tg.x;
    const uint g = tg.y;
    const uint h = g * 4u + sg;

    const float scale_l2 = p.scale * kLog2E;
    threadgroup bfloat* sq_sg = sq + sg * (8u * 128u);
    for (uint r = 0u; r < 8u; ++r) {
        const float4 qv = *reinterpret_cast<device const float4*>(Q + (ulong(h) * 8u + r) * 128u + lane * 4u);
        *reinterpret_cast<threadgroup bfloat4*>(sq_sg + r * 128u + lane * 4u) = bfloat4(qv * scale_l2);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint total_ctx = (p.anchor_pos > p.lo) ? (p.anchor_pos - p.lo) : 0u;
    const uint chunk = ((total_ctx + p.splits - 1u) / p.splits + 15u) & ~15u;
    const uint j_begin = p.lo + split * chunk;
    const uint j_end = min(j_begin + chunk, p.anchor_pos);
    const uint nctx = (j_end > j_begin) ? ((j_end - j_begin + uint(kKTile) - 1u) / uint(kKTile)) : 0u;
    const bool is_last = (split + 1u == p.splits);
    const uint ntiles = nctx + (is_last ? 1u : 0u);

    device const bfloat* Kr = ring_k + ulong(g) * DF2_RING_CAP * 128u;
    device const bfloat* Vr = ring_v + ulong(g) * DF2_RING_CAP * 128u;

    threadgroup float* s_sg = s_buf + sg * uint(kTileM * kKTile);
    threadgroup bfloat* sp_sg = reinterpret_cast<threadgroup bfloat*>(s_sg);

    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tq(
        sq_sg, dextents<int, 2>{128, kTileM}, array<int, 2>{1, 128});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tk(
        sk, dextents<int, 2>{128, kKTile}, array<int, 2>{1, 128});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tp(
        sp_sg, dextents<int, 2>{kKTile, kTileM}, array<int, 2>{1, kKTile});
    tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> tv(
        sv, dextents<int, 2>{128, kKTile}, array<int, 2>{1, 128});

    constexpr auto desc_qk = matmul2d_descriptor(
        kTileM, kKTile, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    constexpr auto desc_pv = matmul2d_descriptor(
        kTileM, 64, kKTile, false, false, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_qk, execution_simdgroups<1>> op_qk;
    matmul2d<desc_pv, execution_simdgroups<1>> op_pv;

    auto q_probe = tq.slice<kTileK, kTileM>(0, 0);
    auto k_probe = tk.slice<kTileK, kKTile>(0, 0);
    auto p_slice = tp.slice<kKTile, kTileM>(0, 0);
    auto v_probe = tv.slice<64, kKTile>(0, 0);

    auto acc_o0 = op_pv.template get_destination_cooperative_tensor<decltype(p_slice), decltype(v_probe), float>();
    auto acc_o1 = op_pv.template get_destination_cooperative_tensor<decltype(p_slice), decltype(v_probe), float>();
#pragma unroll
    for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
        acc_o0[i] = 0.0f;
        acc_o1[i] = 0.0f;
    }

    float M[8], L[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        M[r] = -INFINITY;
        L[r] = 0.0f;
    }

    for (uint t = 0u; t < ntiles; ++t) {
        const bool blk = (t == nctx);
        const uint j0 = j_begin + t * uint(kKTile);

        // 1. Cooperative 16B coalesced load of K & V (256 uint4s / 128 threads = 2 uint4s per thread!)
#pragma unroll
        for (uint u = 0u; u < 2u; ++u) {
            const uint i = u * 128u + tid;
            const uint key = i >> 4u;      // 0..15
            const uint u4_col = i & 15u;   // 0..15 (8 bfloats each)
            if (blk) {
                if (key < 8u) {
                    const ulong boff = (ulong(g) * 8u + key) * 128u + u4_col * 8u;
                    const float4 ka = *reinterpret_cast<device const float4*>(Kb + boff);
                    const float4 kb = *reinterpret_cast<device const float4*>(Kb + boff + 4u);
                    const float4 va = *reinterpret_cast<device const float4*>(Vb + boff);
                    const float4 vb = *reinterpret_cast<device const float4*>(Vb + boff + 4u);
                    *reinterpret_cast<threadgroup bfloat4*>(&sk[key * 128u + u4_col * 8u]) = bfloat4(ka);
                    *reinterpret_cast<threadgroup bfloat4*>(&sk[key * 128u + u4_col * 8u + 4u]) = bfloat4(kb);
                    *reinterpret_cast<threadgroup bfloat4*>(&sv[key * 128u + u4_col * 8u]) = bfloat4(va);
                    *reinterpret_cast<threadgroup bfloat4*>(&sv[key * 128u + u4_col * 8u + 4u]) = bfloat4(vb);
                } else {
                    *reinterpret_cast<threadgroup uint4*>(&sk[key * 128u + u4_col * 8u]) = uint4(0u);
                    *reinterpret_cast<threadgroup uint4*>(&sv[key * 128u + u4_col * 8u]) = uint4(0u);
                }
            } else {
                const uint j = j0 + key;
                if (j < j_end) {
                    const ulong roff = ulong(j & (DF2_RING_CAP - 1u)) * 128u + u4_col * 8u;
                    *reinterpret_cast<threadgroup uint4*>(&sk[key * 128u + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(Kr + roff);
                    *reinterpret_cast<threadgroup uint4*>(&sv[key * 128u + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(Vr + roff);
                } else {
                    *reinterpret_cast<threadgroup uint4*>(&sk[key * 128u + u4_col * 8u]) = uint4(0u);
                    *reinterpret_cast<threadgroup uint4*>(&sv[key * 128u + u4_col * 8u]) = uint4(0u);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Metal 4 NAX Q[8, 128] x K[16, 128]^T -> S[8, 16]
        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(q_probe), decltype(k_probe), float>();
#pragma unroll
        for (ushort i = 0; i < acc_s.get_capacity(); ++i) acc_s[i] = 0.0f;
#pragma unroll
        for (int d0 = 0; d0 < 128; d0 += kTileK) {
            auto qs = tq.slice<kTileK, kTileM>(d0, 0);
            auto ks = tk.slice<kTileK, kKTile>(d0, 0);
            op_qk.run(qs, ks, acc_s);
        }

#pragma unroll
        for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
            if (!acc_s.is_valid_element(i)) continue;
            const auto idx = acc_s.get_multidimensional_index(i);
            s_sg[uint(idx[1]) * uint(kKTile) + uint(idx[0])] = acc_s[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Online softmax in log2 domain (16 keys -> lanes 0..15 active)
        const uint j = j0 + lane;
        const bool kvalid = (lane < uint(kKTile)) && (blk ? (lane < 8u) : (j < j_end));
        float corr[8];
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const bool vis = kvalid && (blk || (j + (DF2_RING_CAP - 1u) >= p.anchor_pos + r));
            const float val = vis ? s_sg[r * uint(kKTile) + lane] : -INFINITY;
            const float rmax = simd_max(val);
            const float mn = max(M[r], rmax);
            float c = 1.0f;
            float pv = 0.0f;
            if (mn > -INFINITY) {
                c = (M[r] == -INFINITY) ? 0.0f : exp2(M[r] - mn);
                pv = (val == -INFINITY) ? 0.0f : exp2(val - mn);
            }
            const float rsum = simd_sum(pv);
            L[r] = L[r] * c + rsum;
            M[r] = mn;
            corr[r] = c;
            if (lane < uint(kKTile)) sp_sg[r * uint(kKTile) + lane] = bfloat(pv);
        }

#pragma unroll
        for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
            if (!acc_o0.is_valid_element(i)) continue;
            const float cf = corr[uint(acc_o0.get_multidimensional_index(i)[1])];
            acc_o0[i] *= cf;
            acc_o1[i] *= cf;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Metal 4 NAX P[8, 16] x V[16, 128] -> acc_o0, acc_o1
        auto vs0 = tv.slice<64, kKTile>(0, 0);
        auto vs1 = tv.slice<64, kKTile>(64, 0);
        op_pv.run(p_slice, vs0, acc_o0);
        op_pv.run(p_slice, vs1, acc_o1);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Write split-KV partials (convert M from log2 back to natural log for df2_attn_reduce_q8)
#pragma unroll
    for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
        if (!acc_o0.is_valid_element(i)) continue;
        const auto idx = acc_o0.get_multidimensional_index(i);
        const uint r = uint(idx[1]);
        const uint d_in = uint(idx[0]);
        const ulong base = (ulong(split) * DF2_Q_HEADS + h) * 8u + r;
        part_o[base * 128u + d_in] = acc_o0[i];
        part_o[base * 128u + d_in + 64u] = acc_o1[i];
    }
    if (lane == 0u) {
#pragma unroll
        for (uint r = 0u; r < 8u; ++r) {
            const ulong base = (ulong(split) * DF2_Q_HEADS + h) * 8u + r;
            part_ml[base * 2u] = (M[r] == -INFINITY) ? -INFINITY : (M[r] * kLn2);
            part_ml[base * 2u + 1u] = L[r];
        }
    }
}

kernel void df2_attn_reduce_q8(device const float* part_o [[buffer(0)]],
                               device const float* part_ml [[buffer(1)]],
                               device char* attn_q8 [[buffer(2)]],
                               device float* attn_sc [[buffer(3)]],
                               constant Df2AttnParams& p [[buffer(4)]],
                               uint2 tg [[threadgroup_position_in_grid]],
                               ushort lane [[thread_index_in_simdgroup]],
                               ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint h = tg.x;
    const uint r = tg.y;
    const uint d0 = sg * 64u + 2u * lane;
    float mx = -INFINITY;
    for (uint s = 0; s < p.splits; ++s) {
        mx = max(mx, part_ml[((ulong(s) * DF2_Q_HEADS + h) * 8u + r) * 2u]);
    }
    float num0 = 0.0f, num1 = 0.0f, den = 0.0f;
    for (uint s = 0; s < p.splits; ++s) {
        const ulong base = (ulong(s) * DF2_Q_HEADS + h) * 8u + r;
        const float m = part_ml[base * 2u];
        if (m == -INFINITY) continue;
        const float w = exp(m - mx);
        num0 += w * part_o[base * 128u + d0];
        num1 += w * part_o[base * 128u + d0 + 1u];
        den += w * part_ml[base * 2u + 1u];
    }
    const float inv_den = (den > 0.0f) ? (1.0f / den) : 0.0f;
    const uint g_idx = h * 2u + sg;
    sg_quantize64_q8(num0 * inv_den, num1 * inv_den,
                     attn_q8 + ulong(r) * DF2_Q_DIM + g_idx * 64u,
                     attn_sc + ulong(r) * 64u + g_idx, lane);
}

// ============================================================================
// 5. LM Head Top-16 (2-Bit Screen + Exact BF16 Rescore) & Candidate Path Selector
// ============================================================================

kernel void df2_head_screen2b(device const char* hn_q8 [[buffer(0)]],
                              device const float* hn_sc [[buffer(1)]],
                              device const uint4* head_q2 [[buffer(2)]],
                              device const half* head_sc [[buffer(3)]],
                              device uint* sl_ids [[buffer(4)]],
                              constant Df2HeadScreenParams& p [[buffer(5)]],
                              uint group_id [[threadgroup_position_in_grid]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kGroups = DF2_HIDDEN / 64u;
    const uint sg_global = group_id * 4u + sg;
    const uint total_sgs = p.total_groups * 4u;
    const short2 coord = nax_i8_coord(lane);
    const bool active_row = (uint(coord.y) < DF2_DRAFTS);
    const uint m0 = active_row ? (uint(coord.y) + 1u) : 1u;

    constexpr auto desc_set = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply);
    constexpr auto desc_acc = matmul2d_descriptor(kFragM, kFragN, kFragK, false, true, false,
                                                  matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc_set, execution_simdgroup> op_set;
    matmul2d<desc_acc, execution_simdgroup> op_acc;
    auto ct_a = op_acc.template get_left_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto ct_b = op_acc.template get_right_input_cooperative_tensor<int8_t, int8_t, int32_t>();
    auto acc = op_acc.template get_destination_cooperative_tensor<decltype(ct_a), decltype(ct_b), int32_t>();

    float b1 = -INFINITY, b2 = -INFINITY;
    uint i1 = 0xFFFFFFFFu, i2 = 0xFFFFFFFFu;
    const bool top1_only = (p.shortlist_k <= total_sgs);

    for (uint tile = sg_global; tile < p.n_tiles; tile += total_sgs) {
        float cf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const ulong q2_base = ulong(tile) * kGroups * 32u;
        for (uint g = 0; g < kGroups; ++g) {
            const uint4 w = head_q2[q2_base + ulong(g) * 32u + lane];
#pragma unroll
            for (uint t = 0; t < 4u; ++t) {
                const uint shift = 2u * t;
#pragma unroll
                for (uint q = 0; q < 4u; ++q) {
                    const uint bits = (w[q] >> shift) & 0x03030303u;
                    const char4 quad = as_type<char4>(bits << 1u) - char4(3);
                    ct_b[q * 4u + 0u] = quad.x; ct_b[q * 4u + 1u] = quad.y;
                    ct_b[q * 4u + 2u] = quad.z; ct_b[q * 4u + 3u] = quad.w;
                }
                const uint k_off = g * 64u + t * 16u + uint(coord.x);
                const char4 a0 = as_type<char4>(*((device const uint*)(hn_q8 + ulong(m0) * DF2_HIDDEN + k_off)));
                ct_a[0] = a0.x; ct_a[1] = a0.y; ct_a[2] = a0.z; ct_a[3] = a0.w;
                ct_a[4] = 0; ct_a[5] = 0; ct_a[6] = 0; ct_a[7] = 0;
                if (t == 0u) op_set.run(ct_a, ct_b, acc);
                else op_acc.run(ct_a, ct_b, acc);
            }
            const float sa = hn_sc[ulong(m0) * kGroups + g];
            device const half* sp = head_sc + q2_base + ulong(g) * 32u + uint(coord.x);
            const half4 sw0 = *((device const half4*)(sp));
            const half4 sw1 = *((device const half4*)(sp + 16u));
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int e0 = ((c & 4) << 1) | (c & 3);
                const float sw = float((c < 4) ? sw0[c] : sw1[c - 4]);
                cf[c] = fma(sa * sw, float(acc[e0]), cf[c]);
            }
        }
        if (active_row) {
            const uint row_base = tile * 32u + uint(coord.x);
#pragma unroll
            for (uint c = 0; c < 8u; ++c) {
                const uint copy_row = row_base + (c & 3u) + 16u * (c >> 2u);
                const uint tok = screen_token_of(copy_row, p.n_tiles);
                if (tok < p.n_vocab) {
                    const float v = cf[c];
                    if (v > b1) {
                        b2 = b1; i2 = i1;
                        b1 = v;  i1 = tok;
                    } else if (!top1_only && v > b2) {
                        b2 = v;  i2 = tok;
                    }
                }
            }
        }
    }

    if (active_row) {
        const uint d_row = uint(coord.y);
        for (uint pass = 0; pass < 2u; ++pass) {
            const ushort xr = (pass == 0u) ? 1u : 8u;
            const float ov1 = simd_shuffle_xor(b1, xr); const uint oi1 = simd_shuffle_xor(i1, xr);
            const float ov2 = simd_shuffle_xor(b2, xr); const uint oi2 = simd_shuffle_xor(i2, xr);
            if (oi1 != 0xFFFFFFFFu && oi1 != i1 && oi1 != i2) {
                if (ov1 > b1) { b2 = b1; i2 = i1; b1 = ov1; i1 = oi1; }
                else if (!top1_only && ov1 > b2) { b2 = ov1; i2 = oi1; }
            }
            if (!top1_only && oi2 != 0xFFFFFFFFu && oi2 != i1 && oi2 != i2) {
                if (ov2 > b1) { b2 = b1; i2 = i1; b1 = ov2; i1 = oi2; }
                else if (ov2 > b2) { b2 = ov2; i2 = oi2; }
            }
        }
        if (coord.x == 0) {
            if (top1_only) {
                sl_ids[ulong(d_row) * p.shortlist_k + sg_global] = i1;
            } else {
                sl_ids[ulong(d_row) * p.shortlist_k + sg_global * 2u] = i1;
                sl_ids[ulong(d_row) * p.shortlist_k + sg_global * 2u + 1u] = i2;
            }
        }
    }
}

kernel void df2_rescore_bf16(device const float* hn_f32 [[buffer(0)]],
                             device const bfloat* tgt_unembed [[buffer(1)]],
                             device const uint* sl_ids [[buffer(2)]],
                             device float* sl_vals [[buffer(3)]],
                             constant Df2RescoreParams& p [[buffer(4)]],
                             uint2 tg [[threadgroup_position_in_grid]],
                             ushort lane [[thread_index_in_simdgroup]],
                             ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint c_idx = tg.x * 8u + sg;
    const uint d_row = tg.y;
    if (c_idx >= p.shortlist_k || d_row >= DF2_DRAFTS) return;
    const uint tok = sl_ids[ulong(d_row) * p.shortlist_k + c_idx];
    if (tok >= p.n_vocab) {
        if (lane == 0) sl_vals[ulong(d_row) * p.shortlist_k + c_idx] = -INFINITY;
        return;
    }
    device const float4* xp = reinterpret_cast<device const float4*>(hn_f32 + ulong(d_row + 1u) * DF2_HIDDEN);
    device const bfloat4* wp = reinterpret_cast<device const bfloat4*>(tgt_unembed + ulong(tok) * DF2_HIDDEN);
    float acc = 0.0f;
    for (uint i = lane; i < DF2_HIDDEN / 4u; i += 32u) {
        acc += dot(xp[i], float4(wp[i]));
    }
    const float s = simd_sum(acc);
    if (lane == 0) sl_vals[ulong(d_row) * p.shortlist_k + c_idx] = s;
}

kernel void df2_head_exact_bf16(device const float* hn_f32 [[buffer(0)]],
                                device const bfloat* tgt_unembed [[buffer(1)]],
                                device float* exact_logits [[buffer(2)]],
                                constant Df2RescoreParams& p [[buffer(3)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint tok = tg.x * 8u + sg;
    const uint d_row = tg.y;
    if (tok >= p.n_vocab || d_row >= DF2_DRAFTS) return;
    device const float4* xp = reinterpret_cast<device const float4*>(hn_f32 + ulong(d_row + 1u) * DF2_HIDDEN);
    device const bfloat4* wp = reinterpret_cast<device const bfloat4*>(tgt_unembed + ulong(tok) * DF2_HIDDEN);
    float acc = 0.0f;
    for (uint i = lane; i < DF2_HIDDEN / 4u; i += 32u) {
        acc += dot(xp[i], float4(wp[i]));
    }
    const float s = simd_sum(acc);
    if (lane == 0) exact_logits[ulong(d_row) * p.n_vocab + tok] = s;
}

kernel void df2_top16_extract(device const float* vals [[buffer(0)]],
                              device const uint* ids [[buffer(1)]],
                              device int* cand_ids [[buffer(2)]],
                              device float* cand_vals [[buffer(3)]],
                              constant Df2RescoreParams& p [[buffer(4)]],
                              uint d_row [[threadgroup_position_in_grid]],
                              ushort tid [[thread_index_in_threadgroup]],
                              ushort lane [[thread_index_in_simdgroup]],
                              ushort sg [[simdgroup_index_in_threadgroup]]) {
    if (d_row >= DF2_DRAFTS) return;
    const uint n = p.shortlist_k;
    const bool use_ids = (p.pad != 0u);
    device const float* vr = vals + ulong(d_row) * n;
    device const uint* ir = ids + ulong(d_row) * n;

    threadgroup float sv[8];
    threadgroup uint si[8];
    threadgroup float chosen_v[16];
    threadgroup uint chosen_i[16];

    for (uint q = 0; q < DF2_SEL_TOPK; ++q) {
        float bv = -INFINITY;
        uint bi = 0xFFFFFFFFu;
        for (uint k = tid; k < n; k += 256u) {
            const uint id = use_ids ? ir[k] : k;
            if (id >= p.n_vocab) continue;
            bool already = false;
            for (uint p0 = 0; p0 < q; ++p0) {
                if (chosen_i[p0] == id) { already = true; break; }
            }
            if (already) continue;
            const float v = vr[k];
            if (v > bv || (v == bv && id < bi)) {
                bv = v;
                bi = id;
            }
        }
        for (ushort off = 16u; off > 0u; off >>= 1u) {
            const float ov = simd_shuffle_xor(bv, off);
            const uint oi = simd_shuffle_xor(bi, off);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { sv[sg] = bv; si[sg] = bi; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float gv = sv[0]; uint gi = si[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sv[s] > gv || (sv[s] == gv && si[s] < gi)) { gv = sv[s]; gi = si[s]; }
            }
            chosen_v[q] = gv;
            chosen_i[q] = gi;
            cand_vals[d_row * DF2_SEL_TOPK + q] = gv;
            cand_ids[d_row * DF2_SEL_TOPK + q] = int(gi);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void df2_sel_hidden_proj(device const float* hn_f32 [[buffer(0)]],
                                device const bfloat* hidden_proj [[buffer(1)]],
                                device float* sel_out [[buffer(2)]],
                                uint2 tg [[threadgroup_position_in_grid]],
                                ushort lane [[thread_index_in_simdgroup]],
                                ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint d = tg.x * 8u + sg;
    const uint p_idx = tg.y;
    if (d >= DF2_SEL_RANK || p_idx >= DF2_DRAFTS) return;
    device const float4* xp = reinterpret_cast<device const float4*>(hn_f32 + ulong(p_idx + 1u) * DF2_HIDDEN);
    device const bfloat4* wp = reinterpret_cast<device const bfloat4*>(hidden_proj + ulong(d) * DF2_HIDDEN);
    float acc = 0.0f;
    for (uint i = lane; i < DF2_HIDDEN / 4u; i += 32u) {
        acc += dot(xp[i], float4(wp[i]));
    }
    const float s = simd_sum(acc);
    if (lane == 0) sel_out[ulong(p_idx) * DF2_SEL_RANK + d] = s;
}

kernel void df2_selector_lattice(device const int* cand_ids [[buffer(0)]],
                                 device const float* cand_vals [[buffer(1)]],
                                 device const float* sel [[buffer(2)]],
                                 device const bfloat* cbA [[buffer(3)]],
                                 device const bfloat* cbB [[buffer(4)]],
                                 device float* edge_scores [[buffer(5)]],
                                 constant Df2LatticeParams& p [[buffer(6)]],
                                 uint2 tg [[threadgroup_position_in_grid]],
                                 uint2 ntgs [[threadgroups_per_grid]],
                                 ushort lane [[thread_index_in_simdgroup]],
                                 ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint pp = tg.x;
    const uint ntask = (pp == 0u) ? 16u : 256u;
    device const float* s = sel + ulong(pp) * DF2_SEL_RANK + ulong(lane) * 8u;
    const float4 s0 = *(device const float4*)s;
    const float4 s1 = *(device const float4*)(s + 4u);

    for (uint t = tg.y * 8u + sg; t < ntask; t += 8u * ntgs.y) {
        const uint j = t >> 4u;
        const uint k = t & 15u;
        const uint pred = (pp == 0u) ? p.anchor : uint(cand_ids[(pp - 1u) * 16u + j]);
        const uint succ = uint(cand_ids[pp * 16u + k]);
        device const bfloat* a = cbA + ulong(pred) * DF2_SEL_RANK + ulong(lane) * 8u;
        device const bfloat* b = cbB + ulong(succ) * DF2_SEL_RANK + ulong(lane) * 8u;
        const float4 a0 = float4(*(device const bfloat4*)a);
        const float4 a1 = float4(*(device const bfloat4*)(a + 4u));
        const float4 b0 = float4(*(device const bfloat4*)b);
        const float4 b1 = float4(*(device const bfloat4*)(b + 4u));
        const float corr = simd_sum(dot(a0 * s0, b0) + dot(a1 * s1, b1));
        if (lane == 0) {
            const float raw = cand_vals[pp * 16u + k] + corr;
            const float capped = (p.softcap > 0.0f) ? (p.softcap * tanh(raw / p.softcap)) : raw;
            edge_scores[pp * 256u + j * 16u + k] = capped;
        }
    }
}
