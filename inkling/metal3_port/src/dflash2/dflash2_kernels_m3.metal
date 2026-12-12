#pragma clang fp reassociate(off)
#include "dflash2_abi.h"

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

namespace {

inline short2 nax_i8_coord(ushort lane) {
    const short qid = lane >> 2;
    return short2(((qid & 2) | (lane & 1)) * 4, (qid & 4) | ((lane >> 1) & 3));
}

// Exact integer MMA via Metal 3.2 simdgroup_matrix:
// A_half[8 x 16] (exact int8->half) * B_half[32 x 16]^T (exact int8->half) -> acc[4] (exact int32 in float)
inline void df2_sg_mma_8x32_k16(
    threadgroup const half* a_tile,
    threadgroup const half* b_tile,
    thread simdgroup_float8x8 acc[4]) {
    simdgroup_half8x8 ma;
    simdgroup_half8x8 mb[4];
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
        simdgroup_load(ma, a_tile + k, 16);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_load(mb[n], b_tile + n * 8 * 16 + k, 16, ulong2(0, 0), true);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_multiply_accumulate(acc[n], ma, mb[n], acc[n]);
        }
    }
}

inline void df2_sg_mma_16x32_k16(
    threadgroup const half* a_tile,
    threadgroup const half* b_tile,
    thread simdgroup_float8x8 acc0[4],
    thread simdgroup_float8x8 acc1[4]) {
    simdgroup_half8x8 ma0, ma1;
    simdgroup_half8x8 mb[4];
#pragma unroll
    for (int k = 0; k < 16; k += 8) {
        simdgroup_load(ma0, a_tile + k, 16);
        simdgroup_load(ma1, a_tile + 8 * 16 + k, 16);
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_load(mb[n], b_tile + n * 8 * 16 + k, 16, ulong2(0, 0), true);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_multiply_accumulate(acc0[n], ma0, mb[n], acc0[n]);
            simdgroup_multiply_accumulate(acc1[n], ma1, mb[n], acc1[n]);
        }
    }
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

    // 10 KiB per TG: a[4][16*16] (2 KiB) + b[4][32*16] (4 KiB) + c[4][8*32] (4 KiB)
    threadgroup half a_stage[4][16 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float c_stage[4][8 * 32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = c_stage[sg];

    float cf[16];
#pragma unroll
    for (uint r = 0u; r < 16u; ++r) cf[r] = 0.0f;

    const uint m0 = row_base + min(uint(coord.y), mb - 1u);
    const uint m1 = row_base + min(uint(coord.y) + 8u, mb - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = g_begin; g < g_end; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 w0 = w_q6[goff + lane];
        const uint4 w1 = w_q6[goff + 32u + lane];
        const uint4 w2 = w_q6[goff + 64u + lane];

        simdgroup_float8x8 acc0[4];
        simdgroup_float8x8 acc1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((w2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);
            if (mb > 8u) {
                const char4 a1 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m1) * p.k_in + k_off)));
                *reinterpret_cast<threadgroup half4*>(&my_a[(uint(coord.y) + 8u) * 16u + uint(coord.x)]) = half4(a1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (mb > 8u) {
                df2_sg_mma_16x32_k16(my_a, my_b, acc0, acc1);
            } else {
                df2_sg_mma_8x32_k16(my_a, my_b, acc0);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sw = float(w_sc[s_tile_base + ulong(g) * 32u + lane]);
#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc0[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint mb0 = min(8u, mb);
        for (uint r = 0u; r < mb0; ++r) {
            const float sa = x_sc[ulong(row_base + r) * n_groups + g];
            cf[r] = fma(sa * sw, my_c[r * 32u + lane], cf[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (mb > 8u) {
#pragma unroll
            for (int n = 0; n < 4; ++n) simdgroup_store(acc1[n], my_c + n * 8, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 8u; r < mb; ++r) {
                const float sa = x_sc[ulong(row_base + r) * n_groups + g];
                cf[r] = fma(sa * sw, my_c[(r - 8u) * 32u + lane], cf[r]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col = col_base + lane;
    if (col < p.n_out) {
        if (p.splits == 1u) {
            for (uint r = 0u; r < mb; ++r) {
                out[ulong(row_base + r) * p.out_stride + p.out_offset + col] = cf[r];
            }
        } else {
            const ulong split_base = ulong(split) * p.rows * p.n_out;
            for (uint r = 0u; r < mb; ++r) {
                partials[split_base + ulong(row_base + r) * p.n_out + col] = cf[r];
            }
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c[4][8*32] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float c_stage[4][8 * 32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = c_stage[sg];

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

        simdgroup_float8x8 acc_g[4];
        simdgroup_float8x8 acc_u[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_g[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);

            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((gw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_g);
            simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((uw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float gsw = float(gate_sc[s_tile_base + ulong(g) * 32u + lane]);
        const float usw = float(up_sc[s_tile_base + ulong(g) * 32u + lane]);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_g[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fg[r] = fma(sa * gsw, my_c[r * 32u + lane], fg[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_u[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fu[r] = fma(sa * usw, my_c[r * 32u + lane], fu[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint col = col_base + lane;
    if (col < p.n_out) {
        const ulong split_base = ulong(split) * p.rows * p.n_out;
        for (uint r = 0u; r < p.rows; ++r) {
            const ulong o = split_base + ulong(r) * p.n_out + col;
            p_gate[o] = fg[r];
            p_up[o] = fu[r];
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

    // 10 KiB per TG: a[4][16*16] (2 KiB) + b[4][32*16] (4 KiB) + c[4][8*32] (4 KiB)
    threadgroup half a_stage[4][16 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float c_stage[4][8 * 32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = c_stage[sg];

    float cf[16];
#pragma unroll
    for (uint r = 0u; r < 16u; ++r) cf[r] = 0.0f;

    const uint m0 = row_base + min(uint(coord.y), mb - 1u);
    const uint m1 = row_base + min(uint(coord.y) + 8u, mb - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 64u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = g_begin; g < g_end; ++g) {
        const ulong goff = w_tile_base + ulong(g) * 64u;
        const uint4 w0 = w_q4[goff + lane];
        const uint4 w1 = w_q4[goff + 32u + lane];

        simdgroup_float8x8 acc0[4];
        simdgroup_float8x8 acc1[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc0[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc1[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);
            if (mb > 8u) {
                const char4 a1 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m1) * p.k_in + k_off)));
                *reinterpret_cast<threadgroup half4*>(&my_a[(uint(coord.y) + 8u) * 16u + uint(coord.x)]) = half4(a1);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (mb > 8u) {
                df2_sg_mma_16x32_k16(my_a, my_b, acc0, acc1);
            } else {
                df2_sg_mma_8x32_k16(my_a, my_b, acc0);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sw = float(w_sc[s_tile_base + ulong(g) * 32u + lane]);
#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc0[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint mb0 = min(8u, mb);
        for (uint r = 0u; r < mb0; ++r) {
            const float sa = x_sc[ulong(row_base + r) * n_groups + g];
            cf[r] = fma(sa * sw, my_c[r * 32u + lane], cf[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (mb > 8u) {
#pragma unroll
            for (int n = 0; n < 4; ++n) simdgroup_store(acc1[n], my_c + n * 8, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 8u; r < mb; ++r) {
                const float sa = x_sc[ulong(row_base + r) * n_groups + g];
                cf[r] = fma(sa * sw, my_c[(r - 8u) * 32u + lane], cf[r]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint col = col_base + lane;
    if (col < p.n_out) {
        if (p.splits == 1u) {
            for (uint r = 0u; r < mb; ++r) {
                out[ulong(row_base + r) * p.out_stride + p.out_offset + col] = cf[r];
            }
        } else {
            const ulong split_base = ulong(split) * p.rows * p.n_out;
            for (uint r = 0u; r < mb; ++r) {
                partials[split_base + ulong(row_base + r) * p.n_out + col] = cf[r];
            }
        }
    }
}

// High-occupancy In-TG 4-SG Split-K Q4G64 Metal 3.2 simdgroup_matrix for M <= 8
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c_or_red[4][8][32] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float red[4][8][32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = &red[sg][0][0];

    float cf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 64u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong goff = w_tile_base + ulong(g) * 64u;
        const uint4 w0 = w_q4[goff + lane];
        const uint4 w1 = w_q4[goff + 32u + lane];

        simdgroup_float8x8 acc[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sw = float(w_sc[s_tile_base + ulong(g) * 32u + lane]);
#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            cf[r] = fma(sa * sw, my_c[r * 32u + lane], cf[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < p.rows; ++r) {
        red[sg][r][lane] = cf[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_base + lane < p.n_out) {
        for (uint r = sg; r < p.rows; r += 4u) {
            const float s = red[0][r][lane] + red[1][r][lane] + red[2][r][lane] + red[3][r][lane];
            out[ulong(r) * p.out_stride + p.out_offset + col_base + lane] = s;
        }
    }
}

// Fused Q4G64 Gate+Up SwiGLU -> Direct Q8G64 Quantize via Metal 3.2 simdgroup_matrix.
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c_or_act[8][128] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float s_act[8][128];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = (&s_act[0][0]) + sg * (8u * 32u);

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

        simdgroup_float8x8 acc_g[4];
        simdgroup_float8x8 acc_u[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_g[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);

            const uint shift4 = 4u * (t & 1u);
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_g);
            simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const char4 quad = as_type<char4>(lo) - char4(8);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float gsw = float(gate_sc[s_tile_base + ulong(g) * 32u + lane]);
        const float usw = float(up_sc[s_tile_base + ulong(g) * 32u + lane]);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_g[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fg[r] = fma(sa * gsw, my_c[r * 32u + lane], fg[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_u[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fu[r] = fma(sa * usw, my_c[r * 32u + lane], fu[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < p.rows; ++r) {
        s_act[r][sg * 32u + lane] = siluf(fg[r]) * fu[r];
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

// High-occupancy In-TG 4-SG Split-K Q6G64 Metal 3.2 simdgroup_matrix for M <= 8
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c_or_red[4][8][32] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float red[4][8][32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = &red[sg][0][0];

    float cf[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    const uint m0 = min(uint(coord.y), p.rows - 1u);
    const ulong w_tile_base = ulong(tile_n) * n_groups * 96u;
    const ulong s_tile_base = ulong(tile_n) * n_groups * 32u;

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong goff = w_tile_base + ulong(g) * 96u;
        const uint4 w0 = w_q6[goff + lane];
        const uint4 w1 = w_q6[goff + 32u + lane];
        const uint4 w2 = w_q6[goff + 64u + lane];

        simdgroup_float8x8 acc[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? w0[q] : w1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((w2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float sw = float(w_sc[s_tile_base + ulong(g) * 32u + lane]);
#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            cf[r] = fma(sa * sw, my_c[r * 32u + lane], cf[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < p.rows; ++r) {
        red[sg][r][lane] = cf[r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (col_base + lane < p.n_out) {
        for (uint r = sg; r < p.rows; r += 4u) {
            const float s = red[0][r][lane] + red[1][r][lane] + red[2][r][lane] + red[3][r][lane];
            out[ulong(r) * p.out_stride + p.out_offset + col_base + lane] = s;
        }
    }
}

// Fused Q6G64 Gate+Up SwiGLU -> Direct Q8G64 Quantize via Metal 3.2 simdgroup_matrix.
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c_or_act[8][128] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float s_act[8][128];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = (&s_act[0][0]) + sg * (8u * 32u);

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

        simdgroup_float8x8 acc_g[4];
        simdgroup_float8x8 acc_u[4];
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_g[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_u[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }

#pragma unroll
        for (uint t = 0u; t < 4u; ++t) {
            const uint k_off = g * 64u + t * 16u + uint(coord.x);
            const char4 a0 = as_type<char4>(*((device const uint*)(x_q8 + ulong(m0) * p.k_in + k_off)));
            *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);

            const uint shift4 = 4u * (t & 1u);
            const uint shift2 = 2u * t;
#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? gw0[q] : gw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((gw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_g);
            simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const uint lo = (((t < 2u) ? uw0[q] : uw1[q]) >> shift4) & 0x0f0f0f0fu;
                const uint hi = ((uw2[q] >> shift2) & 0x03030303u) << 4u;
                const char4 quad = as_type<char4>(lo | hi) - char4(32);
                *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            df2_sg_mma_8x32_k16(my_a, my_b, acc_u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float gsw = float(gate_sc[s_tile_base + ulong(g) * 32u + lane]);
        const float usw = float(up_sc[s_tile_base + ulong(g) * 32u + lane]);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_g[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fg[r] = fma(sa * gsw, my_c[r * 32u + lane], fg[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

#pragma unroll
        for (int n = 0; n < 4; ++n) simdgroup_store(acc_u[n], my_c + n * 8, 32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < p.rows; ++r) {
            const float sa = x_sc[ulong(r) * n_groups + g];
            fu[r] = fma(sa * usw, my_c[r * 32u + lane], fu[r]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < p.rows; ++r) {
        s_act[r][sg * 32u + lane] = siluf(fg[r]) * fu[r];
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
    constexpr uint TK = 16u, KLD = 129u;
    threadgroup float qs[4 * 8 * 128];
    threadgroup float ks[TK * KLD];
    threadgroup float ps[4 * 8 * TK];

    const uint split = tg.x;
    const uint g = tg.y;
    const uint h = g * 4u + sg;

    for (uint i = tid; i < 4u * 8u * 128u; i += 128u) {
        qs[i] = Q[ulong(g) * 4u * 1024u + i];
    }

    const uint total_ctx = (p.anchor_pos > p.lo) ? (p.anchor_pos - p.lo) : 0u;
    const uint chunk = ((total_ctx + p.splits - 1u) / p.splits + 15u) & ~15u;
    const uint j_begin = p.lo + split * chunk;
    const uint j_end = min(j_begin + chunk, p.anchor_pos);
    const uint nctx = (j_end > j_begin) ? ((j_end - j_begin + TK - 1u) / TK) : 0u;
    const bool is_last = (split + 1u == p.splits);
    const uint ntiles = nctx + (is_last ? 1u : 0u);

    device const bfloat* Kr = ring_k + ulong(g) * DF2_RING_CAP * 128u;
    device const bfloat* Vr = ring_v + ulong(g) * DF2_RING_CAP * 128u;

    const uint rg = lane >> 4u;
    const uint kl = lane & 15u;
    float M[8], L[8];
    float4 O[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) {
        M[r] = -INFINITY;
        L[r] = 0.0f;
        O[r] = float4(0.0f);
    }

    const threadgroup float* qh = qs + sg * 1024u;
    threadgroup float* pw = ps + sg * 8u * TK;

    for (uint t = 0; t < ntiles; ++t) {
        const bool blk = (t == nctx);
        const uint j0 = j_begin + t * TK;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            const uint key = tid >> 3u;
            const uint d0 = (tid & 7u) * 16u;
            threadgroup float* kd = ks + key * KLD + d0;
            if (blk) {
                for (int i = 0; i < 4; ++i) {
                    const float4 v = (key < 8u) ? *(device const float4*)(Kb + (g * 8u + key) * 128u + d0 + 4u * i) : float4(0.0f);
                    kd[4 * i + 0] = v.x; kd[4 * i + 1] = v.y; kd[4 * i + 2] = v.z; kd[4 * i + 3] = v.w;
                }
            } else {
                const uint j = j0 + key;
                for (int i = 0; i < 4; ++i) {
                    const float4 v = (j < j_end) ? float4(*(device const bfloat4*)(Kr + (j & (DF2_RING_CAP - 1u)) * 128u + d0 + 4u * i))
                                                 : float4(0.0f);
                    kd[4 * i + 0] = v.x; kd[4 * i + 1] = v.y; kd[4 * i + 2] = v.z; kd[4 * i + 3] = v.w;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float sc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        const threadgroup float* kk = ks + kl * KLD;
        const threadgroup float* q0 = qh + (4u * rg) * 128u;
        for (uint d = 0; d < 128u; d += 4u) {
            const float4 kv = float4(kk[d], kk[d + 1u], kk[d + 2u], kk[d + 3u]);
            for (int i = 0; i < 4; ++i) sc[i] += dot(kv, *(const threadgroup float4*)(q0 + i * 128u + d));
        }
        const uint j = j0 + kl;
        const bool kvalid = blk ? (kl < 8u) : (j < j_end);
        for (int i = 0; i < 4; ++i) {
            const uint r = 4u * rg + uint(i);
            const bool vis = kvalid && (blk || (j + (DF2_RING_CAP - 1u) >= p.anchor_pos + r));
            sc[i] = vis ? (sc[i] * p.scale) : -INFINITY;
        }
        float tm[4], tmo[4];
        for (int i = 0; i < 4; ++i) {
            float v = sc[i];
            v = max(v, simd_shuffle_xor(v, 8u));
            v = max(v, simd_shuffle_xor(v, 4u));
            v = max(v, simd_shuffle_xor(v, 2u));
            v = max(v, simd_shuffle_xor(v, 1u));
            tm[i] = v;
            tmo[i] = simd_shuffle_xor(v, 16u);
        }
        float mnew[8], alpha[8];
        for (int r = 0; r < 8; ++r) {
            const uint i = uint(r) & 3u;
            const bool own = (uint(r) >> 2u) == rg;
            const float tmax = own ? tm[i] : tmo[i];
            mnew[r] = max(M[r], tmax);
            alpha[r] = (mnew[r] == -INFINITY) ? 1.0f : exp(M[r] - mnew[r]);
        }
        float pe[4];
        for (int i = 0; i < 4; ++i) {
            const float mr = rg ? mnew[4 + i] : mnew[i];
            pe[i] = (sc[i] == -INFINITY) ? 0.0f : exp(sc[i] - mr);
            pw[(4u * rg + uint(i)) * TK + kl] = pe[i];
        }
        float ts[4], tso[4];
        for (int i = 0; i < 4; ++i) {
            float v = pe[i];
            v += simd_shuffle_xor(v, 8u);
            v += simd_shuffle_xor(v, 4u);
            v += simd_shuffle_xor(v, 2u);
            v += simd_shuffle_xor(v, 1u);
            ts[i] = v;
            tso[i] = simd_shuffle_xor(v, 16u);
        }
        for (int r = 0; r < 8; ++r) {
            const uint i = uint(r) & 3u;
            const bool own = (uint(r) >> 2u) == rg;
            L[r] = L[r] * alpha[r] + (own ? ts[i] : tso[i]);
            M[r] = mnew[r];
            O[r] *= alpha[r];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint nk = blk ? 8u : min(TK, j_end - j0);
        for (uint kq = 0; kq < nk; ++kq) {
            const float4 v = blk ? *(device const float4*)(Vb + (g * 8u + kq) * 128u + 4u * lane)
                                 : float4(*(device const bfloat4*)(Vr + ((j0 + kq) & (DF2_RING_CAP - 1u)) * 128u + 4u * lane));
            for (int r = 0; r < 8; ++r) O[r] += pw[r * TK + kq] * v;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (int r = 0; r < 8; ++r) {
        const ulong base = (ulong(split) * DF2_Q_HEADS + h) * 8u + uint(r);
        *(device float4*)(part_o + base * 128u + 4u * lane) = O[r];
        if (lane == 0) {
            part_ml[base * 2u] = M[r];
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

    // 9 KiB per TG: a[4][8*16] (1 KiB) + b[4][32*16] (4 KiB) + c[4][8*32] (4 KiB)
    threadgroup half a_stage[4][8 * 16];
    threadgroup half b_stage[4][32 * 16];
    threadgroup float c_stage[4][8 * 32];
    threadgroup half* my_a = a_stage[sg];
    threadgroup half* my_b = b_stage[sg];
    threadgroup float* my_c = c_stage[sg];

    float b1[DF2_DRAFTS], b2[DF2_DRAFTS];
    uint i1[DF2_DRAFTS], i2[DF2_DRAFTS];
#pragma unroll
    for (uint d = 0u; d < DF2_DRAFTS; ++d) {
        b1[d] = -INFINITY; b2[d] = -INFINITY;
        i1[d] = 0xFFFFFFFFu; i2[d] = 0xFFFFFFFFu;
    }
    const bool top1_only = (p.shortlist_k <= total_sgs);

    for (uint tile = sg_global; tile < p.n_tiles; tile += total_sgs) {
        float cf[DF2_DRAFTS] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        const ulong q2_base = ulong(tile) * kGroups * 32u;
        for (uint g = 0u; g < kGroups; ++g) {
            const uint4 w = head_q2[q2_base + ulong(g) * 32u + lane];
            simdgroup_float8x8 acc[4];
#pragma unroll
            for (int n = 0; n < 4; ++n) acc[n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

#pragma unroll
            for (uint t = 0u; t < 4u; ++t) {
                const uint shift = 2u * t;
#pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    const uint bits = (w[q] >> shift) & 0x03030303u;
                    const char4 quad = as_type<char4>(bits << 1u) - char4(3);
                    *reinterpret_cast<threadgroup half4*>(&my_b[(uint(coord.y) + 8u * q) * 16u + uint(coord.x)]) = half4(quad);
                }
                const uint k_off = g * 64u + t * 16u + uint(coord.x);
                const char4 a0 = as_type<char4>(*((device const uint*)(hn_q8 + ulong(m0) * DF2_HIDDEN + k_off)));
                *reinterpret_cast<threadgroup half4*>(&my_a[uint(coord.y) * 16u + uint(coord.x)]) = half4(a0);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                df2_sg_mma_8x32_k16(my_a, my_b, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const float sw = float(head_sc[q2_base + ulong(g) * 32u + lane]);
#pragma unroll
            for (int n = 0; n < 4; ++n) simdgroup_store(acc[n], my_c + n * 8, 32);
            simdgroup_barrier(mem_flags::mem_threadgroup);
#pragma unroll
            for (uint d = 0u; d < DF2_DRAFTS; ++d) {
                const float sa = hn_sc[ulong(d + 1u) * kGroups + g];
                cf[d] = fma(sa * sw, my_c[d * 32u + lane], cf[d]);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint copy_row = tile * 32u + lane;
        const uint tok = screen_token_of(copy_row, p.n_tiles);
        if (tok < p.n_vocab) {
#pragma unroll
            for (uint d = 0u; d < DF2_DRAFTS; ++d) {
                const float v = cf[d];
                if (v > b1[d]) {
                    b2[d] = b1[d]; i2[d] = i1[d];
                    b1[d] = v;     i1[d] = tok;
                } else if (!top1_only && v > b2[d]) {
                    b2[d] = v;     i2[d] = tok;
                }
            }
        }
    }

    // Reduce top-2 across all 32 lanes per draft row d = 0..6
#pragma unroll
    for (uint d = 0u; d < DF2_DRAFTS; ++d) {
        float rb1 = b1[d], rb2 = b2[d];
        uint ri1 = i1[d], ri2 = i2[d];
        for (ushort xr = 16u; xr > 0u; xr >>= 1u) {
            const float ov1 = simd_shuffle_xor(rb1, xr); const uint oi1 = simd_shuffle_xor(ri1, xr);
            const float ov2 = simd_shuffle_xor(rb2, xr); const uint oi2 = simd_shuffle_xor(ri2, xr);
            if (oi1 != 0xFFFFFFFFu && oi1 != ri1 && oi1 != ri2) {
                if (ov1 > rb1) { rb2 = rb1; ri2 = ri1; rb1 = ov1; ri1 = oi1; }
                else if (!top1_only && ov1 > rb2) { rb2 = ov1; ri2 = oi1; }
            }
            if (!top1_only && oi2 != 0xFFFFFFFFu && oi2 != ri1 && oi2 != ri2) {
                if (ov2 > rb1) { rb2 = rb1; ri2 = ri1; rb1 = ov2; ri1 = oi2; }
                else if (ov2 > rb2) { rb2 = ov2; ri2 = oi2; }
            }
        }
        if (lane == 0u) {
            if (top1_only) {
                sl_ids[ulong(d) * p.shortlist_k + sg_global] = ri1;
            } else {
                sl_ids[ulong(d) * p.shortlist_k + sg_global * 2u] = ri1;
                sl_ids[ulong(d) * p.shortlist_k + sg_global * 2u + 1u] = ri2;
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
