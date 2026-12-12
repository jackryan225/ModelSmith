#pragma once

#include <metal_stdlib>
#include <metal_simdgroup_matrix>
using namespace metal;

#include "metal/common.h"

// ============================================================================
// Metal 3.2 (simdgroup_matrix) Shared Helpers for ModelSmith Fallback Port
// Compatible with Apple7+ (M1 / M2 / M3 / M4 / M5) on macOS 15.0+ (-std=metal3.2)
// ============================================================================

inline void m3_bf16_u4_to_h4x2(uint4 v, threadgroup half4* dst) {
    const float2 f0 = bf16x2_to_f32(v.x);
    const float2 f1 = bf16x2_to_f32(v.y);
    const float2 f2 = bf16x2_to_f32(v.z);
    const float2 f3 = bf16x2_to_f32(v.w);
    dst[0] = half4(half(f0.x), half(f0.y), half(f1.x), half(f1.y));
    dst[1] = half4(half(f2.x), half(f2.y), half(f3.x), half(f3.y));
}

inline void m3_bf16_u2_to_h4(uint2 v, threadgroup half4* dst) {
    const float2 f0 = bf16x2_to_f32(v.x);
    const float2 f1 = bf16x2_to_f32(v.y);
    dst[0] = half4(half(f0.x), half(f0.y), half(f1.x), half(f1.y));
}

// 1 simdgroup (32 lanes) stages [kRows x 32] BF16 -> threadgroup half[kRows * 32].
// kRows must be a multiple of 8 (8, 16, or 32). K must be a multiple of 32.
template <uint kRows>
inline void m3_stage_bf16_sg(
    device const bfloat* src_base,
    uint row0,
    uint max_rows,
    uint k0,
    uint K,
    threadgroup half* dst,
    uint lane) {
    const uint c8 = lane & 3u;     // 0..3 (each uint4 = 8 bfloats)
    const uint r_base = lane >> 2u; // 0..7
    const uint k_u4 = k0 >> 3u;
    const uint K_u4 = K >> 3u;
    device const uint4* src_u4 = reinterpret_cast<device const uint4*>(src_base);

#pragma unroll
    for (uint rb = 0u; rb < kRows; rb += 8u) {
        const uint r_loc = rb + r_base;
        const uint r_abs = row0 + r_loc;
        threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + r_loc * 32u + c8 * 8u);
        if (r_abs < max_rows) {
            const uint4 v = src_u4[ulong(r_abs) * K_u4 + k_u4 + c8];
            m3_bf16_u4_to_h4x2(v, d4);
        } else {
            d4[0] = half4(0.0h);
            d4[1] = half4(0.0h);
        }
    }
}

// 4 simdgroups (128 threads) collaboratively stage [16 x 32] BF16 -> threadgroup half[16 * 32].
inline void m3_stage_bf16_16x32_tg128(
    device const bfloat* src_base,
    uint row0,
    uint max_rows,
    uint k0,
    uint K,
    threadgroup half* dst,
    uint tid) {
    // 16 * 32 = 512 bfloats = 128 uint2 -> 1 uint2 (4 bfloats) per thread!
    const uint r_loc = tid >> 3u;  // 0..15
    const uint c4 = tid & 7u;      // 0..7
    const uint r_abs = row0 + r_loc;
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + r_loc * 32u + c4 * 4u);
    if (r_abs < max_rows) {
        device const uint2* src_u2 = reinterpret_cast<device const uint2*>(src_base);
        const uint2 v = src_u2[ulong(r_abs) * (K >> 2u) + (k0 >> 2u) + c4];
        m3_bf16_u2_to_h4(v, d4);
    } else {
        d4[0] = half4(0.0h);
    }
}

// 4 simdgroups (128 threads) collaboratively stage [kRows x 32] BF16 -> threadgroup half[kRows * 32].
// kRows = 16 (1 uint2/thread), 32 (1 uint4/thread), or 64 (2 uint4/thread).
template <uint kRows>
inline void m3_stage_bf16_tg128(
    device const bfloat* src_base,
    uint row0,
    uint max_rows,
    uint k0,
    uint K,
    threadgroup half* dst,
    uint tid) {
    // kRows == 32 or 64: 1 or 2 uint4 (8 bfloats) per thread!
    const uint c8 = tid & 3u;      // 0..3
    const uint r_base = tid >> 2u; // 0..31
    const uint k_u4 = k0 >> 3u;
    const uint K_u4 = K >> 3u;
    device const uint4* src_u4 = reinterpret_cast<device const uint4*>(src_base);
#pragma unroll
    for (uint rb = 0u; rb < kRows; rb += 32u) {
        const uint r_loc = rb + r_base;
        const uint r_abs = row0 + r_loc;
        threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + r_loc * 32u + c8 * 8u);
        if (r_abs < max_rows) {
            const uint4 v = src_u4[ulong(r_abs) * K_u4 + k_u4 + c8];
            m3_bf16_u4_to_h4x2(v, d4);
        } else {
            d4[0] = half4(0.0h);
            d4[1] = half4(0.0h);
        }
    }
}

template <>
inline void m3_stage_bf16_tg128<16u>(
    device const bfloat* src_base,
    uint row0,
    uint max_rows,
    uint k0,
    uint K,
    threadgroup half* dst,
    uint tid) {
    m3_stage_bf16_16x32_tg128(src_base, row0, max_rows, k0, K, dst, tid);
}

// 2 simdgroups (64 threads) collaboratively stage [16 x 32] BF16 -> threadgroup half[16 * 32].
inline void m3_stage_bf16_16x32_tg64(
    device const bfloat* src_base,
    uint row0,
    uint max_rows,
    uint k0,
    uint K,
    threadgroup half* dst,
    uint tid) {
    // 16 * 32 = 512 bfloats = 64 uint4 -> 1 uint4 (8 bfloats) per thread!
    const uint c8 = tid & 3u;      // 0..3
    const uint r_loc = tid >> 2u;  // 0..15
    const uint r_abs = row0 + r_loc;
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst + r_loc * 32u + c8 * 8u);
    if (r_abs < max_rows) {
        device const uint4* src_u4 = reinterpret_cast<device const uint4*>(src_base);
        const uint4 v = src_u4[ulong(r_abs) * (K >> 3u) + (k0 >> 3u) + c8];
        m3_bf16_u4_to_h4x2(v, d4);
    } else {
        d4[0] = half4(0.0h);
        d4[1] = half4(0.0h);
    }
}

// Wrapper struct avoids Apple Metal 3.2 compiler bug when decaying 2D arrays
// of simdgroup_matrix<float, 8, 8> to pointer parameters across helper calls.
template <int kMTiles>
struct M3Acc {
    simdgroup_float8x8 v[kMTiles][4];
    inline __attribute__((always_inline)) void zero() thread {
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                v[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            }
        }
    }
};

// Core simdgroup_matrix MMA tile: C[M_TILES*8, 32] += A[M_TILES*8, 32] @ B[32, 32]^T
// A is row-major [M, 32] (stride 32), B is row-major [32, 32] (stride 32, loaded transposed).
template <int kMTiles>
inline __attribute__((always_inline)) void m3_sg_mma_mx32_k32(
    threadgroup const half* a_tile,
    threadgroup const half* b_tile,
    thread M3Acc<kMTiles>& acc) {
    simdgroup_half8x8 ma[kMTiles];
    simdgroup_half8x8 mb[4];
#pragma unroll
    for (int k = 0; k < 32; k += 8) {
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            simdgroup_load(ma[m], a_tile + m * 8 * 32 + k, 32);
        }
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_load(mb[n], b_tile + n * 8 * 32 + k, 32, ulong2(0, 0), true);
        }
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                simdgroup_multiply_accumulate(acc.v[m][n], ma[m], mb[n], acc.v[m][n]);
            }
        }
    }
}

// Store a [kMTiles*8, 32] accumulator tile into threadgroup float[kMTiles*8 * 32].
template <int kMTiles>
inline __attribute__((always_inline)) void m3_sg_store_tg(
    thread const M3Acc<kMTiles>& acc,
    threadgroup float* dst) {
#pragma unroll
    for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_store(acc.v[m][n], dst + m * 8 * 32 + n * 8, 32);
        }
    }
}

// Store a [kMTiles*8, 32] accumulator tile to device float* y with bounds checks.
// Uses direct simdgroup_store on interior tiles, and per-SG TG staging on boundary tiles.
template <int kMTiles>
inline __attribute__((always_inline)) void m3_sg_store_device(
    thread const M3Acc<kMTiles>& acc,
    device float* y,
    uint row0,
    uint col0,
    uint M,
    uint N,
    uint out_stride,
    uint out_col_off,
    threadgroup float* sg_tmp_8x32,
    uint lane) {
    constexpr uint kTileM = uint(kMTiles * 8);
    if (row0 + kTileM <= M && col0 + 32u <= N) {
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
            device float* dst_m = y + ulong(row0 + uint(m * 8)) * out_stride + out_col_off + col0;
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                simdgroup_store(acc.v[m][n], dst_m + uint(n * 8), out_stride);
            }
        }
    } else {
        // Boundary tile: flush 8 rows at a time via 1 KiB per-SG TG buffer (coalesced 32-lane stores!)
        const uint c = col0 + lane;
        const bool live_c = (c < N);
#pragma unroll
        for (int m = 0; m < kMTiles; ++m) {
#pragma unroll
            for (int n = 0; n < 4; ++n) {
                simdgroup_store(acc.v[m][n], sg_tmp_8x32 + n * 8, 32);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (live_c) {
                for (uint r = 0u; r < 8u; ++r) {
                    const uint r_abs = row0 + uint(m * 8) + r;
                    if (r_abs < M) {
                        y[ulong(r_abs) * out_stride + out_col_off + c] = sg_tmp_8x32[r * 32u + lane];
                    }
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}
