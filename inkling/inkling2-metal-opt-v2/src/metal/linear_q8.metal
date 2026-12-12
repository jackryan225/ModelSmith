#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/common.h"

// ============================================================================
// Symmetric Q8G64 Tiled Dense Linear & Unembed Kernels (W8A16, Zero Act Quant!)
// ============================================================================
// Layout per matrix W[N, K] (K % 64 == 0, n_tiles = ceil(N / 32), n_groups = K / 64):
//   q8: int8_t [n_tiles][n_groups][2 (k_half)][32 (row_in_tile)][32 (k_in_half)]
//       -> 2048 B (128 uint4) per 32x64 tile-group; each 32x32 k_half is 1024 B (64 uint4).
//   sc: half   [n_tiles][n_groups][32 (row_in_tile)]
//       -> 64 B per 32x64 tile-group.
// Rows >= N inside the final 32-row tile are zero-padded so every tile executes uniform NAX!

// ---------------------------------------------------------------------------
// 1. Init-Time GPU Packer: BF16 [N, K] -> Q8G64 Tiled (Runs Once at Engine::init)
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 32), K / 64, 1), 32 threads (1 simdgroup).
kernel void pack_bf16_to_q8g64_tiled(
    device const uchar* src_weights [[buffer(0)]],
    device uchar* dst_q8 [[buffer(1)]],
    device uchar* dst_sc [[buffer(2)]],
    constant Q8PackParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]]) {
    const uint tile_n = tg_id.x;
    const uint g = tg_id.y;
    const uint n_groups = p.K >> 6u;
    const uint row = tile_n * 32u + lane;
    const bool live = (row < p.N);

    float vals[64];
    float amax = 0.0f;
    if (live) {
        device const uint4* src_u4 = reinterpret_cast<device const uint4*>(
            src_weights + p.src_byte_off + ulong(row) * p.K * 2ul + ulong(g) * 64ul * 2ul);
#pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint4 wv = src_u4[i];
            const float2 f0 = bf16x2_to_f32(wv.x);
            const float2 f1 = bf16x2_to_f32(wv.y);
            const float2 f2 = bf16x2_to_f32(wv.z);
            const float2 f3 = bf16x2_to_f32(wv.w);
            const uint base = i * 8u;
            vals[base + 0u] = f0.x; vals[base + 1u] = f0.y;
            vals[base + 2u] = f1.x; vals[base + 3u] = f1.y;
            vals[base + 4u] = f2.x; vals[base + 5u] = f2.y;
            vals[base + 6u] = f3.x; vals[base + 7u] = f3.y;
            amax = max(amax, max(max(fabs(f0.x), fabs(f0.y)), max(fabs(f1.x), fabs(f1.y))));
            amax = max(amax, max(max(fabs(f2.x), fabs(f2.y)), max(fabs(f3.x), fabs(f3.y))));
        }
    } else {
#pragma unroll
        for (uint k = 0u; k < 64u; ++k) vals[k] = 0.0f;
    }

    // Quantize against the exact FP16-rounded scale to eliminate scale-truncation bias.
    const half hsc = live ? half(amax / 127.0f) : half(0.0h);
    const float fsc = float(hsc);
    const float inv_s = (fsc > 1e-12f) ? (1.0f / fsc) : 0.0f;

    device half* sc_tile = reinterpret_cast<device half*>(
        dst_sc + p.dst_sc_byte_off + (ulong(tile_n) * n_groups + g) * 64ul);
    sc_tile[lane] = hsc;

    const ulong tile_q8_off = p.dst_q8_byte_off + (ulong(tile_n) * n_groups + g) * 2048ul;
    device char4* q0_dst = reinterpret_cast<device char4*>(dst_q8 + tile_q8_off + ulong(lane) * 32ul);
    device char4* q1_dst = reinterpret_cast<device char4*>(dst_q8 + tile_q8_off + 1024ul + ulong(lane) * 32ul);

#pragma unroll
    for (uint c4 = 0u; c4 < 8u; ++c4) {
        const uint k0 = c4 * 4u;
        q0_dst[c4] = char4(
            char(clamp(int(rint(vals[k0 + 0u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k0 + 1u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k0 + 2u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k0 + 3u] * inv_s)), -127, 127)));
        const uint k1 = 32u + c4 * 4u;
        q1_dst[c4] = char4(
            char(clamp(int(rint(vals[k1 + 0u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k1 + 1u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k1 + 2u] * inv_s)), -127, 127)),
            char(clamp(int(rint(vals[k1 + 3u] * inv_s)), -127, 127)));
    }
}

// Helper: dot 16 int8_t weights (dequantized via exact FP16 half4*sc matching NAX!) against 16 BF16 activations in FP32.
inline float dot16_i8_bf16(uint4 qw, half sc, uint4 xa, uint4 xb) {
    const float4 w0 = float4(half4(as_type<char4>(qw.x)) * sc);
    const float4 w1 = float4(half4(as_type<char4>(qw.y)) * sc);
    const float4 w2 = float4(half4(as_type<char4>(qw.z)) * sc);
    const float4 w3 = float4(half4(as_type<char4>(qw.w)) * sc);
    const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
    const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
    const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
    const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
    float acc = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x1.x, w0.w * x1.y)));
    acc = fma(w1.x, x2.x, fma(w1.y, x2.y, fma(w1.z, x3.x, fma(w1.w, x3.y, acc))));
    acc = fma(w2.x, x4.x, fma(w2.y, x4.y, fma(w2.z, x5.x, fma(w2.w, x5.y, acc))));
    acc = fma(w3.x, x6.x, fma(w3.y, x6.y, fma(w3.z, x7.x, fma(w3.w, x7.y, acc))));
    return acc;
}

// ---------------------------------------------------------------------------
// 2. M=1 Bandwidth-Saturating Q8G64 GEMV (Split-K 4 SGs/Tile, 512B Bursts!)
// ---------------------------------------------------------------------------
// Grid: (ceil(N / 32), 1, 1), 128 threads (4 SGs splitting K/64 in 4 quarters).
kernel void q8_gemv_single_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint tile_n [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint col0 = tile_n * 32u;
    if (col0 >= p.N) return;

    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;              // 0..15
    const uint r1 = r0 + 16u;                // 16..31
    const uint k_chunk_u4 = (lane & 1u) * 2u; // 0 or 2 uint4s (0 or 16 BF16s)

    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        const uint x0_i = g * 8u + k_chunk_u4;
        const uint4 xa0 = x_u4[x0_i];
        const uint4 xb0 = x_u4[x0_i + 1u];
        const uint4 q0a = q8_u4[base_u4 + lane];
        const uint4 q1a = q8_u4[base_u4 + 32u + lane];
        acc0 += dot16_i8_bf16(q0a, sc0, xa0, xb0);
        acc1 += dot16_i8_bf16(q1a, sc1, xa0, xb0);

        const uint x1_i = g * 8u + 4u + k_chunk_u4;
        const uint4 xa1 = x_u4[x1_i];
        const uint4 xb1 = x_u4[x1_i + 1u];
        const uint4 q0b = q8_u4[base_u4 + 64u + lane];
        const uint4 q1b = q8_u4[base_u4 + 96u + lane];
        acc0 += dot16_i8_bf16(q0b, sc0, xa1, xb1);
        acc1 += dot16_i8_bf16(q1b, sc1, xa1, xb1);
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);

    threadgroup float tg_acc[4][32];
    if ((lane & 1u) == 0u) {
        tg_acc[sg][r0] = acc0;
        tg_acc[sg][r1] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint col = col0 + lane;
        if (col < p.N) {
            y[p.out_col_off + col] = tg_acc[0][lane] + tg_acc[1][lane] + tg_acc[2][lane] + tg_acc[3][lane];
        }
    }
}

// Multi-segment M=1 Q8G64 GEMV (up to 6 segments sharing input x [1, K]).
// Grid: (total_n_tiles, 1, 1), 128 threads (4 SGs splitting K/64).
kernel void q8_gemv_multiseg_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint tile_global [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (tile_global >= p.total_n_tiles) return;
    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile_global >= p.seg_tile_start[s]) seg = s;
    }
    const uint tile_n = tile_global - p.seg_tile_start[seg];
    const uint col0 = tile_n * 32u;
    const uint seg_n = p.seg_rows[seg];

    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_chunk_u4 = (lane & 1u) * 2u;

    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_off[seg]);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_off[seg]);

    float acc0 = 0.0f, acc1 = 0.0f;
    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        const uint x0_i = g * 8u + k_chunk_u4;
        const uint4 xa0 = x_u4[x0_i];
        const uint4 xb0 = x_u4[x0_i + 1u];
        const uint4 q0a = q8_u4[base_u4 + lane];
        const uint4 q1a = q8_u4[base_u4 + 32u + lane];
        acc0 += dot16_i8_bf16(q0a, sc0, xa0, xb0);
        acc1 += dot16_i8_bf16(q1a, sc1, xa0, xb0);

        const uint x1_i = g * 8u + 4u + k_chunk_u4;
        const uint4 xa1 = x_u4[x1_i];
        const uint4 xb1 = x_u4[x1_i + 1u];
        const uint4 q0b = q8_u4[base_u4 + 64u + lane];
        const uint4 q1b = q8_u4[base_u4 + 96u + lane];
        acc0 += dot16_i8_bf16(q0b, sc0, xa1, xb1);
        acc1 += dot16_i8_bf16(q1b, sc1, xa1, xb1);
    }

    acc0 += simd_shuffle_xor(acc0, 1u);
    acc1 += simd_shuffle_xor(acc1, 1u);

    threadgroup float tg_acc[4][32];
    if ((lane & 1u) == 0u) {
        tg_acc[sg][r0] = acc0;
        tg_acc[sg][r1] = acc1;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint col = col0 + lane;
        if (col < seg_n) {
            const uint b = p.seg_out_buf[seg];
            device float* dst = (b == 0u) ? y0 : (b == 1u ? y1 : y2);
            dst[p.seg_out_col_off[seg] + col] =
                tg_acc[0][lane] + tg_acc[1][lane] + tg_acc[2][lane] + tg_acc[3][lane];
        }
    }
}

// ---------------------------------------------------------------------------
// 2b. M = 2..8 Register-Reused Multi-Row Q8G64 GEMV (Eliminates M=2..8 Cliff!)
// ---------------------------------------------------------------------------
// Reads each Q8 weight byte ONCE across ceil(N / 32) TGs (full 40-core saturation,
// zero simdgroup_barriers in the K-loop!), multiplying against M <= M_MAX rows in registers.
template <uint M_MAX>
inline void q8_gemv_single_m_impl(
    device const bfloat* x,
    device const uchar* q8_base,
    device const uchar* sc_base,
    device float* y,
    constant Q8LinearParams& p,
    threadgroup float* tg_acc,
    uint tile_n,
    uint lane,
    uint sg) {
    const uint col0 = tile_n * 32u;
    if (col0 >= p.N) return;

    const uint mb = min(M_MAX, p.M);
    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_chunk_u4 = (lane & 1u) * 2u;
    const uint K_u4 = p.K >> 3u;

    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

    float acc0[M_MAX];
    float acc1[M_MAX];
#pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        // k_half = 0
        {
            const uint4 q0a = q8_u4[base_u4 + lane];
            const uint4 q1a = q8_u4[base_u4 + 32u + lane];
            const float4 w0_0 = float4(half4(as_type<char4>(q0a.x)) * sc0);
            const float4 w0_1 = float4(half4(as_type<char4>(q0a.y)) * sc0);
            const float4 w0_2 = float4(half4(as_type<char4>(q0a.z)) * sc0);
            const float4 w0_3 = float4(half4(as_type<char4>(q0a.w)) * sc0);
            const float4 w1_0 = float4(half4(as_type<char4>(q1a.x)) * sc1);
            const float4 w1_1 = float4(half4(as_type<char4>(q1a.y)) * sc1);
            const float4 w1_2 = float4(half4(as_type<char4>(q1a.z)) * sc1);
            const float4 w1_3 = float4(half4(as_type<char4>(q1a.w)) * sc1);

            const uint x0_i = g * 8u + k_chunk_u4;
            for (uint m = 0u; m < mb; ++m) {
                const uint4 xa = x_u4[ulong(m) * K_u4 + x0_i];
                const uint4 xb = x_u4[ulong(m) * K_u4 + x0_i + 1u];
                const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
                const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
                const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
                const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
                float a0 = fma(w0_0.x, x0.x, fma(w0_0.y, x0.y, fma(w0_0.z, x1.x, w0_0.w * x1.y)));
                a0 = fma(w0_1.x, x2.x, fma(w0_1.y, x2.y, fma(w0_1.z, x3.x, fma(w0_1.w, x3.y, a0))));
                a0 = fma(w0_2.x, x4.x, fma(w0_2.y, x4.y, fma(w0_2.z, x5.x, fma(w0_2.w, x5.y, a0))));
                a0 = fma(w0_3.x, x6.x, fma(w0_3.y, x6.y, fma(w0_3.z, x7.x, fma(w0_3.w, x7.y, a0))));
                acc0[m] += a0;
                float a1 = fma(w1_0.x, x0.x, fma(w1_0.y, x0.y, fma(w1_0.z, x1.x, w1_0.w * x1.y)));
                a1 = fma(w1_1.x, x2.x, fma(w1_1.y, x2.y, fma(w1_1.z, x3.x, fma(w1_1.w, x3.y, a1))));
                a1 = fma(w1_2.x, x4.x, fma(w1_2.y, x4.y, fma(w1_2.z, x5.x, fma(w1_2.w, x5.y, a1))));
                a1 = fma(w1_3.x, x6.x, fma(w1_3.y, x6.y, fma(w1_3.z, x7.x, fma(w1_3.w, x7.y, a1))));
                acc1[m] += a1;
            }
        }
        // k_half = 1
        {
            const uint4 q0b = q8_u4[base_u4 + 64u + lane];
            const uint4 q1b = q8_u4[base_u4 + 96u + lane];
            const float4 w0_0 = float4(half4(as_type<char4>(q0b.x)) * sc0);
            const float4 w0_1 = float4(half4(as_type<char4>(q0b.y)) * sc0);
            const float4 w0_2 = float4(half4(as_type<char4>(q0b.z)) * sc0);
            const float4 w0_3 = float4(half4(as_type<char4>(q0b.w)) * sc0);
            const float4 w1_0 = float4(half4(as_type<char4>(q1b.x)) * sc1);
            const float4 w1_1 = float4(half4(as_type<char4>(q1b.y)) * sc1);
            const float4 w1_2 = float4(half4(as_type<char4>(q1b.z)) * sc1);
            const float4 w1_3 = float4(half4(as_type<char4>(q1b.w)) * sc1);

            const uint x1_i = g * 8u + 4u + k_chunk_u4;
            for (uint m = 0u; m < mb; ++m) {
                const uint4 xa = x_u4[ulong(m) * K_u4 + x1_i];
                const uint4 xb = x_u4[ulong(m) * K_u4 + x1_i + 1u];
                const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
                const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
                const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
                const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
                float a0 = fma(w0_0.x, x0.x, fma(w0_0.y, x0.y, fma(w0_0.z, x1.x, w0_0.w * x1.y)));
                a0 = fma(w0_1.x, x2.x, fma(w0_1.y, x2.y, fma(w0_1.z, x3.x, fma(w0_1.w, x3.y, a0))));
                a0 = fma(w0_2.x, x4.x, fma(w0_2.y, x4.y, fma(w0_2.z, x5.x, fma(w0_2.w, x5.y, a0))));
                a0 = fma(w0_3.x, x6.x, fma(w0_3.y, x6.y, fma(w0_3.z, x7.x, fma(w0_3.w, x7.y, a0))));
                acc0[m] += a0;
                float a1 = fma(w1_0.x, x0.x, fma(w1_0.y, x0.y, fma(w1_0.z, x1.x, w1_0.w * x1.y)));
                a1 = fma(w1_1.x, x2.x, fma(w1_1.y, x2.y, fma(w1_1.z, x3.x, fma(w1_1.w, x3.y, a1))));
                a1 = fma(w1_2.x, x4.x, fma(w1_2.y, x4.y, fma(w1_2.z, x5.x, fma(w1_2.w, x5.y, a1))));
                a1 = fma(w1_3.x, x6.x, fma(w1_3.y, x6.y, fma(w1_3.z, x7.x, fma(w1_3.w, x7.y, a1))));
                acc1[m] += a1;
            }
        }
    }

    for (uint m = 0u; m < mb; ++m) {
        acc0[m] += simd_shuffle_xor(acc0[m], 1u);
        acc1[m] += simd_shuffle_xor(acc1[m], 1u);
        if ((lane & 1u) == 0u) {
            tg_acc[(sg * M_MAX + m) * 32u + r0] = acc0[m];
            tg_acc[(sg * M_MAX + m) * 32u + r1] = acc1[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint col = col0 + lane;
        if (col < p.N) {
            for (uint m = 0u; m < mb; ++m) {
                y[ulong(m) * p.out_stride + p.out_col_off + col] =
                    tg_acc[(0u * M_MAX + m) * 32u + lane] + tg_acc[(1u * M_MAX + m) * 32u + lane] +
                    tg_acc[(2u * M_MAX + m) * 32u + lane] + tg_acc[(3u * M_MAX + m) * 32u + lane];
            }
        }
    }
}

kernel void q8_gemv_single_m4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint tile_n [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_acc[4u * 4u * 32u];
    q8_gemv_single_m_impl<4u>(x, q8_base, sc_base, y, p, tg_acc, tile_n, lane, sg);
}

kernel void q8_gemv_single_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint tile_n [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_acc[4u * 8u * 32u];
    q8_gemv_single_m_impl<8u>(x, q8_base, sc_base, y, p, tg_acc, tile_n, lane, sg);
}

template <uint M_MAX>
inline void q8_gemv_multiseg_m_impl(
    device const bfloat* x,
    device const uchar* q8_base,
    device const uchar* sc_base,
    device float* y0,
    device float* y1,
    device float* y2,
    constant Q8MultiSegParams& p,
    threadgroup float* tg_acc,
    uint tile_global,
    uint lane,
    uint sg) {
    if (tile_global >= p.total_n_tiles) return;
    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile_global >= p.seg_tile_start[s]) seg = s;
    }
    const uint tile_n = tile_global - p.seg_tile_start[seg];
    const uint col0 = tile_n * 32u;
    const uint seg_n = p.seg_rows[seg];

    const uint mb = min(M_MAX, p.M);
    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_chunk_u4 = (lane & 1u) * 2u;
    const uint K_u4 = p.K >> 3u;

    device const uint4* x_u4 = reinterpret_cast<device const uint4*>(x);
    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_off[seg]);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_off[seg]);

    float acc0[M_MAX];
    float acc1[M_MAX];
#pragma unroll
    for (uint m = 0u; m < M_MAX; ++m) {
        acc0[m] = 0.0f;
        acc1[m] = 0.0f;
    }

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        // k_half = 0
        {
            const uint4 q0a = q8_u4[base_u4 + lane];
            const uint4 q1a = q8_u4[base_u4 + 32u + lane];
            const float4 w0_0 = float4(half4(as_type<char4>(q0a.x)) * sc0);
            const float4 w0_1 = float4(half4(as_type<char4>(q0a.y)) * sc0);
            const float4 w0_2 = float4(half4(as_type<char4>(q0a.z)) * sc0);
            const float4 w0_3 = float4(half4(as_type<char4>(q0a.w)) * sc0);
            const float4 w1_0 = float4(half4(as_type<char4>(q1a.x)) * sc1);
            const float4 w1_1 = float4(half4(as_type<char4>(q1a.y)) * sc1);
            const float4 w1_2 = float4(half4(as_type<char4>(q1a.z)) * sc1);
            const float4 w1_3 = float4(half4(as_type<char4>(q1a.w)) * sc1);

            const uint x0_i = g * 8u + k_chunk_u4;
            for (uint m = 0u; m < mb; ++m) {
                const uint4 xa = x_u4[ulong(m) * K_u4 + x0_i];
                const uint4 xb = x_u4[ulong(m) * K_u4 + x0_i + 1u];
                const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
                const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
                const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
                const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
                float a0 = fma(w0_0.x, x0.x, fma(w0_0.y, x0.y, fma(w0_0.z, x1.x, w0_0.w * x1.y)));
                a0 = fma(w0_1.x, x2.x, fma(w0_1.y, x2.y, fma(w0_1.z, x3.x, fma(w0_1.w, x3.y, a0))));
                a0 = fma(w0_2.x, x4.x, fma(w0_2.y, x4.y, fma(w0_2.z, x5.x, fma(w0_2.w, x5.y, a0))));
                a0 = fma(w0_3.x, x6.x, fma(w0_3.y, x6.y, fma(w0_3.z, x7.x, fma(w0_3.w, x7.y, a0))));
                acc0[m] += a0;
                float a1 = fma(w1_0.x, x0.x, fma(w1_0.y, x0.y, fma(w1_0.z, x1.x, w1_0.w * x1.y)));
                a1 = fma(w1_1.x, x2.x, fma(w1_1.y, x2.y, fma(w1_1.z, x3.x, fma(w1_1.w, x3.y, a1))));
                a1 = fma(w1_2.x, x4.x, fma(w1_2.y, x4.y, fma(w1_2.z, x5.x, fma(w1_2.w, x5.y, a1))));
                a1 = fma(w1_3.x, x6.x, fma(w1_3.y, x6.y, fma(w1_3.z, x7.x, fma(w1_3.w, x7.y, a1))));
                acc1[m] += a1;
            }
        }
        // k_half = 1
        {
            const uint4 q0b = q8_u4[base_u4 + 64u + lane];
            const uint4 q1b = q8_u4[base_u4 + 96u + lane];
            const float4 w0_0 = float4(half4(as_type<char4>(q0b.x)) * sc0);
            const float4 w0_1 = float4(half4(as_type<char4>(q0b.y)) * sc0);
            const float4 w0_2 = float4(half4(as_type<char4>(q0b.z)) * sc0);
            const float4 w0_3 = float4(half4(as_type<char4>(q0b.w)) * sc0);
            const float4 w1_0 = float4(half4(as_type<char4>(q1b.x)) * sc1);
            const float4 w1_1 = float4(half4(as_type<char4>(q1b.y)) * sc1);
            const float4 w1_2 = float4(half4(as_type<char4>(q1b.z)) * sc1);
            const float4 w1_3 = float4(half4(as_type<char4>(q1b.w)) * sc1);

            const uint x1_i = g * 8u + 4u + k_chunk_u4;
            for (uint m = 0u; m < mb; ++m) {
                const uint4 xa = x_u4[ulong(m) * K_u4 + x1_i];
                const uint4 xb = x_u4[ulong(m) * K_u4 + x1_i + 1u];
                const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
                const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
                const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
                const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
                float a0 = fma(w0_0.x, x0.x, fma(w0_0.y, x0.y, fma(w0_0.z, x1.x, w0_0.w * x1.y)));
                a0 = fma(w0_1.x, x2.x, fma(w0_1.y, x2.y, fma(w0_1.z, x3.x, fma(w0_1.w, x3.y, a0))));
                a0 = fma(w0_2.x, x4.x, fma(w0_2.y, x4.y, fma(w0_2.z, x5.x, fma(w0_2.w, x5.y, a0))));
                a0 = fma(w0_3.x, x6.x, fma(w0_3.y, x6.y, fma(w0_3.z, x7.x, fma(w0_3.w, x7.y, a0))));
                acc0[m] += a0;
                float a1 = fma(w1_0.x, x0.x, fma(w1_0.y, x0.y, fma(w1_0.z, x1.x, w1_0.w * x1.y)));
                a1 = fma(w1_1.x, x2.x, fma(w1_1.y, x2.y, fma(w1_1.z, x3.x, fma(w1_1.w, x3.y, a1))));
                a1 = fma(w1_2.x, x4.x, fma(w1_2.y, x4.y, fma(w1_2.z, x5.x, fma(w1_2.w, x5.y, a1))));
                a1 = fma(w1_3.x, x6.x, fma(w1_3.y, x6.y, fma(w1_3.z, x7.x, fma(w1_3.w, x7.y, a1))));
                acc1[m] += a1;
            }
        }
    }

    for (uint m = 0u; m < mb; ++m) {
        acc0[m] += simd_shuffle_xor(acc0[m], 1u);
        acc1[m] += simd_shuffle_xor(acc1[m], 1u);
        if ((lane & 1u) == 0u) {
            tg_acc[(sg * M_MAX + m) * 32u + r0] = acc0[m];
            tg_acc[(sg * M_MAX + m) * 32u + r1] = acc1[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint col = col0 + lane;
        if (col < seg_n) {
            const uint b = p.seg_out_buf[seg];
            const uint ld = p.ld_out[b];
            const uint col_off = p.seg_out_col_off[seg];
            device float* dst = (b == 0u) ? y0 : (b == 1u ? y1 : y2);
            for (uint m = 0u; m < mb; ++m) {
                dst[ulong(m) * ld + col_off + col] =
                    tg_acc[(0u * M_MAX + m) * 32u + lane] + tg_acc[(1u * M_MAX + m) * 32u + lane] +
                    tg_acc[(2u * M_MAX + m) * 32u + lane] + tg_acc[(3u * M_MAX + m) * 32u + lane];
            }
        }
    }
}

kernel void q8_gemv_multiseg_m4(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint tile_global [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_acc[4u * 4u * 32u];
    q8_gemv_multiseg_m_impl<4u>(x, q8_base, sc_base, y0, y1, y2, p, tg_acc, tile_global, lane, sg);
}

kernel void q8_gemv_multiseg_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint tile_global [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup float tg_acc[4u * 8u * 32u];
    q8_gemv_multiseg_m_impl<8u>(x, q8_base, sc_base, y0, y1, y2, p, tg_acc, tile_global, lane, sg);
}

// ---------------------------------------------------------------------------
// 3. M = 2..16 High-Occupancy Split-K W8A16 FP16-NAX (4 SGs Split K per 32-col Tile!)
// ---------------------------------------------------------------------------
// 4x more TGs & SGs/core vs non-split NAX: saturates all 40 M5 Max cores just like unembed (500+ GB/s)!
// Aliases 8 KiB TG scratch: 4 x 2 KiB FP16 b_stage during K-loop -> 4 x (kTileM x 32) FP32 reduce at epilogue!
// Grid: (ceil(N / 32), ceil(M / kTileM), 1), 128 threads (4 SGs splitting K/64).
template <int kTileM>
inline void q8_gemm_nax_single_splitk_impl(
    device bfloat* x,
    device const uchar* q8_base,
    device const uchar* sc_base,
    device float* y,
    constant Q8LinearParams& p,
    threadgroup uchar* tg_scratch,
    uint2 tg_id,
    uint lane,
    uint sg) {
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint tile_n = tg_id.x;
    const uint col0 = tile_n * uint(kTileN);
    const uint row0 = tg_id.y * uint(kTileM);
    if (col0 >= p.N || row0 >= p.M) return;

    const uint mb = min(uint(kTileM), p.M - row0);
    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half* my_b0 = reinterpret_cast<threadgroup half*>(tg_scratch + sg * 4096u);
    threadgroup half* my_b1 = my_b0 + 1024u;
    threadgroup half4* dst0_a = reinterpret_cast<threadgroup half4*>(my_b0 + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1_a = reinterpret_cast<threadgroup half4*>(my_b0 + r1 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst0_b = reinterpret_cast<threadgroup half4*>(my_b1 + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1_b = reinterpret_cast<threadgroup half4*>(my_b1 + r1 * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        my_b0, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        my_b1, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        {
            const uint4 q0 = q8_u4[base_u4 + lane];
            const uint4 q1 = q8_u4[base_u4 + 32u + lane];
            dst0_a[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0_a[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0_a[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0_a[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1_a[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1_a[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1_a[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1_a[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs0, acc);
        }
        {
            const uint4 q0 = q8_u4[base_u4 + 64u + lane];
            const uint4 q1 = q8_u4[base_u4 + 96u + lane];
            dst0_b[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0_b[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0_b[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0_b[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1_b[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1_b[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1_b[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1_b[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs1, acc);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * uint(kTileM * kTileN);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        sg_out[uint(idx[1]) * uint(kTileN) + uint(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs cooperatively reduce mb rows x 32 cols (each SG owns rows r = sg, sg+4, ...; lane owns col!)
    threadgroup float* base_out = reinterpret_cast<threadgroup float*>(tg_scratch);
    const uint c = col0 + lane;
    if (c < p.N) {
        for (uint r = sg; r < mb; r += 4u) {
            const uint off = r * uint(kTileN) + lane;
            const float sum = base_out[0u * uint(kTileM * kTileN) + off] +
                              base_out[1u * uint(kTileM * kTileN) + off] +
                              base_out[2u * uint(kTileM * kTileN) + off] +
                              base_out[3u * uint(kTileM * kTileN) + off];
            y[ulong(row0 + r) * p.out_stride + p.out_col_off + c] = sum;
        }
    }
}

kernel void q8_gemm_nax_single_sk_m8(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];
    q8_gemm_nax_single_splitk_impl<8>(x, q8_base, sc_base, y, p, tg_scratch, tg_id, lane, sg);
}

kernel void q8_gemm_nax_single_sk_m16(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];
    q8_gemm_nax_single_splitk_impl<16>(x, q8_base, sc_base, y, p, tg_scratch, tg_id, lane, sg);
}

template <int kTileM>
inline void q8_gemm_nax_multiseg_splitk_impl(
    device bfloat* x,
    device const uchar* q8_base,
    device const uchar* sc_base,
    device float* y0,
    device float* y1,
    device float* y2,
    constant Q8MultiSegParams& p,
    threadgroup uchar* tg_scratch,
    uint2 tg_id,
    uint lane,
    uint sg) {
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint tile_global = tg_id.x;
    const uint row0 = tg_id.y * uint(kTileM);
    if (tile_global >= p.total_n_tiles || row0 >= p.M) return;

    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile_global >= p.seg_tile_start[s]) seg = s;
    }
    const uint tile_n = tile_global - p.seg_tile_start[seg];
    const uint col0 = tile_n * uint(kTileN);
    const uint seg_n = p.seg_rows[seg];
    const uint mb = min(uint(kTileM), p.M - row0);
    const uint n_groups = p.K >> 6u;

    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half* my_b0 = reinterpret_cast<threadgroup half*>(tg_scratch + sg * 4096u);
    threadgroup half* my_b1 = my_b0 + 1024u;
    threadgroup half4* dst0_a = reinterpret_cast<threadgroup half4*>(my_b0 + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1_a = reinterpret_cast<threadgroup half4*>(my_b0 + r1 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst0_b = reinterpret_cast<threadgroup half4*>(my_b1 + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1_b = reinterpret_cast<threadgroup half4*>(my_b1 + r1 * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        my_b0, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        my_b1, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_off[seg]);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_off[seg]);

    for (uint g = sg; g < n_groups; g += 4u) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        {
            const uint4 q0 = q8_u4[base_u4 + lane];
            const uint4 q1 = q8_u4[base_u4 + 32u + lane];
            dst0_a[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0_a[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0_a[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0_a[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1_a[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1_a[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1_a[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1_a[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs0, acc);
        }
        {
            const uint4 q0 = q8_u4[base_u4 + 64u + lane];
            const uint4 q1 = q8_u4[base_u4 + 96u + lane];
            dst0_b[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0_b[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0_b[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0_b[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1_b[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1_b[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1_b[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1_b[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs1, acc);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* sg_out = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * uint(kTileM * kTileN);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        sg_out[uint(idx[1]) * uint(kTileN) + uint(idx[0])] = acc[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_b = p.seg_out_buf[seg];
    const uint ld = p.ld_out[out_b];
    const uint col_off = p.seg_out_col_off[seg];
    device float* dst_buf = (out_b == 0u) ? y0 : (out_b == 1u ? y1 : y2);

    threadgroup float* base_out = reinterpret_cast<threadgroup float*>(tg_scratch);
    const uint c = col0 + lane;
    if (c < seg_n) {
        for (uint r = sg; r < mb; r += 4u) {
            const uint off = r * uint(kTileN) + lane;
            const float sum = base_out[0u * uint(kTileM * kTileN) + off] +
                              base_out[1u * uint(kTileM * kTileN) + off] +
                              base_out[2u * uint(kTileM * kTileN) + off] +
                              base_out[3u * uint(kTileM * kTileN) + off];
            dst_buf[ulong(row0 + r) * ld + col_off + c] = sum;
        }
    }
}

kernel void q8_gemm_nax_multiseg_sk_m8(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];
    q8_gemm_nax_multiseg_splitk_impl<8>(x, q8_base, sc_base, y0, y1, y2, p, tg_scratch, tg_id, lane, sg);
}

kernel void q8_gemm_nax_multiseg_sk_m16(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];
    q8_gemm_nax_multiseg_splitk_impl<16>(x, q8_base, sc_base, y0, y1, y2, p, tg_scratch, tg_id, lane, sg);
}

// ---------------------------------------------------------------------------
// 3b. Legacy Non-Split M = 9..32 W8A16 FP16-NAX (kept for unit-test compat)
// ---------------------------------------------------------------------------
// 2 SGs/TG (64 cols/TG) for single projections (wo: 36 TGs x 2 SGs).
// Grid: (ceil(N / 64), ceil(M / 16), 1), 64 threads (2 SGs).
kernel void q8_gemm_nax_single_m16(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint tile_n = tg_id.x * 2u + sg;
    const uint col0 = tile_n * uint(kTileN);
    const uint row0 = tg_id.y * uint(kTileM);
    if (col0 >= p.N || row0 >= p.M) return;

    const uint n_groups = p.K >> 6u;
    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half b_stage[2][kTileN * kTileK];  // 4 KiB total (2 KiB/SG)
    threadgroup half* my_b = b_stage[sg];
    threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(my_b + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(my_b + r1 * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb(
        my_b, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs = tb.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        {
            const uint4 q0 = q8_u4[base_u4 + lane];
            const uint4 q1 = q8_u4[base_u4 + 32u + lane];
            dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            const uint4 q0 = q8_u4[base_u4 + 64u + lane];
            const uint4 q1 = q8_u4[base_u4 + 96u + lane];
            dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = row0 + uint(idx[1]);
        const uint c = col0 + uint(idx[0]);
        if (r < p.M && c < p.N) {
            y[ulong(r) * p.out_stride + p.out_col_off + c] = acc[i];
        }
    }
}

// Multi-segment M = 2..32 W8A16 FP16-NAX (4 SGs = 128 cols/TG, zero cross-SG barriers!).
// Grid: (ceil(total_n_tiles / 4), ceil(M / 16), 1), 128 threads (4 SGs).
kernel void q8_gemm_nax_multiseg_m16(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint tile_global = tg_id.x * 4u + sg;
    const uint row0 = tg_id.y * uint(kTileM);
    if (tile_global >= p.total_n_tiles || row0 >= p.M) return;

    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile_global >= p.seg_tile_start[s]) seg = s;
    }
    const uint tile_n = tile_global - p.seg_tile_start[seg];
    const uint col0 = tile_n * uint(kTileN);
    const uint seg_n = p.seg_rows[seg];
    const uint n_groups = p.K >> 6u;

    const uint r0 = lane >> 1u;
    const uint r1 = r0 + 16u;
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half b_stage[4][kTileN * kTileK];  // 8 KiB total (2 KiB/SG)
    threadgroup half* my_b = b_stage[sg];
    threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(my_b + r0 * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(my_b + r1 * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(row0) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb(
        my_b, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs = tb.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_off[seg]);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_off[seg]);

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul;
        const half sc0 = sc_ptr[tg_idx * 32ul + r0];
        const half sc1 = sc_ptr[tg_idx * 32ul + r1];

        {
            const uint4 q0 = q8_u4[base_u4 + lane];
            const uint4 q1 = q8_u4[base_u4 + 32u + lane];
            dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        {
            const uint4 q0 = q8_u4[base_u4 + 64u + lane];
            const uint4 q1 = q8_u4[base_u4 + 96u + lane];
            dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
            dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
            dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
            dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
            dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
            dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
            dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
            dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint out_b = p.seg_out_buf[seg];
    const uint ld = p.ld_out[out_b];
    const uint col_off = p.seg_out_col_off[seg];
    device float* dst_buf = (out_b == 0u) ? y0 : (out_b == 1u ? y1 : y2);

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = row0 + uint(idx[1]);
        const uint c = col0 + uint(idx[0]);
        if (r < p.M && c < seg_n) {
            dst_buf[ulong(r) * ld + col_off + c] = acc[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 4. M > 32 Prefill W8A16 FP16-NAX (2x2 SG = 64x64/TG, Double-Buffered!)
// ---------------------------------------------------------------------------
// sg_m = sg >> 1 (0..1, 32 M-rows each), sg_n = sg & 1 (0..1, 32 N-cols each).
// Both M-halves cooperatively decode 32x32 weights (only 1 uint4/thread!) into double-buffered 8 KiB TG!
// Grid: (ceil(N / 64), ceil(M / 64), 1), 128 threads (4 SGs).
kernel void q8_gemm_nax_single(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y [[buffer(3)]],
    constant Q8LinearParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint tile_n = tg_id.x * 2u + sg_n;
    const uint col0 = tile_n * uint(kTileN);
    const uint row0 = tg_id.y * 64u + sg_m * uint(kTileM);
    const bool live_col = (col0 < p.N);
    const bool sg_active = live_col && (row0 < p.M);
    const uint safe_row = (row0 < p.M) ? row0 : (tg_id.y * 64u);

    const uint n_groups = p.K >> 6u;
    const uint my_r = sg_m * 16u + (lane >> 1u);
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half b_stage[2][2][kTileN * kTileK];  // 8 KiB total (2 sg_n x 2 double-buf x 2 KiB)
    threadgroup half* my_b0 = b_stage[sg_n][0];
    threadgroup half* my_b1 = b_stage[sg_n][1];
    threadgroup half4* dst_b0 = reinterpret_cast<threadgroup half4*>(my_b0 + my_r * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst_b1 = reinterpret_cast<threadgroup half4*>(my_b1 + my_r * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(safe_row) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        my_b0, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        my_b1, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul + sg_m * 32ul;
        const half sc = live_col ? sc_ptr[tg_idx * 32ul + my_r] : half(0.0h);

        // k_half = 0 -> slot 0
        if (live_col) {
            const uint4 q = q8_u4[base_u4 + lane];
            dst_b0[0] = half4(as_type<char4>(q.x)) * sc;
            dst_b0[1] = half4(as_type<char4>(q.y)) * sc;
            dst_b0[2] = half4(as_type<char4>(q.z)) * sc;
            dst_b0[3] = half4(as_type<char4>(q.w)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs0, acc);
        }

        // k_half = 1 -> slot 1
        if (live_col) {
            const uint4 q = q8_u4[base_u4 + 64u + lane];
            dst_b1[0] = half4(as_type<char4>(q.x)) * sc;
            dst_b1[1] = half4(as_type<char4>(q.y)) * sc;
            dst_b1[2] = half4(as_type<char4>(q.z)) * sc;
            dst_b1[3] = half4(as_type<char4>(q.w)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs1, acc);
        }
    }

    if (!sg_active) return;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = row0 + uint(idx[1]);
        const uint c = col0 + uint(idx[0]);
        if (r < p.M && c < p.N) {
            y[ulong(r) * p.out_stride + p.out_col_off + c] = acc[i];
        }
    }
}

// Multi-segment M > 32 Prefill W8A16 FP16-NAX (2x2 SG = 64x64/TG, Double-Buffered!).
// Grid: (ceil(total_n_tiles / 2), ceil(M / 64), 1), 128 threads (4 SGs).
kernel void q8_gemm_nax_multiseg(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* y0 [[buffer(3)]],
    device float* y1 [[buffer(4)]],
    device float* y2 [[buffer(5)]],
    constant Q8MultiSegParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint tile_global = tg_id.x * 2u + sg_n;
    const uint row0 = tg_id.y * 64u + sg_m * uint(kTileM);
    const bool live_tile = (tile_global < p.total_n_tiles);
    const bool sg_active = live_tile && (row0 < p.M);
    const uint safe_row = (row0 < p.M) ? row0 : (tg_id.y * 64u);

    uint seg = 0u;
    if (live_tile) {
        for (uint s = 0u; s < p.n_segs; ++s) {
            if (tile_global >= p.seg_tile_start[s]) seg = s;
        }
    }
    const uint tile_n = live_tile ? (tile_global - p.seg_tile_start[seg]) : 0u;
    const uint col0 = tile_n * uint(kTileN);
    const uint seg_n = p.seg_rows[seg];
    const uint n_groups = p.K >> 6u;

    const uint my_r = sg_m * 16u + (lane >> 1u);
    const uint k_off_h4 = (lane & 1u) * 4u;

    threadgroup half b_stage[2][2][kTileN * kTileK];  // 8 KiB total
    threadgroup half* my_b0 = b_stage[sg_n][0];
    threadgroup half* my_b1 = b_stage[sg_n][1];
    threadgroup half4* dst_b0 = reinterpret_cast<threadgroup half4*>(my_b0 + my_r * uint(kTileK)) + k_off_h4;
    threadgroup half4* dst_b1 = reinterpret_cast<threadgroup half4*>(my_b1 + my_r * uint(kTileK)) + k_off_h4;

    auto ta = tensor(x + ulong(safe_row) * p.K, dextents<int, 2>{int(p.K), kTileM}, array<int, 2>{1, int(p.K)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        my_b0, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        my_b1, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_off[seg]);
    device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_off[seg]);

    for (uint g = 0u; g < n_groups; ++g) {
        const ulong tg_idx = ulong(tile_n) * n_groups + g;
        const ulong base_u4 = tg_idx * 128ul + sg_m * 32ul;
        const half sc = live_tile ? sc_ptr[tg_idx * 32ul + my_r] : half(0.0h);

        if (live_tile) {
            const uint4 q = q8_u4[base_u4 + lane];
            dst_b0[0] = half4(as_type<char4>(q.x)) * sc;
            dst_b0[1] = half4(as_type<char4>(q.y)) * sc;
            dst_b0[2] = half4(as_type<char4>(q.z)) * sc;
            dst_b0[3] = half4(as_type<char4>(q.w)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
            op.run(as0, bs0, acc);
        }

        if (live_tile) {
            const uint4 q = q8_u4[base_u4 + 64u + lane];
            dst_b1[0] = half4(as_type<char4>(q.x)) * sc;
            dst_b1[1] = half4(as_type<char4>(q.y)) * sc;
            dst_b1[2] = half4(as_type<char4>(q.z)) * sc;
            dst_b1[3] = half4(as_type<char4>(q.w)) * sc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_active) {
            auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
            op.run(as1, bs1, acc);
        }
    }

    if (!sg_active) return;
    const uint out_b = p.seg_out_buf[seg];
    const uint ld = p.ld_out[out_b];
    const uint col_off = p.seg_out_col_off[seg];
    device float* dst_buf = (out_b == 0u) ? y0 : (out_b == 1u ? y1 : y2);

#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = row0 + uint(idx[1]);
        const uint c = col0 + uint(idx[0]);
        if (r < p.M && c < seg_n) {
            dst_buf[ulong(r) * ld + col_off + c] = acc[i];
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Q8G64 Unembed + Softcap(30) + Partial Argmax (M=1 and M=2..32 NAX!)
// ---------------------------------------------------------------------------
// M=1: Grid: (ceil(vocab / 128) = 1563, 1, 1), 128 threads (4 SGs x 32 vocab rows/SG).
kernel void unembed_q8_softcap_partial_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device float* part_val [[buffer(4)]],
    device int* part_idx [[buffer(5)]],
    constant Q8UnembedArgmaxParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint tile_n = tg_id * 4u + sg;
    const uint col0 = tile_n * 32u;
    const uint n_groups = p.hidden >> 6u;
    const float inv_cap = 1.0f / p.softcap;

    float best_v = -INFINITY;
    int best_i = -1;

    if (col0 < p.vocab) {
        const uint r0 = lane >> 1u;
        const uint r1 = r0 + 16u;
        const uint k_chunk_u4 = (lane & 1u) * 2u;

        device const uint4* x_u4 = reinterpret_cast<device const uint4*>(x);
        device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
        device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint g = 0u; g < n_groups; ++g) {
            const ulong tg_idx = ulong(tile_n) * n_groups + g;
            const ulong base_u4 = tg_idx * 128ul;
            const half sc0 = sc_ptr[tg_idx * 32ul + r0];
            const half sc1 = sc_ptr[tg_idx * 32ul + r1];

            const uint x0_i = g * 8u + k_chunk_u4;
            const uint4 xa0 = x_u4[x0_i];
            const uint4 xb0 = x_u4[x0_i + 1u];
            const uint4 q0a = q8_u4[base_u4 + lane];
            const uint4 q1a = q8_u4[base_u4 + 32u + lane];
            acc0 += dot16_i8_bf16(q0a, sc0, xa0, xb0);
            acc1 += dot16_i8_bf16(q1a, sc1, xa0, xb0);

            const uint x1_i = g * 8u + 4u + k_chunk_u4;
            const uint4 xa1 = x_u4[x1_i];
            const uint4 xb1 = x_u4[x1_i + 1u];
            const uint4 q0b = q8_u4[base_u4 + 64u + lane];
            const uint4 q1b = q8_u4[base_u4 + 96u + lane];
            acc0 += dot16_i8_bf16(q0b, sc0, xa1, xb1);
            acc1 += dot16_i8_bf16(q1b, sc1, xa1, xb1);
        }

        acc0 += simd_shuffle_xor(acc0, 1u);
        acc1 += simd_shuffle_xor(acc1, 1u);

        if ((lane & 1u) == 0u) {
            const uint v0 = col0 + r0;
            const uint v1 = col0 + r1;
            if (v0 < p.vocab) {
                const float val0 = p.softcap * tanh(acc0 * inv_cap);
                if (p.write_logits) logits[v0] = val0;
                best_v = val0;
                best_i = int(v0);
            }
            if (v1 < p.vocab) {
                const float val1 = p.softcap * tanh(acc1 * inv_cap);
                if (p.write_logits) logits[v1] = val1;
                if (val1 > best_v || (val1 == best_v && int(v1) < best_i)) {
                    best_v = val1;
                    best_i = int(v1);
                }
            }
        }
    }

    // Intra-SG argmax reduction across all 32 lanes
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(best_v, off);
        const int oi = simd_shuffle_xor(best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float tg_v[4];
    threadgroup int tg_i[4];
    if (lane == 0u) {
        tg_v[sg] = best_v;
        tg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        float bv = tg_v[0];
        int bi = tg_i[0];
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_v[s] > bv || (tg_v[s] == bv && tg_i[s] < bi)) {
                bv = tg_v[s];
                bi = tg_i[s];
            }
        }
        part_val[tg_id] = bv;
        part_idx[tg_id] = bi;
    }
}

// M = 2..32 NAX Q8G64 Unembed + Softcap(30) + Partial Argmax!
// Reads 475 MB Q8 unembed ONCE for up to 16 rows! Aliases 8 KiB TG scratch!
// Grid: (ceil(vocab / 128) = 1563, ceil(rows / 16), 1), 128 threads (4 SGs x 32 vocab cols/SG).
kernel void unembed_q8_softcap_partial_nax_m16(
    device bfloat* x [[buffer(0)]],
    device const uchar* q8_base [[buffer(1)]],
    device const uchar* sc_base [[buffer(2)]],
    device float* logits [[buffer(3)]],
    device float* part_val [[buffer(4)]],
    device int* part_idx [[buffer(5)]],
    constant Q8UnembedArgmaxParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;
    constexpr uint kVocabPerTG = 128u;

    const uint m0 = tg_id.y * uint(kTileM);
    const uint mb = min(uint(kTileM), p.rows - m0);
    const uint tile_n = tg_id.x * 4u + sg;
    const uint col0 = tile_n * uint(kTileN);
    const uint num_tiles = (p.vocab + kVocabPerTG - 1u) / kVocabPerTG;
    const uint n_groups = p.hidden >> 6u;
    const float inv_cap = 1.0f / p.softcap;

    // Aliased 8 KiB TG scratch: 4 x 2 KiB FP16 b_stage -> 4 x 2 KiB FP32 ot at epilogue!
    threadgroup uchar tg_scratch[8192];
    threadgroup float tg_v[4][16];
    threadgroup int tg_i[4][16];

    const bool live_sg = (col0 < p.vocab);
    if (live_sg) {
        const uint r0 = lane >> 1u;
        const uint r1 = r0 + 16u;
        const uint k_off_h4 = (lane & 1u) * 4u;

        threadgroup half* my_b = reinterpret_cast<threadgroup half*>(tg_scratch + sg * 2048u);
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(my_b + r0 * uint(kTileK)) + k_off_h4;
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(my_b + r1 * uint(kTileK)) + k_off_h4;

        auto ta = tensor(x + ulong(m0) * p.hidden, dextents<int, 2>{int(p.hidden), kTileM}, array<int, 2>{1, int(p.hidden)});
        tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb(
            my_b, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
        auto bs = tb.slice<kTileK, kTileN>(0, 0);

        constexpr auto desc = matmul2d_descriptor(
            kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
        matmul2d<desc, execution_simdgroups<1>> op;
        auto a0 = ta.slice<kTileK, kTileM>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        device const uint4* q8_u4 = reinterpret_cast<device const uint4*>(q8_base + p.q8_byte_off);
        device const half* sc_ptr = reinterpret_cast<device const half*>(sc_base + p.sc_byte_off);

        for (uint g = 0u; g < n_groups; ++g) {
            const ulong tg_idx = ulong(tile_n) * n_groups + g;
            const ulong base_u4 = tg_idx * 128ul;
            const half sc0 = sc_ptr[tg_idx * 32ul + r0];
            const half sc1 = sc_ptr[tg_idx * 32ul + r1];

            {
                const uint4 q0 = q8_u4[base_u4 + lane];
                const uint4 q1 = q8_u4[base_u4 + 32u + lane];
                dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
                dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
                dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
                dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
                dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
                dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
                dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
                dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto as0 = ta.slice<kTileK, kTileM>(int(g * 64u), 0);
                op.run(as0, bs, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            {
                const uint4 q0 = q8_u4[base_u4 + 64u + lane];
                const uint4 q1 = q8_u4[base_u4 + 96u + lane];
                dst0[0] = half4(as_type<char4>(q0.x)) * sc0;
                dst0[1] = half4(as_type<char4>(q0.y)) * sc0;
                dst0[2] = half4(as_type<char4>(q0.z)) * sc0;
                dst0[3] = half4(as_type<char4>(q0.w)) * sc0;
                dst1[0] = half4(as_type<char4>(q1.x)) * sc1;
                dst1[1] = half4(as_type<char4>(q1.y)) * sc1;
                dst1[2] = half4(as_type<char4>(q1.z)) * sc1;
                dst1[3] = half4(as_type<char4>(q1.w)) * sc1;
                simdgroup_barrier(mem_flags::mem_threadgroup);
                auto as1 = ta.slice<kTileK, kTileM>(int(g * 64u + 32u), 0);
                op.run(as1, bs, acc);
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* my_ot = reinterpret_cast<threadgroup float*>(tg_scratch + sg * 2048u);
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            if (!acc.is_valid_element(i)) continue;
            const auto idx = acc.get_multidimensional_index(i);
            my_ot[uint(idx[1]) * uint(kTileN) + uint(idx[0])] = acc[i];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        if (lane < mb) {
            const uint r = lane;
            float bv = -INFINITY;
            int bi = -1;
            for (uint c = 0u; c < uint(kTileN); ++c) {
                const uint v_idx = col0 + c;
                if (v_idx >= p.vocab) break;
                const float val = p.softcap * tanh(my_ot[r * uint(kTileN) + c] * inv_cap);
                if (p.write_logits) logits[ulong(m0 + r) * p.vocab + v_idx] = val;
                if (val > bv || (val == bv && int(v_idx) < bi)) {
                    bv = val;
                    bi = int(v_idx);
                }
            }
            tg_v[sg][r] = bv;
            tg_i[sg][r] = bi;
        }
    } else if (lane < mb) {
        tg_v[sg][lane] = -INFINITY;
        tg_i[sg][lane] = -1;
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane < mb) {
        const uint r = lane;
        float bv = tg_v[0][r];
        int bi = tg_i[0][r];
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_v[s][r] > bv || (tg_v[s][r] == bv && tg_i[s][r] < bi)) {
                bv = tg_v[s][r];
                bi = tg_i[s][r];
            }
        }
        const ulong slot = ulong(m0 + r) * num_tiles + tg_id.x;
        part_val[slot] = bv;
        part_idx[slot] = bi;
    }
}

// ---------------------------------------------------------------------------
// 6. Fast GPU Sparse Logit Threshold Extraction (Eliminates 200K CPU Scan!)
// ---------------------------------------------------------------------------
// Grid: (64, rows, 1), 256 threads/TG. Each TG scans ~3136 vocab logits coalesced
// and atomically compacts every token with logit >= argmax_val[row] - window.
kernel void sparse_logits_zero_counts(
    device uint* counts [[buffer(0)]],
    constant uint& rows [[buffer(1)]],
    uint tid [[thread_position_in_grid]]) {
    if (tid < rows) counts[tid] = 0u;
}

kernel void sparse_logits_extract_kernel(
    device const float* logits [[buffer(0)]],
    device const float* argmax_val [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    device float* out_vals [[buffer(3)]],
    device atomic_uint* out_counts [[buffer(4)]],
    constant SparseLogitsParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint r = tg_id.y;
    if (r >= p.rows) return;
    const float thresh = argmax_val[r] - p.window;
    device const float* row_l = logits + ulong(r) * p.vocab;
    device int* dst_i = out_ids + ulong(r) * p.max_out_per_row;
    device float* dst_v = out_vals + ulong(r) * p.max_out_per_row;

    const uint stride = 64u * 256u;  // 16384 threads across vocab
    const uint start = tg_id.x * 256u + tid;
    for (uint v = start; v < p.vocab; v += stride) {
        const float lg = row_l[v];
        if (lg >= thresh) {
            const uint pos = atomic_fetch_add_explicit(&out_counts[r], 1u, memory_order_relaxed);
            if (pos < p.max_out_per_row) {
                dst_i[pos] = int(v);
                dst_v[pos] = lg;
            }
        }
    }
}
