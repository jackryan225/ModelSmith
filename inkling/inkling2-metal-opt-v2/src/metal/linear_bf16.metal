#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/common.h"

// ---------------------------------------------------------------------------
// 1. M=1 Bandwidth-Saturating BF16 GEMV (2 Rows/SG = 8 Rows/TG, 2x MLP!)
// ---------------------------------------------------------------------------
// 4 simdgroups (128 threads) per threadgroup, 2 rows per simdgroup (8 rows/TG).
// Loads & unpacks x ONCE for both rows while keeping 2 independent weight uint4 streams in flight!
// All Inkling-2-Mini linear projection dimensions (3072, 2304, 1024, 384, 32, 24) are multiples of 8!

kernel void bf16_gemv_single_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16LinearParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row0 = tg_id * 8u + sg * 2u;
    if (row0 >= p.N) return;
    const bool has1 = (row0 + 1u) < p.N;
    const uint K8 = p.K >> 3u;
    device const uint4* wp0 = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_byte_offset + ulong(row0) * p.K * 2ul);
    device const uint4* wp1 = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_byte_offset + ulong(has1 ? (row0 + 1u) : row0) * p.K * 2ul);
    device const uint4* xp = reinterpret_cast<device const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const uint4 xv = xp[i];
        const uint4 wv0 = wp0[i];
        const uint4 wv1 = wp1[i];
        const float2 x0 = bf16x2_to_f32(xv.x), x1 = bf16x2_to_f32(xv.y);
        const float2 x2 = bf16x2_to_f32(xv.z), x3 = bf16x2_to_f32(xv.w);
        const float2 w00 = bf16x2_to_f32(wv0.x), w01 = bf16x2_to_f32(wv0.y);
        const float2 w02 = bf16x2_to_f32(wv0.z), w03 = bf16x2_to_f32(wv0.w);
        a0 = fma(w00.x, x0.x, fma(w00.y, x0.y, fma(w01.x, x1.x, fma(w01.y, x1.y, a0))));
        a0 = fma(w02.x, x2.x, fma(w02.y, x2.y, fma(w03.x, x3.x, fma(w03.y, x3.y, a0))));
        const float2 w10 = bf16x2_to_f32(wv1.x), w11 = bf16x2_to_f32(wv1.y);
        const float2 w12 = bf16x2_to_f32(wv1.z), w13 = bf16x2_to_f32(wv1.w);
        a1 = fma(w10.x, x0.x, fma(w10.y, x0.y, fma(w11.x, x1.x, fma(w11.y, x1.y, a1))));
        a1 = fma(w12.x, x2.x, fma(w12.y, x2.y, fma(w13.x, x3.x, fma(w13.y, x3.y, a1))));
    }
    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    if (lane == 0u) {
        y[p.out_col_off + row0] = s0;
        if (has1) y[p.out_col_off + row0 + 1u] = s1;
    }
}

// Multi-segment M=1 fused GEMV (up to 6 segments sharing input x [1, K], 8 rows/TG!).
// Grid: (total_n_tiles_8, 1, 1), threadsPerThreadgroup: 128 (2 rows/SG, 8 rows/TG).
kernel void bf16_gemv_multiseg_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    constant Bf16MultiSegParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tg_id >= p.seg_tile_start[s]) seg = s;
    }
    const uint row0 = (tg_id - p.seg_tile_start[seg]) * 8u + sg * 2u;
    if (row0 >= p.seg_rows[seg]) return;
    const bool has1 = (row0 + 1u) < p.seg_rows[seg];

    const uint K8 = p.K >> 3u;
    device const uint4* wp0 = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_off[seg] + ulong(row0) * p.K * 2ul);
    device const uint4* wp1 = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_off[seg] + ulong(has1 ? (row0 + 1u) : row0) * p.K * 2ul);
    device const uint4* xp = reinterpret_cast<device const uint4*>(x);

    float a0 = 0.0f, a1 = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const uint4 xv = xp[i];
        const uint4 wv0 = wp0[i];
        const uint4 wv1 = wp1[i];
        const float2 x0 = bf16x2_to_f32(xv.x), x1 = bf16x2_to_f32(xv.y);
        const float2 x2 = bf16x2_to_f32(xv.z), x3 = bf16x2_to_f32(xv.w);
        const float2 w00 = bf16x2_to_f32(wv0.x), w01 = bf16x2_to_f32(wv0.y);
        const float2 w02 = bf16x2_to_f32(wv0.z), w03 = bf16x2_to_f32(wv0.w);
        a0 = fma(w00.x, x0.x, fma(w00.y, x0.y, fma(w01.x, x1.x, fma(w01.y, x1.y, a0))));
        a0 = fma(w02.x, x2.x, fma(w02.y, x2.y, fma(w03.x, x3.x, fma(w03.y, x3.y, a0))));
        const float2 w10 = bf16x2_to_f32(wv1.x), w11 = bf16x2_to_f32(wv1.y);
        const float2 w12 = bf16x2_to_f32(wv1.z), w13 = bf16x2_to_f32(wv1.w);
        a1 = fma(w10.x, x0.x, fma(w10.y, x0.y, fma(w11.x, x1.x, fma(w11.y, x1.y, a1))));
        a1 = fma(w12.x, x2.x, fma(w12.y, x2.y, fma(w13.x, x3.x, fma(w13.y, x3.y, a1))));
    }
    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    if (lane == 0u) {
        const uint col = p.seg_out_col_off[seg] + row0;
        const uint b = p.seg_out_buf[seg];
        device float* dst = (b == 0u) ? y0 : (b == 1u ? y1 : y2);
        dst[col] = s0;
        if (has1) dst[col + 1u] = s1;
    }
}

// ---------------------------------------------------------------------------
// 2. Register-Blocked Multi-Row BF16 GEMV (M = 1..8, Zero TG Mem, Single Weight Read)
// ---------------------------------------------------------------------------
// Reads each 16B weight vector ONCE and accumulates up to 8 rows simultaneously in registers.
template <uint MaxM>
inline void bf16_gemv_row_block(
    device const bfloat* x,
    device const uint4* wp,
    uint M,
    uint K,
    uint lane,
    thread float (&acc)[MaxM]) {
    const uint K8 = K >> 3u;
#pragma unroll
    for (uint m = 0u; m < MaxM; ++m) acc[m] = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const uint4 wv = wp[i];
        const float2 w0 = bf16x2_to_f32(wv.x);
        const float2 w1 = bf16x2_to_f32(wv.y);
        const float2 w2 = bf16x2_to_f32(wv.z);
        const float2 w3 = bf16x2_to_f32(wv.w);
#pragma unroll
        for (uint m = 0u; m < MaxM; ++m) {
            if (m >= M) break;
            const uint4 xv = reinterpret_cast<device const uint4*>(x + ulong(m) * K)[i];
            const float2 x0 = bf16x2_to_f32(xv.x);
            const float2 x1 = bf16x2_to_f32(xv.y);
            const float2 x2 = bf16x2_to_f32(xv.z);
            const float2 x3 = bf16x2_to_f32(xv.w);
            float a = acc[m];
            a = fma(w0.x, x0.x, fma(w0.y, x0.y, a));
            a = fma(w1.x, x1.x, fma(w1.y, x1.y, a));
            a = fma(w2.x, x2.x, fma(w2.y, x2.y, a));
            a = fma(w3.x, x3.x, fma(w3.y, x3.y, a));
            acc[m] = a;
        }
    }
#pragma unroll
    for (uint m = 0u; m < MaxM; ++m) {
        if (m < M) acc[m] = simd_sum(acc[m]);
    }
}

kernel void bf16_gemv_single_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16LinearParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x * 4u + sg;
    if (row >= p.N) return;
    const uint m0 = tg_id.y * 8u;
    const uint mb = min(8u, p.M - m0);
    device const uint4* wp = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_byte_offset + ulong(row) * p.K * 2ul);
    float acc[8];
    bf16_gemv_row_block<8u>(x + ulong(m0) * p.K, wp, mb, p.K, lane, acc);
    if (lane == 0u) {
        for (uint m = 0u; m < mb; ++m) {
            y[ulong(m0 + m) * p.out_stride + p.out_col_off + row] = acc[m];
        }
    }
}

kernel void bf16_gemv_multiseg_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    constant Bf16MultiSegParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tg_id.x >= p.seg_tile_start[s]) seg = s;
    }
    const uint local_row = (tg_id.x - p.seg_tile_start[seg]) * 4u + sg;
    if (local_row >= p.seg_rows[seg]) return;
    const uint m0 = tg_id.y * 8u;
    const uint mb = min(8u, p.M - m0);
    device const uint4* wp = reinterpret_cast<device const uint4*>(
        weights_base + p.weight_off[seg] + ulong(local_row) * p.K * 2ul);
    float acc[8];
    bf16_gemv_row_block<8u>(x + ulong(m0) * p.K, wp, mb, p.K, lane, acc);
    if (lane == 0u) {
        const uint col = p.seg_out_col_off[seg] + local_row;
        const uint b = p.seg_out_buf[seg];
        const uint ld = p.ld_out[b];
        device float* dst = (b == 0u) ? y0 : (b == 1u ? y1 : y2);
        for (uint m = 0u; m < mb; ++m) {
            dst[ulong(m0 + m) * ld + col] = acc[m];
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Metal 4 MPP NAX BF16 GEMM (Prefill M > 32: Zero-Barrier 2x2 SG 64x64!)
// ---------------------------------------------------------------------------
// 4 simdgroups (128 threads) per TG in 2x2 layout: each SG computes 32x32 via NAX matmul2d(32,32,32)
// -> 64 rows x 64 cols per TG with ZERO TG barriers on full tiles (2x arithmetic intensity over 16x32)!
// Handles any non-multiple-of-32 tail (wsink N=24) via a 2 KiB TG staging buffer + NAX matmul2d!
// Grid: (ceil(N / 64), ceil(M / 64), 1), threadsPerThreadgroup: (128, 1, 1).
kernel void bf16_gemm_nax_single(
    device bfloat* x [[buffer(0)]],
    device uchar* weights_base [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16LinearParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint sg_m = sg >> 1u;   // 0..1
    const uint sg_n = sg & 1u;    // 0..1
    const uint row0 = tg_id.y * 64u + sg_m * uint(kTileM);
    const uint col0 = tg_id.x * 64u + sg_n * uint(kTileN);
    if (row0 >= p.M || col0 >= p.N) return;

    const uint K = p.K;
    const uint steps = K / uint(kTileK);

    auto a = tensor(x + ulong(row0) * K, dextents<int, 2>{int(K), kTileM}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    if (col0 + uint(kTileN) <= p.N) {
        device bfloat* w_ptr = reinterpret_cast<device bfloat*>(
            weights_base + p.weight_byte_offset + ulong(col0) * K * 2ul);
        auto b = tensor(w_ptr, dextents<int, 2>{int(K), kTileN}, array<int, 2>{1, int(K)});
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto b0 = b.slice<kTileK, kTileN>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        for (uint s = 0u; s < steps; ++s) {
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            auto bs = b.slice<kTileK, kTileN>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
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
    } else {
        threadgroup bfloat b_tail[4][kTileN * kTileK];
        threadgroup bfloat* bt_ptr = b_tail[sg];
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
            bt_ptr, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
        auto bs = bt.slice<kTileK, kTileN>(0, 0);
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        const bool live_col = (col0 + lane) < p.N;
        device const uint4* w_row = reinterpret_cast<device const uint4*>(
            weights_base + p.weight_byte_offset + ulong(live_col ? (col0 + lane) : 0u) * K * 2ul);
        threadgroup uint4* b_dst = reinterpret_cast<threadgroup uint4*>(bt_ptr + lane * uint(kTileK));
        for (uint s = 0u; s < steps; ++s) {
            if (live_col) {
                b_dst[0] = w_row[s * 4u + 0u];
                b_dst[1] = w_row[s * 4u + 1u];
                b_dst[2] = w_row[s * 4u + 2u];
                b_dst[3] = w_row[s * 4u + 3u];
            } else {
                b_dst[0] = uint4(0u);
                b_dst[1] = uint4(0u);
                b_dst[2] = uint4(0u);
                b_dst[3] = uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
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
}

// Multi-segment NAX BF16 GEMM for Prefill (M > 32, 2x2 SG = 64 rows x 64 cols per TG, ZERO barriers on full tiles!).
// seg_tile_start is in 32-col tiles; launch Grid: ((total_n_tiles + 1) / 2, (M + 63) / 64, 1), 128 threads.
kernel void bf16_gemm_nax_multiseg(
    device bfloat* x [[buffer(0)]],
    device uchar* weights_base [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    constant Bf16MultiSegParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint tile32 = tg_id.x * 2u + sg_n;
    const uint row0 = tg_id.y * 64u + sg_m * uint(kTileM);
    if (tile32 >= p.total_n_tiles || row0 >= p.M) return;

    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile32 >= p.seg_tile_start[s]) seg = s;
    }
    const uint col0 = (tile32 - p.seg_tile_start[seg]) * uint(kTileN);
    const uint seg_n = p.seg_rows[seg];
    const uint K = p.K;
    const uint steps = K / uint(kTileK);

    auto a = tensor(x + ulong(row0) * K, dextents<int, 2>{int(K), kTileM}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    const uint out_b = p.seg_out_buf[seg];
    const uint ld = p.ld_out[out_b];
    const uint col_off = p.seg_out_col_off[seg];
    device float* dst_buf = (out_b == 0u) ? y0 : (out_b == 1u ? y1 : y2);

    if (col0 + uint(kTileN) <= seg_n) {
        device bfloat* w_ptr = reinterpret_cast<device bfloat*>(
            weights_base + p.weight_off[seg] + ulong(col0) * K * 2ul);
        auto b = tensor(w_ptr, dextents<int, 2>{int(K), kTileN}, array<int, 2>{1, int(K)});
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto b0 = b.slice<kTileK, kTileN>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        for (uint s = 0u; s < steps; ++s) {
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            auto bs = b.slice<kTileK, kTileN>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
        }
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
    } else {
        // Tail segment (wsink N=24): pad 24 -> 32 in 2 KiB per-SG TG mem and run exact NAX!
        threadgroup bfloat b_tail[4][kTileN * kTileK];
        threadgroup bfloat* bt_ptr = b_tail[sg];
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
            bt_ptr, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
        auto bs = bt.slice<kTileK, kTileN>(0, 0);
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        const bool live_col = (col0 + lane) < seg_n;
        device const uint4* w_row = reinterpret_cast<device const uint4*>(
            weights_base + p.weight_off[seg] + ulong(live_col ? (col0 + lane) : 0u) * K * 2ul);
        threadgroup uint4* b_dst = reinterpret_cast<threadgroup uint4*>(bt_ptr + lane * uint(kTileK));
        for (uint s = 0u; s < steps; ++s) {
            if (live_col) {
                b_dst[0] = w_row[s * 4u + 0u];
                b_dst[1] = w_row[s * 4u + 1u];
                b_dst[2] = w_row[s * 4u + 2u];
                b_dst[3] = w_row[s * 4u + 3u];
            } else {
                b_dst[0] = uint4(0u);
                b_dst[1] = uint4(0u);
                b_dst[2] = uint4(0u);
                b_dst[3] = uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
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
}

// ---------------------------------------------------------------------------
// 3b. Metal 4 MPP NAX BF16 GEMM Specialized for M = 8..32 Verify (Multi-SG, Zero TG-Slot Cap!)
// ---------------------------------------------------------------------------
// 2 simdgroups (64 threads) per TG = 64 cols/TG -> 36 TGs x 2 SGs for wo (N=2304),
// eliminating M5 Max's 1-SG TG-slot cap while keeping ~1 TG per GPU core!
// Grid: (ceil(N / 64), ceil(M / 16), 1), 64 threads (2 SGs).
kernel void bf16_gemm_nax_single_m16(
    device bfloat* x [[buffer(0)]],
    device uchar* weights_base [[buffer(1)]],
    device float* y [[buffer(2)]],
    constant Bf16LinearParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint col0 = (tg_id.x * 2u + sg) * uint(kTileN);
    const uint row0 = tg_id.y * uint(kTileM);
    if (col0 >= p.N || row0 >= p.M) return;

    const uint K = p.K;
    const uint steps = K / uint(kTileK);

    auto a = tensor(x + ulong(row0) * K, dextents<int, 2>{int(K), kTileM}, array<int, 2>{1, int(K)});
    device bfloat* w_ptr = reinterpret_cast<device bfloat*>(
        weights_base + p.weight_byte_offset + ulong(col0) * K * 2ul);
    auto b = tensor(w_ptr, dextents<int, 2>{int(K), kTileN}, array<int, 2>{1, int(K)});

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = a.slice<kTileK, kTileM>(0, 0);
    auto b0 = b.slice<kTileK, kTileN>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint s = 0u; s < steps; ++s) {
        auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
        auto bs = b.slice<kTileK, kTileN>(int(s * uint(kTileK)), 0);
        op.run(as, bs, acc);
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

// Multi-segment NAX BF16 GEMM for M = 8..32 (4 SGs = 128 cols/TG, NAX-accelerated wsink N=24 tail!).
// Matches unembed_softcap_partial_nax_m16's 4-SG/TG layout (423 GB/s!), zero 1-SG TG-slot cap!
// Grid: (ceil(total_n_tiles / 4), ceil(M / 16), 1), 128 threads (4 SGs).
kernel void bf16_gemm_nax_multiseg_m16(
    device bfloat* x [[buffer(0)]],
    device uchar* weights_base [[buffer(1)]],
    device float* y0 [[buffer(2)]],
    device float* y1 [[buffer(3)]],
    device float* y2 [[buffer(4)]],
    constant Bf16MultiSegParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint tile32 = tg_id.x * 4u + sg;
    const uint row0 = tg_id.y * uint(kTileM);
    if (tile32 >= p.total_n_tiles || row0 >= p.M) return;

    uint seg = 0u;
    for (uint s = 0u; s < p.n_segs; ++s) {
        if (tile32 >= p.seg_tile_start[s]) seg = s;
    }
    const uint col0 = (tile32 - p.seg_tile_start[seg]) * uint(kTileN);
    const uint seg_n = p.seg_rows[seg];
    const uint K = p.K;
    const uint steps = K / uint(kTileK);

    auto a = tensor(x + ulong(row0) * K, dextents<int, 2>{int(K), kTileM}, array<int, 2>{1, int(K)});
    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;

    const uint out_b = p.seg_out_buf[seg];
    const uint ld = p.ld_out[out_b];
    const uint col_off = p.seg_out_col_off[seg];
    device float* dst_buf = (out_b == 0u) ? y0 : (out_b == 1u ? y1 : y2);

    if (col0 + uint(kTileN) <= seg_n) {
        device bfloat* w_ptr = reinterpret_cast<device bfloat*>(
            weights_base + p.weight_off[seg] + ulong(col0) * K * 2ul);
        auto b = tensor(w_ptr, dextents<int, 2>{int(K), kTileN}, array<int, 2>{1, int(K)});
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto b0 = b.slice<kTileK, kTileN>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        for (uint s = 0u; s < steps; ++s) {
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            auto bs = b.slice<kTileK, kTileN>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
        }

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
    } else {
        // Fast NAX tail path for wsink (N=24): per-SG 2 KiB TG staging!
        threadgroup bfloat b_tail[4][kTileN * kTileK];
        threadgroup bfloat* bt_ptr = b_tail[sg];
        tensor<threadgroup bfloat, dextents<int, 2>, tensor_inline> bt(
            bt_ptr, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
        auto bs = bt.slice<kTileK, kTileN>(0, 0);
        auto a0 = a.slice<kTileK, kTileM>(0, 0);
        auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(bs), float>();
#pragma unroll
        for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

        const bool live_col = (col0 + lane) < seg_n;
        device const uint4* w_row = reinterpret_cast<device const uint4*>(
            weights_base + p.weight_off[seg] + ulong(live_col ? (col0 + lane) : 0u) * K * 2ul);
        threadgroup uint4* b_dst = reinterpret_cast<threadgroup uint4*>(bt_ptr + lane * uint(kTileK));
        for (uint s = 0u; s < steps; ++s) {
            if (live_col) {
                b_dst[0] = w_row[s * 4u + 0u];
                b_dst[1] = w_row[s * 4u + 1u];
                b_dst[2] = w_row[s * 4u + 2u];
                b_dst[3] = w_row[s * 4u + 3u];
            } else {
                b_dst[0] = uint4(0u);
                b_dst[1] = uint4(0u);
                b_dst[2] = uint4(0u);
                b_dst[3] = uint4(0u);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
            op.run(as, bs, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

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
}

// ---------------------------------------------------------------------------
// 4. Fused LM Head (Unembed BF16 [200058, 2304]) + Softcap(30) + Partial Argmax
// ---------------------------------------------------------------------------
// Grid: (num_vocab_tiles, rows, 1), 128 threads (4 SGs), each TG processes 16 vocab rows (4 per SG).
// Reduces to 1 (max_val, max_idx) per TG -> 12504 partials -> reduced by argmax_finalize_kernel!
// For M <= 8, multi-row unembed reads the 922 MB unembed matrix ONCE for all rows!
kernel void unembed_softcap_partial_m1(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* logits [[buffer(2)]],
    device float* part_val [[buffer(3)]],
    device int* part_idx [[buffer(4)]],
    constant UnembedArgmaxParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kRowsPerSG = 4u;
    constexpr uint kRowsPerTG = 16u;
    const uint K8 = p.hidden >> 3u;
    const float inv_cap = 1.0f / p.softcap;

    const uint v0 = tg_id * kRowsPerTG + sg * kRowsPerSG;
    float best_v = -INFINITY;
    int best_i = -1;

    if (v0 < p.vocab) {
        // Compute all 4 vocab rows SIMULTANEOUSLY in ONE K loop: 4x fewer x loads + 4x weight MLP!
        const uint v1 = min(v0 + 1u, p.vocab - 1u);
        const uint v2 = min(v0 + 2u, p.vocab - 1u);
        const uint v3 = min(v0 + 3u, p.vocab - 1u);
        device const uint4* wp0 = reinterpret_cast<device const uint4*>(weights_base + p.weight_byte_offset + ulong(v0) * p.hidden * 2ul);
        device const uint4* wp1 = reinterpret_cast<device const uint4*>(weights_base + p.weight_byte_offset + ulong(v1) * p.hidden * 2ul);
        device const uint4* wp2 = reinterpret_cast<device const uint4*>(weights_base + p.weight_byte_offset + ulong(v2) * p.hidden * 2ul);
        device const uint4* wp3 = reinterpret_cast<device const uint4*>(weights_base + p.weight_byte_offset + ulong(v3) * p.hidden * 2ul);
        device const uint4* xp = reinterpret_cast<device const uint4*>(x);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint i = lane; i < K8; i += 32u) {
            const uint4 xv = xp[i];
            const uint4 w0 = wp0[i];
            const uint4 w1 = wp1[i];
            const uint4 w2 = wp2[i];
            const uint4 w3 = wp3[i];
            const float2 x0 = bf16x2_to_f32(xv.x), x1 = bf16x2_to_f32(xv.y);
            const float2 x2 = bf16x2_to_f32(xv.z), x3 = bf16x2_to_f32(xv.w);

            const float2 u00 = bf16x2_to_f32(w0.x), u01 = bf16x2_to_f32(w0.y);
            const float2 u02 = bf16x2_to_f32(w0.z), u03 = bf16x2_to_f32(w0.w);
            a0 = fma(u00.x, x0.x, fma(u00.y, x0.y, fma(u01.x, x1.x, fma(u01.y, x1.y, a0))));
            a0 = fma(u02.x, x2.x, fma(u02.y, x2.y, fma(u03.x, x3.x, fma(u03.y, x3.y, a0))));

            const float2 u10 = bf16x2_to_f32(w1.x), u11 = bf16x2_to_f32(w1.y);
            const float2 u12 = bf16x2_to_f32(w1.z), u13 = bf16x2_to_f32(w1.w);
            a1 = fma(u10.x, x0.x, fma(u10.y, x0.y, fma(u11.x, x1.x, fma(u11.y, x1.y, a1))));
            a1 = fma(u12.x, x2.x, fma(u12.y, x2.y, fma(u13.x, x3.x, fma(u13.y, x3.y, a1))));

            const float2 u20 = bf16x2_to_f32(w2.x), u21 = bf16x2_to_f32(w2.y);
            const float2 u22 = bf16x2_to_f32(w2.z), u23 = bf16x2_to_f32(w2.w);
            a2 = fma(u20.x, x0.x, fma(u20.y, x0.y, fma(u21.x, x1.x, fma(u21.y, x1.y, a2))));
            a2 = fma(u22.x, x2.x, fma(u22.y, x2.y, fma(u23.x, x3.x, fma(u23.y, x3.y, a2))));

            const float2 u30 = bf16x2_to_f32(w3.x), u31 = bf16x2_to_f32(w3.y);
            const float2 u32 = bf16x2_to_f32(w3.z), u33 = bf16x2_to_f32(w3.w);
            a3 = fma(u30.x, x0.x, fma(u30.y, x0.y, fma(u31.x, x1.x, fma(u31.y, x1.y, a3))));
            a3 = fma(u32.x, x2.x, fma(u32.y, x2.y, fma(u33.x, x3.x, fma(u33.y, x3.y, a3))));
        }

        float vals[4] = {simd_sum(a0), simd_sum(a1), simd_sum(a2), simd_sum(a3)};
        if (lane == 0u) {
            for (uint rr = 0u; rr < kRowsPerSG; ++rr) {
                const uint v_idx = v0 + rr;
                if (v_idx >= p.vocab) break;
                const float val = p.softcap * tanh(vals[rr] * inv_cap);
                if (p.write_logits) logits[v_idx] = val;
                if (val > best_v || (val == best_v && int(v_idx) < best_i)) {
                    best_v = val;
                    best_i = int(v_idx);
                }
            }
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

// Multi-row unembed + softcap(30) + partial argmax (reads unembed weights ONCE per 8 rows!).
// Grid: (ceil(vocab / 16), ceil(rows / 8), 1), 128 threads (4 SGs).
kernel void unembed_softcap_partial_m8(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* logits [[buffer(2)]],
    device float* part_val [[buffer(3)]],
    device int* part_idx [[buffer(4)]],
    constant UnembedArgmaxParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kRowsPerSG = 4u;
    constexpr uint kRowsPerTG = 16u;
    const uint m0 = tg_id.y * 8u;
    const uint mb = min(8u, p.rows - m0);
    const uint num_tiles = (p.vocab + kRowsPerTG - 1u) / kRowsPerTG;
    const float inv_cap = 1.0f / p.softcap;

    float best_v[8];
    int best_i[8];
#pragma unroll
    for (uint m = 0u; m < 8u; ++m) {
        best_v[m] = -INFINITY;
        best_i[m] = -1;
    }

    for (uint rr = 0u; rr < kRowsPerSG; ++rr) {
        const uint v_idx = tg_id.x * kRowsPerTG + sg * kRowsPerSG + rr;
        if (v_idx >= p.vocab) break;
        device const uint4* wp = reinterpret_cast<device const uint4*>(
            weights_base + p.weight_byte_offset + ulong(v_idx) * p.hidden * 2ul);
        float acc[8];
        bf16_gemv_row_block<8u>(x + ulong(m0) * p.hidden, wp, mb, p.hidden, lane, acc);
        if (lane == 0u) {
            for (uint m = 0u; m < mb; ++m) {
                const float val = p.softcap * tanh(acc[m] * inv_cap);
                if (p.write_logits) logits[ulong(m0 + m) * p.vocab + v_idx] = val;
                if (val > best_v[m] || (val == best_v[m] && int(v_idx) < best_i[m])) {
                    best_v[m] = val;
                    best_i[m] = int(v_idx);
                }
            }
        }
    }

    threadgroup float tg_v[4][8];
    threadgroup int tg_i[4][8];
    if (lane == 0u) {
        for (uint m = 0u; m < mb; ++m) {
            tg_v[sg][m] = best_v[m];
            tg_i[sg][m] = best_i[m];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane < mb) {
        const uint m = lane;
        float bv = tg_v[0][m];
        int bi = tg_i[0][m];
        for (uint s = 1u; s < 4u; ++s) {
            if (tg_v[s][m] > bv || (tg_v[s][m] == bv && tg_i[s][m] < bi)) {
                bv = tg_v[s][m];
                bi = tg_i[s][m];
            }
        }
        const ulong slot = ulong(m0 + m) * num_tiles + tg_id.x;
        part_val[slot] = bv;
        part_idx[slot] = bi;
    }
}

// Metal 4 NAX Multi-Row Unembed + Softcap(30) + Partial Argmax (reads 922 MB ONCE for up to 16 rows!).
// Grid: (ceil(vocab / 128) = 1563, ceil(rows / 16), 1), 128 threads (4 SGs x 32 vocab cols/SG).
// Since vocab_padded = 201024 >= 1563 * 128 = 200064, every 32-col tile is 100% in-bounds!
kernel void unembed_softcap_partial_nax_m16(
    device bfloat* x [[buffer(0)]],
    device uchar* weights_base [[buffer(1)]],
    device float* logits [[buffer(2)]],
    device float* part_val [[buffer(3)]],
    device int* part_idx [[buffer(4)]],
    constant UnembedArgmaxParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;
    constexpr uint kVocabPerTG = 128u;

    const uint m0 = tg_id.y * uint(kTileM);
    const uint mb = min(uint(kTileM), p.rows - m0);
    const uint col0 = tg_id.x * kVocabPerTG + sg * uint(kTileN);
    const uint num_tiles = (p.vocab + kVocabPerTG - 1u) / kVocabPerTG;
    const uint K = p.hidden;
    const uint steps = K / uint(kTileK);
    const float inv_cap = 1.0f / p.softcap;

    auto a = tensor(x + ulong(m0) * K, dextents<int, 2>{int(K), kTileM}, array<int, 2>{1, int(K)});
    device bfloat* w_ptr = reinterpret_cast<device bfloat*>(
        weights_base + p.weight_byte_offset + ulong(col0) * K * 2ul);
    auto b = tensor(w_ptr, dextents<int, 2>{int(K), kTileN}, array<int, 2>{1, int(K)});

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a0 = a.slice<kTileK, kTileM>(0, 0);
    auto b0 = b.slice<kTileK, kTileN>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a0), decltype(b0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    for (uint s = 0u; s < steps; ++s) {
        auto as = a.slice<kTileK, kTileM>(int(s * uint(kTileK)), 0);
        auto bs = b.slice<kTileK, kTileN>(int(s * uint(kTileK)), 0);
        op.run(as, bs, acc);
    }

    threadgroup float ot[4][kTileM * kTileN];
    threadgroup float* my_ot = ot[sg];
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        my_ot[uint(idx[1]) * uint(kTileN) + uint(idx[0])] = acc[i];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // 16 rows -> lanes 0..15 each scan 32 vocab columns for row `lane`!
    threadgroup float tg_v[4][16];
    threadgroup int tg_i[4][16];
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

// Finalize argmax over num_tiles partials per row.
// Grid: (rows, 1, 1), 256 threads.
kernel void argmax_finalize_kernel(
    device const float* part_val [[buffer(0)]],
    device const int* part_idx [[buffer(1)]],
    device float* out_val [[buffer(2)]],
    device int* out_idx [[buffer(3)]],
    constant uint& num_tiles [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const ulong base = ulong(row) * num_tiles;
    float bv = -INFINITY;
    int bi = -1;
    for (uint i = tid; i < num_tiles; i += 256u) {
        const float v = part_val[base + i];
        const int idx = part_idx[base + i];
        if (v > bv || (v == bv && idx < bi)) {
            bv = v;
            bi = idx;
        }
    }
    // SIMD reduce
    for (ushort off = 16u; off > 0u; off >>= 1u) {
        const float ov = simd_shuffle_xor(bv, off);
        const int oi = simd_shuffle_xor(bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float sv[8];
    threadgroup int si[8];
    if (lane == 0u) {
        sv[sg] = bv;
        si[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float fv = sv[0];
        int fi = si[0];
        for (uint s = 1u; s < 8u; ++s) {
            if (sv[s] > fv || (sv[s] == fv && si[s] < fi)) {
                fv = sv[s];
                fi = si[s];
            }
        }
        out_val[row] = fv;
        out_idx[row] = fi;
    }
}
