#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/common.h"

// ---------------------------------------------------------------------------
// Zero-Copy MXFP8 Grouped-MoE Kernels (Layers 20..23)
// ---------------------------------------------------------------------------
// Raw safetensors layout (layers 20..23):
//   w13_weight:       F8_E4M3 [128][2304][2304] (even row = gate, odd row = up)
//   w13_weight_scale: U8      [128][2304][72]   (UE8M0 per 32 values)
//   w2_weight:        F8_E4M3 [128][2304][1152]
//   w2_weight_scale:  U8      [128][2304][36]   (UE8M0 per 32 values)

inline float mxfp8_dot16(uint4 w, uint4 xa, uint4 xb) {
    const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
    const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
    const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
    const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
    const uchar4 b0 = as_type<uchar4>(w.x), b1 = as_type<uchar4>(w.y);
    const uchar4 b2 = as_type<uchar4>(w.z), b3 = as_type<uchar4>(w.w);
    float d0 = fma(float(e4m3_signed_f16(b0.x)), x0.x,
               fma(float(e4m3_signed_f16(b0.y)), x0.y,
               fma(float(e4m3_signed_f16(b0.z)), x1.x,
                   float(e4m3_signed_f16(b0.w)) * x1.y)));
    d0 = fma(float(e4m3_signed_f16(b1.x)), x2.x,
         fma(float(e4m3_signed_f16(b1.y)), x2.y,
         fma(float(e4m3_signed_f16(b1.z)), x3.x,
         fma(float(e4m3_signed_f16(b1.w)), x3.y, d0))));
    float d1 = fma(float(e4m3_signed_f16(b2.x)), x4.x,
               fma(float(e4m3_signed_f16(b2.y)), x4.y,
               fma(float(e4m3_signed_f16(b2.z)), x5.x,
                   float(e4m3_signed_f16(b2.w)) * x5.y)));
    d1 = fma(float(e4m3_signed_f16(b3.x)), x6.x,
         fma(float(e4m3_signed_f16(b3.y)), x6.y,
         fma(float(e4m3_signed_f16(b3.z)), x7.x,
         fma(float(e4m3_signed_f16(b3.w)), x7.y, d1))));
    return d0 + d1;
}

inline void mxfp8_decode16_h(uint4 w, thread half4& r0, thread half4& r1, thread half4& r2, thread half4& r3) {
    const uchar4 b0 = as_type<uchar4>(w.x), b1 = as_type<uchar4>(w.y);
    const uchar4 b2 = as_type<uchar4>(w.z), b3 = as_type<uchar4>(w.w);
    r0 = half4(e4m3_signed_f16(b0.x), e4m3_signed_f16(b0.y), e4m3_signed_f16(b0.z), e4m3_signed_f16(b0.w));
    r1 = half4(e4m3_signed_f16(b1.x), e4m3_signed_f16(b1.y), e4m3_signed_f16(b1.z), e4m3_signed_f16(b1.w));
    r2 = half4(e4m3_signed_f16(b2.x), e4m3_signed_f16(b2.y), e4m3_signed_f16(b2.z), e4m3_signed_f16(b2.w));
    r3 = half4(e4m3_signed_f16(b3.x), e4m3_signed_f16(b3.y), e4m3_signed_f16(b3.z), e4m3_signed_f16(b3.w));
}

inline float mxfp8_dot16_h_bf16(half4 w0, half4 w1, half4 w2, half4 w3, uint4 xa, uint4 xb) {
    const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
    const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
    const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
    const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
    float d0 = fma(float(w0.x), x0.x, fma(float(w0.y), x0.y, fma(float(w0.z), x1.x, float(w0.w) * x1.y)));
    d0 = fma(float(w1.x), x2.x, fma(float(w1.y), x2.y, fma(float(w1.z), x3.x, fma(float(w1.w), x3.y, d0))));
    float d1 = fma(float(w2.x), x4.x, fma(float(w2.y), x4.y, fma(float(w2.z), x5.x, float(w2.w) * x5.y)));
    d1 = fma(float(w3.x), x6.x, fma(float(w3.y), x6.y, fma(float(w3.z), x7.x, fma(float(w3.w), x7.y, d1))));
    return d0 + d1;
}

inline void mxfp8_decode16_f(uint4 w, thread float4& r0, thread float4& r1, thread float4& r2, thread float4& r3) {
    const uchar4 b0 = as_type<uchar4>(w.x), b1 = as_type<uchar4>(w.y);
    const uchar4 b2 = as_type<uchar4>(w.z), b3 = as_type<uchar4>(w.w);
    r0 = float4(float(e4m3_signed_f16(b0.x)), float(e4m3_signed_f16(b0.y)), float(e4m3_signed_f16(b0.z)), float(e4m3_signed_f16(b0.w)));
    r1 = float4(float(e4m3_signed_f16(b1.x)), float(e4m3_signed_f16(b1.y)), float(e4m3_signed_f16(b1.z)), float(e4m3_signed_f16(b1.w)));
    r2 = float4(float(e4m3_signed_f16(b2.x)), float(e4m3_signed_f16(b2.y)), float(e4m3_signed_f16(b2.z)), float(e4m3_signed_f16(b2.w)));
    r3 = float4(float(e4m3_signed_f16(b3.x)), float(e4m3_signed_f16(b3.y)), float(e4m3_signed_f16(b3.z)), float(e4m3_signed_f16(b3.w)));
}

inline float mxfp8_dot16_f_bf16(float4 w0, float4 w1, float4 w2, float4 w3, uint4 xa, uint4 xb) {
    const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
    const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
    const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
    const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
    float d0 = fma(w0.x, x0.x, fma(w0.y, x0.y, fma(w0.z, x1.x, w0.w * x1.y)));
    d0 = fma(w1.x, x2.x, fma(w1.y, x2.y, fma(w1.z, x3.x, fma(w1.w, x3.y, d0))));
    float d1 = fma(w2.x, x4.x, fma(w2.y, x4.y, fma(w2.z, x5.x, w2.w * x5.y)));
    d1 = fma(w3.x, x6.x, fma(w3.y, x6.y, fma(w3.z, x7.x, fma(w3.w, x7.y, d1))));
    return d0 + d1;
}

template <int CNT>
inline void mxfp8_w13_cnt_impl(
    device const bfloat* x,
    device const uint4* wg_ptr,
    device const uint4* wu_ptr,
    device const uchar* sg_ptr,
    device const uchar* su_ptr,
    device const int* ent_tok,
    device bfloat* h_out,
    int e_start,
    uint j,
    uint sub,
    uint K16,
    constant MoeExpertParams& p) {
    device const uint4* xp[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) {
        xp[b] = reinterpret_cast<device const uint4*>(x + ulong(ent_tok[e_start + b]) * p.hidden);
    }
    float acc_g[CNT];
    float acc_u[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) { acc_g[b] = 0.0f; acc_u[b] = 0.0f; }

    for (uint blk = sub; blk < K16; blk += 16u) {
        const uint s_idx = blk >> 1u;
        const uint4 gw = wg_ptr[blk];
        const uint4 uw = wu_ptr[blk];
        const float gs = ue8m0_scale(sg_ptr[s_idx]);
        const float us = ue8m0_scale(su_ptr[s_idx]);
        uint4 xa[CNT], xb[CNT];
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            xa[b] = xp[b][blk * 2u];
            xb[b] = xp[b][blk * 2u + 1u];
        }
        float4 w0, w1, w2, w3;
        mxfp8_decode16_f(gw, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            acc_g[b] = fma(mxfp8_dot16_f_bf16(w0, w1, w2, w3, xa[b], xb[b]), gs, acc_g[b]);
        }
        mxfp8_decode16_f(uw, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            acc_u[b] = fma(mxfp8_dot16_f_bf16(w0, w1, w2, w3, xa[b], xb[b]), us, acc_u[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < CNT; ++b) {
        float gv = acc_g[b], uv = acc_u[b];
        gv += simd_shuffle_xor(gv, 8u); gv += simd_shuffle_xor(gv, 4u);
        gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
        uv += simd_shuffle_xor(uv, 8u); uv += simd_shuffle_xor(uv, 4u);
        uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
        if (sub == 0u) {
            h_out[ulong(e_start + b) * p.intermediate + j] =
                bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
        }
    }
}

template <int CNT>
inline void mxfp8_w2_cnt_impl(
    device const bfloat* h_in,
    device const uint4* w_ptr,
    device const uchar* s_ptr,
    device const int* ent_dst,
    device float* ex_rows_out,
    int e_start,
    uint out_row,
    uint sub,
    uint K16,
    constant MoeExpertParams& p) {
    device const uint4* hp[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) {
        hp[b] = reinterpret_cast<device const uint4*>(h_in + ulong(e_start + b) * p.intermediate);
    }
    float acc[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) acc[b] = 0.0f;

    for (uint blk = sub; blk < K16; blk += 8u) {
        const uint s_idx = blk >> 1u;
        const uint4 wv = w_ptr[blk];
        const float sc = ue8m0_scale(s_ptr[s_idx]);
        float4 w0, w1, w2, w3;
        mxfp8_decode16_f(wv, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            const uint4 ha = hp[b][blk * 2u];
            const uint4 hb = hp[b][blk * 2u + 1u];
            acc[b] = fma(mxfp8_dot16_f_bf16(w0, w1, w2, w3, ha, hb), sc, acc[b]);
        }
    }
#pragma unroll
    for (int b = 0; b < CNT; ++b) {
        float sum = acc[b];
        sum += simd_shuffle_xor(sum, 4u);
        sum += simd_shuffle_xor(sum, 2u);
        sum += simd_shuffle_xor(sum, 1u);
        if (sub == 0u) {
            const int dst_slot = ent_dst[e_start + b];
            ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = sum;
        }
    }
}

// Decode/Verify MXFP8 W13 + Softcapped SwiGLU (16 lanes/row, 8 rows/TG, uint4 loads, M=1 & M=8/16!).
kernel void moe_mxfp8_w13_swiglu_grouped(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const int* grp_expert [[buffer(2)]],
    device const int* grp_start [[buffer(3)]],
    device const int* grp_end [[buffer(4)]],
    device const int* ent_tok [[buffer(5)]],
    device bfloat* h_out [[buffer(6)]],
    constant MoeExpertParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint half_sg = lane >> 4u;
    const uint sub = lane & 15u;
    const uint j = tg_id.x * 8u + sg * 2u + half_sg;
    if (j >= p.intermediate) return;
    const uint g = tg_id.y;
    const uint e = uint(grp_expert[g]);
    const int e_start = grp_start[g];
    const int e_end = grp_end[g];

    const ulong row_w_bytes = ulong(p.hidden);        // 2304
    const ulong row_s_bytes = ulong(p.hidden >> 5u);  // 72
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    device const uint4* wg_ptr = reinterpret_cast<device const uint4*>(
        weights_base + exp_w_off + ulong(2u * j) * row_w_bytes);
    device const uint4* wu_ptr = reinterpret_cast<device const uint4*>(
        weights_base + exp_w_off + ulong(2u * j + 1u) * row_w_bytes);
    device const uchar* sg_ptr = weights_base + exp_s_off + ulong(2u * j) * row_s_bytes;
    device const uchar* su_ptr = weights_base + exp_s_off + ulong(2u * j + 1u) * row_s_bytes;

    const uint K16 = p.hidden >> 4u;  // 144 = 9 * 16

    if (e_end - e_start == 1) {
        const int tok = ent_tok[e_start];
        device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden);
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint blk = sub; blk < K16; blk += 16u) {
            const uint s_idx = blk >> 1u;
            const uint4 gw = wg_ptr[blk];
            const uint4 uw = wu_ptr[blk];
            const float gs = ue8m0_scale(sg_ptr[s_idx]);
            const float us = ue8m0_scale(su_ptr[s_idx]);
            const uint4 xa = xp[blk * 2u];
            const uint4 xb = xp[blk * 2u + 1u];
            acc_g = fma(mxfp8_dot16(gw, xa, xb), gs, acc_g);
            acc_u = fma(mxfp8_dot16(uw, xa, xb), us, acc_u);
        }
        acc_g += simd_shuffle_xor(acc_g, 8u); acc_g += simd_shuffle_xor(acc_g, 4u);
        acc_g += simd_shuffle_xor(acc_g, 2u); acc_g += simd_shuffle_xor(acc_g, 1u);
        acc_u += simd_shuffle_xor(acc_u, 8u); acc_u += simd_shuffle_xor(acc_u, 4u);
        acc_u += simd_shuffle_xor(acc_u, 2u); acc_u += simd_shuffle_xor(acc_u, 1u);
        if (sub == 0u) {
            h_out[ulong(e_start) * p.intermediate + j] =
                bfloat(swiglu_softcap_f32(acc_g, acc_u, p.gate_softcap, p.up_softcap));
        }
        return;
    }

    const int e_cnt = e_end - e_start;
    if (e_cnt == 2) { mxfp8_w13_cnt_impl<2>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, K16, p); return; }
    if (e_cnt == 3) { mxfp8_w13_cnt_impl<3>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, K16, p); return; }
    if (e_cnt == 4) { mxfp8_w13_cnt_impl<4>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, K16, p); return; }

    for (int p0 = e_start; p0 < e_end; p0 += 8) {
        const int cnt = min(8, e_end - p0);
        int tok[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) tok[b] = (b < cnt) ? ent_tok[p0 + b] : 0;

        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk = sub; blk < K16; blk += 16u) {
            const uint s_idx = blk >> 1u;
            const uint4 gw = wg_ptr[blk];
            const uint4 uw = wu_ptr[blk];
            const float gs = ue8m0_scale(sg_ptr[s_idx]);
            const float us = ue8m0_scale(su_ptr[s_idx]);
            half4 g0, g1, g2, g3, u0, u1, u2, u3;
            mxfp8_decode16_h(gw, g0, g1, g2, g3);
            mxfp8_decode16_h(uw, u0, u1, u2, u3);
            for (int b = 0; b < cnt; ++b) {
                device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(tok[b]) * p.hidden);
                const uint4 xa = xp[blk * 2u];
                const uint4 xb = xp[blk * 2u + 1u];
                acc_g[b] = fma(mxfp8_dot16_h_bf16(g0, g1, g2, g3, xa, xb), gs, acc_g[b]);
                acc_u[b] = fma(mxfp8_dot16_h_bf16(u0, u1, u2, u3, xa, xb), us, acc_u[b]);
            }
        }

        for (int b = 0; b < cnt; ++b) {
            float gv = acc_g[b], uv = acc_u[b];
            gv += simd_shuffle_xor(gv, 8u); gv += simd_shuffle_xor(gv, 4u);
            gv += simd_shuffle_xor(gv, 2u); gv += simd_shuffle_xor(gv, 1u);
            uv += simd_shuffle_xor(uv, 8u); uv += simd_shuffle_xor(uv, 4u);
            uv += simd_shuffle_xor(uv, 2u); uv += simd_shuffle_xor(uv, 1u);
            if (sub == 0u) {
                h_out[ulong(p0 + b) * p.intermediate + j] =
                    bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
            }
        }
    }
}

// Decode/Verify MXFP8 W2 (8 lanes/row, 16 rows/TG, uint4 loads, M=1 & M=8/16!).
kernel void moe_mxfp8_w2_grouped(
    device const bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const int* grp_expert [[buffer(2)]],
    device const int* grp_start [[buffer(3)]],
    device const int* grp_end [[buffer(4)]],
    device const int* ent_dst [[buffer(5)]],
    device float* ex_rows_out [[buffer(6)]],
    constant MoeExpertParams& p [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint q_sg = lane >> 3u;
    const uint sub = lane & 7u;
    const uint out_row = tg_id.x * 16u + sg * 4u + q_sg;
    if (out_row >= p.hidden) return;

    const uint g = tg_id.y;
    const uint e = uint(grp_expert[g]);
    const int e_start = grp_start[g];
    const int e_end = grp_end[g];

    const ulong row_w_bytes = ulong(p.intermediate);       // 1152
    const ulong row_s_bytes = ulong(p.intermediate >> 5u); // 36
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    device const uint4* w_ptr = reinterpret_cast<device const uint4*>(
        weights_base + exp_w_off + ulong(out_row) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(out_row) * row_s_bytes;

    const uint K16 = p.intermediate >> 4u;  // 72 = 9 * 8

    if (e_end - e_start == 1) {
        device const uint4* hp = reinterpret_cast<device const uint4*>(h_in + ulong(e_start) * p.intermediate);
        float acc = 0.0f;
        for (uint blk = sub; blk < K16; blk += 8u) {
            const uint s_idx = blk >> 1u;
            const uint4 wv = w_ptr[blk];
            const float sc = ue8m0_scale(s_ptr[s_idx]);
            const uint4 ha = hp[blk * 2u];
            const uint4 hb = hp[blk * 2u + 1u];
            acc = fma(mxfp8_dot16(wv, ha, hb), sc, acc);
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub == 0u) {
            const int dst_slot = ent_dst[e_start];
            ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = acc;
        }
        return;
    }

    const int e_cnt = e_end - e_start;
    if (e_cnt == 2) { mxfp8_w2_cnt_impl<2>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, K16, p); return; }
    if (e_cnt == 3) { mxfp8_w2_cnt_impl<3>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, K16, p); return; }
    if (e_cnt == 4) { mxfp8_w2_cnt_impl<4>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, K16, p); return; }

    for (int p0 = e_start; p0 < e_end; p0 += 8) {
        const int cnt = min(8, e_end - p0);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk = sub; blk < K16; blk += 8u) {
            const uint s_idx = blk >> 1u;
            const uint4 wv = w_ptr[blk];
            const float sc = ue8m0_scale(s_ptr[s_idx]);
            half4 w0, w1, w2, w3;
            mxfp8_decode16_h(wv, w0, w1, w2, w3);
            for (int b = 0; b < cnt; ++b) {
                device const uint4* hp = reinterpret_cast<device const uint4*>(h_in + ulong(p0 + b) * p.intermediate);
                const uint4 ha = hp[blk * 2u];
                const uint4 hb = hp[blk * 2u + 1u];
                acc[b] = fma(mxfp8_dot16_h_bf16(w0, w1, w2, w3, ha, hb), sc, acc[b]);
            }
        }

        for (int b = 0; b < cnt; ++b) {
            float sum = acc[b];
            sum += simd_shuffle_xor(sum, 4u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 1u);
            if (sub == 0u) {
                const int dst_slot = ent_dst[p0 + b];
                ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = sum;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Metal 4 MPP NAX Grouped MXFP8 Prefill (4-SG 64x32, Double-Buffered FP16 Stage!)
// ---------------------------------------------------------------------------
kernel void moe_mxfp8_w13_swiglu_nax(
    device bfloat* x_sorted [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const MoeTileDesc* tiles [[buffer(2)]],
    device bfloat* h_out [[buffer(3)]],
    constant MoeExpertParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint j0 = tg_id.x * 16u;
    const uint w_row0 = 2u * j0;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (j0 >= p.intermediate || tile.row_count == 0u) return;

    const uint e = tile.expert_id;
    const uint row_off_sg = sg * uint(kTileM);
    const bool sg_active = (row_off_sg < tile.row_count);
    const uint safe_row = sg_active ? (tile.first_row + row_off_sg) : tile.first_row;

    const ulong row_w_bytes = ulong(p.hidden);
    const ulong row_s_bytes = ulong(p.hidden >> 5u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    threadgroup uchar tg_scratch[8192];
    threadgroup half* b_stage0 = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* b_stage1 = reinterpret_cast<threadgroup half*>(tg_scratch + 2048u);

    const uint tid = sg * 32u + lane;
    const uint b_r = tid >> 2u;   // 0..31
    const uint b_c4 = tid & 3u;   // 0..3 (8 bytes = uint2)
    const uint w_abs_row = w_row0 + b_r;
    const bool live_col = w_abs_row < (2u * p.intermediate);
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    auto ta = tensor(x_sorted + ulong(safe_row) * p.hidden,
                     dextents<int, 2>{int(p.hidden), kTileM},
                     array<int, 2>{1, int(p.hidden)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        b_stage0, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        b_stage1, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_probe = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_probe), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint steps = p.hidden / uint(kTileK);
    for (uint step = 0u; step < steps; ++step) {
        const uint2 wv = live_col ? w_ptr[step * 4u + b_c4] : uint2(0u);
        const half sc = live_col ? ue8m0_prescale256_h(s_ptr[step]) : half(0.0h);
        threadgroup half* dst = ((step & 1u) ? b_stage1 : b_stage0) + b_r * kTileK + b_c4 * 8u;
        decode_mxfp8_8_to_f16_vec(wv, sc, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto as = ta.slice<kTileK, kTileM>(int(step * uint(kTileK)), 0);
            if (step & 1u) op.run(as, bs1, acc);
            else op.run(as, bs0, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;

    constexpr float kInv256 = 1.0f / 256.0f;
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (kTileM * kTileN);
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        ot[uint(idx[1]) * kTileN + uint(idx[0])] = acc[i] * kInv256;
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_rows = min(uint(kTileM), tile.row_count - row_off_sg);
    for (uint item = lane; item < sg_rows * 16u; item += 32u) {
        const uint r = item >> 4u;
        const uint jj = item & 15u;
        if (j0 + jj < p.intermediate) {
            const float gv = ot[r * kTileN + 2u * jj];
            const float uv = ot[r * kTileN + 2u * jj + 1u];
            h_out[ulong(tile.first_row + row_off_sg + r) * p.intermediate + (j0 + jj)] =
                bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
        }
    }
}

kernel void moe_mxfp8_w2_nax(
    device bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const MoeTileDesc* tiles [[buffer(2)]],
    device const int* ent_dst [[buffer(3)]],
    device float* ex_rows_out [[buffer(4)]],
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;
    constexpr int kTileK = 32;

    const uint col0 = tg_id.x * uint(kTileN);
    const MoeTileDesc tile = tiles[tg_id.y];
    if (col0 >= p.hidden || tile.row_count == 0u) return;

    const uint e = tile.expert_id;
    const uint row_off_sg = sg * uint(kTileM);
    const bool sg_active = (row_off_sg < tile.row_count);
    const uint safe_row = sg_active ? (tile.first_row + row_off_sg) : tile.first_row;

    const uint tid = sg * 32u + lane;
    threadgroup int s_dst[64];
    if (tid < 64u) {
        const uint r = min(tid, tile.row_count - 1u);
        s_dst[tid] = ent_dst[tile.first_row + r];
    }

    const ulong row_w_bytes = ulong(p.intermediate);
    const ulong row_s_bytes = ulong(p.intermediate >> 5u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    threadgroup half b_stage[2 * kTileN * kTileK];  // 4 KiB double-buffered FP16!

    const uint b_r = tid >> 2u;
    const uint b_c4 = tid & 3u;
    const uint w_abs_row = col0 + b_r;
    const bool live_col = w_abs_row < p.hidden;
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    auto ta = tensor(h_in + ulong(safe_row) * p.intermediate,
                     dextents<int, 2>{int(p.intermediate), kTileM},
                     array<int, 2>{1, int(p.intermediate)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb0(
        b_stage, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tb1(
        b_stage + kTileN * kTileK, dextents<int, 2>{kTileK, kTileN}, array<int, 2>{1, kTileK});
    auto bs0 = tb0.slice<kTileK, kTileN>(0, 0);
    auto bs1 = tb1.slice<kTileK, kTileN>(0, 0);

    constexpr auto desc = matmul2d_descriptor(
        kTileM, kTileN, kTileK, false, true, false, matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> op;
    auto a_probe = ta.slice<kTileK, kTileM>(0, 0);
    auto acc = op.template get_destination_cooperative_tensor<decltype(a_probe), decltype(bs0), float>();
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) acc[i] = 0.0f;

    const uint steps = p.intermediate / uint(kTileK);
    for (uint step = 0u; step < steps; ++step) {
        const uint2 wv = live_col ? w_ptr[step * 4u + b_c4] : uint2(0u);
        const half sc = live_col ? ue8m0_prescale256_h(s_ptr[step]) : half(0.0h);
        threadgroup half* dst = b_stage + (step & 1u) * (kTileN * kTileK) + b_r * kTileK + b_c4 * 8u;
        decode_mxfp8_8_to_f16_vec(wv, sc, dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            auto as = ta.slice<kTileK, kTileM>(int(step * uint(kTileK)), 0);
            if (step & 1u) op.run(as, bs1, acc);
            else op.run(as, bs0, acc);
        }
    }

    if (!sg_active) return;
    constexpr float kInv256 = 1.0f / 256.0f;
#pragma unroll
    for (ushort i = 0; i < acc.get_capacity(); ++i) {
        if (!acc.is_valid_element(i)) continue;
        const auto idx = acc.get_multidimensional_index(i);
        const uint r = row_off_sg + uint(idx[1]);
        const uint c = col0 + uint(idx[0]);
        if (r < tile.row_count && c < p.hidden) {
            ex_rows_out[ulong(s_dst[r]) * p.hidden + c] = acc[i] * kInv256;
        }
    }
}
