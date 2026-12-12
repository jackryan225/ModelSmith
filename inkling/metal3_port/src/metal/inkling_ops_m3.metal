#pragma clang fp reassociate(off)
#include "m3_sg_helpers.h"

// Helper: threadgroup sum over 256 threads (8 simdgroups) in deterministic sg order.
inline float tg_sum_256(float v, uint lane, uint sg, threadgroup float* red8) {
    v = simd_sum(v);
    if (lane == 0u) red8[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float s = 0.0f;
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) s += red8[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    return s;
}

// Single-barrier 2-scalar reduction using a dedicated per-iteration slot (eliminates trailing barrier!).
inline float2 tg_sum2_256_once(float2 v, uint lane, uint sg, threadgroup float2* red8) {
    v = float2(simd_sum(v.x), simd_sum(v.y));
    if (lane == 0u) red8[sg] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float2 s = float2(0.0f);
#pragma unroll
    for (uint i = 0u; i < 8u; ++i) s += red8[i];
    return s;
}

// ---------------------------------------------------------------------------
// 1. Token Embedding Gather (BF16) + RMSNorm -> FP32 X0
// ---------------------------------------------------------------------------
// Grid: (rows, 1, 1), 256 threads (9 elements/thread for hidden=2304).
kernel void embed_norm_kernel(
    device const int* tokens [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* embed_norm_w [[buffer(2)]],
    device float* x0_out [[buffer(3)]],
    constant EmbedNormParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const uint tok = uint(tokens[row]);
    device const bfloat* erow = reinterpret_cast<device const bfloat*>(
        weights_base + p.embed_byte_offset + ulong(tok) * p.hidden * 2ul);

    float vals[9];
    float ss = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float v = float(erow[c]);
        vals[j] = v;
        ss = fma(v, v, ss);
    }
    threadgroup float red[8];
    const float total_ss = tg_sum_256(ss, lane, sg, red);
    const float inv = rsqrt(total_ss / float(p.hidden) + p.eps);
    device float* dst = x0_out + ulong(row) * p.hidden;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        dst[c] = vals[j] * inv * embed_norm_w[c];
    }
}

// ---------------------------------------------------------------------------
// 2. Block Attention-Residual Mix + Optional RMSNorm (attnres_mix_norm)
// ---------------------------------------------------------------------------
// Grid: (rows, n_queries, 1), 256 threads (9 elements/thread).
// State pointers passed as separate role slots via an array of base offsets inside a single role_buf!
// role_buf holds 8 role planes, each of stride `role_plane_floats`.
// `state_slots[0..n_states-1]` selects which role planes participate.

kernel void attnres_mix_norm_kernel(
    device const float* role_buf [[buffer(0)]],
    device const float* queries [[buffer(1)]],
    device const float* norm_w [[buffer(2)]],
    device float* out_mix [[buffer(3)]],
    device bfloat* out_bf16_0 [[buffer(4)]],
    device bfloat* out_bf16_1 [[buffer(5)]],
    device bfloat* out_bf16_2 [[buffer(6)]],
    device float* out_f32 [[buffer(7)]],
    constant AttnResMixNormParams& p [[buffer(8)]],
    constant MixSlotTable& st [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint q = tg_id.y;
    if (row >= p.rows || q >= p.n_queries) return;

    threadgroup float red[8];
    threadgroup float2 red2[kMaxMixStates][8];
    float mixed[9];

    if (p.has_query == 0u) {
        // Layer 0 attention input: passthrough last state directly.
        const uint sl = st.slots[p.n_states - 1u];
        device const float* src = role_buf + ulong(sl) * st.role_plane_floats + ulong(row) * p.hidden;
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) {
            mixed[j] = src[tid + j * 256u];
        }
    } else {
        device const float* qvec = queries + ulong(p.query_row_offset + q) * p.hidden;
        float inv[kMaxMixStates];
        float sc[kMaxMixStates];
        const float inv_sqrt_d = rsqrt(float(p.hidden));

        for (uint i = 0u; i < p.n_states; ++i) {
            const uint sl = st.slots[i];
            device const float* src = role_buf + ulong(sl) * st.role_plane_floats + ulong(row) * p.hidden;
            float ss = 0.0f;
            float dot = 0.0f;
#pragma unroll
            for (uint j = 0u; j < 9u; ++j) {
                const uint c = tid + j * 256u;
                const float x = src[c];
                ss = fma(x, x, ss);
                dot = fma(qvec[c], x, dot);
            }
            const float2 tot = tg_sum2_256_once(float2(ss, dot), lane, sg, red2[i]);
            inv[i] = rsqrt(tot.x / float(p.hidden) + p.eps);
            sc[i] = tot.y * inv[i] * inv_sqrt_d;
        }
        float mx = sc[0];
        for (uint i = 1u; i < p.n_states; ++i) mx = max(mx, sc[i]);
        float den = 0.0f;
        for (uint i = 0u; i < p.n_states; ++i) {
            sc[i] = exp(sc[i] - mx);
            den += sc[i];
        }
        float w[kMaxMixStates];
        for (uint i = 0u; i < p.n_states; ++i) w[i] = (sc[i] / den) * inv[i];
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) mixed[j] = 0.0f;
        for (uint i = 0u; i < p.n_states; ++i) {
            const uint sl = st.slots[i];
            device const float* src = role_buf + ulong(sl) * st.role_plane_floats + ulong(row) * p.hidden;
            const float wi = w[i];
#pragma unroll
            for (uint j = 0u; j < 9u; ++j) {
                mixed[j] = fma(wi, src[tid + j * 256u], mixed[j]);
            }
        }
    }

    if (p.write_mix != 0u) {
        device float* dst = out_mix + ulong(q) * p.out_q_stride_floats + ulong(row) * p.hidden;
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) dst[tid + j * 256u] = mixed[j];
        return;
    }

    // RMSNorm with norm_w + write BF16 (and optional FP32)
    float ss = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) ss = fma(mixed[j], mixed[j], ss);
    const float tot_ss = tg_sum_256(ss, lane, sg, red);
    const float inv = rsqrt(tot_ss / float(p.hidden) + p.eps);

    device const float* nw = norm_w + st.norm_offsets[q];
    device bfloat* ob = (q == 0u) ? out_bf16_0 : (q == 1u ? out_bf16_1 : out_bf16_2);
    device bfloat* dst_b = ob + ulong(row) * p.hidden;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float y = mixed[j] * inv * nw[c];
        dst_b[c] = bfloat(y);
        if (p.write_f32 != 0u && q == 0u) {
            out_f32[ulong(row) * p.hidden + c] = y;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Cross-Pass Message Bank Mix (48 streams from 2 bank states in 1 dispatch!)
// ---------------------------------------------------------------------------
// Grid: (rows, 48, 1), 256 threads.
kernel void cross_pass_msg_kernel(
    device const float* bank0 [[buffer(0)]],
    device const float* bank1 [[buffer(1)]],
    device const float* msg_queries [[buffer(2)]],  // [48][2304] FP32
    device float* msg_out [[buffer(3)]],            // [48][rows][2304] FP32
    constant CrossPassMsgParams& p [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint q = tg_id.y;
    if (row >= p.rows || q >= p.n_queries) return;

    device const float* s0 = bank0 + ulong(row) * p.hidden;
    device const float* s1 = bank1 + ulong(row) * p.hidden;
    device const float* qv = msg_queries + ulong(q) * p.hidden;

    float v0[9], v1[9];
    float ss0 = 0.0f, ss1 = 0.0f, d0 = 0.0f, d1 = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float a = s0[c], b = s1[c], qc = qv[c];
        v0[j] = a;
        v1[j] = b;
        ss0 = fma(a, a, ss0);
        ss1 = fma(b, b, ss1);
        d0 = fma(qc, a, d0);
        d1 = fma(qc, b, d1);
    }
    threadgroup float2 red2[2][8];
    const float2 tot0 = tg_sum2_256_once(float2(ss0, d0), lane, sg, red2[0]);
    const float2 tot1 = tg_sum2_256_once(float2(ss1, d1), lane, sg, red2[1]);
    const float inv0 = rsqrt(tot0.x / float(p.hidden) + p.eps);
    const float inv1 = rsqrt(tot1.x / float(p.hidden) + p.eps);
    const float inv_sqrt_d = rsqrt(float(p.hidden));
    const float sc0 = tot0.y * inv0 * inv_sqrt_d;
    const float sc1 = tot1.y * inv1 * inv_sqrt_d;
    const float mx = max(sc0, sc1);
    const float e0 = exp(sc0 - mx), e1 = exp(sc1 - mx);
    const float den = e0 + e1;
    const float w0 = (e0 / den) * inv0;
    const float w1 = (e1 / den) * inv1;

    device float* dst = msg_out + (ulong(q) * p.rows + row) * p.hidden;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        dst[tid + j * 256u] = fma(w0, v0[j], w1 * v1[j]);
    }
}

// ---------------------------------------------------------------------------
// 4. Loop Controllers: Down [64, 4608] + Up/Blend/Norm (gate_rank = 64)
// ---------------------------------------------------------------------------
// 4A-Decode/Verify (rows <= 8): Batched High-Occupancy ctrl_down_fused_kernel
// Grid: (rank / 4 = 16, ceil(rows / 8), n_streams), 128 threads (4 SGs, 1 rank/SG).
// Reads down_weight ONCE across up to 8 rows! 48 TGs (attn) / 16 TGs (mlp) even at M=1!
kernel void ctrl_down_fused_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device const uchar* weights_base [[buffer(2)]],
    device float* hid_out [[buffer(3)]],  // [n_streams][rows][rank]
    constant CtrlDownParams& p [[buffer(4)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r_idx = tg_id.x * 4u + sg;
    const uint m0 = tg_id.y * 8u;
    const uint s = tg_id.z;
    if (r_idx >= p.rank || m0 >= p.rows || s >= p.n_streams) return;
    const uint mb = min(8u, p.rows - m0);

    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* d_stream = dest_base + ulong(p.full_layer ? s : 0u) * row_stride;
    device const float* m_stream = msg_base + ulong(s) * row_stride;

    const ulong down_row_off = p.down_off[s] + ulong(r_idx) * (2ul * p.hidden) * 2ul;
    device const uint4* wd_ptr = reinterpret_cast<device const uint4*>(weights_base + down_row_off);
    device const uint4* wm_ptr = reinterpret_cast<device const uint4*>(weights_base + down_row_off + ulong(p.hidden) * 2ul);

    const uint K8 = p.hidden >> 3u;  // 288 = 9 * 32

    if (mb == 1u) {
        device const float4* d4 = reinterpret_cast<device const float4*>(d_stream + ulong(m0) * p.hidden);
        device const float4* m4 = reinterpret_cast<device const float4*>(m_stream + ulong(m0) * p.hidden);
        float dd = 0.0f, sd = 0.0f, dm = 0.0f, sm = 0.0f;
        for (uint i = lane; i < K8; i += 32u) {
            const float4 da = d4[i * 2u], db = d4[i * 2u + 1u];
            const uint4 wd = wd_ptr[i];
            const float2 wd0 = bf16x2_to_f32(wd.x), wd1 = bf16x2_to_f32(wd.y);
            const float2 wd2 = bf16x2_to_f32(wd.z), wd3 = bf16x2_to_f32(wd.w);
            sd = fma(da.x, da.x, fma(da.y, da.y, fma(da.z, da.z, fma(da.w, da.w, sd))));
            sd = fma(db.x, db.x, fma(db.y, db.y, fma(db.z, db.z, fma(db.w, db.w, sd))));
            dd = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd))));
            dd = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd))));

            const float4 ma = m4[i * 2u], mbv = m4[i * 2u + 1u];
            const uint4 wm = wm_ptr[i];
            const float2 wm0 = bf16x2_to_f32(wm.x), wm1 = bf16x2_to_f32(wm.y);
            const float2 wm2 = bf16x2_to_f32(wm.z), wm3 = bf16x2_to_f32(wm.w);
            sm = fma(ma.x, ma.x, fma(ma.y, ma.y, fma(ma.z, ma.z, fma(ma.w, ma.w, sm))));
            sm = fma(mbv.x, mbv.x, fma(mbv.y, mbv.y, fma(mbv.z, mbv.z, fma(mbv.w, mbv.w, sm))));
            dm = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm))));
            dm = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm))));
        }
        dd = simd_sum(dd); sd = simd_sum(sd);
        dm = simd_sum(dm); sm = simd_sum(sm);
        if (lane == 0u) {
            hid_out[(ulong(s) * p.rows + m0) * p.rank + r_idx] =
                dd * rsqrt(sd / float(p.hidden) + p.eps) + dm * rsqrt(sm / float(p.hidden) + p.eps);
        }
        return;
    }

    float dd[8], sd[8], dm[8], sm[8];
#pragma unroll
    for (uint m = 0u; m < 8u; ++m) { dd[m] = 0.0f; sd[m] = 0.0f; dm[m] = 0.0f; sm[m] = 0.0f; }

    for (uint i = lane; i < K8; i += 32u) {
        const uint4 wd = wd_ptr[i];
        const float2 wd0 = bf16x2_to_f32(wd.x), wd1 = bf16x2_to_f32(wd.y);
        const float2 wd2 = bf16x2_to_f32(wd.z), wd3 = bf16x2_to_f32(wd.w);
        const uint4 wm = wm_ptr[i];
        const float2 wm0 = bf16x2_to_f32(wm.x), wm1 = bf16x2_to_f32(wm.y);
        const float2 wm2 = bf16x2_to_f32(wm.z), wm3 = bf16x2_to_f32(wm.w);
        for (uint m = 0u; m < mb; ++m) {
            device const float4* d4 = reinterpret_cast<device const float4*>(d_stream + ulong(m0 + m) * p.hidden);
            device const float4* m4 = reinterpret_cast<device const float4*>(m_stream + ulong(m0 + m) * p.hidden);
            const float4 da = d4[i * 2u], db = d4[i * 2u + 1u];
            const float4 ma = m4[i * 2u], mbv = m4[i * 2u + 1u];
            sd[m] = fma(da.x, da.x, fma(da.y, da.y, fma(da.z, da.z, fma(da.w, da.w, sd[m]))));
            sd[m] = fma(db.x, db.x, fma(db.y, db.y, fma(db.z, db.z, fma(db.w, db.w, sd[m]))));
            dd[m] = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd[m]))));
            dd[m] = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd[m]))));
            sm[m] = fma(ma.x, ma.x, fma(ma.y, ma.y, fma(ma.z, ma.z, fma(ma.w, ma.w, sm[m]))));
            sm[m] = fma(mbv.x, mbv.x, fma(mbv.y, mbv.y, fma(mbv.z, mbv.z, fma(mbv.w, mbv.w, sm[m]))));
            dm[m] = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm[m]))));
            dm[m] = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm[m]))));
        }
    }
    for (uint m = 0u; m < mb; ++m) {
        const float td = simd_sum(dd[m]), tsd = simd_sum(sd[m]);
        const float tm = simd_sum(dm[m]), tsm = simd_sum(sm[m]);
        if (lane == 0u) {
            hid_out[(ulong(s) * p.rows + m0 + m) * p.rank + r_idx] =
                td * rsqrt(tsd / float(p.hidden) + p.eps) + tm * rsqrt(tsm / float(p.hidden) + p.eps);
        }
    }
}

// 4B-Decode/Verify (rows <= 8): High-Occupancy 100%-Coalesced ctrl_up_blend_coalesced_kernel
// Grid: (ceil(2304 / 32) = 72, ceil(rows / 8), n_streams), 128 threads (4 SGs, 32 channels/TG, 4 lanes/channel).
// Each 4-lane group reads 1 channel's 64 BF16 weights as 4 x 2 uint4 = 128B CONTIGUOUS cache line!
// Reads gain_w & forget_w ONCE across up to 8 rows! 216 TGs (attn) / 72 TGs (mlp) even at M=1!
kernel void ctrl_up_blend_coalesced_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device const float* hid_in [[buffer(2)]],
    device const uchar* weights_base [[buffer(3)]],
    device float* blend_out [[buffer(4)]],  // [n_streams][rows][hidden] FP32
    constant CtrlUpBlendNormParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint c_local = (sg * 8u) + (lane >> 2u);  // 0..31
    const uint sub = lane & 3u;                     // 0..3 (16 BF16 = 2 uint4s per lane)
    const uint c = tg_id.x * 32u + c_local;
    const uint m0 = tg_id.y * 8u;
    const uint s = tg_id.z;
    if (m0 >= p.rows || s >= p.n_streams) return;
    const uint mb = min(8u, p.rows - m0);

    threadgroup float sh[8][64];
    for (uint idx = tid; idx < mb * p.rank; idx += 128u) {
        const uint m = idx >> 6u;
        const uint r = idx & 63u;
        sh[m][r] = hid_in[(ulong(s) * p.rows + m0 + m) * p.rank + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= p.hidden) return;

    device const uint4* gp = reinterpret_cast<device const uint4*>(
        weights_base + p.gain_off[s] + ulong(c) * p.rank * 2ul);
    device const uint4* fp = reinterpret_cast<device const uint4*>(
        weights_base + p.forget_off[s] + ulong(c) * p.rank * 2ul);

    const uint4 ga = gp[sub * 2u], gb = gp[sub * 2u + 1u];
    const uint4 fa = fp[sub * 2u], fb = fp[sub * 2u + 1u];

    const float2 g0 = bf16x2_to_f32(ga.x), g1 = bf16x2_to_f32(ga.y);
    const float2 g2 = bf16x2_to_f32(ga.z), g3 = bf16x2_to_f32(ga.w);
    const float2 g4 = bf16x2_to_f32(gb.x), g5 = bf16x2_to_f32(gb.y);
    const float2 g6 = bf16x2_to_f32(gb.z), g7 = bf16x2_to_f32(gb.w);
    const float2 f0 = bf16x2_to_f32(fa.x), f1 = bf16x2_to_f32(fa.y);
    const float2 f2 = bf16x2_to_f32(fa.z), f3 = bf16x2_to_f32(fa.w);
    const float2 f4 = bf16x2_to_f32(fb.x), f5 = bf16x2_to_f32(fb.y);
    const float2 f6 = bf16x2_to_f32(fb.z), f7 = bf16x2_to_f32(fb.w);

    const uint b0 = sub * 16u;
    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* d_stream = dest_base + ulong(p.full_layer ? s : 0u) * row_stride;
    device const float* m_stream = msg_base + ulong(s) * row_stride;
    device float* out_stream = blend_out + ulong(s) * row_stride;

    for (uint m = 0u; m < mb; ++m) {
        const threadgroup float* hm = sh[m] + b0;
        float gv = fma(g0.x, hm[0], fma(g0.y, hm[1], fma(g1.x, hm[2], fma(g1.y, hm[3], 0.0f))));
        gv = fma(g2.x, hm[4], fma(g2.y, hm[5], fma(g3.x, hm[6], fma(g3.y, hm[7], gv))));
        gv = fma(g4.x, hm[8], fma(g4.y, hm[9], fma(g5.x, hm[10], fma(g5.y, hm[11], gv))));
        gv = fma(g6.x, hm[12], fma(g6.y, hm[13], fma(g7.x, hm[14], fma(g7.y, hm[15], gv))));

        float fv = fma(f0.x, hm[0], fma(f0.y, hm[1], fma(f1.x, hm[2], fma(f1.y, hm[3], 0.0f))));
        fv = fma(f2.x, hm[4], fma(f2.y, hm[5], fma(f3.x, hm[6], fma(f3.y, hm[7], fv))));
        fv = fma(f4.x, hm[8], fma(f4.y, hm[9], fma(f5.x, hm[10], fma(f5.y, hm[11], fv))));
        fv = fma(f6.x, hm[12], fma(f6.y, hm[13], fma(f7.x, hm[14], fma(f7.y, hm[15], fv))));

        gv += simd_shuffle_xor(gv, 2u);
        gv += simd_shuffle_xor(gv, 1u);
        fv += simd_shuffle_xor(fv, 2u);
        fv += simd_shuffle_xor(fv, 1u);

        if (sub == 0u) {
            const ulong idx = ulong(m0 + m) * p.hidden + c;
            out_stream[idx] = (1.0f - tanh(fv)) * d_stream[idx] + tanh(gv) * m_stream[idx];
        }
    }
}

// 4C-Prefill (rows > 8): Pair-Norm to BF16 [n_streams][rows_pad][4608] for NAX ctrl_down GEMM!
kernel void ctrl_pair_norm_bf16_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device bfloat* pair_out [[buffer(2)]],
    constant CtrlDownParams& p [[buffer(3)]],
    constant uint& rows_pad [[buffer(4)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint s = tg_id.y;
    if (row >= p.rows || s >= p.n_streams) return;

    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* dest = dest_base + ulong(p.full_layer ? s : 0u) * row_stride + ulong(row) * p.hidden;
    device const float* msg = msg_base + ulong(s) * row_stride + ulong(row) * p.hidden;
    device bfloat* dst = pair_out + (ulong(s) * rows_pad + row) * (2ul * p.hidden);

    float dv[9], mv[9];
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        dv[j] = dest[c];
        mv[j] = msg[c];
        sd = fma(dv[j], dv[j], sd);
        sm = fma(mv[j], mv[j], sm);
    }
    threadgroup float red[8];
    const float inv_d = rsqrt(tg_sum_256(sd, lane, sg, red) / float(p.hidden) + p.eps);
    const float inv_m = rsqrt(tg_sum_256(sm, lane, sg, red) / float(p.hidden) + p.eps);
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        dst[c] = bfloat(dv[j] * inv_d);
        dst[p.hidden + c] = bfloat(mv[j] * inv_m);
    }
}

// 4D-Prefill (rows > 8): Metal 3.2 simdgroup_matrix Fused ctrl_up (gain + forget, K=64) + Blend!
// Grid: (ceil(2304 / 32) = 72, ceil(rows / 64), n_streams), 128 threads (4 SGs x 16 rows).
kernel void ctrl_up_blend_nax_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device const float* hid_in [[buffer(2)]],    // [n_streams][rows][64] FP32
    device uchar* weights_base [[buffer(3)]],
    device float* blend_out [[buffer(4)]],       // [n_streams][rows][2304] FP32
    constant CtrlUpBlendNormParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kTileN = 32;

    const uint col0 = tg_id.x * uint(kTileN);
    const uint row0 = tg_id.y * 64u + sg * uint(kTileM);
    const uint s = tg_id.z;
    if (col0 >= p.hidden || s >= p.n_streams) return;
    const bool owns = row0 < p.rows;
    const uint tid = sg * 32u + lane;

    // 12 KiB aliased TG scratch:
    //   Compute phase: [0..8191] ah_stage[4][16*64] (half), [8192..12287] w_stage[32*64] (half)
    //   Epilogue phase: [0..4095] out_g[4][8*32] (float), [4096..8191] out_f[4][8*32] (float)
    threadgroup uchar tg_scratch[12288];
    threadgroup half* ah_sg = reinterpret_cast<threadgroup half*>(tg_scratch + sg * 2048u);
    threadgroup half* w_stage = reinterpret_cast<threadgroup half*>(tg_scratch + 8192u);

    if (owns) {
        for (uint i = lane; i < uint(kTileM) * 64u; i += 32u) {
            const uint r = i >> 6u;
            const uint k = i & 63u;
            ah_sg[i] = (row0 + r < p.rows)
                ? half(bfloat(hid_in[(ulong(s) * p.rows + row0 + r) * p.rank + k]))
                : half(0.0h);
        }
    }

    // Collaboratively load gain [32 x 64] BF16 -> w_stage (2 uint4 = 16 bfloats per thread across 128 threads)
    const uint w_r = tid >> 2u;   // 0..31
    const uint w_c = tid & 3u;    // 0..3 (each step covers 2 uint4 -> 16 bfloats? Wait: 64 bfloats = 8 uint4!)
    const uint w_abs_row = col0 + w_r;
    const bool live_col = (w_abs_row < p.hidden);
    device const uint4* g_u4 = reinterpret_cast<device const uint4*>(
        weights_base + p.gain_off[s] + ulong(live_col ? w_abs_row : 0u) * p.rank * 2ul);
    device const uint4* f_u4 = reinterpret_cast<device const uint4*>(
        weights_base + p.forget_off[s] + ulong(live_col ? w_abs_row : 0u) * p.rank * 2ul);

    {
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(w_stage + w_r * 64u + w_c * 8u);
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(w_stage + w_r * 64u + (w_c + 4u) * 8u);
        if (live_col) {
            m3_bf16_u4_to_h4x2(g_u4[w_c], dst0);
            m3_bf16_u4_to_h4x2(g_u4[w_c + 4u], dst1);
        } else {
            dst0[0] = half4(0.0h); dst0[1] = half4(0.0h);
            dst1[0] = half4(0.0h); dst1[1] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc_g[2][4];
    simdgroup_float8x8 acc_f[2][4];
#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            acc_g[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_f[m][n] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    if (owns) {
        simdgroup_half8x8 ma[2];
        simdgroup_half8x8 mb[4];
#pragma unroll
        for (int k = 0; k < 64; k += 8) {
#pragma unroll
            for (int m = 0; m < 2; ++m) simdgroup_load(ma[m], ah_sg + m * 8 * 64 + k, 64);
#pragma unroll
            for (int n = 0; n < 4; ++n) simdgroup_load(mb[n], w_stage + n * 8 * 64 + k, 64, ulong2(0, 0), true);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int n = 0; n < 4; ++n) simdgroup_multiply_accumulate(acc_g[m][n], ma[m], mb[n], acc_g[m][n]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Collaboratively load forget [32 x 64] BF16 -> w_stage
    {
        threadgroup half4* dst0 = reinterpret_cast<threadgroup half4*>(w_stage + w_r * 64u + w_c * 8u);
        threadgroup half4* dst1 = reinterpret_cast<threadgroup half4*>(w_stage + w_r * 64u + (w_c + 4u) * 8u);
        if (live_col) {
            m3_bf16_u4_to_h4x2(f_u4[w_c], dst0);
            m3_bf16_u4_to_h4x2(f_u4[w_c + 4u], dst1);
        } else {
            dst0[0] = half4(0.0h); dst0[1] = half4(0.0h);
            dst1[0] = half4(0.0h); dst1[1] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (owns) {
        simdgroup_half8x8 ma[2];
        simdgroup_half8x8 mb[4];
#pragma unroll
        for (int k = 0; k < 64; k += 8) {
#pragma unroll
            for (int m = 0; m < 2; ++m) simdgroup_load(ma[m], ah_sg + m * 8 * 64 + k, 64);
#pragma unroll
            for (int n = 0; n < 4; ++n) simdgroup_load(mb[n], w_stage + n * 8 * 64 + k, 64, ulong2(0, 0), true);
#pragma unroll
            for (int m = 0; m < 2; ++m) {
#pragma unroll
                for (int n = 0; n < 4; ++n) simdgroup_multiply_accumulate(acc_f[m][n], ma[m], mb[n], acc_f[m][n]);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!owns) return;

    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* d_stream = dest_base + ulong(p.full_layer ? s : 0u) * row_stride;
    device const float* m_stream = msg_base + ulong(s) * row_stride;
    device float* out_stream = blend_out + ulong(s) * row_stride;

    threadgroup float* sg_g = reinterpret_cast<threadgroup float*>(tg_scratch + sg * 1024u);
    threadgroup float* sg_f = reinterpret_cast<threadgroup float*>(tg_scratch + 4096u + sg * 1024u);
    const uint c = col0 + lane;
    const bool live_c = (c < p.hidden);

#pragma unroll
    for (int m = 0; m < 2; ++m) {
#pragma unroll
        for (int n = 0; n < 4; ++n) {
            simdgroup_store(acc_g[m][n], sg_g + n * 8, 32);
            simdgroup_store(acc_f[m][n], sg_f + n * 8, 32);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (live_c) {
            for (uint r = 0u; r < 8u; ++r) {
                const uint r_abs = row0 + uint(m * 8) + r;
                if (r_abs < p.rows) {
                    const ulong oidx = ulong(r_abs) * p.hidden + c;
                    const float gv = sg_g[r * 32u + lane];
                    const float fv = sg_f[r * 32u + lane];
                    out_stream[oidx] = (1.0f - tanh(fv)) * d_stream[oidx] + tanh(gv) * m_stream[oidx];
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 4D2-Verify (rows in 2..32): 100% EXACT-FP32 High-Occupancy Controllers (ZERO BF16 truncation, ZERO spills!)
// Step 1: Compute RMSNorm inverse scales (inv_d, inv_m) ONCE per (row, stream) instead of 64x!
// Grid: (rows, n_streams, 1), 256 threads.
kernel void ctrl_rms_norms_f32_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device float2* inv_out [[buffer(2)]],  // [n_streams][rows] float2(inv_d, inv_m)
    constant CtrlDownParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint s = tg_id.y;
    if (row >= p.rows || s >= p.n_streams) return;
    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* dest = dest_base + ulong(p.full_layer ? s : 0u) * row_stride + ulong(row) * p.hidden;
    device const float* msg = msg_base + ulong(s) * row_stride + ulong(row) * p.hidden;
    float sd = 0.0f, sm = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float dv = dest[c];
        const float mv = msg[c];
        sd = fma(dv, dv, sd);
        sm = fma(mv, mv, sm);
    }
    threadgroup float2 red2[8];
    const float2 tot = tg_sum2_256_once(float2(sd, sm), lane, sg, red2);
    if (tid == 0u) {
        inv_out[ulong(s) * p.rows + row] = float2(
            rsqrt(tot.x / float(p.hidden) + p.eps),
            rsqrt(tot.y / float(p.hidden) + p.eps));
    }
}

// Step 2: 2-way Split-K, 4-row unrolled Exact-FP32 ctrl_down (64 TGs MLP / 192 TGs Attn at M=8, ZERO spills!)
// Grid: (rank / 4 = 16, 2 /* kSplits */, ceil(rows / 4) * n_streams), 128 threads (4 SGs, 1 rank/SG).
kernel void ctrl_down_f32_m4_sk2_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device const float2* inv_in [[buffer(2)]],
    device const uchar* weights_base [[buffer(3)]],
    device float* hid_part [[buffer(4)]],  // [n_streams][2][rows][64] FP32
    constant CtrlDownParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r_idx = tg_id.x * 4u + sg;
    const uint k_sp = tg_id.y;  // 0 or 1
    const uint n_row_tiles = (p.rows + 3u) >> 2u;
    const uint s = tg_id.z / n_row_tiles;
    const uint m0 = (tg_id.z % n_row_tiles) * 4u;
    if (r_idx >= p.rank || m0 >= p.rows || s >= p.n_streams) return;
    const uint mb = min(4u, p.rows - m0);

    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* d_stream = dest_base + ulong(p.full_layer ? s : 0u) * row_stride;
    device const float* m_stream = msg_base + ulong(s) * row_stride;

    const ulong down_row_off = p.down_off[s] + ulong(r_idx) * (2ul * p.hidden) * 2ul;
    device const uint4* wd_ptr = reinterpret_cast<device const uint4*>(weights_base + down_row_off);
    device const uint4* wm_ptr = reinterpret_cast<device const uint4*>(weights_base + down_row_off + ulong(p.hidden) * 2ul);

    const uint K8 = p.hidden >> 3u;  // 288
    const uint k_half = K8 >> 1u;    // 144
    const uint i_begin = (k_sp == 0u) ? 0u : k_half;
    const uint i_end = (k_sp == 0u) ? k_half : K8;

    const uint r1 = min(m0 + 1u, p.rows - 1u);
    const uint r2 = min(m0 + 2u, p.rows - 1u);
    const uint r3 = min(m0 + 3u, p.rows - 1u);
    device const float4* d0 = reinterpret_cast<device const float4*>(d_stream + ulong(m0) * p.hidden);
    device const float4* d1 = reinterpret_cast<device const float4*>(d_stream + ulong(r1) * p.hidden);
    device const float4* d2 = reinterpret_cast<device const float4*>(d_stream + ulong(r2) * p.hidden);
    device const float4* d3 = reinterpret_cast<device const float4*>(d_stream + ulong(r3) * p.hidden);
    device const float4* m0p = reinterpret_cast<device const float4*>(m_stream + ulong(m0) * p.hidden);
    device const float4* m1p = reinterpret_cast<device const float4*>(m_stream + ulong(r1) * p.hidden);
    device const float4* m2p = reinterpret_cast<device const float4*>(m_stream + ulong(r2) * p.hidden);
    device const float4* m3p = reinterpret_cast<device const float4*>(m_stream + ulong(r3) * p.hidden);

    float dd0 = 0.0f, dd1 = 0.0f, dd2 = 0.0f, dd3 = 0.0f;
    float dm0 = 0.0f, dm1 = 0.0f, dm2 = 0.0f, dm3 = 0.0f;

    for (uint i = i_begin + lane; i < i_end; i += 32u) {
        const uint4 wd = wd_ptr[i];
        const float2 wd0 = bf16x2_to_f32(wd.x), wd1 = bf16x2_to_f32(wd.y);
        const float2 wd2 = bf16x2_to_f32(wd.z), wd3 = bf16x2_to_f32(wd.w);
        const uint4 wm = wm_ptr[i];
        const float2 wm0 = bf16x2_to_f32(wm.x), wm1 = bf16x2_to_f32(wm.y);
        const float2 wm2 = bf16x2_to_f32(wm.z), wm3 = bf16x2_to_f32(wm.w);
        const uint i2 = i * 2u;
        {
            const float4 da = d0[i2], db = d0[i2 + 1u];
            const float4 ma = m0p[i2], mbv = m0p[i2 + 1u];
            dd0 = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd0))));
            dd0 = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd0))));
            dm0 = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm0))));
            dm0 = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm0))));
        }
        if (mb >= 2u) {
            const float4 da = d1[i2], db = d1[i2 + 1u];
            const float4 ma = m1p[i2], mbv = m1p[i2 + 1u];
            dd1 = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd1))));
            dd1 = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd1))));
            dm1 = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm1))));
            dm1 = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm1))));
        }
        if (mb >= 3u) {
            const float4 da = d2[i2], db = d2[i2 + 1u];
            const float4 ma = m2p[i2], mbv = m2p[i2 + 1u];
            dd2 = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd2))));
            dd2 = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd2))));
            dm2 = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm2))));
            dm2 = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm2))));
        }
        if (mb == 4u) {
            const float4 da = d3[i2], db = d3[i2 + 1u];
            const float4 ma = m3p[i2], mbv = m3p[i2 + 1u];
            dd3 = fma(wd0.x, da.x, fma(wd0.y, da.y, fma(wd1.x, da.z, fma(wd1.y, da.w, dd3))));
            dd3 = fma(wd2.x, db.x, fma(wd2.y, db.y, fma(wd3.x, db.z, fma(wd3.y, db.w, dd3))));
            dm3 = fma(wm0.x, ma.x, fma(wm0.y, ma.y, fma(wm1.x, ma.z, fma(wm1.y, ma.w, dm3))));
            dm3 = fma(wm2.x, mbv.x, fma(wm2.y, mbv.y, fma(wm3.x, mbv.z, fma(wm3.y, mbv.w, dm3))));
        }
    }

    dd0 = simd_sum(dd0); dm0 = simd_sum(dm0);
    dd1 = (mb >= 2u) ? simd_sum(dd1) : 0.0f; dm1 = (mb >= 2u) ? simd_sum(dm1) : 0.0f;
    dd2 = (mb >= 3u) ? simd_sum(dd2) : 0.0f; dm2 = (mb >= 3u) ? simd_sum(dm2) : 0.0f;
    dd3 = (mb == 4u) ? simd_sum(dd3) : 0.0f; dm3 = (mb == 4u) ? simd_sum(dm3) : 0.0f;

    if (lane == 0u) {
        const ulong base = (ulong(s) * 2u + k_sp) * p.rows;
        const float2 iv0 = inv_in[ulong(s) * p.rows + m0];
        hid_part[(base + m0) * p.rank + r_idx] = dd0 * iv0.x + dm0 * iv0.y;
        if (mb >= 2u) {
            const float2 iv1 = inv_in[ulong(s) * p.rows + m0 + 1u];
            hid_part[(base + m0 + 1u) * p.rank + r_idx] = dd1 * iv1.x + dm1 * iv1.y;
        }
        if (mb >= 3u) {
            const float2 iv2 = inv_in[ulong(s) * p.rows + m0 + 2u];
            hid_part[(base + m0 + 2u) * p.rank + r_idx] = dd2 * iv2.x + dm2 * iv2.y;
        }
        if (mb == 4u) {
            const float2 iv3 = inv_in[ulong(s) * p.rows + m0 + 3u];
            hid_part[(base + m0 + 3u) * p.rank + r_idx] = dd3 * iv3.x + dm3 * iv3.y;
        }
    }
}

// Step 3: Exact-FP32 4-row coalesced ctrl_up + Split-K2 Reduce + Blend (144 TGs MLP / 432 TGs Attn at M=8!)
// Grid: (ceil(2304 / 32) = 72, ceil(rows / 4), n_streams), 128 threads.
kernel void ctrl_up_blend_f32_m4_sk2_kernel(
    device const float* dest_base [[buffer(0)]],
    device const float* msg_base [[buffer(1)]],
    device const float* hid_part [[buffer(2)]],   // [n_streams][2][rows][64] FP32
    device const uchar* weights_base [[buffer(3)]],
    device float* blend_out [[buffer(4)]],        // [n_streams][rows][2304] FP32
    constant CtrlUpBlendNormParams& p [[buffer(5)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint c_local = (sg * 8u) + (lane >> 2u);
    const uint sub = lane & 3u;
    const uint c = tg_id.x * 32u + c_local;
    const uint m0 = tg_id.y * 4u;
    const uint s = tg_id.z;
    if (m0 >= p.rows || s >= p.n_streams) return;
    const uint mb = min(4u, p.rows - m0);

    threadgroup float sh[4][64];
    const ulong base0 = (ulong(s) * 2u) * p.rows;
    const ulong base1 = (ulong(s) * 2u + 1u) * p.rows;
    for (uint idx = tid; idx < mb * p.rank; idx += 128u) {
        const uint m = idx >> 6u;
        const uint r = idx & 63u;
        sh[m][r] = hid_part[(base0 + m0 + m) * p.rank + r] + hid_part[(base1 + m0 + m) * p.rank + r];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= p.hidden) return;

    device const uint4* gp = reinterpret_cast<device const uint4*>(
        weights_base + p.gain_off[s] + ulong(c) * p.rank * 2ul);
    device const uint4* fp = reinterpret_cast<device const uint4*>(
        weights_base + p.forget_off[s] + ulong(c) * p.rank * 2ul);

    const uint4 ga = gp[sub * 2u], gb = gp[sub * 2u + 1u];
    const uint4 fa = fp[sub * 2u], fb = fp[sub * 2u + 1u];

    const float2 g0 = bf16x2_to_f32(ga.x), g1 = bf16x2_to_f32(ga.y);
    const float2 g2 = bf16x2_to_f32(ga.z), g3 = bf16x2_to_f32(ga.w);
    const float2 g4 = bf16x2_to_f32(gb.x), g5 = bf16x2_to_f32(gb.y);
    const float2 g6 = bf16x2_to_f32(gb.z), g7 = bf16x2_to_f32(gb.w);
    const float2 f0 = bf16x2_to_f32(fa.x), f1 = bf16x2_to_f32(fa.y);
    const float2 f2 = bf16x2_to_f32(fa.z), f3 = bf16x2_to_f32(fa.w);
    const float2 f4 = bf16x2_to_f32(fb.x), f5 = bf16x2_to_f32(fb.y);
    const float2 f6 = bf16x2_to_f32(fb.z), f7 = bf16x2_to_f32(fb.w);

    const uint b0 = sub * 16u;
    const ulong row_stride = ulong(p.rows) * p.hidden;
    device const float* d_stream = dest_base + ulong(p.full_layer ? s : 0u) * row_stride;
    device const float* m_stream = msg_base + ulong(s) * row_stride;
    device float* out_stream = blend_out + ulong(s) * row_stride;

    for (uint m = 0u; m < mb; ++m) {
        const threadgroup float* hm = sh[m] + b0;
        float gv = fma(g0.x, hm[0], fma(g0.y, hm[1], fma(g1.x, hm[2], fma(g1.y, hm[3], 0.0f))));
        gv = fma(g2.x, hm[4], fma(g2.y, hm[5], fma(g3.x, hm[6], fma(g3.y, hm[7], gv))));
        gv = fma(g4.x, hm[8], fma(g4.y, hm[9], fma(g5.x, hm[10], fma(g5.y, hm[11], gv))));
        gv = fma(g6.x, hm[12], fma(g6.y, hm[13], fma(g7.x, hm[14], fma(g7.y, hm[15], gv))));

        float fv = fma(f0.x, hm[0], fma(f0.y, hm[1], fma(f1.x, hm[2], fma(f1.y, hm[3], 0.0f))));
        fv = fma(f2.x, hm[4], fma(f2.y, hm[5], fma(f3.x, hm[6], fma(f3.y, hm[7], fv))));
        fv = fma(f4.x, hm[8], fma(f4.y, hm[9], fma(f5.x, hm[10], fma(f5.y, hm[11], fv))));
        fv = fma(f6.x, hm[12], fma(f6.y, hm[13], fma(f7.x, hm[14], fma(f7.y, hm[15], fv))));

        gv += simd_shuffle_xor(gv, 2u);
        gv += simd_shuffle_xor(gv, 1u);
        fv += simd_shuffle_xor(fv, 2u);
        fv += simd_shuffle_xor(fv, 1u);

        if (sub == 0u) {
            const ulong idx = ulong(m0 + m) * p.hidden + c;
            out_stream[idx] = (1.0f - tanh(fv)) * d_stream[idx] + tanh(gv) * m_stream[idx];
        }
    }
}

// 4E. Fast RMSNorm of blended controller streams -> BF16 (+ optional FP32 for s==0)
// Grid: (rows, n_streams, 1), 256 threads.
kernel void rmsnorm_streams_kernel(
    device const float* blend_in [[buffer(0)]],
    device const float* norm_w [[buffer(1)]],
    device bfloat* out_bf16_0 [[buffer(2)]],
    device bfloat* out_bf16_1 [[buffer(3)]],
    device bfloat* out_bf16_2 [[buffer(4)]],
    device float* out_f32_s0 [[buffer(5)]],
    constant CtrlUpBlendNormParams& p [[buffer(6)]],
    constant uint4& norm_offsets [[buffer(7)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint s = tg_id.y;
    if (row >= p.rows || s >= p.n_streams) return;

    device const float* src = blend_in + (ulong(s) * p.rows + row) * p.hidden;
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const float x = src[tid + j * 256u];
        v[j] = x;
        ss = fma(x, x, ss);
    }
    threadgroup float red[8];
    const float inv = rsqrt(tg_sum_256(ss, lane, sg, red) / float(p.hidden) + p.eps);
    const uint noff = (s == 0u) ? norm_offsets.x : (s == 1u ? norm_offsets.y : norm_offsets.z);
    device const float* nw = norm_w + noff;
    device bfloat* ob = (s == 0u) ? out_bf16_0 : (s == 1u ? out_bf16_1 : out_bf16_2);
    device bfloat* dst_b = ob + ulong(row) * p.hidden;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float outv = v[j] * inv * nw[c];
        dst_b[c] = bfloat(outv);
        if (p.write_f32_s0 != 0u && s == 0u) {
            out_f32_s0[ulong(row) * p.hidden + c] = outv;
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Fused Post-Attention: attn_sconv4 + Residual + MLP attn_res Mix (+ RMSNorm)
// ---------------------------------------------------------------------------
// Grid: (rows, 1, 1), 256 threads (9 elements/thread).

kernel void post_attn_sconv_mix_kernel(
    device const float* o_proj [[buffer(0)]],
    device const float* role_buf [[buffer(1)]],
    device const int* pos_buf [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device const float* attn_taps [[buffer(4)]],    // [2304][4], tap j = lag j (0..3)
    device float* a_ring [[buffer(5)]],             // [kConvRing][2304]
    device float* tree_a_scratch [[buffer(6)]],     // [32][2304] when tree_mode=1
    device float* resid_out [[buffer(7)]],          // [rows][2304]
    device const float* mlp_query [[buffer(8)]],    // [2304]
    device const float* mlp_norm_w [[buffer(9)]],   // [2304]
    device float* mix_out [[buffer(10)]],           // when has_msgs=1
    device bfloat* mlp_bf16 [[buffer(11)]],         // when has_msgs=0
    device float* mlp_f32 [[buffer(12)]],           // when has_msgs=0
    constant PostAttnParams& p [[buffer(13)]],
    constant PostAttnSlots& sl [[buffer(14)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const float inv_sqrt5 = rsqrt(5.0f);

    device const float* hid_ptr = role_buf + ulong(sl.hid_slot) * sl.role_plane_floats + ulong(row) * p.hidden;
    float res[9];
    float raw_o[9];

#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        float acc = 0.0f;
        float x0 = 0.0f;
#pragma unroll
        for (uint lag = 0u; lag < kSConvK; ++lag) {
            const float x = sconv_lookup(o_proj, p.hidden, a_ring, p.hidden, pos_buf, parent_buf, row, lag, c);
            if (lag == 0u) x0 = x;
            acc = fma(attn_taps[c * kSConvK + lag], x, acc);
        }
        raw_o[j] = x0;
        const float conv = (acc + x0) * inv_sqrt5;
        res[j] = (p.boundary != 0u) ? conv : (conv + hid_ptr[c]);
        resid_out[ulong(row) * p.hidden + c] = res[j];
    }

    // Ring update (race-free when rows <= 32 and !tree_mode; for rows > 32, ring_store_tail runs next!)
    if (p.tree_mode != 0u) {
        device float* dst = tree_a_scratch + ulong(row) * p.hidden;
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) dst[tid + j * 256u] = raw_o[j];
    } else if (p.rows <= 32u) {
        const uint slot = uint(pos_buf[row]) % kConvRing;
        device float* dst = a_ring + ulong(slot) * p.hidden;
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) dst[tid + j * 256u] = raw_o[j];
    }

    // MLP attn_res mix over [blocks..., (hid if boundary), res]
    // Two-pass L1-cached mix eliminates v[6][9] (54 float regs -> ZERO local-memory spills!)
    const uint nb = p.n_blocks + (p.boundary != 0u ? 1u : 0u);
    const uint n_states = nb + 1u;
    threadgroup float red[8];
    threadgroup float2 red2[kMaxMixStates][8];
    float inv[kMaxMixStates];
    float sc[kMaxMixStates];
    const float inv_sqrt_d = rsqrt(float(p.hidden));

    for (uint i = 0u; i < n_states; ++i) {
        float ss = 0.0f, dot = 0.0f;
        if (i < nb) {
            const uint rslot = (i < p.n_blocks) ? sl.block_slots[i] : sl.hid_slot;
            device const float* src = role_buf + ulong(rslot) * sl.role_plane_floats + ulong(row) * p.hidden;
#pragma unroll
            for (uint j = 0u; j < 9u; ++j) {
                const uint c = tid + j * 256u;
                const float x = src[c];
                ss = fma(x, x, ss);
                dot = fma(mlp_query[c], x, dot);
            }
        } else {
#pragma unroll
            for (uint j = 0u; j < 9u; ++j) {
                const uint c = tid + j * 256u;
                const float x = res[j];
                ss = fma(x, x, ss);
                dot = fma(mlp_query[c], x, dot);
            }
        }
        const float2 tot = tg_sum2_256_once(float2(ss, dot), lane, sg, red2[i]);
        inv[i] = rsqrt(tot.x / float(p.hidden) + p.eps);
        sc[i] = tot.y * inv[i] * inv_sqrt_d;
    }

    float mx = sc[0];
    for (uint i = 1u; i < n_states; ++i) mx = max(mx, sc[i]);
    float den = 0.0f;
    for (uint i = 0u; i < n_states; ++i) {
        sc[i] = exp(sc[i] - mx);
        den += sc[i];
    }
    float w[kMaxMixStates];
    for (uint i = 0u; i < n_states; ++i) w[i] = (sc[i] / den) * inv[i];

    float mixed[9];
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) mixed[j] = w[nb] * res[j];
    for (uint i = 0u; i < nb; ++i) {
        const uint rslot = (i < p.n_blocks) ? sl.block_slots[i] : sl.hid_slot;
        device const float* src = role_buf + ulong(rslot) * sl.role_plane_floats + ulong(row) * p.hidden;
        const float wi = w[i];
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) {
            mixed[j] = fma(wi, src[tid + j * 256u], mixed[j]);
        }
    }

    if (p.has_msgs != 0u) {
        device float* dst = mix_out + ulong(row) * p.hidden;
#pragma unroll
        for (uint j = 0u; j < 9u; ++j) dst[tid + j * 256u] = mixed[j];
        return;
    }

    float ss = 0.0f;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) ss = fma(mixed[j], mixed[j], ss);
    const float inv_n = rsqrt(tg_sum_256(ss, lane, sg, red) / float(p.hidden) + p.eps);
    device bfloat* ob = mlp_bf16 + ulong(row) * p.hidden;
    device float* of = mlp_f32 + ulong(row) * p.hidden;
#pragma unroll
    for (uint j = 0u; j < 9u; ++j) {
        const uint c = tid + j * 256u;
        const float y = mixed[j] * inv_n * mlp_norm_w[c];
        ob[c] = bfloat(y);
        of[c] = y;
    }
}

// ---------------------------------------------------------------------------
// 6. Fused MoE Finish: Weighted Top-8 Combine + mlp_sconv4 + Residual + Tap
// ---------------------------------------------------------------------------
// Step A (only when rows > 32 prefill, or fused for all rows!):
// Actually we can ALWAYS compute `moe_sum[row, c]` first OR fuse for rows <= 32!
// Wait: computing `moe_sum[rows, 2304]` takes 0.003 ms and works identically for ANY M (linear OR tree)!
// Let's fuse weighted combine + sconv4 for decode/verify (`rows <= 32`) AND also support `moe_combine_kernel` + `post_sconv_kernel` for prefill (`rows > 32`)!
kernel void moe_finish_fused_kernel(
    device const float* ex_rows [[buffer(0)]],      // [rows * top_k][2304]
    device const float* rw [[buffer(1)]],           // [rows][top_k]
    device const int* pos_buf [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device const float* mlp_taps [[buffer(4)]],     // [2304][4], tap j = lag j (0..3)
    device float* m_ring [[buffer(5)]],             // [kConvRing][2304]
    device float* tree_m_scratch [[buffer(6)]],     // [32][2304] when tree_mode=1
    device const float* resid [[buffer(7)]],        // [rows][2304]
    device float* out_buf [[buffer(8)]],            // [rows][2304]
    device float* tap_base [[buffer(9)]],           // DSpark tap buffer (if has_tap=1)
    constant MoeFinishParams& p [[buffer(10)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint c = tg_id.y * 256u + tid;
    if (row >= p.rows || c >= p.hidden) return;

    const float inv_sqrt5 = rsqrt(5.0f);
    float acc = 0.0f;
    float x0 = 0.0f;

    int cur = int(row);
#pragma unroll
    for (uint lag = 0u; lag < kSConvK; ++lag) {
        float x = 0.0f;
        if (cur >= 0) {
            const ulong wbase = ulong(cur) * p.top_k;
            for (uint s = 0u; s < p.top_k; ++s) {
                x = fma(rw[wbase + s], ex_rows[(wbase + s) * p.hidden + c], x);
            }
            cur = parent_buf[cur];
        } else {
            const int pos_l = pos_buf[row] - int(lag);
            x = (pos_l < 0) ? 0.0f : m_ring[ulong(uint(pos_l) % kConvRing) * p.hidden + c];
        }
        if (lag == 0u) x0 = x;
        acc = fma(mlp_taps[c * kSConvK + lag], x, acc);
    }

    const ulong idx = ulong(row) * p.hidden + c;
    const float y = (acc + x0) * inv_sqrt5 + resid[idx];
    out_buf[idx] = y;
    if (p.has_tap != 0u) {
        device float* tap_dst = reinterpret_cast<device float*>(
            reinterpret_cast<device uchar*>(tap_base) + p.tap_byte_offset);
        tap_dst[idx] = y;
    }
    if (p.tree_mode != 0u) {
        tree_m_scratch[idx] = x0;
    } else if (p.rows <= 32u) {
        const uint slot = uint(pos_buf[row]) % kConvRing;
        m_ring[ulong(slot) * p.hidden + c] = x0;
    }
}

// High-efficiency TG-cached MoE Finish for rows <= 32:
// Computes 8-expert weighted sum ONCE per (row, c) -> 4x LESS global ex_rows reads!
// Grid: (ceil(2304 / 64) = 36, 1, 1), 256 threads (64 channels x 4 rows in parallel).
kernel void moe_finish_fused_tg_kernel(
    device const float* ex_rows [[buffer(0)]],      // [rows * top_k][2304]
    device const float* rw [[buffer(1)]],           // [rows][top_k]
    device const int* pos_buf [[buffer(2)]],
    device const int* parent_buf [[buffer(3)]],
    device const float* mlp_taps [[buffer(4)]],     // [2304][4], tap j = lag j (0..3)
    device float* m_ring [[buffer(5)]],             // [kConvRing][2304]
    device float* tree_m_scratch [[buffer(6)]],     // [32][2304] when tree_mode=1
    device const float* resid [[buffer(7)]],        // [rows][2304]
    device float* out_buf [[buffer(8)]],            // [rows][2304]
    device float* tap_base [[buffer(9)]],           // DSpark tap buffer (if has_tap=1)
    constant MoeFinishParams& p [[buffer(10)]],
    uint tg_x [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint c_local = tid & 63u;
    const uint row_grp = tid >> 6u;  // 0..3
    const uint c = tg_x * 64u + c_local;

    threadgroup float s_sum[32][64];  // 8 KiB exact!
    if (c < p.hidden) {
        for (uint r = row_grp; r < p.rows; r += 4u) {
            const ulong wbase = ulong(r) * p.top_k;
            float x0 = 0.0f;
            for (uint s = 0u; s < p.top_k; ++s) {
                x0 = fma(rw[wbase + s], ex_rows[(wbase + s) * p.hidden + c], x0);
            }
            s_sum[r][c_local] = x0;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (c >= p.hidden) return;

    const float inv_sqrt5 = rsqrt(5.0f);
    const float t0 = mlp_taps[c * kSConvK + 0u];
    const float t1 = mlp_taps[c * kSConvK + 1u];
    const float t2 = mlp_taps[c * kSConvK + 2u];
    const float t3 = mlp_taps[c * kSConvK + 3u];
    const float taps[4] = {t0, t1, t2, t3};

    for (uint r = row_grp; r < p.rows; r += 4u) {
        float acc = 0.0f;
        const float x0 = s_sum[r][c_local];
        int cur = int(r);
#pragma unroll
        for (uint lag = 0u; lag < kSConvK; ++lag) {
            float x = 0.0f;
            if (cur >= 0) {
                x = s_sum[cur][c_local];
                cur = parent_buf[cur];
            } else {
                const int pos_l = pos_buf[r] - int(lag);
                x = (pos_l < 0) ? 0.0f : m_ring[ulong(uint(pos_l) % kConvRing) * p.hidden + c];
            }
            acc = fma(taps[lag], x, acc);
        }
        const ulong idx = ulong(r) * p.hidden + c;
        const float y = (acc + x0) * inv_sqrt5 + resid[idx];
        out_buf[idx] = y;
        if (p.has_tap != 0u) {
            device float* tap_dst = reinterpret_cast<device float*>(
                reinterpret_cast<device uchar*>(tap_base) + p.tap_byte_offset);
            tap_dst[idx] = y;
        }
        if (p.tree_mode != 0u) {
            tree_m_scratch[idx] = x0;
        } else {
            const uint slot = uint(pos_buf[r]) % kConvRing;
            m_ring[ulong(slot) * p.hidden + c] = x0;
        }
    }
}

// Separate combine + tail ring store for prefill chunks (rows > 32)
kernel void moe_combine_kernel(
    device const float* ex_rows [[buffer(0)]],
    device const float* rw [[buffer(1)]],
    device float* moe_sum [[buffer(2)]],
    constant uint3& dims [[buffer(3)]],  // {rows, hidden, top_k}
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint c = tg_id.y * 256u + tid;
    if (row >= dims.x || c >= dims.y) return;
    const ulong wbase = ulong(row) * dims.z;
    float x = 0.0f;
    for (uint s = 0u; s < dims.z; ++s) {
        x = fma(rw[wbase + s], ex_rows[(wbase + s) * dims.y + c], x);
    }
    moe_sum[ulong(row) * dims.y + c] = x;
}

kernel void mlp_post_sconv_prefill_kernel(
    device const float* moe_sum [[buffer(0)]],
    device const int* pos_buf [[buffer(1)]],
    device const int* parent_buf [[buffer(2)]],
    device const float* mlp_taps [[buffer(3)]],
    device const float* m_ring [[buffer(4)]],
    device const float* resid [[buffer(5)]],
    device float* out_buf [[buffer(6)]],
    device float* tap_base [[buffer(7)]],
    constant MoeFinishParams& p [[buffer(8)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint row = tg_id.x;
    const uint c = tg_id.y * 256u + tid;
    if (row >= p.rows || c >= p.hidden) return;
    const float inv_sqrt5 = rsqrt(5.0f);
    float acc = 0.0f;
    float x0 = 0.0f;
#pragma unroll
    for (uint lag = 0u; lag < kSConvK; ++lag) {
        const float x = sconv_lookup(moe_sum, p.hidden, m_ring, p.hidden, pos_buf, parent_buf, row, lag, c);
        if (lag == 0u) x0 = x;
        acc = fma(mlp_taps[c * kSConvK + lag], x, acc);
    }
    const ulong idx = ulong(row) * p.hidden + c;
    const float y = (acc + x0) * inv_sqrt5 + resid[idx];
    out_buf[idx] = y;
    if (p.has_tap != 0u) {
        device float* tap_dst = reinterpret_cast<device float*>(
            reinterpret_cast<device uchar*>(tap_base) + p.tap_byte_offset);
        tap_dst[idx] = y;
    }
}

// Race-free ring update for prefill chunks (rows > 32): copies last min(rows, 4) rows into ring.
// Grid: (ceil(width / 256), min(rows, 4), 1), 256 threads.
kernel void ring_store_tail_kernel(
    device const float* src [[buffer(0)]],
    device const int* pos_buf [[buffer(1)]],
    device float* ring [[buffer(2)]],
    constant uint4& p [[buffer(3)]],  // {rows, width, ld, src_col_off}
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint rows = p.x, width = p.y, ld = p.z, col_off = p.w;
    const uint keep = min(rows, kSConvK);
    const uint r = (rows - keep) + tg_id.y;
    const uint c = tg_id.x * 256u + tid;
    if (r >= rows || c >= width) return;
    const uint slot = uint(pos_buf[r]) % kConvRing;
    ring[ulong(slot) * width + c] = src[ulong(r) * ld + col_off + c];
}

// Copy rows [0..rows-1] from one buffer to DSpark tap slot (when tap input wasn't fused).
kernel void copy_f32_rows_kernel(
    device const float* src [[buffer(0)]],
    device float* dst [[buffer(1)]],
    constant uint2& p [[buffer(2)]],  // {total_floats, dst_float_offset}
    uint gid [[thread_position_in_grid]]) {
    if (gid >= p.x) return;
    dst[p.y + gid] = src[gid];
}

// Tree speculative accept commit: copies accepted tree nodes into committed KV cache and sconv4 rings.
// Grid: (count, 1, 1), 256 threads.
kernel void tree_commit_visit_kernel(
    device const int* accepted_nodes [[buffer(0)]],
    device const half* tree_k [[buffer(1)]],
    device const half* tree_v [[buffer(2)]],
    device half* k_cache [[buffer(3)]],
    device half* v_cache [[buffer(4)]],
    device const float* tree_kr [[buffer(5)]],
    device const float* tree_vr [[buffer(6)]],
    device const float* tree_ar [[buffer(7)]],
    device const float* tree_mr [[buffer(8)]],
    device float* k_ring [[buffer(9)]],
    device float* v_ring [[buffer(10)]],
    device float* a_ring [[buffer(11)]],
    device float* m_ring [[buffer(12)]],
    constant TreeCommitParams& p [[buffer(13)]],
    uint idx [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    if (idx >= p.count) return;
    const uint node = uint(accepted_nodes[idx]);
    const uint dst_pos = p.base_pos + idx;
    const uint kv_cell = dst_pos % p.cap;
    const uint r_slot = dst_pos % kConvRing;
    const uint kv_dim = kKvHeads * kHeadDim;  // 1024

    for (uint c = tid; c < kv_dim; c += 256u) {
        k_cache[ulong(kv_cell) * kv_dim + c] = tree_k[ulong(node) * kv_dim + c];
        v_cache[ulong(kv_cell) * kv_dim + c] = tree_v[ulong(node) * kv_dim + c];
        k_ring[ulong(r_slot) * kv_dim + c] = tree_kr[ulong(node) * kv_dim + c];
        v_ring[ulong(r_slot) * kv_dim + c] = tree_vr[ulong(node) * kv_dim + c];
    }
    for (uint c = tid; c < p.hidden; c += 256u) {
        a_ring[ulong(r_slot) * p.hidden + c] = tree_ar[ulong(node) * p.hidden + c];
        m_ring[ulong(r_slot) * p.hidden + c] = tree_mr[ulong(node) * p.hidden + c];
    }
}
