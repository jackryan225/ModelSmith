#pragma clang fp reassociate(off)
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#include <metal_stdlib>
using namespace metal;
using namespace mpp::tensor_ops;

#include "metal/common.h"

// ---------------------------------------------------------------------------
// 1. Attention Prepare Kernel:
//    - K/V short convolution (local static 1/sqrt(5), OR full static+dynamic 1/3)
//    - K L2-clip (22.627417), V RMSNorm (no gamma) -> FP16 KV cache (or tree scratch)
//    - Q & R scale + L2-clip + full-layer log-scaling (tau)
//    - Sink copy
//    - K/V ring update (for rows <= 32 & !tree_mode; prefill follows with ring_store_tail)
// ---------------------------------------------------------------------------
// Grid: (rows, 8 kv_heads, 1), 128 threads (4 simdgroups):
//   sg 0: K sconv4 + clip + cache + ring
//   sg 1: V sconv4 + RMSNorm + cache + ring
//   sg 2: Q heads 3g, 3g+1
//   sg 3: Q head 3g+2 + R heads 3g..3g+2 + Sinks 3g..3g+2
kernel void attn_prepare_kernel(
    device const float* yq [[buffer(0)]],
    device const float* yk [[buffer(1)]],
    device const float* yv [[buffer(2)]],
    device const int* pos_buf [[buffer(3)]],
    device const int* parent_buf [[buffer(4)]],
    device const float* k_conv [[buffer(5)]],     // [1024][4] FP32, tap[c*4 + lag]
    device const float* v_conv [[buffer(6)]],     // [1024][4] FP32, tap[c*4 + lag]
    device const float* q_scale [[buffer(7)]],    // [24][128] FP32
    device const float* r_scale [[buffer(8)]],    // [24][16]  FP32
    device float* k_ring [[buffer(9)]],           // [kConvRing][1024]
    device float* v_ring [[buffer(10)]],          // [kConvRing][1024]
    device half* k_cache [[buffer(11)]],          // [cap][8][128]
    device half* v_cache [[buffer(12)]],          // [cap][8][128]
    device half* tree_k_scratch [[buffer(13)]],   // [32][8][128]
    device half* tree_v_scratch [[buffer(14)]],   // [32][8][128]
    device float* tree_kr_scratch [[buffer(15)]], // [32][1024]
    device float* tree_vr_scratch [[buffer(16)]], // [32][1024]
    device float* q_out [[buffer(17)]],           // [rows][24][128]
    device float* r_out [[buffer(18)]],           // [rows][24][16]
    device float* sink_out [[buffer(19)]],        // [rows][24]
    constant AttnPrepareParams& p [[buffer(20)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg_id.x;
    const uint g = tg_id.y;  // KV head 0..7
    if (r >= p.rows || g >= kKvHeads) return;
    const int pos = pos_buf[r];

    if (sg < 2u) {
        const bool is_v = (sg == 1u);
        device const float* yall = is_v ? yv : yk;
        const uint ld = is_v ? p.ldv : p.ldk;
        device const float* taps = is_v ? v_conv : k_conv;
        device float* ring = is_v ? v_ring : k_ring;
        const float inv_k = (p.full != 0u) ? (1.0f / 3.0f) : rsqrt(float(kSConvK) + 1.0f);

        float dyn_taps[kSConvK];
        if (p.full != 0u) {
            device const float* ycur = yall + ulong(r) * ld;
#pragma unroll
            for (uint lag = 0u; lag < kSConvK; ++lag) {
                dyn_taps[lag] = ycur[kOffTaps + g * kSConvK + lag];
            }
        }

        float val[4];
        float raw[4];
        float ss = 0.0f;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint c = g * kHeadDim + lane * 4u + u;
            float acc = 0.0f;
            float x0 = 0.0f;
#pragma unroll
            for (uint lag = 0u; lag < kSConvK; ++lag) {
                const float x = sconv_lookup(yall, ld, ring, kKvHeads * kHeadDim, pos_buf, parent_buf, r, lag, c);
                if (lag == 0u) x0 = x;
                float t = taps[c * kSConvK + lag];
                if (p.full != 0u) t += dyn_taps[lag];
                acc = fma(t, x, acc);
            }
            raw[u] = x0;
            val[u] = (acc + x0) * inv_k;
            ss = fma(val[u], val[u], ss);
        }
        ss = simd_sum(ss);
        const float factor = is_v
            ? rsqrt(ss / float(kHeadDim) + p.eps)
            : min(p.qk_clip / (sqrt(ss) + 1.0e-6f), 1.0f);

        if (p.tree_mode != 0u) {
            device half* tkv = is_v ? tree_v_scratch : tree_k_scratch;
            device float* tr = is_v ? tree_vr_scratch : tree_kr_scratch;
            const ulong kv_off = (ulong(r) * kKvHeads + g) * kHeadDim + lane * 4u;
            const ulong r_off = ulong(r) * (kKvHeads * kHeadDim) + g * kHeadDim + lane * 4u;
#pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                tkv[kv_off + u] = half(val[u] * factor);
                tr[r_off + u] = raw[u];
            }
        } else {
            device half* kv = is_v ? v_cache : k_cache;
            const uint cell = uint(pos) % p.cap;
            const ulong kv_off = (ulong(cell) * kKvHeads + g) * kHeadDim + lane * 4u;
#pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                kv[kv_off + u] = half(val[u] * factor);
            }
            if (p.rows <= 32u) {
                const uint rslot = uint(pos) % kConvRing;
                const ulong r_off = ulong(rslot) * (kKvHeads * kHeadDim) + g * kHeadDim + lane * 4u;
#pragma unroll
                for (uint u = 0u; u < 4u; ++u) {
                    ring[r_off + u] = raw[u];
                }
            }
        }
        return;
    }

    // sg == 2 (Q heads 3g, 3g+1) or sg == 3 (Q head 3g+2 + R heads + sinks)
    device const float* yqr = yq + ulong(r) * p.ldq;
    const float tau = (p.full != 0u) ? tau_log_scale(pos, p.log_floor, p.log_alpha) : 1.0f;
    const uint h0 = g * kGqaGroup + (sg == 2u ? 0u : 2u);
    const uint nh = (sg == 2u) ? 2u : 1u;

    for (uint k = 0u; k < nh; ++k) {
        const uint h = h0 + k;
        float qv[4];
        float ss = 0.0f;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint d = lane * 4u + u;
            qv[u] = yqr[kOffQ + h * kHeadDim + d] * q_scale[h * kHeadDim + d];
            ss = fma(qv[u], qv[u], ss);
        }
        ss = simd_sum(ss);
        const float f = min(p.qk_clip / (sqrt(ss) + 1.0e-6f), 1.0f) * tau;
        const ulong qoff = (ulong(r) * kHeads + h) * kHeadDim + lane * 4u;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) q_out[qoff + u] = qv[u] * f;
    }

    if (sg == 3u) {
        for (uint k = 0u; k < kGqaGroup; ++k) {
            const uint h = g * kGqaGroup + k;
            const float rv = (lane < kDRel) ? (yqr[kOffR + h * kDRel + lane] * r_scale[h * kDRel + lane]) : 0.0f;
            const float rs = simd_sum(rv * rv);
            const float fr = min(p.rel_clip / (sqrt(rs) + 1.0e-6f), 1.0f) * tau;
            if (lane < kDRel) {
                r_out[(ulong(r) * kHeads + h) * kDRel + lane] = rv * fr;
            }
            if (lane == 0u) {
                sink_out[ulong(r) * kHeads + h] = yqr[kOffSink + h];
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. Decode / Verify Split-KV FlashAttention (GQA 3:1, rel_bias, sink, tree_mask)
// ---------------------------------------------------------------------------
// Grid: (rows, 8 kv_heads, splits), 128 threads (4 simdgroups).
// Each simdgroup processes keys in strided tiles of 32 (1 key per lane).
// Shares K & V across all 3 Q heads of KV head g!
kernel void attn_split_decode_kernel(
    device const float* q_buf [[buffer(0)]],
    device const float* r_buf [[buffer(1)]],
    device const float* rel_table [[buffer(2)]],     // [16][1024] FP32
    device const int* pos_buf [[buffer(3)]],
    device const uint64_t* tree_mask [[buffer(4)]],  // [rows] bitmask over candidate nodes [0..rows-1]
    device const half* k_cache [[buffer(5)]],        // [cap][8][128]
    device const half* v_cache [[buffer(6)]],        // [cap][8][128]
    device const half* tree_k [[buffer(7)]],         // [32][8][128]
    device const half* tree_v [[buffer(8)]],         // [32][8][128]
    device float* part_ml [[buffer(9)]],             // [rows][24][splits][2]
    device float* part_acc [[buffer(10)]],           // [rows][24][splits][128]
    constant AttnDecodeParams& p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg_id.x;
    const uint g = tg_id.y;
    const uint s = tg_id.z;
    if (r >= p.rows || g >= kKvHeads || s >= p.splits) return;

    const int qpos = pos_buf[r];
    const int lo = (p.window > 0u) ? max(0, qpos - int(p.window) + 1) : 0;
    const int committed_hi = (p.tree_mode != 0u) ? int(p.base_pos) : (qpos + 1);
    const int n_committed = max(0, committed_hi - lo);
    const int n_tree = (p.tree_mode != 0u) ? int(p.rows) : 0;
    const int total_keys = n_committed + n_tree;

    const int chunk = (total_keys + int(p.splits) - 1) / int(p.splits);
    const int k_lo = int(s) * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    // Stage 3 Q heads and 3 R heads into threadgroup memory (1.7 KiB)
    threadgroup float sq[kGqaGroup][kHeadDim];
    threadgroup float sr[kGqaGroup][kDRel];
    const uint tid = sg * 32u + lane;
    for (uint i = tid; i < kGqaGroup * kHeadDim; i += 128u) {
        sq[i / kHeadDim][i % kHeadDim] = q_buf[(ulong(r) * kHeads + g * kGqaGroup) * kHeadDim + i];
    }
    for (uint i = tid; i < kGqaGroup * kDRel; i += 128u) {
        sr[i / kDRel][i % kDRel] = r_buf[(ulong(r) * kHeads + g * kGqaGroup) * kDRel + i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m[kGqaGroup];
    float l[kGqaGroup];
    float acc[kGqaGroup][4];
#pragma unroll
    for (uint h = 0u; h < kGqaGroup; ++h) {
        m[h] = -INFINITY;
        l[h] = 0.0f;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) acc[h][u] = 0.0f;
    }

    const uint64_t mask = (p.tree_mode != 0u) ? tree_mask[r] : 0ull;

    // Threadgroup scratch for 4 warps x 32 keys? Even cleaner: each SG holds 1 key's score per lane
    // OR each lane owns 4 dims of head_dim (32 * 4 = 128) and loops over keys in slice!
    // WAIT: Lane-owns-4-dims (32 lanes = 128 head_dim!) uses ZERO TG memory for V,
    // 100% coalesced 8-byte half4 loads of K and V, and 1 simd_sum per key!
    // Let's compare:
    //   Each SG walks keys `k_idx = k_lo + sg; k_idx < k_hi; k_idx += 4`:
    //   - Lane `lane` loads `half4` K[d..d+3] and `half4` V[d..d+3] (exact 128-element coalesced 256B line!)
    //   - Computes dot products for ALL 3 Q heads in registers + 3 `simd_sum`s
    //   - Computes rel_bias in parallel across lanes 0..15 (`simd_sum` over 16 lanes!)
    //   - Updates online softmax (m, l, acc[h][0..3]) in registers with ZERO TG barriers!
    //   - That's 4x less TG memory, 0 inner barriers, 100% coalesced K/V loads!
    float q_reg[kGqaGroup][4];
#pragma unroll
    for (uint h = 0u; h < kGqaGroup; ++h) {
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            q_reg[h][u] = sq[h][lane * 4u + u];
        }
    }

    for (int k_idx = k_lo + int(sg); k_idx < k_hi; k_idx += 4) {
        int key_pos = 0;
        device const half* kp = nullptr;
        device const half* vp = nullptr;
        bool valid = true;

        if (k_idx < n_committed) {
            key_pos = lo + k_idx;
            const uint cell = uint(key_pos) % p.cap;
            const ulong off = (ulong(cell) * kKvHeads + g) * kHeadDim;
            kp = k_cache + off;
            vp = v_cache + off;
        } else {
            const uint node = uint(k_idx - n_committed);
            key_pos = pos_buf[node];
            valid = ((mask >> node) & 1ull) != 0ull;
            if (p.window > 0u && (qpos - key_pos >= int(p.window) || qpos < key_pos)) valid = false;
            const ulong off = (ulong(node) * kKvHeads + g) * kHeadDim;
            kp = tree_k + off;
            vp = tree_v + off;
        }
        if (!valid) continue;

        const half4 kh = *reinterpret_cast<device const half4*>(kp + lane * 4u);
        const half4 vh = *reinterpret_cast<device const half4*>(vp + lane * 4u);
        const float4 kf = float4(kh);
        const float4 vf = float4(vh);

        const int dist = qpos - key_pos;
        const float rtab = (dist >= 0 && dist < int(kRelExtent) && lane < kDRel)
            ? rel_table[ulong(lane) * kRelExtent + uint(dist)]
            : 0.0f;

#pragma unroll
        for (uint h = 0u; h < kGqaGroup; ++h) {
            float qk = fma(q_reg[h][0], kf.x, fma(q_reg[h][1], kf.y, fma(q_reg[h][2], kf.z, q_reg[h][3] * kf.w)));
            qk = simd_sum(qk);
            float rb = (lane < kDRel) ? (sr[h][lane] * rtab) : 0.0f;
            rb = simd_sum(rb);
            const float score = qk * p.scale + rb;

            const float mn = max(m[h], score);
            const float corr = (m[h] == -INFINITY) ? 0.0f : exp(m[h] - mn);
            const float w = exp(score - mn);
            l[h] = l[h] * corr + w;
            acc[h][0] = fma(w, vf.x, acc[h][0] * corr);
            acc[h][1] = fma(w, vf.y, acc[h][1] * corr);
            acc[h][2] = fma(w, vf.z, acc[h][2] * corr);
            acc[h][3] = fma(w, vf.w, acc[h][3] * corr);
            m[h] = mn;
        }
    }

    // Merge the 4 simdgroups in TG memory
    threadgroup float sm_m[4][kGqaGroup];
    threadgroup float sm_l[4][kGqaGroup];
    threadgroup float sm_acc[4][kGqaGroup][kHeadDim];

#pragma unroll
    for (uint h = 0u; h < kGqaGroup; ++h) {
        if (lane == 0u) {
            sm_m[sg][h] = m[h];
            sm_l[sg][h] = l[h];
        }
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            sm_acc[sg][h][lane * 4u + u] = acc[h][u];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < kGqaGroup * kHeadDim; i += 128u) {
        const uint h = i / kHeadDim;
        const uint d = i % kHeadDim;
        float mm = -INFINITY;
        for (uint w = 0u; w < 4u; ++w) mm = max(mm, sm_m[w][h]);
        float ll = 0.0f;
        float aa = 0.0f;
        if (mm > -INFINITY) {
            for (uint w = 0u; w < 4u; ++w) {
                if (sm_m[w][h] == -INFINITY) continue;
                const float f = exp(sm_m[w][h] - mm);
                ll = fma(sm_l[w][h], f, ll);
                aa = fma(sm_acc[w][h][d], f, aa);
            }
        }
        const ulong slot = (ulong(r) * kHeads + g * kGqaGroup + h) * p.splits + s;
        part_acc[slot * kHeadDim + d] = aa;
        if (d == 0u) {
            part_ml[slot * 2u] = mm;
            part_ml[slot * 2u + 1u] = ll;
        }
    }
}

// Combine split-KV partials + attention sink + output sigmoid gate -> BF16 [rows][3072]!
// Grid: (rows, 24 heads, 1), 128 threads (1 thread per head_dim).
kernel void attn_combine_gate_kernel(
    device const float* part_ml [[buffer(0)]],
    device const float* part_acc [[buffer(1)]],
    device const float* sink_buf [[buffer(2)]],
    device const float* yq [[buffer(3)]],
    device bfloat* attn_gated_bf16 [[buffer(4)]],
    constant AttnDecodeParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint d [[thread_index_in_threadgroup]]) {
    const uint r = tg_id.x;
    const uint h = tg_id.y;
    if (r >= p.rows || h >= kHeads || d >= kHeadDim) return;

    const ulong base = (ulong(r) * kHeads + h) * p.splits;
    const float sink = sink_buf[ulong(r) * kHeads + h];
    float mm = sink;
    for (uint s = 0u; s < p.splits; ++s) {
        mm = max(mm, part_ml[(base + s) * 2u]);
    }
    float ll = exp(sink - mm);
    float aa = 0.0f;
    for (uint s = 0u; s < p.splits; ++s) {
        const float sm = part_ml[(base + s) * 2u];
        if (sm == -INFINITY) continue;
        const float f = exp(sm - mm);
        ll = fma(part_ml[(base + s) * 2u + 1u], f, ll);
        aa = fma(part_acc[(base + s) * kHeadDim + d], f, aa);
    }
    const uint c = h * kHeadDim + d;
    const float gate_logit = yq[ulong(r) * p.gate_ld + p.gate_off + c];
    const float out_val = (aa / ll) * sigmoid_f32(gate_logit);
    attn_gated_bf16[ulong(r) * (kHeads * kHeadDim) + c] = bfloat(out_val);
}

// ---------------------------------------------------------------------------
// 3. Prefill FlashAttention Kernel (M > 32, Causal + Window + RelBias + Sink + Gate)
// ---------------------------------------------------------------------------
// Grid: (ceil(rows / 4), 8 kv_heads, 1), 128 threads (4 simdgroups, 1 query row per SG!).
// Each SG holds 1 query row x 3 Q heads in registers, walks causal KV range in tiles of 32
// staged in TG memory (shared across the 4 query rows -> 4x KV bandwidth reuse!),
// applies exact rel_bias, sink, and sigmoid gate directly into BF16 output!
kernel void attn_prefill_flash_kernel(
    device const float* q_buf [[buffer(0)]],
    device const float* r_buf [[buffer(1)]],
    device const float* sink_buf [[buffer(2)]],
    device const float* rel_table [[buffer(3)]],
    device const int* pos_buf [[buffer(4)]],
    device const float* yq [[buffer(5)]],
    device const half* k_cache [[buffer(6)]],
    device const half* v_cache [[buffer(7)]],
    device bfloat* attn_gated_bf16 [[buffer(8)]],
    constant AttnDecodeParams& p [[buffer(9)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kQRows = 4u;
    constexpr uint kKTile = 16u;

    const uint r0 = tg_id.x * kQRows;
    const uint r = r0 + sg;
    const uint g = tg_id.y;
    if (g >= kKvHeads) return;

    const bool active = (r < p.rows);
    const int qpos = active ? pos_buf[r] : 0;
    const int r0_pos = pos_buf[r0];
    const int r_last = min(r0 + kQRows - 1u, p.rows - 1u);
    const int max_qpos = pos_buf[r_last];

    const int block_lo = (p.window > 0u) ? max(0, r0_pos - int(p.window) + 1) : 0;
    const int block_hi = max_qpos + 1;
    const int my_lo = (p.window > 0u) ? max(0, qpos - int(p.window) + 1) : 0;

    float q_reg[kGqaGroup][4];
    float r_reg[kGqaGroup];
    float m[kGqaGroup];
    float l[kGqaGroup];
    float acc[kGqaGroup][4];

#pragma unroll
    for (uint h = 0u; h < kGqaGroup; ++h) {
        m[h] = active ? sink_buf[ulong(r) * kHeads + g * kGqaGroup + h] : -INFINITY;
        l[h] = active ? 1.0f : 0.0f;  // exp(sink - sink) = 1.0f
        r_reg[h] = (active && lane < kDRel) ? r_buf[(ulong(r) * kHeads + g * kGqaGroup + h) * kDRel + lane] : 0.0f;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            q_reg[h][u] = active ? q_buf[(ulong(r) * kHeads + g * kGqaGroup + h) * kHeadDim + lane * 4u + u] : 0.0f;
            acc[h][u] = 0.0f;
        }
    }

    threadgroup half sk[kKTile][kHeadDim];
    threadgroup half sv[kKTile][kHeadDim];
    const uint tid = sg * 32u + lane;

    for (int k0 = block_lo; k0 < block_hi; k0 += int(kKTile)) {
        const int kn = min(int(kKTile), block_hi - k0);
        // 128 threads load 16 x 128 halfs = 512 half4s -> 4 half4 loads per thread!
        for (uint i = tid; i < uint(kn) * 32u; i += 128u) {
            const uint ki = i >> 5u;
            const uint d4 = i & 31u;
            const uint cell = uint(k0 + int(ki)) % p.cap;
            const ulong off = (ulong(cell) * kKvHeads + g) * kHeadDim + d4 * 4u;
            *reinterpret_cast<threadgroup half4*>(&sk[ki][d4 * 4u]) = *reinterpret_cast<device const half4*>(k_cache + off);
            *reinterpret_cast<threadgroup half4*>(&sv[ki][d4 * 4u]) = *reinterpret_cast<device const half4*>(v_cache + off);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (int ki = 0; ki < kn; ++ki) {
                const int kpos = k0 + ki;
                if (kpos < my_lo || kpos > qpos) continue;

                const float4 kf = float4(*reinterpret_cast<threadgroup const half4*>(&sk[ki][lane * 4u]));
                const float4 vf = float4(*reinterpret_cast<threadgroup const half4*>(&sv[ki][lane * 4u]));
                const int dist = qpos - kpos;
                const float rtab = (dist >= 0 && dist < int(kRelExtent) && lane < kDRel)
                    ? rel_table[ulong(lane) * kRelExtent + uint(dist)]
                    : 0.0f;

#pragma unroll
                for (uint h = 0u; h < kGqaGroup; ++h) {
                    float qk = fma(q_reg[h][0], kf.x, fma(q_reg[h][1], kf.y, fma(q_reg[h][2], kf.z, q_reg[h][3] * kf.w)));
                    qk = simd_sum(qk);
                    float rb = (lane < kDRel) ? (r_reg[h] * rtab) : 0.0f;
                    rb = simd_sum(rb);
                    const float score = qk * p.scale + rb;

                    const float mn = max(m[h], score);
                    const float corr = exp(m[h] - mn);
                    const float w = exp(score - mn);
                    l[h] = l[h] * corr + w;
                    acc[h][0] = fma(w, vf.x, acc[h][0] * corr);
                    acc[h][1] = fma(w, vf.y, acc[h][1] * corr);
                    acc[h][2] = fma(w, vf.z, acc[h][2] * corr);
                    acc[h][3] = fma(w, vf.w, acc[h][3] * corr);
                    m[h] = mn;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!active) return;
#pragma unroll
    for (uint h = 0u; h < kGqaGroup; ++h) {
        const float inv_l = 1.0f / l[h];
        const uint head = g * kGqaGroup + h;
        const ulong base_c = ulong(head) * kHeadDim + lane * 4u;
        device const float* gate_ptr = yq + ulong(r) * p.gate_ld + p.gate_off + base_c;
        device bfloat* out_ptr = attn_gated_bf16 + ulong(r) * (kHeads * kHeadDim) + base_c;
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            out_ptr[u] = bfloat((acc[h][u] * inv_l) * sigmoid_f32(gate_ptr[u]));
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Batch-Shared Metal 4 NAX Split-KV Decode / Verify Kernels (M <= 8, M <= 16)
// ---------------------------------------------------------------------------
// Uses Metal 4 NAX `float x half -> float` matmul2d (100% exact FP32 Q & P, native FP16 K & V)
// with 3 SGs (96 threads = 1 SG per GQA Q head sharing ONE K/V load across all 8 or 16 rows!).
// Cuts 32K–128K KV DRAM traffic by ~8x–16x AND eliminates scalar simd_sum/exp bottleneck!
// Uses the exact same part_ml / part_acc layout as attn_split_decode_kernel.
template <int kTileM>
inline void attn_split_decode_shared_nax_impl(
    device float* q_buf,
    device const float* r_buf,
    device const float* rel_table,
    device const int* pos_buf,
    device const uint64_t* tree_mask,
    device const half* k_cache,
    device const half* v_cache,
    device const half* tree_k,
    device const half* tree_v,
    device float* part_ml,
    device float* part_acc,
    constant AttnDecodeParams& p,
    threadgroup half* skv,
    threadgroup float* s_buf,
    threadgroup int* sk_pos,
    uint3 tg_id,
    uint lane,
    uint sg) {
    constexpr int kKTile = 32;
    constexpr int kTileK = 32;
    constexpr uint kThreads = 96u;  // 3 SGs = kGqaGroup
    constexpr float kLog2E = 1.4426950408889634f;

    const uint r_base = tg_id.x * uint(kTileM);
    const uint g = tg_id.y;
    const uint s = tg_id.z;
    if (r_base >= p.rows || g >= kKvHeads || s >= p.splits) return;

    const uint row_cnt = min(uint(kTileM), p.rows - r_base);
    const uint h_abs = g * kGqaGroup + sg;

    int qpos[kTileM];
    int my_lo[kTileM];
    uint64_t mask[kTileM];
    float m[kTileM];
    float l[kTileM];
    int min_qpos = 0x7FFFFFFF;
    int max_qpos = -1;
    int max_lo = 0;

#pragma unroll
    for (uint qr = 0u; qr < uint(kTileM); ++qr) {
        if (qr < row_cnt) {
            const uint r = r_base + qr;
            const int qp = pos_buf[r];
            const int ml = (p.window > 0u) ? max(0, qp - int(p.window) + 1) : 0;
            qpos[qr] = qp;
            my_lo[qr] = ml;
            mask[qr] = (p.tree_mode != 0u) ? tree_mask[r] : 0ull;
            min_qpos = min(min_qpos, qp);
            max_qpos = max(max_qpos, qp);
            max_lo = max(max_lo, ml);
        } else {
            qpos[qr] = -1;
            my_lo[qr] = 0;
            mask[qr] = 0ull;
        }
        m[qr] = -INFINITY;
        l[qr] = 0.0f;
    }

    const int batch_lo = (p.window > 0u) ? max(0, min_qpos - int(p.window) + 1) : 0;
    const int committed_hi = (p.tree_mode != 0u) ? int(p.base_pos) : (max_qpos + 1);
    const int n_committed = max(0, committed_hi - batch_lo);
    const int n_tree = (p.tree_mode != 0u) ? int(p.rows) : 0;
    const int total_keys = n_committed + n_tree;

    const int chunk = (total_keys + int(p.splits) - 1) / int(p.splits);
    const int k_lo = int(s) * chunk;
    const int k_hi = min(total_keys, k_lo + chunk);

    threadgroup float* s_sg = s_buf + sg * uint(kTileM * kKTile);

    // Direct FP32 Q tensor [rows, 128] strided by 24*128=3072 across rows + shared 8 KiB skv:
    // Only 11.3 KiB TG mem (M=8) / 14.3 KiB (M=16) -> 2x TG occupancy per GPU core & exact FP32 Q*K^T & P*V!
    auto tq = tensor(q_buf + (ulong(r_base) * kHeads + h_abs) * kHeadDim,
                     dextents<int, 2>{int(kHeadDim), kTileM},
                     array<int, 2>{1, int(kHeads * kHeadDim)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tk(
        skv, dextents<int, 2>{int(kHeadDim), kKTile}, array<int, 2>{1, int(kHeadDim)});
    tensor<threadgroup float, dextents<int, 2>, tensor_inline> tp(
        s_sg, dextents<int, 2>{kKTile, kTileM}, array<int, 2>{1, kKTile});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tv(
        skv, dextents<int, 2>{int(kHeadDim), kKTile}, array<int, 2>{1, int(kHeadDim)});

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

    const uint tid = sg * 32u + lane;
    const uint cap = p.cap;

    for (int k0 = k_lo; k0 < k_hi; k0 += kKTile) {
        const int kn = min(kKTile, k_hi - k0);
        const uint total_u4 = uint(kKTile) * 16u;  // 512 uint4s

        // 1. Cooperative coalesced 16B load of K into shared 8 KiB skv
        for (uint i = tid; i < total_u4; i += kThreads) {
            const uint ki = i >> 4u;
            const uint u4_col = i & 15u;
            if (int(ki) < kn) {
                const int k_idx = k0 + int(ki);
                int key_pos = 0;
                if (k_idx < n_committed) {
                    key_pos = batch_lo + k_idx;
                    const uint uk = uint(key_pos);
                    const uint cell = (uk < cap) ? uk : (uk % cap);
                    const ulong off = (ulong(cell) * kKvHeads + g) * kHeadDim + u4_col * 8u;
                    *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(k_cache + off);
                } else {
                    const uint node = uint(k_idx - n_committed);
                    key_pos = pos_buf[node];
                    const ulong off = (ulong(node) * kKvHeads + g) * kHeadDim + u4_col * 8u;
                    *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(tree_k + off);
                }
                if (u4_col == 0u) sk_pos[ki] = key_pos;
            } else {
                *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) = uint4(0u);
                if (u4_col == 0u) sk_pos[ki] = -1;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Exact FP32 Q x FP16 K^T via Metal 4 NAX
        auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(q_probe), decltype(k_probe), float>();
#pragma unroll
        for (ushort i = 0; i < acc_s.get_capacity(); ++i) acc_s[i] = 0.0f;
#pragma unroll
        for (int d0 = 0; d0 < int(kHeadDim); d0 += kTileK) {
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
        // Barrier ensures all 3 SGs finished reading K from skv AND s_sg is visible before V load & softmax
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Cooperative coalesced 16B load of V into skv (overlaps with L2/DRAM while softmax runs right after!)
        for (uint i = tid; i < total_u4; i += kThreads) {
            const uint ki = i >> 4u;
            const uint u4_col = i & 15u;
            if (int(ki) < kn) {
                const int k_idx = k0 + int(ki);
                if (k_idx < n_committed) {
                    const uint uk = uint(batch_lo + k_idx);
                    const uint cell = (uk < cap) ? uk : (uk % cap);
                    const ulong off = (ulong(cell) * kKvHeads + g) * kHeadDim + u4_col * 8u;
                    *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(v_cache + off);
                } else {
                    const uint node = uint(k_idx - n_committed);
                    const ulong off = (ulong(node) * kKvHeads + g) * kHeadDim + u4_col * 8u;
                    *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) =
                        *reinterpret_cast<device const uint4*>(tree_v + off);
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(&skv[ki * kHeadDim + u4_col * 8u]) = uint4(0u);
            }
        }

        // 4. Tile-level exact FP32 online softmax (runs while V writes complete, then 1 single barrier before PV!)
        const int k_end_idx = k0 + kn - 1;
        const bool all_committed = (k_end_idx < n_committed);
        const int first_pos = batch_lo + k0;
        const int last_pos = batch_lo + k_end_idx;
        const bool fast_bulk = (kn == kKTile) && all_committed &&
                               (first_pos >= max_lo) &&
                               (last_pos <= min_qpos) &&
                               (min_qpos - last_pos >= int(kRelExtent));

        float corr[kTileM];
        if (fast_bulk) {
            // Fast bulk path: dist >= 1024 for all rows & keys -> rel_bias == 0.0, zero masks!
#pragma unroll
            for (uint qr = 0u; qr < uint(kTileM); ++qr) {
                if (qr < row_cnt) {
                    const float val = s_sg[qr * uint(kKTile) + lane] * p.scale;
                    const float rmax = simd_max(val);
                    const float mn = max(m[qr], rmax);
                    const float c = (m[qr] == -INFINITY) ? 0.0f : exp2((m[qr] - mn) * kLog2E);
                    const float pv = exp2((val - mn) * kLog2E);
                    const float rsum = simd_sum(pv);
                    l[qr] = l[qr] * c + rsum;
                    m[qr] = mn;
                    corr[qr] = c;
                    s_sg[qr * uint(kKTile) + lane] = pv;
                } else {
                    corr[qr] = 1.0f;
                    s_sg[qr * uint(kKTile) + lane] = 0.0f;
                }
            }
        } else {
            const int k_idx = k0 + int(lane);
            const int key_pos = sk_pos[lane];
            const bool is_comm = (k_idx < n_committed);
            const uint node = is_comm ? 0u : uint(k_idx - n_committed);
            for (uint qr = 0u; qr < uint(kTileM); ++qr) {
                if (qr < row_cnt) {
                    bool valid = (int(lane) < kn);
                    if (valid) {
                        if (is_comm) {
                            if (p.tree_mode != 0u) {
                                valid = (key_pos >= my_lo[qr]);
                            } else {
                                valid = (key_pos >= my_lo[qr] && key_pos <= qpos[qr]);
                            }
                        } else {
                            valid = (((mask[qr] >> node) & 1ull) != 0ull);
                            if (p.window > 0u && (qpos[qr] - key_pos >= int(p.window) || qpos[qr] < key_pos)) {
                                valid = false;
                            }
                        }
                    }
                    float val = valid ? (s_sg[qr * uint(kKTile) + lane] * p.scale) : -INFINITY;
                    if (valid) {
                        const int dist = qpos[qr] - key_pos;
                        if (dist >= 0 && dist < int(kRelExtent)) {
                            device const float4* rp = reinterpret_cast<device const float4*>(
                                r_buf + (ulong(r_base + qr) * kHeads + h_abs) * kDRel);
                            const float4 rv0 = rp[0], rv1 = rp[1], rv2 = rp[2], rv3 = rp[3];
                            const uint ud = uint(dist);
                            float rb = fma(rv0.x, rel_table[0u * kRelExtent + ud],
                                       fma(rv0.y, rel_table[1u * kRelExtent + ud],
                                       fma(rv0.z, rel_table[2u * kRelExtent + ud],
                                           rv0.w * rel_table[3u * kRelExtent + ud])));
                            rb = fma(rv1.x, rel_table[4u * kRelExtent + ud],
                                 fma(rv1.y, rel_table[5u * kRelExtent + ud],
                                 fma(rv1.z, rel_table[6u * kRelExtent + ud],
                                 fma(rv1.w, rel_table[7u * kRelExtent + ud], rb))));
                            rb = fma(rv2.x, rel_table[8u * kRelExtent + ud],
                                 fma(rv2.y, rel_table[9u * kRelExtent + ud],
                                 fma(rv2.z, rel_table[10u * kRelExtent + ud],
                                 fma(rv2.w, rel_table[11u * kRelExtent + ud], rb))));
                            rb = fma(rv3.x, rel_table[12u * kRelExtent + ud],
                                 fma(rv3.y, rel_table[13u * kRelExtent + ud],
                                 fma(rv3.z, rel_table[14u * kRelExtent + ud],
                                 fma(rv3.w, rel_table[15u * kRelExtent + ud], rb))));
                            val += rb;
                        }
                    }
                    const float rmax = simd_max(val);
                    const float mn = max(m[qr], rmax);
                    float c = 1.0f;
                    float pv = 0.0f;
                    if (mn > -INFINITY) {
                        c = (m[qr] == -INFINITY) ? 0.0f : exp(m[qr] - mn);
                        pv = (val == -INFINITY) ? 0.0f : exp(val - mn);
                    }
                    const float rsum = simd_sum(pv);
                    l[qr] = l[qr] * c + rsum;
                    m[qr] = mn;
                    corr[qr] = c;
                    s_sg[qr * uint(kKTile) + lane] = pv;
                } else {
                    corr[qr] = 1.0f;
                    s_sg[qr * uint(kKTile) + lane] = 0.0f;
                }
            }
        }

        // Rescale acc_o0..acc_o1 in registers before PV accumulation
#pragma unroll
        for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
            if (!acc_o0.is_valid_element(i)) continue;
            const float cf = corr[uint(acc_o0.get_multidimensional_index(i)[1])];
            acc_o0[i] *= cf;
            acc_o1[i] *= cf;
        }
        // Single barrier ensures BOTH V load in skv AND P writes in s_sg are visible before PV!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Exact FP32 P x FP16 V -> FP32 acc via full-rate Metal 4 NAX (2 x 64-col calls!)
        auto vs0 = tv.slice<64, kKTile>(0, 0);
        auto vs1 = tv.slice<64, kKTile>(64, 0);
        op_pv.run(p_slice, vs0, acc_o0);
        op_pv.run(p_slice, vs1, acc_o1);

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 5. Write split-KV partials directly to part_acc and part_ml
#pragma unroll
    for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
        if (!acc_o0.is_valid_element(i)) continue;
        const auto idx = acc_o0.get_multidimensional_index(i);
        const uint qr = uint(idx[1]);
        if (qr >= row_cnt) continue;
        const ulong slot = (ulong(r_base + qr) * kHeads + h_abs) * p.splits + s;
        device float* dst = part_acc + slot * kHeadDim;
        const uint d_in = uint(idx[0]);
        dst[d_in] = acc_o0[i];
        dst[d_in + 64u] = acc_o1[i];
    }
    if (lane == 0u) {
#pragma unroll
        for (uint qr = 0u; qr < uint(kTileM); ++qr) {
            if (qr < row_cnt) {
                const ulong slot = (ulong(r_base + qr) * kHeads + h_abs) * p.splits + s;
                part_ml[slot * 2u] = m[qr];
                part_ml[slot * 2u + 1u] = l[qr];
            }
        }
    }
}

// Grid: (ceil(rows / 8), 8 kv_heads, splits), 96 threads (3 SGs = 3 GQA heads)
// TG memory: skv(8 KiB) + s_buf(3 KiB) + sk_pos(128 B) = 11.1 KiB (2x TG occupancy/core!)
kernel void attn_split_decode_shared_m8_kernel(
    device float* q_buf [[buffer(0)]],
    device const float* r_buf [[buffer(1)]],
    device const float* rel_table [[buffer(2)]],
    device const int* pos_buf [[buffer(3)]],
    device const uint64_t* tree_mask [[buffer(4)]],
    device const half* k_cache [[buffer(5)]],
    device const half* v_cache [[buffer(6)]],
    device const half* tree_k [[buffer(7)]],
    device const half* tree_v [[buffer(8)]],
    device float* part_ml [[buffer(9)]],
    device float* part_acc [[buffer(10)]],
    constant AttnDecodeParams& p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half skv[32u * kHeadDim];
    threadgroup float s_buf[3u * 8u * 32u];
    threadgroup int sk_pos[32u];
    attn_split_decode_shared_nax_impl<8>(
        q_buf, r_buf, rel_table, pos_buf, tree_mask, k_cache, v_cache, tree_k, tree_v,
        part_ml, part_acc, p, skv, s_buf, sk_pos, tg_id, lane, sg);
}

// Grid: (ceil(rows / 16), 8 kv_heads, splits), 96 threads (3 SGs = 3 GQA heads)
// TG memory: skv(8 KiB) + s_buf(6 KiB) + sk_pos(128 B) = 14.1 KiB (2x TG occupancy/core!)
kernel void attn_split_decode_shared_m16_kernel(
    device float* q_buf [[buffer(0)]],
    device const float* r_buf [[buffer(1)]],
    device const float* rel_table [[buffer(2)]],
    device const int* pos_buf [[buffer(3)]],
    device const uint64_t* tree_mask [[buffer(4)]],
    device const half* k_cache [[buffer(5)]],
    device const half* v_cache [[buffer(6)]],
    device const half* tree_k [[buffer(7)]],
    device const half* tree_v [[buffer(8)]],
    device float* part_ml [[buffer(9)]],
    device float* part_acc [[buffer(10)]],
    constant AttnDecodeParams& p [[buffer(11)]],
    uint3 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup half skv[32u * kHeadDim];
    threadgroup float s_buf[3u * 16u * 32u];
    threadgroup int sk_pos[32u];
    attn_split_decode_shared_nax_impl<16>(
        q_buf, r_buf, rel_table, pos_buf, tree_mask, k_cache, v_cache, tree_k, tree_v,
        part_ml, part_acc, p, skv, s_buf, sk_pos, tg_id, lane, sg);
}

// ---------------------------------------------------------------------------
// 5. Metal 4 NAX FlashAttention-2 Prefill (Pre-Scaled Q Pack + NAX Matmul2d)
// ---------------------------------------------------------------------------
// Packs Q [rows][24][128] FP32 -> Q_half [24][rows_pad][128] FP16 pre-multiplied by scale,
// zero-padding tail rows up to rows_pad (multiple of 64) for branchless NAX matmul2d slices.
// Grid: (ceil(rows_pad / 4), 24 heads, 1), 128 threads (4 SGs, 1 row per SG).
kernel void attn_pack_q_half_kernel(
    device const float* q_buf [[buffer(0)]],
    device half* q_half [[buffer(1)]],
    constant AttnDecodeParams& p [[buffer(2)]],  // p.pad0 = rows_pad
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint r = tg_id.x * 4u + sg;
    const uint h = tg_id.y;
    const uint rows_pad = p.pad0;
    if (r >= rows_pad || h >= kHeads) return;

    device half4* dst = reinterpret_cast<device half4*>(
        q_half + (ulong(h) * rows_pad + r) * kHeadDim + lane * 4u);
    if (r < p.rows) {
        const float4 qv = *reinterpret_cast<device const float4*>(
            q_buf + (ulong(r) * kHeads + h) * kHeadDim + lane * 4u);
        *dst = half4(qv * (p.scale * 1.4426950408889634f));
    } else {
        *dst = half4(0.0h);
    }
}

// Metal 4 NAX FlashAttention-2 Prefill Kernel:
// - 4 SGs (128 threads), 64 Q rows per TG (16 Q rows per SG), 1 Q head per TG.
// - Grid: (24 heads, ceil(rows / 64), 1) so 3 GQA heads share K/V in L2 simultaneously!
// - Only 16 KiB TG memory (8 KiB aliased K/V stage + 8 KiB aliased S/P stage) -> high occupancy!
// - Exploits kRelExtent = 1024: dist >= 1024 bulk tiles skip rel_bias & masking completely!
// - Local window tiles (dist < 1024) apply exact FP32 rel_bias + causal/window mask before softmax!
kernel void attn_prefill_flash_nax_kernel(
    device half* q_half [[buffer(0)]],             // [24][rows_pad][128] FP16 (pre-scaled by 1/sqrt(128))
    device const float* r_buf [[buffer(1)]],       // [rows][24][16] FP32
    device const float* sink_buf [[buffer(2)]],    // [rows][24] FP32
    device const float* rel_table [[buffer(3)]],   // [16][1024] FP32
    device const int* pos_buf [[buffer(4)]],       // [rows] int32
    device const float* yq [[buffer(5)]],          // [rows][ldq] FP32 (for output sigmoid gate)
    device const half* k_cache [[buffer(6)]],      // [cap][8][128] FP16
    device const half* v_cache [[buffer(7)]],      // [cap][8][128] FP16
    device bfloat* attn_gated_bf16 [[buffer(8)]],  // [rows][3072] BF16
    constant AttnDecodeParams& p [[buffer(9)]],    // p.pad0 = rows_pad
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 16;
    constexpr int kKTile = 32;
    constexpr int kTileK = 32;
    constexpr uint kQBlock = 64u;
    constexpr float kLog2E = 1.4426950408889634f;

    const uint h_abs = tg_id.x;
    const uint q_block = tg_id.y;
    const uint r_block0 = q_block * kQBlock;
    if (h_abs >= kHeads || r_block0 >= p.rows) return;
    const uint g = h_abs / kGqaGroup;
    const uint rows_pad = p.pad0;

    const uint r_sg0 = r_block0 + sg * uint(kTileM);
    const bool sg_active = (r_sg0 < p.rows);
    const uint sg_rows = sg_active ? min(uint(kTileM), p.rows - r_sg0) : 0u;
    const uint safe_r = sg_active ? r_sg0 : 0u;

    const uint r_block_last = min(r_block0 + kQBlock - 1u, p.rows - 1u);
    const int block_first_pos = pos_buf[r_block0];
    const int block_last_pos = pos_buf[r_block_last];
    const int block_lo = (p.window > 0u) ? max(0, block_first_pos - int(p.window) + 1) : 0;
    const int block_hi = block_last_pos + 1;

    int qpos[kTileM];
    int my_lo[kTileM];
    float m[kTileM];
    float l[kTileM];
    int sg_min_qpos = 0x7FFFFFFF;
    int sg_max_qpos = -1;
    int sg_min_lo = 0x7FFFFFFF;
    int sg_max_lo = 0;

#pragma unroll
    for (uint qr = 0u; qr < uint(kTileM); ++qr) {
        if (qr < sg_rows) {
            const uint r = r_sg0 + qr;
            const int qp = pos_buf[r];
            const int ml = (p.window > 0u) ? max(0, qp - int(p.window) + 1) : 0;
            qpos[qr] = qp;
            my_lo[qr] = ml;
            m[qr] = sink_buf[ulong(r) * kHeads + h_abs] * kLog2E;
            l[qr] = 1.0f;  // exp2(sink_l2 - sink_l2) = 1.0f
            sg_min_qpos = min(sg_min_qpos, qp);
            sg_max_qpos = max(sg_max_qpos, qp);
            sg_min_lo = min(sg_min_lo, ml);
            sg_max_lo = max(sg_max_lo, ml);
        } else {
            qpos[qr] = -1;
            my_lo[qr] = 0;
            m[qr] = 0.0f;
            l[qr] = 1.0f;
        }
    }

    // 24 KiB total TG scratch:
    //   sk:    8 KiB (32 x 128 half) — loaded together with sv so only 2 TG barriers per 32 keys!
    //   sv:    8 KiB (32 x 128 half)
    //   s_buf: 8 KiB (4 SGs x 16 x 32 float) — FP32 S, then in-place FP16 P in first half of each SG slice!
    threadgroup half sk[kKTile * kHeadDim];
    threadgroup half sv[kKTile * kHeadDim];
    threadgroup float s_buf[4u * kTileM * kKTile];
    threadgroup float* s_sg = s_buf + sg * uint(kTileM * kKTile);
    threadgroup half* sp_sg = reinterpret_cast<threadgroup half*>(s_sg);

    // MPP tensors
    auto tq = tensor(q_half + (ulong(h_abs) * rows_pad + safe_r) * kHeadDim,
                     dextents<int, 2>{int(kHeadDim), kTileM},
                     array<int, 2>{1, int(kHeadDim)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tk(
        sk, dextents<int, 2>{int(kHeadDim), kKTile}, array<int, 2>{1, int(kHeadDim)});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tp(
        sp_sg, dextents<int, 2>{kKTile, kTileM}, array<int, 2>{1, kKTile});
    tensor<threadgroup half, dextents<int, 2>, tensor_inline> tv(
        sv, dextents<int, 2>{int(kHeadDim), kKTile}, array<int, 2>{1, int(kHeadDim)});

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

    const uint tid = sg * 32u + lane;
    const uint cap = p.cap;

    for (int k0 = block_lo; k0 < block_hi; k0 += kKTile) {
        const int kn = min(kKTile, block_hi - k0);

        // 1. Cooperative coalesced 16B load of BOTH K and V in one pass (2 barriers/tile total!)
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint i = u * 128u + tid;
            const uint ki = i >> 4u;      // 0..31
            const uint u4_col = i & 15u;  // 0..15 (8 halfs each)
            if (int(ki) < kn) {
                const uint uk = uint(k0 + int(ki));
                const uint cell = (uk < cap) ? uk : (uk % cap);
                const ulong off = (ulong(cell) * kKvHeads + g) * kHeadDim + u4_col * 8u;
                *reinterpret_cast<threadgroup uint4*>(&sk[ki * kHeadDim + u4_col * 8u]) =
                    *reinterpret_cast<device const uint4*>(k_cache + off);
                *reinterpret_cast<threadgroup uint4*>(&sv[ki * kHeadDim + u4_col * 8u]) =
                    *reinterpret_cast<device const uint4*>(v_cache + off);
            } else {
                *reinterpret_cast<threadgroup uint4*>(&sk[ki * kHeadDim + u4_col * 8u]) = uint4(0u);
                *reinterpret_cast<threadgroup uint4*>(&sv[ki * kHeadDim + u4_col * 8u]) = uint4(0u);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const bool sg_work = sg_active && (k0 <= sg_max_qpos) && (k0 + kn - 1 >= sg_min_lo);

        if (sg_work) {
            // 2. NAX Q * K^T -> FP32 acc_s [16 x 32] across head_dim=128 (4 x kTileK=32 steps)
            auto acc_s = op_qk.template get_destination_cooperative_tensor<decltype(q_probe), decltype(k_probe), float>();
#pragma unroll
            for (ushort i = 0; i < acc_s.get_capacity(); ++i) acc_s[i] = 0.0f;
#pragma unroll
            for (int d0 = 0; d0 < int(kHeadDim); d0 += kTileK) {
                auto qs = tq.slice<kTileK, kTileM>(d0, 0);
                auto ks = tk.slice<kTileK, kKTile>(d0, 0);
                op_qk.run(qs, ks, acc_s);
            }

            // Store FP32 S into SG slice s_sg[16][32]
#pragma unroll
            for (ushort i = 0; i < acc_s.get_capacity(); ++i) {
                if (!acc_s.is_valid_element(i)) continue;
                const auto idx = acc_s.get_multidimensional_index(i);
                s_sg[uint(idx[1]) * uint(kKTile) + uint(idx[0])] = acc_s[i];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 3. Online softmax (+ exact FP32 rel_bias & masking ONLY when !is_bulk_tile!)
            const bool is_bulk_tile = (kn == kKTile) &&
                                      (k0 >= sg_max_lo) &&
                                      (k0 + kKTile - 1 <= sg_min_qpos) &&
                                      (sg_min_qpos - (k0 + kKTile - 1) >= int(kRelExtent));
            const int kpos = k0 + int(lane);
            float corr[kTileM];

            if (is_bulk_tile) {
                // Fast bulk path: rel_bias == 0.0 identically, zero causal/window masks, 1-cycle exp2!
#pragma unroll
                for (uint qr = 0u; qr < uint(kTileM); ++qr) {
                    const float val = s_sg[qr * uint(kKTile) + lane];
                    const float rmax = simd_max(val);
                    const float mn = max(m[qr], rmax);
                    const float c = exp2(m[qr] - mn);
                    const float pv = exp2(val - mn);
                    const float rsum = simd_sum(pv);
                    l[qr] = l[qr] * c + rsum;
                    m[qr] = mn;
                    corr[qr] = c;
                    sp_sg[qr * uint(kKTile) + lane] = half(pv);
                }
            } else {
                // Local window / causal boundary path: exact FP32 rel_bias for dist < 1024!
                for (uint qr = 0u; qr < uint(kTileM); ++qr) {
                    float val = s_sg[qr * uint(kKTile) + lane];
                    if (qr >= sg_rows || int(lane) >= kn || kpos < my_lo[qr] || kpos > qpos[qr]) {
                        val = -INFINITY;
                    } else {
                        const int dist = qpos[qr] - kpos;
                        if (dist >= 0 && dist < int(kRelExtent)) {
                            device const float4* rp = reinterpret_cast<device const float4*>(
                                r_buf + (ulong(r_sg0 + qr) * kHeads + h_abs) * kDRel);
                            const float4 rv0 = rp[0];
                            const float4 rv1 = rp[1];
                            const float4 rv2 = rp[2];
                            const float4 rv3 = rp[3];
                            const uint ud = uint(dist);
                            float rb = fma(rv0.x, rel_table[0u * kRelExtent + ud],
                                       fma(rv0.y, rel_table[1u * kRelExtent + ud],
                                       fma(rv0.z, rel_table[2u * kRelExtent + ud],
                                           rv0.w * rel_table[3u * kRelExtent + ud])));
                            rb = fma(rv1.x, rel_table[4u * kRelExtent + ud],
                                 fma(rv1.y, rel_table[5u * kRelExtent + ud],
                                 fma(rv1.z, rel_table[6u * kRelExtent + ud],
                                 fma(rv1.w, rel_table[7u * kRelExtent + ud], rb))));
                            rb = fma(rv2.x, rel_table[8u * kRelExtent + ud],
                                 fma(rv2.y, rel_table[9u * kRelExtent + ud],
                                 fma(rv2.z, rel_table[10u * kRelExtent + ud],
                                 fma(rv2.w, rel_table[11u * kRelExtent + ud], rb))));
                            rb = fma(rv3.x, rel_table[12u * kRelExtent + ud],
                                 fma(rv3.y, rel_table[13u * kRelExtent + ud],
                                 fma(rv3.z, rel_table[14u * kRelExtent + ud],
                                 fma(rv3.w, rel_table[15u * kRelExtent + ud], rb))));
                            val = fma(rb, kLog2E, val);
                        }
                    }
                    const float rmax = simd_max(val);
                    const float mn = max(m[qr], rmax);
                    const float c = exp2(m[qr] - mn);
                    const float pv = (val == -INFINITY) ? 0.0f : exp2(val - mn);
                    const float rsum = simd_sum(pv);
                    l[qr] = l[qr] * c + rsum;
                    m[qr] = mn;
                    corr[qr] = c;
                    sp_sg[qr * uint(kKTile) + lane] = half(pv);
                }
            }

            // Rescale register accumulators acc_o0..acc_o1 in-place before PV accumulation
#pragma unroll
            for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
                if (!acc_o0.is_valid_element(i)) continue;
                const float cf = corr[uint(acc_o0.get_multidimensional_index(i)[1])];
                acc_o0[i] *= cf;
                acc_o1[i] *= cf;
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // 4. NAX P[16 x 32] * V[32 x 128] -> acc_o0 (d=0..63), acc_o1 (d=64..127)
            auto vs0 = tv.slice<64, kKTile>(0, 0);
            auto vs1 = tv.slice<64, kKTile>(64, 0);
            op_pv.run(p_slice, vs0, acc_o0);
            op_pv.run(p_slice, vs1, acc_o1);
        }

        // Wait for all SGs to finish reading K & V before next tile load
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (!sg_active) return;

    float inv_l[kTileM];
#pragma unroll
    for (uint qr = 0u; qr < uint(kTileM); ++qr) {
        inv_l[qr] = 1.0f / l[qr];
    }

    // 5. Epilogue: normalize by 1/l[qr], apply sigmoid output gate -> BF16 [rows][3072]
    const uint head_c0 = h_abs * kHeadDim;
#pragma unroll
    for (ushort i = 0; i < acc_o0.get_capacity(); ++i) {
        if (!acc_o0.is_valid_element(i)) continue;
        const auto idx = acc_o0.get_multidimensional_index(i);
        const uint qr = uint(idx[1]);
        if (qr >= sg_rows) continue;
        const uint r = r_sg0 + qr;
        const uint d_in = uint(idx[0]);
        const float il = inv_l[qr];
        device const float* gate_row = yq + ulong(r) * p.gate_ld + p.gate_off + head_c0;
        device bfloat* out_row = attn_gated_bf16 + ulong(r) * (kHeads * kHeadDim) + head_c0;

        out_row[d_in] = bfloat((acc_o0[i] * il) * sigmoid_f32(gate_row[d_in]));
        out_row[d_in + 64u] = bfloat((acc_o1[i] * il) * sigmoid_f32(gate_row[d_in + 64u]));
    }
}
