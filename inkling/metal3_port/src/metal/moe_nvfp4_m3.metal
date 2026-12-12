#pragma clang fp reassociate(off)
#include "m3_sg_helpers.h"

// ---------------------------------------------------------------------------
// 1. High-Occupancy Exact-FP32 MoE Router GEMV + Top-8 Selection (Zero Spills!)
// ---------------------------------------------------------------------------
// Computes router_logits[row, e] = dot(x_f32[row], BF16 gate_weight[e]) in 100% exact FP32!
// Grid: (ceil(n_experts / 4) = 32, ceil(rows / 4), 1), 128 threads (4 SGs, 1 expert/SG).
// - At M=8: 64 TGs (256 SGs) across 40 cores with 4 pure scalar registers (ZERO spills!)
// - At M=16: 128 TGs (512 SGs) across 40 cores!
kernel void moe_router_gemv_f32_m4_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* router_logits [[buffer(2)]],
    constant RouterParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = tg_id.x * 4u + sg;
    const uint m0 = tg_id.y * 4u;
    if (e >= p.n_experts || m0 >= p.rows) return;
    const uint mb = min(4u, p.rows - m0);
    const uint K8 = p.hidden >> 3u;

    device const uint4* wp = reinterpret_cast<device const uint4*>(
        weights_base + p.gate_weight_off + ulong(e) * p.hidden * 2ul);

    if (mb == 1u) {
        device const float4* xp = reinterpret_cast<device const float4*>(x_f32 + ulong(m0) * p.hidden);
        float acc = 0.0f;
        for (uint i = lane; i < K8; i += 32u) {
            const float4 xa = xp[i * 2u];
            const float4 xb = xp[i * 2u + 1u];
            const uint4 wv = wp[i];
            const float2 w0 = bf16x2_to_f32(wv.x), w1 = bf16x2_to_f32(wv.y);
            const float2 w2 = bf16x2_to_f32(wv.z), w3 = bf16x2_to_f32(wv.w);
            acc = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, acc))));
            acc = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, acc))));
        }
        const float s = simd_sum(acc);
        if (lane == 0u) router_logits[ulong(m0) * p.n_experts + e] = s;
        return;
    }

    device const float4* xp0 = reinterpret_cast<device const float4*>(x_f32 + ulong(m0) * p.hidden);
    device const float4* xp1 = reinterpret_cast<device const float4*>(x_f32 + ulong(m0 + 1u) * p.hidden);
    device const float4* xp2 = reinterpret_cast<device const float4*>(x_f32 + ulong(min(m0 + 2u, p.rows - 1u)) * p.hidden);
    device const float4* xp3 = reinterpret_cast<device const float4*>(x_f32 + ulong(min(m0 + 3u, p.rows - 1u)) * p.hidden);

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const uint4 wv = wp[i];
        const float2 w0 = bf16x2_to_f32(wv.x), w1 = bf16x2_to_f32(wv.y);
        const float2 w2 = bf16x2_to_f32(wv.z), w3 = bf16x2_to_f32(wv.w);
        const uint i2 = i * 2u;
        {
            const float4 xa = xp0[i2], xb = xp0[i2 + 1u];
            a0 = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, a0))));
            a0 = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, a0))));
        }
        {
            const float4 xa = xp1[i2], xb = xp1[i2 + 1u];
            a1 = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, a1))));
            a1 = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, a1))));
        }
        if (mb >= 3u) {
            const float4 xa = xp2[i2], xb = xp2[i2 + 1u];
            a2 = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, a2))));
            a2 = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, a2))));
        }
        if (mb == 4u) {
            const float4 xa = xp3[i2], xb = xp3[i2 + 1u];
            a3 = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, a3))));
            a3 = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, a3))));
        }
    }

    const float s0 = simd_sum(a0);
    const float s1 = simd_sum(a1);
    const float s2 = (mb >= 3u) ? simd_sum(a2) : 0.0f;
    const float s3 = (mb == 4u) ? simd_sum(a3) : 0.0f;
    if (lane == 0u) {
        router_logits[ulong(m0) * p.n_experts + e] = s0;
        router_logits[ulong(m0 + 1u) * p.n_experts + e] = s1;
        if (mb >= 3u) router_logits[ulong(m0 + 2u) * p.n_experts + e] = s2;
        if (mb == 4u) router_logits[ulong(m0 + 3u) * p.n_experts + e] = s3;
    }
}

// Legacy 8-row/TG router GEMV (kept for unit-test compatibility).
kernel void moe_router_gemv_f32_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device float* router_logits [[buffer(2)]],
    constant RouterParams& p [[buffer(3)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint e = tg_id.x * 4u + sg;
    const uint m0 = tg_id.y * 8u;
    if (e >= p.n_experts || m0 >= p.rows) return;
    const uint mb = min(8u, p.rows - m0);
    const uint K8 = p.hidden >> 3u;
    device const uint4* wp = reinterpret_cast<device const uint4*>(
        weights_base + p.gate_weight_off + ulong(e) * p.hidden * 2ul);
    float acc[8];
#pragma unroll
    for (uint m = 0u; m < 8u; ++m) acc[m] = 0.0f;
    for (uint i = lane; i < K8; i += 32u) {
        const uint4 wv = wp[i];
        const float2 w0 = bf16x2_to_f32(wv.x), w1 = bf16x2_to_f32(wv.y);
        const float2 w2 = bf16x2_to_f32(wv.z), w3 = bf16x2_to_f32(wv.w);
        for (uint m = 0u; m < mb; ++m) {
            device const float4* xp = reinterpret_cast<device const float4*>(x_f32 + ulong(m0 + m) * p.hidden);
            const float4 xa = xp[i * 2u], xb = xp[i * 2u + 1u];
            acc[m] = fma(w0.x, xa.x, fma(w0.y, xa.y, fma(w1.x, xa.z, fma(w1.y, xa.w, acc[m]))));
            acc[m] = fma(w2.x, xb.x, fma(w2.y, xb.y, fma(w3.x, xb.z, fma(w3.y, xb.w, acc[m]))));
        }
    }
    for (uint m = 0u; m < mb; ++m) {
        const float s = simd_sum(acc[m]);
        if (lane == 0u) router_logits[ulong(m0 + m) * p.n_experts + e] = s;
    }
}

// Legacy fused single-TG router (kept for unit-test compatibility).
kernel void moe_router_topk_kernel(
    device const float* x_f32 [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* gate_bias [[buffer(2)]],
    device int* out_ids [[buffer(3)]],
    device float* out_weights [[buffer(4)]],
    constant RouterParams& p [[buffer(5)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;

    threadgroup float sx[kHidden];
    device const float* xrow = x_f32 + ulong(row) * p.hidden;
    for (uint c = tid; c < p.hidden; c += 128u) {
        sx[c] = xrow[c];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint e = tid;
    float dot = 0.0f;
    if (e < p.n_experts) {
        device const uint4* wp = reinterpret_cast<device const uint4*>(
            weights_base + p.gate_weight_off + ulong(e) * p.hidden * 2ul);
        const uint K8 = p.hidden >> 3u;
        for (uint i = 0u; i < K8; ++i) {
            const uint4 wv = wp[i];
            const float2 w0 = bf16x2_to_f32(wv.x);
            const float2 w1 = bf16x2_to_f32(wv.y);
            const float2 w2 = bf16x2_to_f32(wv.z);
            const float2 w3 = bf16x2_to_f32(wv.w);
            const uint b = i * 8u;
            dot = fma(w0.x, sx[b + 0u], fma(w0.y, sx[b + 1u], dot));
            dot = fma(w1.x, sx[b + 2u], fma(w1.y, sx[b + 3u], dot));
            dot = fma(w2.x, sx[b + 4u], fma(w2.y, sx[b + 5u], dot));
            dot = fma(w3.x, sx[b + 6u], fma(w3.y, sx[b + 7u], dot));
        }
    }

    const float s = (e < p.n_experts) ? sigmoid_f32(dot) : 0.0f;
    const float biased = (e < p.n_experts) ? (s + gate_bias[e]) : -INFINITY;

    threadgroup float tg_s[128];
    threadgroup float tg_b[128];
    tg_s[e] = s;
    tg_b[e] = biased;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lb[4];
        for (uint u = 0u; u < 4u; ++u) lb[u] = tg_b[lane + u * 32u];
        threadgroup float sel_s[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            float best = -INFINITY;
            uint best_u = 0u;
            for (uint u = 0u; u < 4u; ++u) {
                if (lb[u] > best) {
                    best = lb[u];
                    best_u = u;
                }
            }
            const float gmax = simd_max(best);
            const uint cand = (best == gmax) ? (lane + best_u * 32u) : 0xFFFFFFFFu;
            const uint winner = simd_min(cand);
            if (cand == winner) lb[best_u] = -INFINITY;
            if (lane == 0u) {
                out_ids[ulong(row) * p.top_k + k] = int(winner);
                sel_s[k] = tg_s[winner];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) sum += sel_s[k];
            const float denom = sum + 1.0e-20f;
            for (uint k = 0u; k < p.top_k; ++k) {
                out_weights[ulong(row) * p.top_k + k] = (sel_s[k] / denom) * p.route_scale;
            }
        }
    }
}

// 1b. Fast Top-8 Selection from Precomputed Router Logits [rows, 128]
// Grid: (rows, 1, 1), 128 threads.
kernel void moe_router_topk_from_logits_kernel(
    device const float* router_logits [[buffer(0)]],
    device const float* gate_bias [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    device float* out_weights [[buffer(3)]],
    constant RouterParams& p [[buffer(4)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) return;
    const uint e = tid;
    const float s = (e < p.n_experts) ? sigmoid_f32(router_logits[ulong(row) * p.n_experts + e]) : 0.0f;
    const float biased = (e < p.n_experts) ? (s + gate_bias[e]) : -INFINITY;

    threadgroup float tg_s[128];
    threadgroup float tg_b[128];
    tg_s[e] = s;
    tg_b[e] = biased;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lb[4];
        for (uint u = 0u; u < 4u; ++u) lb[u] = tg_b[lane + u * 32u];
        threadgroup float sel_s[16];
        for (uint k = 0u; k < p.top_k; ++k) {
            float best = -INFINITY;
            uint best_u = 0u;
            for (uint u = 0u; u < 4u; ++u) {
                if (lb[u] > best) {
                    best = lb[u];
                    best_u = u;
                }
            }
            const float gmax = simd_max(best);
            const uint cand = (best == gmax) ? (lane + best_u * 32u) : 0xFFFFFFFFu;
            const uint winner = simd_min(cand);
            if (cand == winner) lb[best_u] = -INFINITY;
            if (lane == 0u) {
                out_ids[ulong(row) * p.top_k + k] = int(winner);
                sel_s[k] = tg_s[winner];
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0u) {
            float sum = 0.0f;
            for (uint k = 0u; k < p.top_k; ++k) sum += sel_s[k];
            const float denom = sum + 1.0e-20f;
            for (uint k = 0u; k < p.top_k; ++k) {
                out_weights[ulong(row) * p.top_k + k] = (sel_s[k] / denom) * p.route_scale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 2. On-GPU MoE Grouping, 64-Row Tile Planning & Indirect Dispatch Args
// ---------------------------------------------------------------------------
// Grid: (1, 1, 1), 128 threads (1 thread per expert).
// When p.tile_m == 0 (decode/verify): writes 1 group/expert into grp_*, indirect_args.y = total_groups.
// When p.tile_m > 0  (NAX prefill):   splits hot experts into ceil(c/tile_m) MoeTileDesc tiles, indirect_args.y = total_tiles!
kernel void moe_plan_indirect_kernel(
    device const int* ids [[buffer(0)]],
    device int* grp_expert [[buffer(1)]],
    device int* grp_start [[buffer(2)]],
    device int* grp_end [[buffer(3)]],
    device int* ent_tok [[buffer(4)]],
    device int* ent_dst [[buffer(5)]],
    device uint* indirect_args [[buffer(6)]],
    device MoeTileDesc* tiles [[buffer(7)]],
    constant MoePlanParams& p [[buffer(8)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint n_pairs = p.rows * p.top_k;
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursors[128];
    threadgroup uint3 sg_tot[4];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_pairs; i += 128u) {
        const uint e = uint(ids[i]);
        if (e < p.n_experts) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint n_tiles = (c > 0u && p.tile_m > 0u) ? ((c + p.tile_m - 1u) / p.tile_m) : 0u;
    const uint3 own = uint3(c, c > 0u ? 1u : 0u, n_tiles);
    uint3 pref = simd_prefix_exclusive_sum(own);
    if (lane == 31u) sg_tot[sg] = pref + own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint3 base = uint3(0u, 0u, 0u);
    uint total_groups = 0u;
    uint total_tiles = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) base += sg_tot[s];
        total_groups += sg_tot[s].y;
        total_tiles += sg_tot[s].z;
    }
    const uint my_start = base.x + pref.x;
    const uint my_grp = base.y + pref.y;
    const uint my_tile = base.z + pref.z;
    atomic_store_explicit(&cursors[tid], my_start, memory_order_relaxed);

    if (c > 0u) {
        if (p.tile_m > 0u) {
            for (uint t = 0u; t < n_tiles; ++t) {
                const uint r0 = t * p.tile_m;
                const uint rc = min(p.tile_m, c - r0);
                tiles[my_tile + t] = MoeTileDesc{tid, my_start + r0, rc, 0u};
            }
        } else {
            grp_expert[my_grp] = int(tid);
            grp_start[my_grp] = int(my_start);
            grp_end[my_grp] = int(my_start + c);
        }
    }
    if (tid == 0u) {
        const uint y_dim = (p.tile_m > 0u) ? total_tiles : total_groups;
        indirect_args[0] = p.w13_grid_x;
        indirect_args[1] = y_dim;
        indirect_args[2] = 1u;
        indirect_args[3] = p.w2_grid_x;
        indirect_args[4] = y_dim;
        indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < n_pairs; i += 128u) {
        const uint e = uint(ids[i]);
        if (e < p.n_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            ent_dst[pos] = int(i);
            ent_tok[pos] = int(i / p.top_k);
        }
    }
}

// 2A-Fused (Decode/Verify rows <= 32, !use_nax_moe):
// Fuses top-8 selection (register-only across 4 SGs!) + indirect MoE group planning into ONE 1-TG dispatch!
// Eliminates 48 kernel launches & 48 GPU barriers per verify while preserving 100% bit-exact routing!
kernel void moe_router_topk_plan_fused_kernel(
    device const float* router_logits [[buffer(0)]],
    device const float* gate_bias [[buffer(1)]],
    device int* out_ids [[buffer(2)]],
    device float* out_weights [[buffer(3)]],
    device int* grp_expert [[buffer(4)]],
    device int* grp_start [[buffer(5)]],
    device int* grp_end [[buffer(6)]],
    device int* ent_tok [[buffer(7)]],
    device int* ent_dst [[buffer(8)]],
    device uint* indirect_args [[buffer(9)]],
    constant RouterParams& rp [[buffer(10)]],
    constant MoePlanParams& mp [[buffer(11)]],
    uint tid [[thread_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint counts[128];
    threadgroup atomic_uint cursors[128];
    threadgroup uint2 sg_tot[4];
    threadgroup float s_bias[128];
    threadgroup int tg_ids[32 * 8];

    atomic_store_explicit(&counts[tid], 0u, memory_order_relaxed);
    s_bias[tid] = (tid < rp.n_experts) ? gate_bias[tid] : -INFINITY;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs process rows in parallel: each lane holds 4 experts in registers (ZERO TG barriers inside top-8!)
    for (uint row = sg; row < rp.rows; row += 4u) {
        device const float* rl = router_logits + ulong(row) * rp.n_experts;
        float ls[4];
        float lb[4];
#pragma unroll
        for (uint u = 0u; u < 4u; ++u) {
            const uint e = lane + u * 32u;
            const float s = (e < rp.n_experts) ? sigmoid_f32(rl[e]) : 0.0f;
            ls[u] = s;
            lb[u] = (e < rp.n_experts) ? (s + s_bias[e]) : -INFINITY;
        }
        float sel_s[8];
        uint sel_id[8];
        for (uint k = 0u; k < rp.top_k; ++k) {
            float best = -INFINITY;
            uint best_u = 0u;
#pragma unroll
            for (uint u = 0u; u < 4u; ++u) {
                if (lb[u] > best) { best = lb[u]; best_u = u; }
            }
            const float gmax = simd_max(best);
            const uint cand = (best == gmax) ? (lane + best_u * 32u) : 0xFFFFFFFFu;
            const uint winner = simd_min(cand);
            const float win_s = simd_max((cand == winner) ? ls[best_u] : -INFINITY);
            if (cand == winner) lb[best_u] = -INFINITY;
            sel_id[k] = winner;
            sel_s[k] = win_s;
        }
        if (lane == 0u) {
            float sum = 0.0f;
            for (uint k = 0u; k < rp.top_k; ++k) sum += sel_s[k];
            const float denom = sum + 1.0e-20f;
            for (uint k = 0u; k < rp.top_k; ++k) {
                const uint idx = row * rp.top_k + k;
                const uint w = sel_id[k];
                tg_ids[idx] = int(w);
                out_ids[idx] = int(w);
                out_weights[idx] = (sel_s[k] / denom) * rp.route_scale;
                atomic_fetch_add_explicit(&counts[w], 1u, memory_order_relaxed);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Prefix sum across 128 experts (1 thread per expert)
    const uint c = atomic_load_explicit(&counts[tid], memory_order_relaxed);
    const uint2 own = uint2(c, c > 0u ? 1u : 0u);
    uint2 pref = simd_prefix_exclusive_sum(own);
    if (lane == 31u) sg_tot[sg] = pref + own;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint2 base = uint2(0u, 0u);
    uint total_groups = 0u;
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) base += sg_tot[s];
        total_groups += sg_tot[s].y;
    }
    const uint my_start = base.x + pref.x;
    const uint my_grp = base.y + pref.y;
    atomic_store_explicit(&cursors[tid], my_start, memory_order_relaxed);

    if (c > 0u) {
        grp_expert[my_grp] = int(tid);
        grp_start[my_grp] = int(my_start);
        grp_end[my_grp] = int(my_start + c);
    }
    if (tid == 0u) {
        indirect_args[0] = mp.w13_grid_x;
        indirect_args[1] = total_groups;
        indirect_args[2] = 1u;
        indirect_args[3] = mp.w2_grid_x;
        indirect_args[4] = total_groups;
        indirect_args[5] = 1u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_pairs = mp.rows * mp.top_k;
    for (uint i = tid; i < n_pairs; i += 128u) {
        const uint e = uint(tg_ids[i]);
        if (e < mp.n_experts) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            ent_dst[pos] = int(i);
            ent_tok[pos] = int(i / mp.top_k);
        }
    }
}

// Stage 2b (Prefill NAX): Vectorized uint4 gather x_bf16[ent_tok[pr]] -> x_sorted[pr]
// Grid: (ceil(n_pairs / 4), ceil((hidden/8) / 256) = 2, 1), 256 threads (16B coalesced loads/stores!).
kernel void moe_gather_x_bf16_kernel(
    device const bfloat* x [[buffer(0)]],
    device const int* ent_tok [[buffer(1)]],
    device bfloat* x_sorted [[buffer(2)]],
    constant uint2& dims [[buffer(3)]],  // {n_pairs, hidden}
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    const uint K8 = dims.y >> 3u;  // 288
    const uint col8 = tg_id.y * 256u + tid;
    if (col8 >= K8) return;
    const uint pr0 = tg_id.x * 4u;
    for (uint u = 0u; u < 4u; ++u) {
        const uint pr = pr0 + u;
        if (pr >= dims.x) break;
        const uint tok = uint(ent_tok[pr]);
        device const uint4* src = reinterpret_cast<device const uint4*>(x + ulong(tok) * dims.y);
        device uint4* dst = reinterpret_cast<device uint4*>(x_sorted + ulong(pr) * dims.y);
        dst[col8] = src[col8];
    }
}

// Helper: dot 16 NVFP4 nibbles (uint2 = 8 bytes = 1 exact scale block) against 16 BF16 inputs (2 uint4s).
inline float nvfp4_dot16(uint2 w, uint4 xa, uint4 xb) {
    const float2 x0 = bf16x2_to_f32(xa.x), x1 = bf16x2_to_f32(xa.y);
    const float2 x2 = bf16x2_to_f32(xa.z), x3 = bf16x2_to_f32(xa.w);
    const float2 x4 = bf16x2_to_f32(xb.x), x5 = bf16x2_to_f32(xb.y);
    const float2 x6 = bf16x2_to_f32(xb.z), x7 = bf16x2_to_f32(xb.w);
    float d0 = fma(kE2M1[w.x & 0xFu], x0.x,
               fma(kE2M1[(w.x >> 4u) & 0xFu], x0.y,
               fma(kE2M1[(w.x >> 8u) & 0xFu], x1.x,
                   kE2M1[(w.x >> 12u) & 0xFu] * x1.y)));
    d0 = fma(kE2M1[(w.x >> 16u) & 0xFu], x2.x,
         fma(kE2M1[(w.x >> 20u) & 0xFu], x2.y,
         fma(kE2M1[(w.x >> 24u) & 0xFu], x3.x,
         fma(kE2M1[(w.x >> 28u) & 0xFu], x3.y, d0))));
    float d1 = fma(kE2M1[w.y & 0xFu], x4.x,
               fma(kE2M1[(w.y >> 4u) & 0xFu], x4.y,
               fma(kE2M1[(w.y >> 8u) & 0xFu], x5.x,
                   kE2M1[(w.y >> 12u) & 0xFu] * x5.y)));
    d1 = fma(kE2M1[(w.y >> 16u) & 0xFu], x6.x,
         fma(kE2M1[(w.y >> 20u) & 0xFu], x6.y,
         fma(kE2M1[(w.y >> 24u) & 0xFu], x7.x,
         fma(kE2M1[(w.y >> 28u) & 0xFu], x7.y, d1))));
    return d0 + d1;
}

inline void nvfp4_decode16_h(uint2 w, half sc, thread half4& r0, thread half4& r1, thread half4& r2, thread half4& r3) {
    r0 = half4(kE2M1H[w.x & 0xFu], kE2M1H[(w.x >> 4u) & 0xFu],
               kE2M1H[(w.x >> 8u) & 0xFu], kE2M1H[(w.x >> 12u) & 0xFu]) * sc;
    r1 = half4(kE2M1H[(w.x >> 16u) & 0xFu], kE2M1H[(w.x >> 20u) & 0xFu],
               kE2M1H[(w.x >> 24u) & 0xFu], kE2M1H[w.x >> 28u]) * sc;
    r2 = half4(kE2M1H[w.y & 0xFu], kE2M1H[(w.y >> 4u) & 0xFu],
               kE2M1H[(w.y >> 8u) & 0xFu], kE2M1H[(w.y >> 12u) & 0xFu]) * sc;
    r3 = half4(kE2M1H[(w.y >> 16u) & 0xFu], kE2M1H[(w.y >> 20u) & 0xFu],
               kE2M1H[(w.y >> 24u) & 0xFu], kE2M1H[w.y >> 28u]) * sc;
}

inline float dot16_h_bf16(half4 w0, half4 w1, half4 w2, half4 w3, uint4 xa, uint4 xb) {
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

inline void nvfp4_decode16_f(uint2 w, thread float4& r0, thread float4& r1, thread float4& r2, thread float4& r3) {
    r0 = float4(kE2M1[w.x & 0xFu], kE2M1[(w.x >> 4u) & 0xFu],
                kE2M1[(w.x >> 8u) & 0xFu], kE2M1[(w.x >> 12u) & 0xFu]);
    r1 = float4(kE2M1[(w.x >> 16u) & 0xFu], kE2M1[(w.x >> 20u) & 0xFu],
                kE2M1[(w.x >> 24u) & 0xFu], kE2M1[w.x >> 28u]);
    r2 = float4(kE2M1[w.y & 0xFu], kE2M1[(w.y >> 4u) & 0xFu],
                kE2M1[(w.y >> 8u) & 0xFu], kE2M1[(w.y >> 12u) & 0xFu]);
    r3 = float4(kE2M1[(w.y >> 16u) & 0xFu], kE2M1[(w.y >> 20u) & 0xFu],
                kE2M1[(w.y >> 24u) & 0xFu], kE2M1[w.y >> 28u]);
}

inline float dot16_f_bf16(float4 w0, float4 w1, float4 w2, float4 w3, uint4 xa, uint4 xb) {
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
inline void nvfp4_w13_cnt_impl(
    device const bfloat* x,
    device const uint2* wg_ptr,
    device const uint2* wu_ptr,
    device const uchar* sg_ptr,
    device const uchar* su_ptr,
    device const int* ent_tok,
    device bfloat* h_out,
    int e_start,
    uint j,
    uint sub,
    uint n_blk,
    float oscale,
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

    for (uint blk = sub; blk < n_blk; blk += 16u) {
        const uint2 gw = wg_ptr[blk];
        const uint2 uw = wu_ptr[blk];
        const float gs = float(kUE4M3H[sg_ptr[blk] & 0x7Fu]);
        const float us = float(kUE4M3H[su_ptr[blk] & 0x7Fu]);
        uint4 xa[CNT], xb[CNT];
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            xa[b] = xp[b][blk * 2u];
            xb[b] = xp[b][blk * 2u + 1u];
        }
        float4 w0, w1, w2, w3;
        nvfp4_decode16_f(gw, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            acc_g[b] = fma(dot16_f_bf16(w0, w1, w2, w3, xa[b], xb[b]), gs, acc_g[b]);
        }
        nvfp4_decode16_f(uw, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            acc_u[b] = fma(dot16_f_bf16(w0, w1, w2, w3, xa[b], xb[b]), us, acc_u[b]);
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
                bfloat(swiglu_softcap_f32(gv * oscale, uv * oscale, p.gate_softcap, p.up_softcap));
        }
    }
}

template <int CNT>
inline void nvfp4_w2_cnt_impl(
    device const bfloat* h_in,
    device const uint2* w_ptr,
    device const uchar* s_ptr,
    device const int* ent_dst,
    device float* ex_rows_out,
    int e_start,
    uint out_row,
    uint sub,
    uint n_blk,
    float oscale,
    constant MoeExpertParams& p) {
    device const uint4* hp[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) {
        hp[b] = reinterpret_cast<device const uint4*>(h_in + ulong(e_start + b) * p.intermediate);
    }
    float acc[CNT];
#pragma unroll
    for (int b = 0; b < CNT; ++b) acc[b] = 0.0f;

    for (uint blk = sub; blk < n_blk; blk += 8u) {
        const uint2 wv = w_ptr[blk];
        const float sc = float(kUE4M3H[s_ptr[blk] & 0x7Fu]);
        float4 w0, w1, w2, w3;
        nvfp4_decode16_f(wv, w0, w1, w2, w3);
#pragma unroll
        for (int b = 0; b < CNT; ++b) {
            const uint4 ha = hp[b][blk * 2u];
            const uint4 hb = hp[b][blk * 2u + 1u];
            acc[b] = fma(dot16_f_bf16(w0, w1, w2, w3, ha, hb), sc, acc[b]);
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
            ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = sum * oscale;
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Zero-Copy NVFP4 Fused W13 (16-Lane Full-Scale-Block, 8 Rows/TG, M=1 & M=8/16 Verify!)
// ---------------------------------------------------------------------------
// Grid (via indirect_args[0..2]): (ceil(1152 / 8) = 144, n_groups, 1), 128 threads (4 SGs, 2 rows/SG).
kernel void moe_nvfp4_w13_swiglu_grouped(
    device const bfloat* x [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const int* grp_expert [[buffer(3)]],
    device const int* grp_start [[buffer(4)]],
    device const int* grp_end [[buffer(5)]],
    device const int* ent_tok [[buffer(6)]],
    device bfloat* h_out [[buffer(7)]],
    constant MoeExpertParams& p [[buffer(8)]],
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
    const float oscale = outer_scale[e];

    const ulong row_w_bytes = ulong(p.hidden >> 1u);       // 1152
    const ulong row_s_bytes = ulong(p.hidden >> 4u);       // 144
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    device const uint2* wg_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(2u * j) * row_w_bytes);
    device const uint2* wu_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(2u * j + 1u) * row_w_bytes);
    device const uchar* sg_ptr = weights_base + exp_s_off + ulong(2u * j) * row_s_bytes;
    device const uchar* su_ptr = weights_base + exp_s_off + ulong(2u * j + 1u) * row_s_bytes;

    const uint n_blk = p.hidden >> 4u;  // 144 = 9 * 16

    // Low-register M=1 / single-entry fast path (saturates M5 Max DRAM at >450 GB/s!)
    if (e_end - e_start == 1) {
        const int tok = ent_tok[e_start];
        device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(tok) * p.hidden);
        float acc_g = 0.0f, acc_u = 0.0f;
        for (uint blk = sub; blk < n_blk; blk += 16u) {
            const uint2 gw = wg_ptr[blk];
            const uint2 uw = wu_ptr[blk];
            const float gs = float(kUE4M3H[sg_ptr[blk] & 0x7Fu]);
            const float us = float(kUE4M3H[su_ptr[blk] & 0x7Fu]);
            const uint4 xa = xp[blk * 2u];
            const uint4 xb = xp[blk * 2u + 1u];
            acc_g = fma(nvfp4_dot16(gw, xa, xb), gs, acc_g);
            acc_u = fma(nvfp4_dot16(uw, xa, xb), us, acc_u);
        }
        acc_g += simd_shuffle_xor(acc_g, 8u);
        acc_g += simd_shuffle_xor(acc_g, 4u);
        acc_g += simd_shuffle_xor(acc_g, 2u);
        acc_g += simd_shuffle_xor(acc_g, 1u);
        acc_u += simd_shuffle_xor(acc_u, 8u);
        acc_u += simd_shuffle_xor(acc_u, 4u);
        acc_u += simd_shuffle_xor(acc_u, 2u);
        acc_u += simd_shuffle_xor(acc_u, 1u);
        if (sub == 0u) {
            h_out[ulong(e_start) * p.intermediate + j] =
                bfloat(swiglu_softcap_f32(acc_g * oscale, acc_u * oscale, p.gate_softcap, p.up_softcap));
        }
        return;
    }

    // Compile-time unrolled cnt == 2, 3, 4 fast paths (modal multi-token cases at M=2..16!)
    const int e_cnt = e_end - e_start;
    if (e_cnt == 2) {
        nvfp4_w13_cnt_impl<2>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, n_blk, oscale, p);
        return;
    }
    if (e_cnt == 3) {
        nvfp4_w13_cnt_impl<3>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, n_blk, oscale, p);
        return;
    }
    if (e_cnt == 4) {
        nvfp4_w13_cnt_impl<4>(x, wg_ptr, wu_ptr, sg_ptr, su_ptr, ent_tok, h_out, e_start, j, sub, n_blk, oscale, p);
        return;
    }

    // Multi-token verify path: decodes 16 NVFP4 weights ONCE into exact FP16 regs & reuses across up to 8 tokens!
    for (int p0 = e_start; p0 < e_end; p0 += 8) {
        const int cnt = min(8, e_end - p0);
        int tok[8];
#pragma unroll
        for (int b = 0; b < 8; ++b) tok[b] = (b < cnt) ? ent_tok[p0 + b] : 0;

        float acc_g[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float acc_u[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk = sub; blk < n_blk; blk += 16u) {
            const uint2 gw = wg_ptr[blk];
            const uint2 uw = wu_ptr[blk];
            const half gs = kUE4M3H[sg_ptr[blk] & 0x7Fu];
            const half us = kUE4M3H[su_ptr[blk] & 0x7Fu];
            half4 g0, g1, g2, g3, u0, u1, u2, u3;
            nvfp4_decode16_h(gw, gs, g0, g1, g2, g3);
            nvfp4_decode16_h(uw, us, u0, u1, u2, u3);
            for (int b = 0; b < cnt; ++b) {
                device const uint4* xp = reinterpret_cast<device const uint4*>(x + ulong(tok[b]) * p.hidden);
                const uint4 xa = xp[blk * 2u];
                const uint4 xb = xp[blk * 2u + 1u];
                acc_g[b] += dot16_h_bf16(g0, g1, g2, g3, xa, xb);
                acc_u[b] += dot16_h_bf16(u0, u1, u2, u3, xa, xb);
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
                    bfloat(swiglu_softcap_f32(gv * oscale, uv * oscale, p.gate_softcap, p.up_softcap));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Zero-Copy NVFP4 W2 (8-Lane Full-Scale-Block, 16 Rows/TG, M=1 & M=8/16 Verify!)
// ---------------------------------------------------------------------------
kernel void moe_nvfp4_w2_grouped(
    device const bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const int* grp_expert [[buffer(3)]],
    device const int* grp_start [[buffer(4)]],
    device const int* grp_end [[buffer(5)]],
    device const int* ent_dst [[buffer(6)]],
    device float* ex_rows_out [[buffer(7)]],
    constant MoeExpertParams& p [[buffer(8)]],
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
    const float oscale = outer_scale[e];

    const ulong row_w_bytes = ulong(p.intermediate >> 1u);   // 576
    const ulong row_s_bytes = ulong(p.intermediate >> 4u);   // 72
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(out_row) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(out_row) * row_s_bytes;

    const uint n_blk = p.intermediate >> 4u;  // 72 = 9 * 8

    if (e_end - e_start == 1) {
        device const uint4* hp = reinterpret_cast<device const uint4*>(h_in + ulong(e_start) * p.intermediate);
        float acc = 0.0f;
        for (uint blk = sub; blk < n_blk; blk += 8u) {
            const uint2 wv = w_ptr[blk];
            const float sc = float(kUE4M3H[s_ptr[blk] & 0x7Fu]);
            const uint4 ha = hp[blk * 2u];
            const uint4 hb = hp[blk * 2u + 1u];
            acc = fma(nvfp4_dot16(wv, ha, hb), sc, acc);
        }
        acc += simd_shuffle_xor(acc, 4u);
        acc += simd_shuffle_xor(acc, 2u);
        acc += simd_shuffle_xor(acc, 1u);
        if (sub == 0u) {
            const int dst_slot = ent_dst[e_start];
            ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = acc * oscale;
        }
        return;
    }

    const int e_cnt = e_end - e_start;
    if (e_cnt == 2) {
        nvfp4_w2_cnt_impl<2>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, n_blk, oscale, p);
        return;
    }
    if (e_cnt == 3) {
        nvfp4_w2_cnt_impl<3>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, n_blk, oscale, p);
        return;
    }
    if (e_cnt == 4) {
        nvfp4_w2_cnt_impl<4>(h_in, w_ptr, s_ptr, ent_dst, ex_rows_out, e_start, out_row, sub, n_blk, oscale, p);
        return;
    }

    for (int p0 = e_start; p0 < e_end; p0 += 8) {
        const int cnt = min(8, e_end - p0);
        float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

        for (uint blk = sub; blk < n_blk; blk += 8u) {
            const uint2 wv = w_ptr[blk];
            const half sc = kUE4M3H[s_ptr[blk] & 0x7Fu];
            half4 w0, w1, w2, w3;
            nvfp4_decode16_h(wv, sc, w0, w1, w2, w3);
            for (int b = 0; b < cnt; ++b) {
                device const uint4* hp = reinterpret_cast<device const uint4*>(h_in + ulong(p0 + b) * p.intermediate);
                const uint4 ha = hp[blk * 2u];
                const uint4 hb = hp[blk * 2u + 1u];
                acc[b] += dot16_h_bf16(w0, w1, w2, w3, ha, hb);
            }
        }

        for (int b = 0; b < cnt; ++b) {
            float sum = acc[b];
            sum += simd_shuffle_xor(sum, 4u);
            sum += simd_shuffle_xor(sum, 2u);
            sum += simd_shuffle_xor(sum, 1u);
            if (sub == 0u) {
                const int dst_slot = ent_dst[p0 + b];
                ex_rows_out[ulong(dst_slot) * p.hidden + out_row] = sum * oscale;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Metal 3.2 simdgroup_matrix Grouped NVFP4 Prefill (4-SG 64x32, Double-Buffered FP16 Stage!)
// ---------------------------------------------------------------------------
// Indirect Grid: (ceil(1152 / 16) = 72, total_tiles, 1), 128 threads (4 SGs).
kernel void moe_nvfp4_w13_swiglu_nax(
    device bfloat* x_sorted [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kTileM = 16u;
    constexpr uint kTileN = 32u;  // 16 gate + 16 up interleaved rows
    constexpr uint kTileK = 32u;

    const uint j0 = tg_id.x * 16u;
    const uint w_row0 = 2u * j0;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (j0 >= p.intermediate || tile.row_count == 0u) return;

    const uint e = tile.expert_id;
    const uint row_off_sg = sg * kTileM;
    const bool sg_active = (row_off_sg < tile.row_count);
    const uint row_start = tile.first_row + row_off_sg;
    const uint tile_end = tile.first_row + tile.row_count;

    const ulong row_w_bytes = ulong(p.hidden >> 1u);
    const ulong row_s_bytes = ulong(p.hidden >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    // 8 KiB aliased TG scratch:
    //   Compute: b_stage0 (2 KiB) + b_stage1 (2 KiB) + a_stage[4][16*32] (4 KiB)
    //   Epilogue: ot[4][16*32] float (8 KiB)
    threadgroup uchar tg_scratch[8192];
    threadgroup half* b_stage0 = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* b_stage1 = reinterpret_cast<threadgroup half*>(tg_scratch + 2048u);
    threadgroup half* my_a = reinterpret_cast<threadgroup half*>(tg_scratch + 4096u + sg * 1024u);

    const uint tid = sg * 32u + lane;
    const uint b_r = tid >> 2u;   // 0..31
    const uint b_c4 = tid & 3u;   // 0..3 (8 nibbles = 4 bytes = 1 uint)
    const uint w_abs_row = w_row0 + b_r;
    const bool live_col = w_abs_row < (2u * p.intermediate);
    device const uint* w_ptr = reinterpret_cast<device const uint*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<2> acc; acc.zero();

    const uint steps = p.hidden / kTileK;
    for (uint step = 0u; step < steps; ++step) {
        const uint w_word_idx = step * 4u + b_c4;
        const uint s_idx = w_word_idx >> 1u;
        const uint wv = live_col ? w_ptr[w_word_idx] : 0u;
        const half sc = live_col ? kUE4M3H[s_ptr[s_idx] & 0x7Fu] : half(0.0h);
        threadgroup half* cur_b = (step & 1u) ? b_stage1 : b_stage0;
        decode_nvfp4_8_to_f16_vec(wv, sc, cur_b + b_r * kTileK + b_c4 * 8u);
        if (sg_active) {
            m3_stage_bf16_sg<16u>(x_sorted, row_start, tile_end, step * kTileK, p.hidden, my_a, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            m3_sg_mma_mx32_k32<2>(my_a, cur_b, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;

    const float oscale = outer_scale[e];
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (kTileM * kTileN);
    m3_sg_store_tg<2>(acc, ot);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_rows = min(kTileM, tile.row_count - row_off_sg);
    for (uint item = lane; item < sg_rows * 16u; item += 32u) {
        const uint r = item >> 4u;
        const uint jj = item & 15u;
        if (j0 + jj < p.intermediate) {
            const float gv = ot[r * kTileN + 2u * jj] * oscale;
            const float uv = ot[r * kTileN + 2u * jj + 1u] * oscale;
            h_out[ulong(tile.first_row + row_off_sg + r) * p.intermediate + (j0 + jj)] =
                bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
        }
    }
}

// Indirect Grid: (ceil(2304 / 32) = 72, total_tiles, 1), 128 threads (4 SGs).
kernel void moe_nvfp4_w2_nax(
    device bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device const int* ent_dst [[buffer(4)]],
    device float* ex_rows_out [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint kTileM = 16u;
    constexpr uint kTileN = 32u;
    constexpr uint kTileK = 32u;

    const uint col0 = tg_id.x * kTileN;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (col0 >= p.hidden || tile.row_count == 0u) return;

    const uint e = tile.expert_id;
    const uint row_off_sg = sg * kTileM;
    const bool sg_active = (row_off_sg < tile.row_count);
    const uint row_start = tile.first_row + row_off_sg;
    const uint tile_end = tile.first_row + tile.row_count;

    const uint tid = sg * 32u + lane;
    threadgroup int s_dst[64];
    if (tid < 64u) {
        const uint r = min(tid, tile.row_count - 1u);
        s_dst[tid] = ent_dst[tile.first_row + r];
    }

    const ulong row_w_bytes = ulong(p.intermediate >> 1u);
    const ulong row_s_bytes = ulong(p.intermediate >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    // 8 KiB aliased TG scratch:
    //   Compute: b_stage0 (2 KiB) + b_stage1 (2 KiB) + a_stage[4][16*32] (4 KiB)
    //   Epilogue: ot[4][16*32] float (8 KiB)
    threadgroup uchar tg_scratch[8192];
    threadgroup half* b_stage0 = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* b_stage1 = reinterpret_cast<threadgroup half*>(tg_scratch + 2048u);
    threadgroup half* my_a = reinterpret_cast<threadgroup half*>(tg_scratch + 4096u + sg * 1024u);

    const uint b_r = tid >> 2u;
    const uint b_c4 = tid & 3u;
    const uint w_abs_row = col0 + b_r;
    const bool live_col = w_abs_row < p.hidden;
    device const uint* w_ptr = reinterpret_cast<device const uint*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<2> acc; acc.zero();

    const uint steps = p.intermediate / kTileK;
    for (uint step = 0u; step < steps; ++step) {
        const uint w_word_idx = step * 4u + b_c4;
        const uint s_idx = w_word_idx >> 1u;
        const uint wv = live_col ? w_ptr[w_word_idx] : 0u;
        const half sc = live_col ? kUE4M3H[s_ptr[s_idx] & 0x7Fu] : half(0.0h);
        threadgroup half* cur_b = (step & 1u) ? b_stage1 : b_stage0;
        decode_nvfp4_8_to_f16_vec(wv, sc, cur_b + b_r * kTileK + b_c4 * 8u);
        if (sg_active) {
            m3_stage_bf16_sg<16u>(h_in, row_start, tile_end, step * kTileK, p.intermediate, my_a, lane);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            m3_sg_mma_mx32_k32<2>(my_a, cur_b, acc);
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;
    const float oscale = outer_scale[e];
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (kTileM * kTileN);
    m3_sg_store_tg<2>(acc, ot);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_rows = min(kTileM, tile.row_count - row_off_sg);
    const uint c = col0 + lane;
    if (c < p.hidden) {
        for (uint r = 0u; r < sg_rows; ++r) {
            ex_rows_out[ulong(s_dst[row_off_sg + r]) * p.hidden + c] = ot[r * kTileN + lane] * oscale;
        }
    }
}

// ---------------------------------------------------------------------------
// 6. High-Utilization 2x2-SG Metal 3.2 simdgroup_matrix NVFP4 Prefill (tile_m=32, 64 & 128!)
// ---------------------------------------------------------------------------
inline void decode_nvfp4_16_to_f16_vec(uint2 wv, half sc, threadgroup half* dst) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(kE2M1H[wv.x & 0xFu], kE2M1H[(wv.x >> 4u) & 0xFu],
                  kE2M1H[(wv.x >> 8u) & 0xFu], kE2M1H[(wv.x >> 12u) & 0xFu]) * sc;
    d4[1] = half4(kE2M1H[(wv.x >> 16u) & 0xFu], kE2M1H[(wv.x >> 20u) & 0xFu],
                  kE2M1H[(wv.x >> 24u) & 0xFu], kE2M1H[wv.x >> 28u]) * sc;
    d4[2] = half4(kE2M1H[wv.y & 0xFu], kE2M1H[(wv.y >> 4u) & 0xFu],
                  kE2M1H[(wv.y >> 8u) & 0xFu], kE2M1H[(wv.y >> 12u) & 0xFu]) * sc;
    d4[3] = half4(kE2M1H[(wv.y >> 16u) & 0xFu], kE2M1H[(wv.y >> 20u) & 0xFu],
                  kE2M1H[(wv.y >> 24u) & 0xFu], kE2M1H[wv.y >> 28u]) * sc;
}

template <int kTileM>
inline void moe_nvfp4_w13_m3_2x2_impl(
    device bfloat* x_sorted,
    device const uchar* weights_base,
    device const float* outer_scale,
    device const MoeTileDesc* tiles,
    device bfloat* h_out,
    constant MoeExpertParams& p,
    threadgroup uchar* tg_scratch,
    uint2 tg_id,
    uint lane,
    uint sg) {
    constexpr int kMTiles = kTileM / 8;
    constexpr uint kTileN = 32u;
    constexpr uint kTileK = 32u;
    constexpr uint kRowsTG = uint(2 * kTileM);

    const uint j0_tg = tg_id.x * 32u;
    const uint w_row0 = 2u * j0_tg;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (j0_tg >= p.intermediate || tile.row_count == 0u) return;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint e = tile.expert_id;
    const uint row_off_sg = sg_m * uint(kTileM);
    const uint col_j0_sg = j0_tg + sg_n * 16u;
    const bool sg_active = (row_off_sg < tile.row_count) && (col_j0_sg < p.intermediate);
    const uint tile_end = tile.first_row + tile.row_count;

    const ulong row_w_bytes = ulong(p.hidden >> 1u);
    const ulong row_s_bytes = ulong(p.hidden >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    // Double-buffered B [2][2 sg_n][32 N x 32 K] = 8 KiB; double-buffered A [2][kRowsTG x 32 K] = 4 or 8 KiB.
    threadgroup half* b_base = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* a_base = b_base + 4u * kTileN * kTileK;

    const uint tid = sg * 32u + lane;
    const uint b_r = tid >> 1u;       // 0..63 weight row
    const uint b_h = tid & 1u;        // 0..1 (16-nibble block half inside kTileK=32)
    const uint b_sg_n = b_r >> 5u;    // 0..1
    const uint b_r_in = b_r & 31u;    // 0..31
    const uint w_abs_row = w_row0 + b_r;
    const bool live_col = w_abs_row < (2u * p.intermediate);
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<kMTiles> acc;
    acc.zero();

    const uint steps = p.hidden / kTileK;
    uint2 next_wv = live_col ? w_ptr[b_h] : uint2(0u);
    half next_sc = live_col ? kUE4M3H[s_ptr[b_h] & 0x7Fu] : half(0.0h);
    for (uint step = 0u; step < steps; ++step) {
        const uint buf = step & 1u;
        threadgroup half* b_dst = b_base + (buf * 2u + b_sg_n) * (kTileN * kTileK)
                                  + b_r_in * kTileK + b_h * 16u;
        decode_nvfp4_16_to_f16_vec(next_wv, next_sc, b_dst);
        if (step + 1u < steps) {
            const uint nblk = (step + 1u) * 2u + b_h;
            next_wv = live_col ? w_ptr[nblk] : uint2(0u);
            next_sc = live_col ? kUE4M3H[s_ptr[nblk] & 0x7Fu] : half(0.0h);
        }
        threadgroup half* a_cur = a_base + buf * (kRowsTG * kTileK);
        m3_stage_bf16_tg128<kRowsTG>(x_sorted, tile.first_row, tile_end, step * kTileK, p.hidden, a_cur, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            threadgroup const half* my_a = a_cur + sg_m * uint(kTileM) * kTileK;
            threadgroup const half* my_b = b_base + (buf * 2u + sg_n) * (kTileN * kTileK);
            m3_sg_mma_mx32_k32<kMTiles>(my_a, my_b, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;
    const float oscale = outer_scale[e];
    // All 4 SGs fit in parallel inside tg_scratch (8 KiB for m32, 16 KiB for m64)!
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (uint(kTileM) * kTileN);
    m3_sg_store_tg<kMTiles>(acc, ot);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_rows = min(uint(kTileM), tile.row_count - row_off_sg);
    for (uint item = lane; item < sg_rows * 16u; item += 32u) {
        const uint r = item >> 4u;
        const uint jj = item & 15u;
        if (col_j0_sg + jj < p.intermediate) {
            const float gv = ot[r * kTileN + 2u * jj] * oscale;
            const float uv = ot[r * kTileN + 2u * jj + 1u] * oscale;
            h_out[ulong(tile.first_row + row_off_sg + r) * p.intermediate + (col_j0_sg + jj)] =
                bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
        }
    }
}

template <int kTileM>
inline void moe_nvfp4_w2_m3_2x2_impl(
    device bfloat* h_in,
    device const uchar* weights_base,
    device const float* outer_scale,
    device const MoeTileDesc* tiles,
    device const int* ent_dst,
    device float* ex_rows_out,
    constant MoeExpertParams& p,
    threadgroup uchar* tg_scratch,
    threadgroup int* s_dst,
    uint2 tg_id,
    uint lane,
    uint sg) {
    constexpr int kMTiles = kTileM / 8;
    constexpr uint kTileN = 32u;
    constexpr uint kTileK = 32u;
    constexpr uint kRowsTG = uint(2 * kTileM);

    const uint col0_tg = tg_id.x * 64u;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (col0_tg >= p.hidden || tile.row_count == 0u) return;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint e = tile.expert_id;
    const uint row_off_sg = sg_m * uint(kTileM);
    const uint col0_sg = col0_tg + sg_n * kTileN;
    const bool sg_active = (row_off_sg < tile.row_count) && (col0_sg < p.hidden);
    const uint tile_end = tile.first_row + tile.row_count;

    const uint tid = sg * 32u + lane;
    if (tid < kRowsTG) {
        const uint r = min(tid, tile.row_count - 1u);
        s_dst[tid] = ent_dst[tile.first_row + r];
    }

    const ulong row_w_bytes = ulong(p.intermediate >> 1u);
    const ulong row_s_bytes = ulong(p.intermediate >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    threadgroup half* b_base = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* a_base = b_base + 4u * kTileN * kTileK;

    const uint b_r = tid >> 1u;
    const uint b_h = tid & 1u;
    const uint b_sg_n = b_r >> 5u;
    const uint b_r_in = b_r & 31u;
    const uint w_abs_row = col0_tg + b_r;
    const bool live_col = w_abs_row < p.hidden;
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<kMTiles> acc;
    acc.zero();

    const uint steps = p.intermediate / kTileK;
    uint2 next_wv = live_col ? w_ptr[b_h] : uint2(0u);
    half next_sc = live_col ? kUE4M3H[s_ptr[b_h] & 0x7Fu] : half(0.0h);
    for (uint step = 0u; step < steps; ++step) {
        const uint buf = step & 1u;
        threadgroup half* b_dst = b_base + (buf * 2u + b_sg_n) * (kTileN * kTileK)
                                  + b_r_in * kTileK + b_h * 16u;
        decode_nvfp4_16_to_f16_vec(next_wv, next_sc, b_dst);
        if (step + 1u < steps) {
            const uint nblk = (step + 1u) * 2u + b_h;
            next_wv = live_col ? w_ptr[nblk] : uint2(0u);
            next_sc = live_col ? kUE4M3H[s_ptr[nblk] & 0x7Fu] : half(0.0h);
        }
        threadgroup half* a_cur = a_base + buf * (kRowsTG * kTileK);
        m3_stage_bf16_tg128<kRowsTG>(h_in, tile.first_row, tile_end, step * kTileK, p.intermediate, a_cur, tid);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg_active) {
            threadgroup const half* my_a = a_cur + sg_m * uint(kTileM) * kTileK;
            threadgroup const half* my_b = b_base + (buf * 2u + sg_n) * (kTileN * kTileK);
            m3_sg_mma_mx32_k32<kMTiles>(my_a, my_b, acc);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (!sg_active) return;
    const float oscale = outer_scale[e];
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (uint(kTileM) * kTileN);
    m3_sg_store_tg<kMTiles>(acc, ot);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_rows = min(uint(kTileM), tile.row_count - row_off_sg);
    const uint c = col0_sg + lane;
    if (c < p.hidden) {
        for (uint r = 0u; r < sg_rows; ++r) {
            ex_rows_out[ulong(s_dst[row_off_sg + r]) * p.hidden + c] = ot[r * kTileN + lane] * oscale;
        }
    }
}

// Indirect Grid: (ceil(1152 / 32) = 36, total_tiles, 1), 128 threads, tile_m = 32!
kernel void moe_nvfp4_w13_swiglu_nax_m32(
    device bfloat* x_sorted [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[12288];  // 8 KiB B + 4 KiB A; aliased to 8 KiB FP32 epilogue
    moe_nvfp4_w13_m3_2x2_impl<16>(x_sorted, weights_base, outer_scale, tiles, h_out, p, tg_scratch, tg_id, lane, sg);
}

// Indirect Grid: (ceil(2304 / 64) = 36, total_tiles, 1), 128 threads, tile_m = 32!
kernel void moe_nvfp4_w2_nax_m32(
    device bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device const int* ent_dst [[buffer(4)]],
    device float* ex_rows_out [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[12288];  // 8 KiB B + 4 KiB A; aliased to 8 KiB FP32 epilogue
    threadgroup int s_dst[32];
    moe_nvfp4_w2_m3_2x2_impl<16>(h_in, weights_base, outer_scale, tiles, ent_dst, ex_rows_out, p, tg_scratch, s_dst, tg_id, lane, sg);
}

// Indirect Grid: (ceil(1152 / 32) = 36, total_tiles, 1), 128 threads, tile_m = 64!
kernel void moe_nvfp4_w13_swiglu_nax_m64(
    device bfloat* x_sorted [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];  // 8 KiB B + 8 KiB A; aliased to 16 KiB FP32 epilogue
    moe_nvfp4_w13_m3_2x2_impl<32>(x_sorted, weights_base, outer_scale, tiles, h_out, p, tg_scratch, tg_id, lane, sg);
}

// Indirect Grid: (ceil(2304 / 64) = 36, total_tiles, 1), 128 threads, tile_m = 64!
kernel void moe_nvfp4_w2_nax_m64(
    device bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device const int* ent_dst [[buffer(4)]],
    device float* ex_rows_out [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    threadgroup uchar tg_scratch[16384];  // 8 KiB B + 8 KiB A; aliased to 16 KiB FP32 epilogue
    threadgroup int s_dst[64];
    moe_nvfp4_w2_m3_2x2_impl<32>(h_in, weights_base, outer_scale, tiles, ent_dst, ex_rows_out, p, tg_scratch, s_dst, tg_id, lane, sg);
}

// Indirect Grid: (ceil(1152 / 32) = 36, total_tiles, 1), 128 threads, tile_m = 128!
kernel void moe_nvfp4_w13_swiglu_nax_m128(
    device bfloat* x_sorted [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device bfloat* h_out [[buffer(4)]],
    constant MoeExpertParams& p [[buffer(5)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kMTiles = 4;
    constexpr uint kTileN = 32u;
    constexpr uint kTileK = 32u;

    const uint j0_tg = tg_id.x * 32u;
    const uint w_row0 = 2u * j0_tg;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (j0_tg >= p.intermediate || tile.row_count == 0u) return;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint e = tile.expert_id;
    const uint col_j0_sg = j0_tg + sg_n * 16u;
    const bool col_ok = (col_j0_sg < p.intermediate);
    const uint row_off0 = sg_m * 32u;
    const uint row_off1 = 64u + sg_m * 32u;
    const bool act0 = (row_off0 < tile.row_count) && col_ok;
    const bool act1 = (row_off1 < tile.row_count) && col_ok;
    const uint tile_end = tile.first_row + tile.row_count;

    const ulong row_w_bytes = ulong(p.hidden >> 1u);
    const ulong row_s_bytes = ulong(p.hidden >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(2u * p.intermediate) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(2u * p.intermediate) * row_s_bytes;

    // 16 KiB TG scratch: single-buffered B (4 KiB) + single-buffered A (8 KiB); aliased to 16 KiB FP32 epilogue!
    threadgroup uchar tg_scratch[16384];
    threadgroup half* b_base = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* a_lo = b_base + 2u * kTileN * kTileK;
    threadgroup half* a_hi = a_lo + 64u * kTileK;

    const uint tid = sg * 32u + lane;
    const uint b_r = tid >> 1u;
    const uint b_h = tid & 1u;
    const uint b_sg_n = b_r >> 5u;
    const uint b_r_in = b_r & 31u;
    const uint w_abs_row = w_row0 + b_r;
    const bool live_col = w_abs_row < (2u * p.intermediate);
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<kMTiles> acc0;
    M3Acc<kMTiles> acc1;
    acc0.zero();
    acc1.zero();

    const uint steps = p.hidden / kTileK;
    uint2 next_wv = live_col ? w_ptr[b_h] : uint2(0u);
    half next_sc = live_col ? kUE4M3H[s_ptr[b_h] & 0x7Fu] : half(0.0h);
    const bool has_hi = (tile.row_count > 64u);
    for (uint step = 0u; step < steps; ++step) {
        threadgroup half* b_dst = b_base + b_sg_n * (kTileN * kTileK) + b_r_in * kTileK + b_h * 16u;
        decode_nvfp4_16_to_f16_vec(next_wv, next_sc, b_dst);
        if (step + 1u < steps) {
            const uint nblk = (step + 1u) * 2u + b_h;
            next_wv = live_col ? w_ptr[nblk] : uint2(0u);
            next_sc = live_col ? kUE4M3H[s_ptr[nblk] & 0x7Fu] : half(0.0h);
        }
        m3_stage_bf16_tg128<64u>(x_sorted, tile.first_row, tile_end, step * kTileK, p.hidden, a_lo, tid);
        if (has_hi) {
            m3_stage_bf16_tg128<64u>(x_sorted, tile.first_row + 64u, tile_end, step * kTileK, p.hidden, a_hi, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* my_b = b_base + sg_n * (kTileN * kTileK);
        if (act0) {
            m3_sg_mma_mx32_k32<kMTiles>(a_lo + sg_m * uint(kTileM) * kTileK, my_b, acc0);
        }
        if (act1) {
            m3_sg_mma_mx32_k32<kMTiles>(a_hi + sg_m * uint(kTileM) * kTileK, my_b, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float oscale = outer_scale[e];
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (uint(kTileM) * kTileN);
    if (act0) {
        m3_sg_store_tg<kMTiles>(acc0, ot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_rows = min(uint(kTileM), tile.row_count - row_off0);
        for (uint item = lane; item < sg_rows * 16u; item += 32u) {
            const uint r = item >> 4u;
            const uint jj = item & 15u;
            if (col_j0_sg + jj < p.intermediate) {
                const float gv = ot[r * kTileN + 2u * jj] * oscale;
                const float uv = ot[r * kTileN + 2u * jj + 1u] * oscale;
                h_out[ulong(tile.first_row + row_off0 + r) * p.intermediate + (col_j0_sg + jj)] =
                    bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act1) {
        m3_sg_store_tg<kMTiles>(acc1, ot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_rows = min(uint(kTileM), tile.row_count - row_off1);
        for (uint item = lane; item < sg_rows * 16u; item += 32u) {
            const uint r = item >> 4u;
            const uint jj = item & 15u;
            if (col_j0_sg + jj < p.intermediate) {
                const float gv = ot[r * kTileN + 2u * jj] * oscale;
                const float uv = ot[r * kTileN + 2u * jj + 1u] * oscale;
                h_out[ulong(tile.first_row + row_off1 + r) * p.intermediate + (col_j0_sg + jj)] =
                    bfloat(swiglu_softcap_f32(gv, uv, p.gate_softcap, p.up_softcap));
            }
        }
    }
}

// Indirect Grid: (ceil(2304 / 64) = 36, total_tiles, 1), 128 threads, tile_m = 128!
kernel void moe_nvfp4_w2_nax_m128(
    device bfloat* h_in [[buffer(0)]],
    device const uchar* weights_base [[buffer(1)]],
    device const float* outer_scale [[buffer(2)]],
    device const MoeTileDesc* tiles [[buffer(3)]],
    device const int* ent_dst [[buffer(4)]],
    device float* ex_rows_out [[buffer(5)]],
    constant MoeExpertParams& p [[buffer(6)]],
    uint2 tg_id [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int kTileM = 32;
    constexpr int kMTiles = 4;
    constexpr uint kTileN = 32u;
    constexpr uint kTileK = 32u;

    const uint col0_tg = tg_id.x * 64u;
    const MoeTileDesc tile = tiles[tg_id.y];
    if (col0_tg >= p.hidden || tile.row_count == 0u) return;

    const uint sg_m = sg >> 1u;
    const uint sg_n = sg & 1u;
    const uint e = tile.expert_id;
    const uint col0_sg = col0_tg + sg_n * kTileN;
    const bool col_ok = (col0_sg < p.hidden);
    const uint row_off0 = sg_m * 32u;
    const uint row_off1 = 64u + sg_m * 32u;
    const bool act0 = (row_off0 < tile.row_count) && col_ok;
    const bool act1 = (row_off1 < tile.row_count) && col_ok;
    const uint tile_end = tile.first_row + tile.row_count;

    threadgroup uchar tg_scratch[16384];
    threadgroup int s_dst[128];
    const uint tid = sg * 32u + lane;
    s_dst[tid] = ent_dst[tile.first_row + min(tid, tile.row_count - 1u)];

    const ulong row_w_bytes = ulong(p.intermediate >> 1u);
    const ulong row_s_bytes = ulong(p.intermediate >> 4u);
    const ulong exp_w_off = p.weight_off + ulong(e) * ulong(p.hidden) * row_w_bytes;
    const ulong exp_s_off = p.scale_off + ulong(e) * ulong(p.hidden) * row_s_bytes;

    threadgroup half* b_base = reinterpret_cast<threadgroup half*>(tg_scratch);
    threadgroup half* a_lo = b_base + 2u * kTileN * kTileK;
    threadgroup half* a_hi = a_lo + 64u * kTileK;

    const uint b_r = tid >> 1u;
    const uint b_h = tid & 1u;
    const uint b_sg_n = b_r >> 5u;
    const uint b_r_in = b_r & 31u;
    const uint w_abs_row = col0_tg + b_r;
    const bool live_col = w_abs_row < p.hidden;
    device const uint2* w_ptr = reinterpret_cast<device const uint2*>(
        weights_base + exp_w_off + ulong(live_col ? w_abs_row : 0u) * row_w_bytes);
    device const uchar* s_ptr = weights_base + exp_s_off + ulong(live_col ? w_abs_row : 0u) * row_s_bytes;

    M3Acc<kMTiles> acc0;
    M3Acc<kMTiles> acc1;
    acc0.zero();
    acc1.zero();

    const uint steps = p.intermediate / kTileK;
    uint2 next_wv = live_col ? w_ptr[b_h] : uint2(0u);
    half next_sc = live_col ? kUE4M3H[s_ptr[b_h] & 0x7Fu] : half(0.0h);
    const bool has_hi = (tile.row_count > 64u);
    for (uint step = 0u; step < steps; ++step) {
        threadgroup half* b_dst = b_base + b_sg_n * (kTileN * kTileK) + b_r_in * kTileK + b_h * 16u;
        decode_nvfp4_16_to_f16_vec(next_wv, next_sc, b_dst);
        if (step + 1u < steps) {
            const uint nblk = (step + 1u) * 2u + b_h;
            next_wv = live_col ? w_ptr[nblk] : uint2(0u);
            next_sc = live_col ? kUE4M3H[s_ptr[nblk] & 0x7Fu] : half(0.0h);
        }
        m3_stage_bf16_tg128<64u>(h_in, tile.first_row, tile_end, step * kTileK, p.intermediate, a_lo, tid);
        if (has_hi) {
            m3_stage_bf16_tg128<64u>(h_in, tile.first_row + 64u, tile_end, step * kTileK, p.intermediate, a_hi, tid);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        threadgroup const half* my_b = b_base + sg_n * (kTileN * kTileK);
        if (act0) {
            m3_sg_mma_mx32_k32<kMTiles>(a_lo + sg_m * uint(kTileM) * kTileK, my_b, acc0);
        }
        if (act1) {
            m3_sg_mma_mx32_k32<kMTiles>(a_hi + sg_m * uint(kTileM) * kTileK, my_b, acc1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float oscale = outer_scale[e];
    threadgroup float* ot = reinterpret_cast<threadgroup float*>(tg_scratch) + sg * (uint(kTileM) * kTileN);
    const uint c = col0_sg + lane;
    if (act0) {
        m3_sg_store_tg<kMTiles>(acc0, ot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_rows = min(uint(kTileM), tile.row_count - row_off0);
        if (c < p.hidden) {
            for (uint r = 0u; r < sg_rows; ++r) {
                ex_rows_out[ulong(s_dst[row_off0 + r]) * p.hidden + c] = ot[r * kTileN + lane] * oscale;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (act1) {
        m3_sg_store_tg<kMTiles>(acc1, ot);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint sg_rows = min(uint(kTileM), tile.row_count - row_off1);
        if (c < p.hidden) {
            for (uint r = 0u; r < sg_rows; ++r) {
                ex_rows_out[ulong(s_dst[row_off1 + r]) * p.hidden + c] = ot[r * kTileN + lane] * oscale;
            }
        }
    }
}
