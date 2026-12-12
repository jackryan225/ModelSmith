#import "inkling2/config.hpp"
#import "inkling2/tokenizer.hpp"
#import "metal_runtime.hpp"

#include "abi/kernel_abi.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

namespace {

// Scalar CPU reference helpers matching Inkling-2-Mini specification bit-for-bit.
constexpr float kCpuE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

float cpu_e4m3_unsigned(uint8_t b) {
    uint32_t v = b & 0x7Fu;
    if (v == 0u || v == 0x7Fu) return 0.0f;
    uint32_t e = v >> 3u, m = v & 7u;
    if (e == 0u) return static_cast<float>(m) / 512.0f;
    uint32_t u = ((e + 120u) << 23u) | (m << 20u);
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float cpu_e4m3_signed(uint8_t b) {
    float mag = cpu_e4m3_unsigned(b);
    return (b & 0x80u) ? -mag : mag;
}

float cpu_ue8m0(uint8_t b) {
    if (b == 255u) return 0.0f;
    if (b == 0u) return std::ldexp(1.0f, -127);
    return std::ldexp(1.0f, static_cast<int>(b) - 127);
}

uint16_t f32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16u) & 1u;
    u += 0x7FFFu + lsb;
    return static_cast<uint16_t>(u >> 16u);
}

float bf16_to_f32(uint16_t b) {
    uint32_t u = static_cast<uint32_t>(b) << 16u;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

float cpu_sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }

float cpu_swiglu_softcap(float g, float u, float cg, float cu) {
    return (cg * std::tanh(g / cg)) * cpu_sigmoid(g) * (cu * std::tanh(u / cu));
}

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    float m = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) m = std::max(m, std::fabs(a[i] - b[i]));
    return m;
}

float rel_rms_diff(const std::vector<float>& ref, const std::vector<float>& got) {
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < ref.size(); ++i) {
        double d = static_cast<double>(got[i]) - static_cast<double>(ref[i]);
        num += d * d;
        den += static_cast<double>(ref[i]) * static_cast<double>(ref[i]);
    }
    return static_cast<float>(std::sqrt(num / std::max(den, 1e-12)));
}

int g_failures = 0;
void check(const char* name, bool ok, const char* detail) {
    if (ok) {
        std::printf("  [PASS] %-40s %s\n", name, detail);
    } else {
        std::printf("  [FAIL] %-40s %s\n", name, detail);
        ++g_failures;
    }
}

// ---------------------------------------------------------------------------
// Test 1: Grouped NVFP4 W13+SwiGLU+W2 (Both Decode/Verify & Metal 4 NAX Prefill)
// ---------------------------------------------------------------------------
void test_nvfp4_grouped_moe(inkling2::MetalRuntime& rt, uint32_t rows, int nax_mode) {
    const bool test_nax = (nax_mode > 0);
    std::string err;
    std::mt19937 rng(42 + rows + nax_mode * 1000);
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_byte(0, 255);
    std::uniform_int_distribution<int> dist_scale(40, 105);  // valid non-NaN positive E4M3

    const uint32_t E = test_nax ? 2u : 4u;  // Test multi-tile (>64 rows/expert) when test_nax=true!
    const uint32_t H = inkling2::kHiddenSize;       // 2304
    const uint32_t FF = inkling2::kIntermediateSize; // 1152
    const uint32_t K_top = 2u;

    std::vector<uint16_t> x_bf16((rows + 16u) * H, 0u);
    std::vector<float> x_f32(rows * H);
    for (uint32_t i = 0; i < rows * H; ++i) {
        x_bf16[i] = f32_to_bf16(dist_x(rng));
        x_f32[i] = bf16_to_f32(x_bf16[i]);
    }

    const size_t w13_bytes = E * (2 * FF) * (H / 2);
    const size_t s13_bytes = E * (2 * FF) * (H / 16);
    const size_t w2_bytes = E * H * (FF / 2);
    const size_t s2_bytes = E * H * (FF / 16);

    const uint64_t off_w13 = 0u;
    const uint64_t off_s13 = (off_w13 + w13_bytes + 63u) & ~63ull;
    const uint64_t off_w2 = (off_s13 + s13_bytes + 63u) & ~63ull;
    const uint64_t off_s2 = (off_w2 + w2_bytes + 63u) & ~63ull;
    const uint64_t total_w = off_s2 + s2_bytes + 64u;

    id<MTLBuffer> wbuf = rt.alloc_shared(total_w, "test_nvfp4_w", err);
    uint8_t* wptr = static_cast<uint8_t*>(wbuf.contents);
    for (size_t i = 0; i < w13_bytes; ++i) wptr[off_w13 + i] = static_cast<uint8_t>(dist_byte(rng));
    for (size_t i = 0; i < s13_bytes; ++i) wptr[off_s13 + i] = static_cast<uint8_t>(dist_scale(rng));
    for (size_t i = 0; i < w2_bytes; ++i) wptr[off_w2 + i] = static_cast<uint8_t>(dist_byte(rng));
    for (size_t i = 0; i < s2_bytes; ++i) wptr[off_s2 + i] = static_cast<uint8_t>(dist_scale(rng));

    std::vector<float> os13(128, 0.0f), os2(128, 0.0f);
    for (uint32_t e = 0; e < E; ++e) {
        os13[e] = 0.0002f * static_cast<float>(e + 1u);
        os2[e] = 0.0003f * static_cast<float>(e + 1u);
    }

    // Assign deterministic expert IDs
    const uint32_t n_pairs = rows * K_top;
    std::vector<int32_t> ids(n_pairs);
    for (uint32_t r = 0; r < rows; ++r) {
        ids[r * K_top + 0] = static_cast<int32_t>(r % E);
        ids[r * K_top + 1] = static_cast<int32_t>((r + 1u) % E);
    }

    // Scalar CPU reference
    std::vector<float> ref_out(n_pairs * H, 0.0f);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t tok = p / K_top;
        const uint32_t e = static_cast<uint32_t>(ids[p]);
        std::vector<float> h(FF);
        for (uint32_t j = 0; j < FF; ++j) {
            float g = 0.0f, u = 0.0f;
            const size_t gw_off = off_w13 + (static_cast<size_t>(e) * 2 * FF + 2 * j) * (H / 2);
            const size_t uw_off = off_w13 + (static_cast<size_t>(e) * 2 * FF + 2 * j + 1) * (H / 2);
            const size_t gs_off = off_s13 + (static_cast<size_t>(e) * 2 * FF + 2 * j) * (H / 16);
            const size_t us_off = off_s13 + (static_cast<size_t>(e) * 2 * FF + 2 * j + 1) * (H / 16);
            for (uint32_t blk = 0; blk < H / 16; ++blk) {
                const float gs = cpu_e4m3_unsigned(wptr[gs_off + blk]);
                const float us = cpu_e4m3_unsigned(wptr[us_off + blk]);
                for (uint32_t b = 0; b < 8; ++b) {
                    const uint8_t gb = wptr[gw_off + blk * 8 + b];
                    const uint8_t ub = wptr[uw_off + blk * 8 + b];
                    const float x0 = x_f32[tok * H + blk * 16 + 2 * b];
                    const float x1 = x_f32[tok * H + blk * 16 + 2 * b + 1];
                    g += (kCpuE2M1[gb & 0xFu] * gs) * x0 + (kCpuE2M1[gb >> 4u] * gs) * x1;
                    u += (kCpuE2M1[ub & 0xFu] * us) * x0 + (kCpuE2M1[ub >> 4u] * us) * x1;
                }
            }
            g *= os13[e];
            u *= os13[e];
            h[j] = bf16_to_f32(f32_to_bf16(cpu_swiglu_softcap(g, u, 4.0f, 25.0f)));
        }
        for (uint32_t o = 0; o < H; ++o) {
            float acc = 0.0f;
            const size_t w2o = off_w2 + (static_cast<size_t>(e) * H + o) * (FF / 2);
            const size_t s2o = off_s2 + (static_cast<size_t>(e) * H + o) * (FF / 16);
            for (uint32_t blk = 0; blk < FF / 16; ++blk) {
                const float sc = cpu_e4m3_unsigned(wptr[s2o + blk]);
                for (uint32_t b = 0; b < 8; ++b) {
                    const uint8_t vb = wptr[w2o + blk * 8 + b];
                    acc += (kCpuE2M1[vb & 0xFu] * sc) * h[blk * 16 + 2 * b] +
                           (kCpuE2M1[vb >> 4u] * sc) * h[blk * 16 + 2 * b + 1];
                }
            }
            ref_out[p * H + o] = acc * os2[e];
        }
    }

    // Run Metal kernels: moe_plan_indirect + w13 + w2
    id<MTLBuffer> x_buf = rt.alloc_shared(x_bf16.size() * 2u, "x", err);
    id<MTLBuffer> os13_buf = rt.alloc_shared(128 * 4u, "os13", err);
    id<MTLBuffer> os2_buf = rt.alloc_shared(128 * 4u, "os2", err);
    id<MTLBuffer> ids_buf = rt.alloc_shared(n_pairs * 4u, "ids", err);
    id<MTLBuffer> grp_e = rt.alloc_shared(128 * 4u, "ge", err);
    id<MTLBuffer> grp_s = rt.alloc_shared(128 * 4u, "gs", err);
    id<MTLBuffer> grp_en = rt.alloc_shared(128 * 4u, "gen", err);
    id<MTLBuffer> ent_tok = rt.alloc_shared(n_pairs * 4u, "etok", err);
    id<MTLBuffer> ent_dst = rt.alloc_shared(n_pairs * 4u, "edst", err);
    id<MTLBuffer> ind_buf = rt.alloc_shared(64u, "ind", err);
    id<MTLBuffer> tiles_buf = rt.alloc_shared((128u + n_pairs) * sizeof(MoeTileDesc), "tiles", err);
    id<MTLBuffer> x_sorted = rt.alloc_shared((n_pairs + 64u) * H * 2u, "x_sorted", err);
    id<MTLBuffer> h_buf = rt.alloc_shared((n_pairs + 64u) * FF * 2u, "h", err);
    id<MTLBuffer> out_buf = rt.alloc_shared(n_pairs * H * 4u, "out", err);

    std::memcpy(x_buf.contents, x_bf16.data(), x_bf16.size() * 2u);
    std::memcpy(os13_buf.contents, os13.data(), 128 * 4u);
    std::memcpy(os2_buf.contents, os2.data(), 128 * 4u);
    std::memcpy(ids_buf.contents, ids.data(), n_pairs * 4u);
    rt.commit_residency(err);

    const char* w13_name = "moe_nvfp4_w13_swiglu_grouped";
    const char* w2_name = "moe_nvfp4_w2_grouped";
    uint32_t tile_m = 0u;
    uint32_t n_tiles_w13 = (FF + 7u) / 8u;
    uint32_t n_tiles_w2 = (H + 15u) / 16u;
    const char* mode_tag = "Grouped";
    if (nax_mode == 1) {
        w13_name = "moe_nvfp4_w13_swiglu_nax";
        w2_name = "moe_nvfp4_w2_nax";
        tile_m = 64u;
        n_tiles_w13 = (FF + 15u) / 16u;
        n_tiles_w2 = (H + 31u) / 32u;
        mode_tag = "NAX-1x4-M64";
    } else if (nax_mode == 2) {
        w13_name = "moe_nvfp4_w13_swiglu_nax_m32";
        w2_name = "moe_nvfp4_w2_nax_m32";
        tile_m = 32u;
        n_tiles_w13 = (FF + 31u) / 32u;
        n_tiles_w2 = (H + 63u) / 64u;
        mode_tag = "NAX-2x2-M32";
    } else if (nax_mode == 3) {
        w13_name = "moe_nvfp4_w13_swiglu_nax_m64";
        w2_name = "moe_nvfp4_w2_nax_m64";
        tile_m = 64u;
        n_tiles_w13 = (FF + 31u) / 32u;
        n_tiles_w2 = (H + 63u) / 64u;
        mode_tag = "NAX-2x2-M64";
    }

    id<MTLComputePipelineState> p_plan = rt.pipeline("moe_plan_indirect_kernel", err);
    id<MTLComputePipelineState> p_gather = rt.pipeline("moe_gather_x_bf16_kernel", err);
    id<MTLComputePipelineState> p_w13 = rt.pipeline(w13_name, err);
    id<MTLComputePipelineState> p_w2 = rt.pipeline(w2_name, err);

    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    MoePlanParams mp{rows, K_top, 128u, n_tiles_w13, n_tiles_w2, tile_m};
    [enc setComputePipelineState:p_plan];
    [enc setBuffer:ids_buf offset:0 atIndex:0];
    [enc setBuffer:grp_e offset:0 atIndex:1];
    [enc setBuffer:grp_s offset:0 atIndex:2];
    [enc setBuffer:grp_en offset:0 atIndex:3];
    [enc setBuffer:ent_tok offset:0 atIndex:4];
    [enc setBuffer:ent_dst offset:0 atIndex:5];
    [enc setBuffer:ind_buf offset:0 atIndex:6];
    [enc setBuffer:tiles_buf offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (test_nax) {
        uint32_t gdims[2] = {n_pairs, H};
        [enc setComputePipelineState:p_gather];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:ent_tok offset:0 atIndex:1];
        [enc setBuffer:x_sorted offset:0 atIndex:2];
        [enc setBytes:gdims length:sizeof(gdims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_pairs + 3u) / 4u, ((H >> 3u) + 255u) / 256u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MoeExpertParams ep13{rows, H, FF, K_top, 4.0f, 25.0f, off_w13, off_s13};
        [enc setComputePipelineState:p_w13];
        [enc setBuffer:x_sorted offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:os13_buf offset:0 atIndex:2];
        [enc setBuffer:tiles_buf offset:0 atIndex:3];
        [enc setBuffer:h_buf offset:0 atIndex:4];
        [enc setBytes:&ep13 length:sizeof(ep13) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeExpertParams ep2{rows, H, FF, K_top, 4.0f, 25.0f, off_w2, off_s2};
        [enc setComputePipelineState:p_w2];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:os2_buf offset:0 atIndex:2];
        [enc setBuffer:tiles_buf offset:0 atIndex:3];
        [enc setBuffer:ent_dst offset:0 atIndex:4];
        [enc setBuffer:out_buf offset:0 atIndex:5];
        [enc setBytes:&ep2 length:sizeof(ep2) atIndex:6];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:3 * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        MoeExpertParams ep13{rows, H, FF, K_top, 4.0f, 25.0f, off_w13, off_s13};
        [enc setComputePipelineState:p_w13];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:os13_buf offset:0 atIndex:2];
        [enc setBuffer:grp_e offset:0 atIndex:3];
        [enc setBuffer:grp_s offset:0 atIndex:4];
        [enc setBuffer:grp_en offset:0 atIndex:5];
        [enc setBuffer:ent_tok offset:0 atIndex:6];
        [enc setBuffer:h_buf offset:0 atIndex:7];
        [enc setBytes:&ep13 length:sizeof(ep13) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeExpertParams ep2{rows, H, FF, K_top, 4.0f, 25.0f, off_w2, off_s2};
        [enc setComputePipelineState:p_w2];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:os2_buf offset:0 atIndex:2];
        [enc setBuffer:grp_e offset:0 atIndex:3];
        [enc setBuffer:grp_s offset:0 atIndex:4];
        [enc setBuffer:grp_en offset:0 atIndex:5];
        [enc setBuffer:ent_dst offset:0 atIndex:6];
        [enc setBuffer:out_buf offset:0 atIndex:7];
        [enc setBytes:&ep2 length:sizeof(ep2) atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:3 * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<float> got(n_pairs * H);
    std::memcpy(got.data(), out_buf.contents, n_pairs * H * 4u);
    const float rrms = rel_rms_diff(ref_out, got);
    const float mad = max_abs_diff(ref_out, got);
    char label[64], detail[96];
    std::snprintf(label, sizeof(label), "NVFP4 MoE %s (M=%u)", mode_tag, rows);
    std::snprintf(detail, sizeof(detail), "rel_rms=%.6f max_abs=%.6f", rrms, mad);
    // NAX rounds dequantized weights to BF16 before matmul2d (~0.005 rel_rms); register path is exact FP32 (~1e-5)!
    check(label, rrms < (test_nax ? 0.01f : 1e-4f), detail);
}

// ---------------------------------------------------------------------------
// Test 2: Grouped MXFP8 W13+SwiGLU+W2 (Both Decode/Verify & NAX Prefill)
// ---------------------------------------------------------------------------
void test_mxfp8_grouped_moe(inkling2::MetalRuntime& rt, uint32_t rows, bool test_nax) {
    std::string err;
    std::mt19937 rng(777 + rows + (test_nax ? 2000 : 0));
    std::uniform_real_distribution<float> dist_x(-1.0f, 1.0f);
    std::uniform_int_distribution<int> dist_e4m3(0, 255);
    std::uniform_int_distribution<int> dist_ue8m0(114, 120);  // ~2^-13 .. 2^-7

    const uint32_t E = 2u;
    const uint32_t H = inkling2::kHiddenSize;
    const uint32_t FF = inkling2::kIntermediateSize;
    const uint32_t K_top = 2u;

    std::vector<uint16_t> x_bf16((rows + 16u) * H, 0u);
    std::vector<float> x_f32(rows * H);
    for (uint32_t i = 0; i < rows * H; ++i) {
        x_bf16[i] = f32_to_bf16(dist_x(rng));
        x_f32[i] = bf16_to_f32(x_bf16[i]);
    }

    const size_t w13_bytes = E * (2 * FF) * H;
    const size_t s13_bytes = E * (2 * FF) * (H / 32);
    const size_t w2_bytes = E * H * FF;
    const size_t s2_bytes = E * H * (FF / 32);
    const uint64_t off_w13 = 0u;
    const uint64_t off_s13 = (off_w13 + w13_bytes + 63u) & ~63ull;
    const uint64_t off_w2 = (off_s13 + s13_bytes + 63u) & ~63ull;
    const uint64_t off_s2 = (off_w2 + w2_bytes + 63u) & ~63ull;

    id<MTLBuffer> wbuf = rt.alloc_shared(off_s2 + s2_bytes + 64u, "test_mxfp8_w", err);
    uint8_t* wptr = static_cast<uint8_t*>(wbuf.contents);
    auto rand_fp8 = [&]() -> uint8_t {
        uint8_t v = static_cast<uint8_t>(dist_e4m3(rng));
        if ((v & 0x7Fu) == 0x7Fu) v &= 0xFEu;
        return v;
    };
    for (size_t i = 0; i < w13_bytes; ++i) wptr[off_w13 + i] = rand_fp8();
    for (size_t i = 0; i < s13_bytes; ++i) wptr[off_s13 + i] = static_cast<uint8_t>(dist_ue8m0(rng));
    for (size_t i = 0; i < w2_bytes; ++i) wptr[off_w2 + i] = rand_fp8();
    for (size_t i = 0; i < s2_bytes; ++i) wptr[off_s2 + i] = static_cast<uint8_t>(dist_ue8m0(rng));

    const uint32_t n_pairs = rows * K_top;
    std::vector<int32_t> ids(n_pairs);
    for (uint32_t r = 0; r < rows; ++r) {
        ids[r * K_top + 0] = 0;
        ids[r * K_top + 1] = 1;
    }

    std::vector<float> ref_out(n_pairs * H, 0.0f);
    for (uint32_t p = 0; p < n_pairs; ++p) {
        const uint32_t tok = p / K_top;
        const uint32_t e = static_cast<uint32_t>(ids[p]);
        std::vector<float> h(FF);
        for (uint32_t j = 0; j < FF; ++j) {
            float g = 0.0f, u = 0.0f;
            const size_t gwo = off_w13 + (static_cast<size_t>(e) * 2 * FF + 2 * j) * H;
            const size_t uwo = off_w13 + (static_cast<size_t>(e) * 2 * FF + 2 * j + 1) * H;
            const size_t gso = off_s13 + (static_cast<size_t>(e) * 2 * FF + 2 * j) * (H / 32);
            const size_t uso = off_s13 + (static_cast<size_t>(e) * 2 * FF + 2 * j + 1) * (H / 32);
            for (uint32_t blk = 0; blk < H / 32; ++blk) {
                const float gs = cpu_ue8m0(wptr[gso + blk]);
                const float us = cpu_ue8m0(wptr[uso + blk]);
                for (uint32_t k = 0; k < 32; ++k) {
                    const float xv = x_f32[tok * H + blk * 32 + k];
                    g += cpu_e4m3_signed(wptr[gwo + blk * 32 + k]) * gs * xv;
                    u += cpu_e4m3_signed(wptr[uwo + blk * 32 + k]) * us * xv;
                }
            }
            h[j] = bf16_to_f32(f32_to_bf16(cpu_swiglu_softcap(g, u, 4.0f, 25.0f)));
        }
        for (uint32_t o = 0; o < H; ++o) {
            float acc = 0.0f;
            const size_t w2o = off_w2 + (static_cast<size_t>(e) * H + o) * FF;
            const size_t s2o = off_s2 + (static_cast<size_t>(e) * H + o) * (FF / 32);
            for (uint32_t blk = 0; blk < FF / 32; ++blk) {
                const float sc = cpu_ue8m0(wptr[s2o + blk]);
                for (uint32_t k = 0; k < 32; ++k) {
                    acc += cpu_e4m3_signed(wptr[w2o + blk * 32 + k]) * sc * h[blk * 32 + k];
                }
            }
            ref_out[p * H + o] = acc;
        }
    }

    id<MTLBuffer> x_buf = rt.alloc_shared(x_bf16.size() * 2u, "x", err);
    id<MTLBuffer> ids_buf = rt.alloc_shared(n_pairs * 4u, "ids", err);
    id<MTLBuffer> grp_e = rt.alloc_shared(128 * 4u, "ge", err);
    id<MTLBuffer> grp_s = rt.alloc_shared(128 * 4u, "gs", err);
    id<MTLBuffer> grp_en = rt.alloc_shared(128 * 4u, "gen", err);
    id<MTLBuffer> ent_tok = rt.alloc_shared(n_pairs * 4u, "etok", err);
    id<MTLBuffer> ent_dst = rt.alloc_shared(n_pairs * 4u, "edst", err);
    id<MTLBuffer> ind_buf = rt.alloc_shared(64u, "ind", err);
    id<MTLBuffer> tiles_buf = rt.alloc_shared((128u + n_pairs) * sizeof(MoeTileDesc), "tiles", err);
    id<MTLBuffer> x_sorted = rt.alloc_shared((n_pairs + 32u) * H * 2u, "x_sorted", err);
    id<MTLBuffer> h_buf = rt.alloc_shared((n_pairs + 32u) * FF * 2u, "h", err);
    id<MTLBuffer> out_buf = rt.alloc_shared(n_pairs * H * 4u, "out", err);

    std::memcpy(x_buf.contents, x_bf16.data(), x_bf16.size() * 2u);
    std::memcpy(ids_buf.contents, ids.data(), n_pairs * 4u);
    rt.commit_residency(err);

    id<MTLComputePipelineState> p_plan = rt.pipeline("moe_plan_indirect_kernel", err);
    id<MTLComputePipelineState> p_gather = rt.pipeline("moe_gather_x_bf16_kernel", err);
    id<MTLComputePipelineState> p_w13 = rt.pipeline(test_nax ? "moe_mxfp8_w13_swiglu_nax" : "moe_mxfp8_w13_swiglu_grouped", err);
    id<MTLComputePipelineState> p_w2 = rt.pipeline(test_nax ? "moe_mxfp8_w2_nax" : "moe_mxfp8_w2_grouped", err);

    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    MoePlanParams mp{rows, K_top, 128u, test_nax ? ((FF + 15u) / 16u) : ((FF + 7u) / 8u),
                     test_nax ? ((H + 31u) / 32u) : ((H + 15u) / 16u), test_nax ? 64u : 0u};
    [enc setComputePipelineState:p_plan];
    [enc setBuffer:ids_buf offset:0 atIndex:0];
    [enc setBuffer:grp_e offset:0 atIndex:1];
    [enc setBuffer:grp_s offset:0 atIndex:2];
    [enc setBuffer:grp_en offset:0 atIndex:3];
    [enc setBuffer:ent_tok offset:0 atIndex:4];
    [enc setBuffer:ent_dst offset:0 atIndex:5];
    [enc setBuffer:ind_buf offset:0 atIndex:6];
    [enc setBuffer:tiles_buf offset:0 atIndex:7];
    [enc setBytes:&mp length:sizeof(mp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (test_nax) {
        uint32_t gdims[2] = {n_pairs, H};
        [enc setComputePipelineState:p_gather];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:ent_tok offset:0 atIndex:1];
        [enc setBuffer:x_sorted offset:0 atIndex:2];
        [enc setBytes:gdims length:sizeof(gdims) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake((n_pairs + 3u) / 4u, ((H >> 3u) + 255u) / 256u, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        MoeExpertParams ep13{rows, H, FF, K_top, 4.0f, 25.0f, off_w13, off_s13};
        [enc setComputePipelineState:p_w13];
        [enc setBuffer:x_sorted offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:tiles_buf offset:0 atIndex:2];
        [enc setBuffer:h_buf offset:0 atIndex:3];
        [enc setBytes:&ep13 length:sizeof(ep13) atIndex:4];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeExpertParams ep2{rows, H, FF, K_top, 4.0f, 25.0f, off_w2, off_s2};
        [enc setComputePipelineState:p_w2];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:tiles_buf offset:0 atIndex:2];
        [enc setBuffer:ent_dst offset:0 atIndex:3];
        [enc setBuffer:out_buf offset:0 atIndex:4];
        [enc setBytes:&ep2 length:sizeof(ep2) atIndex:5];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:3 * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    } else {
        MoeExpertParams ep13{rows, H, FF, K_top, 4.0f, 25.0f, off_w13, off_s13};
        [enc setComputePipelineState:p_w13];
        [enc setBuffer:x_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:grp_e offset:0 atIndex:2];
        [enc setBuffer:grp_s offset:0 atIndex:3];
        [enc setBuffer:grp_en offset:0 atIndex:4];
        [enc setBuffer:ent_tok offset:0 atIndex:5];
        [enc setBuffer:h_buf offset:0 atIndex:6];
        [enc setBytes:&ep13 length:sizeof(ep13) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:0 threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        MoeExpertParams ep2{rows, H, FF, K_top, 4.0f, 25.0f, off_w2, off_s2};
        [enc setComputePipelineState:p_w2];
        [enc setBuffer:h_buf offset:0 atIndex:0];
        [enc setBuffer:wbuf offset:0 atIndex:1];
        [enc setBuffer:grp_e offset:0 atIndex:2];
        [enc setBuffer:grp_s offset:0 atIndex:3];
        [enc setBuffer:grp_en offset:0 atIndex:4];
        [enc setBuffer:ent_dst offset:0 atIndex:5];
        [enc setBuffer:out_buf offset:0 atIndex:6];
        [enc setBytes:&ep2 length:sizeof(ep2) atIndex:7];
        [enc dispatchThreadgroupsWithIndirectBuffer:ind_buf indirectBufferOffset:3 * sizeof(uint32_t)
                              threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    }

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<float> got(n_pairs * H);
    std::memcpy(got.data(), out_buf.contents, n_pairs * H * 4u);
    const float rrms = rel_rms_diff(ref_out, got);
    const float mad = max_abs_diff(ref_out, got);
    char label[64], detail[96];
    std::snprintf(label, sizeof(label), "MXFP8 MoE %s (M=%u)", test_nax ? "NAX" : "Grouped", rows);
    std::snprintf(detail, sizeof(detail), "rel_rms=%.6f max_abs=%.6f", rrms, mad);
    check(label, rrms < (test_nax ? 0.01f : 1e-4f), detail);
}

// ---------------------------------------------------------------------------
// Test 3: SConv4 (Local static + Full dynamic) + Attention (rel_bias, sink, gate, tree_mask)
// ---------------------------------------------------------------------------
void test_sconv_and_rel_attention(inkling2::MetalRuntime& rt, bool full_layer) {
    std::string err;
    std::mt19937 rng(full_layer ? 9001 : 8001);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    const uint32_t rows = 6u;
    const uint32_t cap = 64u;
    const uint32_t ldq = 6552u, ldk = 1056u, ldv = 1056u;

    std::vector<float> yq(rows * ldq), yk(rows * ldk), yv(rows * ldv);
    for (float& v : yq) v = dist(rng);
    for (float& v : yk) v = dist(rng);
    for (float& v : yv) v = dist(rng);

    std::vector<float> k_conv(1024 * 4), v_conv(1024 * 4);
    for (float& v : k_conv) v = dist(rng);
    for (float& v : v_conv) v = dist(rng);

    std::vector<float> q_scale(24 * 128), r_scale(24 * 16), rel_table(16 * 1024);
    for (float& v : q_scale) v = dist(rng) + 0.8f;
    for (float& v : r_scale) v = dist(rng) + 0.5f;
    for (float& v : rel_table) v = dist(rng);

    std::vector<int32_t> pos(rows), par(rows);
    for (uint32_t r = 0; r < rows; ++r) {
        pos[r] = static_cast<int32_t>(r);
        par[r] = static_cast<int32_t>(r) - 1;
    }

    // Scalar CPU reference for sconv4 + clip/norm + rel_bias + sink + gate attention
    const float inv_k = full_layer ? (1.0f / 3.0f) : (1.0f / std::sqrt(5.0f));
    std::vector<float> cpu_k(rows * 1024, 0.0f), cpu_v(rows * 1024, 0.0f);
    std::vector<float> cpu_q(rows * 24 * 128, 0.0f), cpu_r(rows * 24 * 16, 0.0f), cpu_sink(rows * 24, 0.0f);

    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t g = 0; g < 8; ++g) {
            float kss = 0.0f, vss = 0.0f;
            float kv[128], vv[128];
            for (uint32_t d = 0; d < 128; ++d) {
                const uint32_t c = g * 128 + d;
                float ka = 0.0f, va = 0.0f;
                for (uint32_t lag = 0; lag < 4; ++lag) {
                    const float kx = (r >= lag) ? yk[(r - lag) * ldk + c] : 0.0f;
                    const float vx = (r >= lag) ? yv[(r - lag) * ldv + c] : 0.0f;
                    float kt = k_conv[c * 4 + lag] + (full_layer ? yk[r * ldk + 1024 + g * 4 + lag] : 0.0f);
                    float vt = v_conv[c * 4 + lag] + (full_layer ? yv[r * ldv + 1024 + g * 4 + lag] : 0.0f);
                    ka += kt * kx;
                    va += vt * vx;
                }
                kv[d] = (ka + yk[r * ldk + c]) * inv_k;
                vv[d] = (va + yv[r * ldv + c]) * inv_k;
                kss += kv[d] * kv[d];
                vss += vv[d] * vv[d];
            }
            const float kf = std::min(inkling2::kQkL2Clip / (std::sqrt(kss) + 1e-6f), 1.0f);
            const float vf = 1.0f / std::sqrt(vss / 128.0f + inkling2::kRmsNormEps);
            for (uint32_t d = 0; d < 128; ++d) {
                cpu_k[r * 1024 + g * 128 + d] = kv[d] * kf;
                cpu_v[r * 1024 + g * 128 + d] = vv[d] * vf;
            }
        }
        const float tau = full_layer ? (1.0f + 0.1f * std::log(std::max(float(pos[r] + 1) / 8192.0f, 1.0f))) : 1.0f;
        for (uint32_t h = 0; h < 24; ++h) {
            float qss = 0.0f;
            float qv[128];
            for (uint32_t d = 0; d < 128; ++d) {
                qv[d] = yq[r * ldq + h * 128 + d] * q_scale[h * 128 + d];
                qss += qv[d] * qv[d];
            }
            const float qf = std::min(inkling2::kQkL2Clip / (std::sqrt(qss) + 1e-6f), 1.0f) * tau;
            for (uint32_t d = 0; d < 128; ++d) cpu_q[(r * 24 + h) * 128 + d] = qv[d] * qf;

            float rss = 0.0f;
            float rv[16];
            for (uint32_t i = 0; i < 16; ++i) {
                rv[i] = yq[r * ldq + 3072 + h * 16 + i] * r_scale[h * 16 + i];
                rss += rv[i] * rv[i];
            }
            const float rf = std::min(inkling2::kRelL2Clip / (std::sqrt(rss) + 1e-6f), 1.0f) * tau;
            for (uint32_t i = 0; i < 16; ++i) cpu_r[(r * 24 + h) * 16 + i] = rv[i] * rf;
            cpu_sink[r * 24 + h] = yq[r * ldq + 6528 + h];
        }
    }

    std::vector<float> ref_out(rows * 3072, 0.0f);
    const float sc = 1.0f / std::sqrt(128.0f);
    for (uint32_t r = 0; r < rows; ++r) {
        for (uint32_t h = 0; h < 24; ++h) {
            const uint32_t g = h / 3;
            std::vector<float> scores(r + 1);
            float m = cpu_sink[r * 24 + h];
            for (uint32_t k = 0; k <= r; ++k) {
                float dot = 0.0f;
                for (uint32_t d = 0; d < 128; ++d)
                    dot += cpu_q[(r * 24 + h) * 128 + d] * cpu_k[k * 1024 + g * 128 + d];
                float rb = 0.0f;
                const uint32_t dist_k = r - k;
                for (uint32_t i = 0; i < 16; ++i)
                    rb += cpu_r[(r * 24 + h) * 16 + i] * rel_table[i * 1024 + dist_k];
                scores[k] = dot * sc + rb;
                m = std::max(m, scores[k]);
            }
            float denom = std::exp(cpu_sink[r * 24 + h] - m);
            for (uint32_t k = 0; k <= r; ++k) denom += std::exp(scores[k] - m);
            for (uint32_t d = 0; d < 128; ++d) {
                float acc = 0.0f;
                for (uint32_t k = 0; k <= r; ++k)
                    acc += std::exp(scores[k] - m) * cpu_v[k * 1024 + g * 128 + d];
                float o = (acc / denom) * cpu_sigmoid(yq[r * ldq + 3456 + h * 128 + d]);
                ref_out[r * 3072 + h * 128 + d] = o;
            }
        }
    }

    // Run Metal attn_prepare + attn_split_decode + attn_combine_gate
    auto mk = [&](const auto& vec, const char* lbl) {
        id<MTLBuffer> b = rt.alloc_shared(vec.size() * sizeof(vec[0]), lbl, err);
        std::memcpy(b.contents, vec.data(), vec.size() * sizeof(vec[0]));
        return b;
    };
    id<MTLBuffer> b_yq = mk(yq, "yq"), b_yk = mk(yk, "yk"), b_yv = mk(yv, "yv");
    id<MTLBuffer> b_pos = mk(pos, "pos"), b_par = mk(par, "par");
    id<MTLBuffer> b_kc = mk(k_conv, "kc"), b_vc = mk(v_conv, "vc");
    id<MTLBuffer> b_qs = mk(q_scale, "qs"), b_rs = mk(r_scale, "rs"), b_rt = mk(rel_table, "rt");
    id<MTLBuffer> b_kr = rt.alloc_shared(64 * 1024 * 4u, "kr", err);
    id<MTLBuffer> b_vr = rt.alloc_shared(64 * 1024 * 4u, "vr", err);
    std::memset(b_kr.contents, 0, 64 * 1024 * 4u);
    std::memset(b_vr.contents, 0, 64 * 1024 * 4u);
    id<MTLBuffer> b_kcache = rt.alloc_shared(cap * 1024 * 2u, "kcache", err);
    id<MTLBuffer> b_vcache = rt.alloc_shared(cap * 1024 * 2u, "vcache", err);
    id<MTLBuffer> b_tk = rt.alloc_shared(32 * 1024 * 2u, "tk", err);
    id<MTLBuffer> b_tv = rt.alloc_shared(32 * 1024 * 2u, "tv", err);
    id<MTLBuffer> b_tkr = rt.alloc_shared(32 * 1024 * 4u, "tkr", err);
    id<MTLBuffer> b_tvr = rt.alloc_shared(32 * 1024 * 4u, "tvr", err);
    id<MTLBuffer> b_q = rt.alloc_shared(rows * 24 * 128 * 4u, "q", err);
    id<MTLBuffer> b_r = rt.alloc_shared(rows * 24 * 16 * 4u, "r", err);
    id<MTLBuffer> b_sink = rt.alloc_shared(rows * 24 * 4u, "sink", err);
    id<MTLBuffer> b_mask = rt.alloc_shared(64 * 8u, "mask", err);
    id<MTLBuffer> b_pml = rt.alloc_shared(rows * 24 * 4 * 2 * 4u, "pml", err);
    id<MTLBuffer> b_pacc = rt.alloc_shared(rows * 24 * 4 * 128 * 4u, "pacc", err);
    id<MTLBuffer> b_out = rt.alloc_shared(rows * 3072 * 2u, "out", err);
    rt.commit_residency(err);

    id<MTLComputePipelineState> p_prep = rt.pipeline("attn_prepare_kernel", err);
    id<MTLComputePipelineState> p_dec = rt.pipeline("attn_split_decode_kernel", err);
    id<MTLComputePipelineState> p_comb = rt.pipeline("attn_combine_gate_kernel", err);

    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

    AttnPrepareParams ap{rows, full_layer ? 1u : 0u, 0u, 0u, cap, ldq, ldk, ldv,
                         inkling2::kQkL2Clip, inkling2::kRelL2Clip, inkling2::kRmsNormEps,
                         inkling2::kLogScaleFloor, inkling2::kLogScaleAlpha, 0u};
    [enc setComputePipelineState:p_prep];
    [enc setBuffer:b_yq offset:0 atIndex:0];
    [enc setBuffer:b_yk offset:0 atIndex:1];
    [enc setBuffer:b_yv offset:0 atIndex:2];
    [enc setBuffer:b_pos offset:0 atIndex:3];
    [enc setBuffer:b_par offset:0 atIndex:4];
    [enc setBuffer:b_kc offset:0 atIndex:5];
    [enc setBuffer:b_vc offset:0 atIndex:6];
    [enc setBuffer:b_qs offset:0 atIndex:7];
    [enc setBuffer:b_rs offset:0 atIndex:8];
    [enc setBuffer:b_kr offset:0 atIndex:9];
    [enc setBuffer:b_vr offset:0 atIndex:10];
    [enc setBuffer:b_kcache offset:0 atIndex:11];
    [enc setBuffer:b_vcache offset:0 atIndex:12];
    [enc setBuffer:b_tk offset:0 atIndex:13];
    [enc setBuffer:b_tv offset:0 atIndex:14];
    [enc setBuffer:b_tkr offset:0 atIndex:15];
    [enc setBuffer:b_tvr offset:0 atIndex:16];
    [enc setBuffer:b_q offset:0 atIndex:17];
    [enc setBuffer:b_r offset:0 atIndex:18];
    [enc setBuffer:b_sink offset:0 atIndex:19];
    [enc setBytes:&ap length:sizeof(ap) atIndex:20];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 8, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    AttnDecodeParams adp{rows, full_layer ? 0u : 1024u, cap, 2u, 0u, 0u, ldq, 3456u, sc, rows, 0u, 0u};
    [enc setComputePipelineState:p_dec];
    [enc setBuffer:b_q offset:0 atIndex:0];
    [enc setBuffer:b_r offset:0 atIndex:1];
    [enc setBuffer:b_rt offset:0 atIndex:2];
    [enc setBuffer:b_pos offset:0 atIndex:3];
    [enc setBuffer:b_mask offset:0 atIndex:4];
    [enc setBuffer:b_kcache offset:0 atIndex:5];
    [enc setBuffer:b_vcache offset:0 atIndex:6];
    [enc setBuffer:b_tk offset:0 atIndex:7];
    [enc setBuffer:b_tv offset:0 atIndex:8];
    [enc setBuffer:b_pml offset:0 atIndex:9];
    [enc setBuffer:b_pacc offset:0 atIndex:10];
    [enc setBytes:&adp length:sizeof(adp) atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 8, 2) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:p_comb];
    [enc setBuffer:b_pml offset:0 atIndex:0];
    [enc setBuffer:b_pacc offset:0 atIndex:1];
    [enc setBuffer:b_sink offset:0 atIndex:2];
    [enc setBuffer:b_yq offset:0 atIndex:3];
    [enc setBuffer:b_out offset:0 atIndex:4];
    [enc setBytes:&adp length:sizeof(adp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<float> got(rows * 3072);
    const uint16_t* ob = static_cast<const uint16_t*>(b_out.contents);
    for (size_t i = 0; i < got.size(); ++i) got[i] = bf16_to_f32(ob[i]);

    const float rrms = rel_rms_diff(ref_out, got);
    const float mad = max_abs_diff(ref_out, got);
    char label[64], detail[96];
    std::snprintf(label, sizeof(label), "SConv4+RelBias+Sink+Gate (%s)", full_layer ? "Full" : "Local");
    std::snprintf(detail, sizeof(detail), "rel_rms=%.6f max_abs=%.6f", rrms, mad);
    // Output is BF16 + FP16 KV cache (~0.003 rel_rms expected)
    check(label, rrms < 0.006f, detail);
}

// ---------------------------------------------------------------------------
// Test 4: Router Top-8 Sigmoid + Bias + Route Scale (8.0) vs Scalar CPU Ref
// ---------------------------------------------------------------------------
void test_router_topk(inkling2::MetalRuntime& rt) {
    std::string err;
    std::mt19937 rng(31415);
    std::uniform_real_distribution<float> dist(-0.2f, 0.2f);
    const uint32_t rows = 8u, H = inkling2::kHiddenSize, E = 128u, K = 8u;

    std::vector<float> x(rows * H), bias(E);
    std::vector<uint16_t> w_bf16(E * H);
    for (float& v : x) v = dist(rng);
    for (float& v : bias) v = dist(rng);
    for (uint16_t& b : w_bf16) b = f32_to_bf16(dist(rng));

    std::vector<int32_t> ref_ids(rows * K);
    std::vector<float> ref_w(rows * K);
    for (uint32_t r = 0; r < rows; ++r) {
        std::vector<float> sc(E), biased(E);
        for (uint32_t e = 0; e < E; ++e) {
            float dot = 0.0f;
            for (uint32_t c = 0; c < H; ++c) dot += bf16_to_f32(w_bf16[e * H + c]) * x[r * H + c];
            sc[e] = cpu_sigmoid(dot);
            biased[e] = sc[e] + bias[e];
        }
        std::vector<int32_t> ord(E);
        for (uint32_t e = 0; e < E; ++e) ord[e] = static_cast<int32_t>(e);
        std::sort(ord.begin(), ord.end(), [&](int32_t a, int32_t b) {
            if (biased[static_cast<size_t>(a)] != biased[static_cast<size_t>(b)])
                return biased[static_cast<size_t>(a)] > biased[static_cast<size_t>(b)];
            return a < b;
        });
        float sum = 0.0f;
        for (uint32_t k = 0; k < K; ++k) {
            ref_ids[r * K + k] = ord[k];
            sum += sc[static_cast<size_t>(ord[k])];
        }
        for (uint32_t k = 0; k < K; ++k) {
            ref_w[r * K + k] = (sc[static_cast<size_t>(ord[k])] / (sum + 1e-20f)) * 8.0f;
        }
    }

    id<MTLBuffer> bx = rt.alloc_shared(x.size() * 4u, "rx", err);
    id<MTLBuffer> bw = rt.alloc_shared(w_bf16.size() * 2u, "rw", err);
    id<MTLBuffer> bb = rt.alloc_shared(bias.size() * 4u, "rb", err);
    id<MTLBuffer> bids = rt.alloc_shared(rows * K * 4u, "rids", err);
    id<MTLBuffer> brw = rt.alloc_shared(rows * K * 4u, "rrw", err);
    std::memcpy(bx.contents, x.data(), x.size() * 4u);
    std::memcpy(bw.contents, w_bf16.data(), w_bf16.size() * 2u);
    std::memcpy(bb.contents, bias.data(), bias.size() * 4u);
    rt.commit_residency(err);

    id<MTLComputePipelineState> pso = rt.pipeline("moe_router_topk_kernel", err);
    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    RouterParams rp{rows, H, E, K, 8.0f, 0u, 0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:bb offset:0 atIndex:2];
    [enc setBuffer:bids offset:0 atIndex:3];
    [enc setBuffer:brw offset:0 atIndex:4];
    [enc setBytes:&rp length:sizeof(rp) atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<int32_t> got_ids(rows * K);
    std::vector<float> got_w(rows * K);
    std::memcpy(got_ids.data(), bids.contents, rows * K * 4u);
    std::memcpy(got_w.data(), brw.contents, rows * K * 4u);

    int mismatches = 0;
    for (size_t i = 0; i < ref_ids.size(); ++i) {
        if (ref_ids[i] != got_ids[i]) ++mismatches;
    }
    const float mad = max_abs_diff(ref_w, got_w);
    char detail[96];
    std::snprintf(detail, sizeof(detail), "id_mismatches=%d/%zu weight_max_abs=%.7f", mismatches, ref_ids.size(), mad);
    check("Router Top-8 Sigmoid+Bias (M=8)", mismatches == 0 && mad < 1e-5f, detail);

    // Also test high-occupancy FP32 moe_router_gemv_f32_kernel + moe_router_topk_from_logits_kernel!
    {
        id<MTLBuffer> blog = rt.alloc_shared(rows * E * 4u, "rlog", err);
        rt.commit_residency(err);
        id<MTLComputePipelineState> p_gemv = rt.pipeline("moe_router_gemv_f32_kernel", err);
        id<MTLComputePipelineState> p_top = rt.pipeline("moe_router_topk_from_logits_kernel", err);
        id<MTLCommandBuffer> cb2 = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        [enc2 setComputePipelineState:p_gemv];
        [enc2 setBuffer:bx offset:0 atIndex:0];
        [enc2 setBuffer:bw offset:0 atIndex:1];
        [enc2 setBuffer:blog offset:0 atIndex:2];
        [enc2 setBytes:&rp length:sizeof(rp) atIndex:3];
        [enc2 dispatchThreadgroups:MTLSizeMake((E + 3u) / 4u, (rows + 7u) / 8u, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc2 setComputePipelineState:p_top];
        [enc2 setBuffer:blog offset:0 atIndex:0];
        [enc2 setBuffer:bb offset:0 atIndex:1];
        [enc2 setBuffer:bids offset:0 atIndex:2];
        [enc2 setBuffer:brw offset:0 atIndex:3];
        [enc2 setBytes:&rp length:sizeof(rp) atIndex:4];
        [enc2 dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        std::memcpy(got_ids.data(), bids.contents, rows * K * 4u);
        std::memcpy(got_w.data(), brw.contents, rows * K * 4u);
        int m2 = 0;
        for (size_t i = 0; i < ref_ids.size(); ++i) {
            if (ref_ids[i] != got_ids[i]) ++m2;
        }
        const float mad2 = max_abs_diff(ref_w, got_w);
        std::snprintf(detail, sizeof(detail), "id_mismatches=%d/%zu weight_max_abs=%.7f", m2, ref_ids.size(), mad2);
        check("Router FP32 High-Occ GEMV+Top8 (M=8)", m2 == 0 && mad2 < 1e-5f, detail);
    }
}

// ---------------------------------------------------------------------------
// Test 5: BF16 NAX GEMM vs M=1/M=8 GEMV Parity
// ---------------------------------------------------------------------------
void test_bf16_nax_vs_scalar(inkling2::MetalRuntime& rt) {
    std::string err;
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const uint32_t M = 24u, N = 256u, K = inkling2::kHiddenSize;

    std::vector<uint16_t> x_bf16((M + 32u) * K, 0u), w_bf16(N * K, 0u);
    for (uint32_t i = 0; i < M * K; ++i) x_bf16[i] = f32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < N * K; ++i) w_bf16[i] = f32_to_bf16(dist(rng));

    std::vector<float> ref(M * N, 0.0f);
    for (uint32_t m = 0; m < M; ++m) {
        for (uint32_t n = 0; n < N; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(x_bf16[m * K + k]) * bf16_to_f32(w_bf16[n * K + k]);
            ref[m * N + n] = acc;
        }
    }

    id<MTLBuffer> bx = rt.alloc_shared(x_bf16.size() * 2u, "bx", err);
    id<MTLBuffer> bw = rt.alloc_shared(w_bf16.size() * 2u, "bw", err);
    id<MTLBuffer> by = rt.alloc_shared(M * N * 4u, "by", err);
    std::memcpy(bx.contents, x_bf16.data(), x_bf16.size() * 2u);
    std::memcpy(bw.contents, w_bf16.data(), w_bf16.size() * 2u);
    rt.commit_residency(err);

    id<MTLComputePipelineState> pso = rt.pipeline("bf16_gemm_nax_single", err);
    id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    Bf16LinearParams lp{M, N, K, N, 0u, 0u, 0u};
    [enc setComputePipelineState:pso];
    [enc setBuffer:bx offset:0 atIndex:0];
    [enc setBuffer:bw offset:0 atIndex:1];
    [enc setBuffer:by offset:0 atIndex:2];
    [enc setBytes:&lp length:sizeof(lp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, (M + 63u) / 64u, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    std::vector<float> got(M * N);
    std::memcpy(got.data(), by.contents, M * N * 4u);
    const float rrms = rel_rms_diff(ref, got);
    const float mad = max_abs_diff(ref, got);
    char detail[96];
    std::snprintf(detail, sizeof(detail), "rel_rms=%.7f max_abs=%.6f", rrms, mad);
    check("Metal 4 NAX BF16 GEMM (M=24,N=256)", rrms < 1e-4f, detail);

    // Also test M=16 direct zero-staging 1-SG 32-col NAX GEMM + NAX Unembed+Softcap+Argmax!
    {
        const uint32_t M16 = 16u;
        id<MTLComputePipelineState> pso16 = rt.pipeline("bf16_gemm_nax_single_m16", err);
        id<MTLCommandBuffer> cb2 = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
        Bf16LinearParams lp2{M16, N, K, N, 0u, 0u, 0u};
        [enc2 setComputePipelineState:pso16];
        [enc2 setBuffer:bx offset:0 atIndex:0];
        [enc2 setBuffer:bw offset:0 atIndex:1];
        [enc2 setBuffer:by offset:0 atIndex:2];
        [enc2 setBytes:&lp2 length:sizeof(lp2) atIndex:3];
        [enc2 dispatchThreadgroups:MTLSizeMake((N + 63u) / 64u, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [enc2 endEncoding];
        [cb2 commit];
        [cb2 waitUntilCompleted];
        std::vector<float> ref16(ref.begin(), ref.begin() + M16 * N);
        std::vector<float> got16(M16 * N);
        std::memcpy(got16.data(), by.contents, M16 * N * 4u);
        const float r16 = rel_rms_diff(ref16, got16);
        const float m16 = max_abs_diff(ref16, got16);
        std::snprintf(detail, sizeof(detail), "rel_rms=%.7f max_abs=%.6f", r16, m16);
        check("Metal 4 NAX BF16 GEMM M16 (direct)", r16 < 1e-4f, detail);
    }

    {
        // Test unembed_softcap_partial_nax_m16 + argmax_finalize_kernel on V=300 (padded 384) x M=11
        const uint32_t Mv = 11u, V = 300u, Vpad = 384u;
        std::vector<uint16_t> wv(Vpad * K, 0u);
        for (uint32_t i = 0; i < Vpad * K; ++i) wv[i] = f32_to_bf16(dist(rng));
        std::vector<int32_t> ref_idx(Mv);
        std::vector<float> ref_val(Mv);
        for (uint32_t m = 0; m < Mv; ++m) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (uint32_t v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(x_bf16[m * K + k]) * bf16_to_f32(wv[v * K + k]);
                float lg = 30.0f * std::tanh(acc / 30.0f);
                if (lg > bv) { bv = lg; bi = static_cast<int32_t>(v); }
            }
            ref_idx[m] = bi;
            ref_val[m] = bv;
        }
        const uint32_t ntiles = (V + 127u) / 128u;
        id<MTLBuffer> bwv = rt.alloc_shared(wv.size() * 2u, "bwv", err);
        id<MTLBuffer> blg = rt.alloc_shared(Mv * V * 4u, "blg", err);
        id<MTLBuffer> bpv = rt.alloc_shared(Mv * ntiles * 4u, "bpv", err);
        id<MTLBuffer> bpi = rt.alloc_shared(Mv * ntiles * 4u, "bpi", err);
        id<MTLBuffer> bov = rt.alloc_shared(Mv * 4u, "bov", err);
        id<MTLBuffer> boi = rt.alloc_shared(Mv * 4u, "boi", err);
        std::memcpy(bwv.contents, wv.data(), wv.size() * 2u);
        rt.commit_residency(err);

        id<MTLComputePipelineState> pu = rt.pipeline("unembed_softcap_partial_nax_m16", err);
        id<MTLComputePipelineState> pf = rt.pipeline("argmax_finalize_kernel", err);
        id<MTLCommandBuffer> cb3 = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc3 = [cb3 computeCommandEncoder];
        UnembedArgmaxParams up{Mv, V, K, 30.0f, 1u, 0u, 0u};
        [enc3 setComputePipelineState:pu];
        [enc3 setBuffer:bx offset:0 atIndex:0];
        [enc3 setBuffer:bwv offset:0 atIndex:1];
        [enc3 setBuffer:blg offset:0 atIndex:2];
        [enc3 setBuffer:bpv offset:0 atIndex:3];
        [enc3 setBuffer:bpi offset:0 atIndex:4];
        [enc3 setBytes:&up length:sizeof(up) atIndex:5];
        [enc3 dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc3 setComputePipelineState:pf];
        [enc3 setBuffer:bpv offset:0 atIndex:0];
        [enc3 setBuffer:bpi offset:0 atIndex:1];
        [enc3 setBuffer:bov offset:0 atIndex:2];
        [enc3 setBuffer:boi offset:0 atIndex:3];
        [enc3 setBytes:&ntiles length:sizeof(ntiles) atIndex:4];
        [enc3 dispatchThreadgroups:MTLSizeMake(Mv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [enc3 endEncoding];
        [cb3 commit];
        [cb3 waitUntilCompleted];

        const int32_t* gi = static_cast<const int32_t*>(boi.contents);
        const float* gv = static_cast<const float*>(bov.contents);
        int mis = 0;
        float md = 0.0f;
        for (uint32_t m = 0; m < Mv; ++m) {
            if (gi[m] != ref_idx[m]) ++mis;
            md = std::max(md, std::fabs(gv[m] - ref_val[m]));
        }
        std::snprintf(detail, sizeof(detail), "argmax_mismatches=%d/%u max_abs=%.6f", mis, Mv, md);
        check("Metal 4 NAX Unembed+Softcap+Argmax (M=11)", mis == 0 && md < 1e-3f, detail);
    }
}

// ---------------------------------------------------------------------------
// Test 5b: Symmetric Q8G64 Pack + GEMV (M=1) + NAX (M=16, M=80) + Unembed
// ---------------------------------------------------------------------------
void test_q8g64_dense_and_unembed(inkling2::MetalRuntime& rt) {
    std::string err;
    std::mt19937 rng(7777);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    const uint32_t K = inkling2::kHiddenSize;  // 2304 (36 * 64)
    const uint32_t M_big = 80u;
    const uint32_t N0 = 128u;
    const uint32_t N1 = 24u;  // tail segment like wsink!

    std::vector<uint16_t> x_bf16((M_big + 32u) * K, 0u);
    std::vector<uint16_t> w0_bf16(N0 * K, 0u), w1_bf16(N1 * K, 0u);
    for (uint32_t i = 0; i < M_big * K; ++i) x_bf16[i] = f32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < N0 * K; ++i) w0_bf16[i] = f32_to_bf16(dist(rng));
    for (uint32_t i = 0; i < N1 * K; ++i) w1_bf16[i] = f32_to_bf16(dist(rng));

    // Exact FP32 references against BF16 weights
    std::vector<float> ref0(M_big * N0, 0.0f), ref1(M_big * N1, 0.0f);
    for (uint32_t m = 0; m < M_big; ++m) {
        for (uint32_t n = 0; n < N0; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(x_bf16[m * K + k]) * bf16_to_f32(w0_bf16[n * K + k]);
            ref0[m * N0 + n] = acc;
        }
        for (uint32_t n = 0; n < N1; ++n) {
            float acc = 0.0f;
            for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(x_bf16[m * K + k]) * bf16_to_f32(w1_bf16[n * K + k]);
            ref1[m * N1 + n] = acc;
        }
    }

    const uint32_t n_groups = K / 64u;
    const uint32_t t0 = (N0 + 31u) / 32u;
    const uint32_t t1 = (N1 + 31u) / 32u;
    const uint64_t q8_off0 = 0ull;
    const uint64_t q8_off1 = static_cast<uint64_t>(t0) * n_groups * 2048ull;
    const uint64_t q8_total = q8_off1 + static_cast<uint64_t>(t1) * n_groups * 2048ull;
    const uint64_t sc_off0 = 0ull;
    const uint64_t sc_off1 = static_cast<uint64_t>(t0) * n_groups * 64ull;
    const uint64_t sc_total = sc_off1 + static_cast<uint64_t>(t1) * n_groups * 64ull;

    const uint64_t w_off1 = static_cast<uint64_t>(N0) * K * 2ull;
    id<MTLBuffer> bx = rt.alloc_shared(x_bf16.size() * 2u, "q8_x", err);
    id<MTLBuffer> bw = rt.alloc_shared((N0 + N1) * K * 2u, "q8_src_w", err);
    id<MTLBuffer> bq8 = rt.alloc_shared(q8_total, "q8_w", err);
    id<MTLBuffer> bsc = rt.alloc_shared(sc_total, "q8_sc", err);
    id<MTLBuffer> by0 = rt.alloc_shared(M_big * N0 * 4u, "q8_y0", err);
    id<MTLBuffer> by1 = rt.alloc_shared(M_big * N1 * 4u, "q8_y1", err);
    id<MTLBuffer> by2 = rt.alloc_shared(64u, "q8_y2", err);
    std::memcpy(bx.contents, x_bf16.data(), x_bf16.size() * 2u);
    std::memcpy(bw.contents, w0_bf16.data(), N0 * K * 2u);
    std::memcpy(static_cast<uint8_t*>(bw.contents) + w_off1, w1_bf16.data(), N1 * K * 2u);
    rt.commit_residency(err);

    // Pack both matrices on GPU
    {
        id<MTLComputePipelineState> pp = rt.pipeline("pack_bf16_to_q8g64_tiled", err);
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        [enc setComputePipelineState:pp];
        Q8PackParams pk0{N0, K, 0ull, q8_off0, sc_off0};
        [enc setBuffer:bw offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBytes:&pk0 length:sizeof(pk0) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(t0, n_groups, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        Q8PackParams pk1{N1, K, w_off1, q8_off1, sc_off1};
        [enc setBytes:&pk1 length:sizeof(pk1) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(t1, n_groups, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    char detail[128];

    // 1. M=1 single GEMV
    {
        id<MTLComputePipelineState> p1 = rt.pipeline("q8_gemv_single_m1", err);
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q8LinearParams lp{1u, N0, K, N0, 0u, 0u, q8_off0, sc_off0};
        [enc setComputePipelineState:p1];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBuffer:by0 offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(t0, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<float> got(N0), ref(ref0.begin(), ref0.begin() + N0);
        std::memcpy(got.data(), by0.contents, N0 * 4u);
        const float rrms = rel_rms_diff(ref, got);
        std::snprintf(detail, sizeof(detail), "rel_rms=%.6f max_abs=%.5f", rrms, max_abs_diff(ref, got));
        check("Q8G64 GEMV Single M=1", rrms < 0.008f, detail);
    }

    // 2. M=1 multiseg GEMV (N0=128 + N1=24 tail!)
    {
        id<MTLComputePipelineState> pm1 = rt.pipeline("q8_gemv_multiseg_m1", err);
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q8MultiSegParams mp{};
        mp.M = 1u; mp.K = K; mp.n_segs = 2u; mp.total_n_tiles = t0 + t1;
        mp.q8_off[0] = q8_off0; mp.sc_off[0] = sc_off0; mp.seg_rows[0] = N0; mp.seg_tile_start[0] = 0u; mp.seg_out_col_off[0] = 0u; mp.seg_out_buf[0] = 0u;
        mp.q8_off[1] = q8_off1; mp.sc_off[1] = sc_off1; mp.seg_rows[1] = N1; mp.seg_tile_start[1] = t0; mp.seg_out_col_off[1] = 0u; mp.seg_out_buf[1] = 1u;
        mp.ld_out[0] = N0; mp.ld_out[1] = N1; mp.ld_out[2] = 1u;
        [enc setComputePipelineState:pm1];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBuffer:by0 offset:0 atIndex:3];
        [enc setBuffer:by1 offset:0 atIndex:4];
        [enc setBuffer:by2 offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(t0 + t1, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<float> got1(N1), r1(ref1.begin(), ref1.begin() + N1);
        std::memcpy(got1.data(), by1.contents, N1 * 4u);
        const float rrms = rel_rms_diff(r1, got1);
        std::snprintf(detail, sizeof(detail), "tail_N24 rel_rms=%.6f", rrms);
        check("Q8G64 GEMV MultiSeg M=1 (incl. N=24 tail)", rrms < 0.008f, detail);
    }

    // 3. M=11 multiseg NAX M16 (N0=128 + N1=24 tail!) & consistency vs M=1!
    {
        const uint32_t Mv = 11u;
        id<MTLComputePipelineState> pm16 = rt.pipeline("q8_gemm_nax_multiseg_m16", err);
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q8MultiSegParams mp{};
        mp.M = Mv; mp.K = K; mp.n_segs = 2u; mp.total_n_tiles = t0 + t1;
        mp.q8_off[0] = q8_off0; mp.sc_off[0] = sc_off0; mp.seg_rows[0] = N0; mp.seg_tile_start[0] = 0u; mp.seg_out_col_off[0] = 0u; mp.seg_out_buf[0] = 0u;
        mp.q8_off[1] = q8_off1; mp.sc_off[1] = sc_off1; mp.seg_rows[1] = N1; mp.seg_tile_start[1] = t0; mp.seg_out_col_off[1] = 0u; mp.seg_out_buf[1] = 1u;
        mp.ld_out[0] = N0; mp.ld_out[1] = N1; mp.ld_out[2] = 1u;
        [enc setComputePipelineState:pm16];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBuffer:by0 offset:0 atIndex:3];
        [enc setBuffer:by1 offset:0 atIndex:4];
        [enc setBuffer:by2 offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((t0 + t1 + 3u) / 4u, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        std::vector<float> got0(Mv * N0), got1(Mv * N1);
        std::memcpy(got0.data(), by0.contents, Mv * N0 * 4u);
        std::memcpy(got1.data(), by1.contents, Mv * N1 * 4u);
        std::vector<float> r0(ref0.begin(), ref0.begin() + Mv * N0);
        std::vector<float> r1(ref1.begin(), ref1.begin() + Mv * N1);
        const float rr0 = rel_rms_diff(r0, got0);
        const float rr1 = rel_rms_diff(r1, got1);
        std::snprintf(detail, sizeof(detail), "seg0=%.6f tail_N24=%.6f", rr0, rr1);
        check("Q8G64 NAX MultiSeg M16 (M=11, N=128+24)", rr0 < 0.008f && rr1 < 0.008f, detail);
    }

    // 4. M=80 multi-tile 2x2 SG Prefill NAX (single & multiseg)
    {
        id<MTLComputePipelineState> ps = rt.pipeline("q8_gemm_nax_single", err);
        id<MTLComputePipelineState> pm = rt.pipeline("q8_gemm_nax_multiseg", err);
        id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        Q8LinearParams lp{M_big, N0, K, N0, 0u, 0u, q8_off0, sc_off0};
        [enc setComputePipelineState:ps];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBuffer:by0 offset:0 atIndex:3];
        [enc setBytes:&lp length:sizeof(lp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake((N0 + 63u) / 64u, (M_big + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        Q8MultiSegParams mp{};
        mp.M = M_big; mp.K = K; mp.n_segs = 2u; mp.total_n_tiles = t0 + t1;
        mp.q8_off[0] = q8_off0; mp.sc_off[0] = sc_off0; mp.seg_rows[0] = N0; mp.seg_tile_start[0] = 0u; mp.seg_out_col_off[0] = 0u; mp.seg_out_buf[0] = 0u;
        mp.q8_off[1] = q8_off1; mp.sc_off[1] = sc_off1; mp.seg_rows[1] = N1; mp.seg_tile_start[1] = t0; mp.seg_out_col_off[1] = 0u; mp.seg_out_buf[1] = 1u;
        mp.ld_out[0] = N0; mp.ld_out[1] = N1; mp.ld_out[2] = 1u;
        [enc setComputePipelineState:pm];
        [enc setBuffer:bx offset:0 atIndex:0];
        [enc setBuffer:bq8 offset:0 atIndex:1];
        [enc setBuffer:bsc offset:0 atIndex:2];
        [enc setBuffer:by0 offset:0 atIndex:3];
        [enc setBuffer:by1 offset:0 atIndex:4];
        [enc setBuffer:by2 offset:0 atIndex:5];
        [enc setBytes:&mp length:sizeof(mp) atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake((t0 + t1 + 1u) / 2u, (M_big + 63u) / 64u, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];

        std::vector<float> got0(M_big * N0), got1(M_big * N1);
        std::memcpy(got0.data(), by0.contents, M_big * N0 * 4u);
        std::memcpy(got1.data(), by1.contents, M_big * N1 * 4u);
        const float rr0 = rel_rms_diff(ref0, got0);
        const float rr1 = rel_rms_diff(ref1, got1);
        std::snprintf(detail, sizeof(detail), "single/mseg seg0=%.6f tail_N24=%.6f", rr0, rr1);
        check("Q8G64 NAX Prefill 2x2 SG (M=80)", rr0 < 0.008f && rr1 < 0.008f, detail);
    }

    // 5. Q8G64 Unembed + Softcap + Argmax (M=1 and M=11 NAX, V=300)
    {
        const uint32_t Mv = 11u, V = 300u;
        const uint32_t vt = (V + 31u) / 32u;
        const uint32_t ntiles = (V + 127u) / 128u;
        std::vector<uint16_t> wv(V * K, 0u);
        for (uint32_t i = 0; i < V * K; ++i) wv[i] = f32_to_bf16(dist(rng));

        std::vector<int32_t> ref_idx(Mv);
        std::vector<float> ref_val(Mv);
        for (uint32_t m = 0; m < Mv; ++m) {
            float bv = -1e30f;
            int32_t bi = -1;
            for (uint32_t v = 0; v < V; ++v) {
                float acc = 0.0f;
                for (uint32_t k = 0; k < K; ++k) acc += bf16_to_f32(x_bf16[m * K + k]) * bf16_to_f32(wv[v * K + k]);
                float lg = 30.0f * std::tanh(acc / 30.0f);
                if (lg > bv) { bv = lg; bi = static_cast<int32_t>(v); }
            }
            ref_idx[m] = bi;
            ref_val[m] = bv;
        }

        id<MTLBuffer> bwv = rt.alloc_shared(wv.size() * 2u, "q8_uv_src", err);
        id<MTLBuffer> bq8v = rt.alloc_shared(static_cast<uint64_t>(vt) * n_groups * 2048ull, "q8_uv_q8", err);
        id<MTLBuffer> bscv = rt.alloc_shared(static_cast<uint64_t>(vt) * n_groups * 64ull, "q8_uv_sc", err);
        id<MTLBuffer> blg = rt.alloc_shared(Mv * V * 4u, "q8_uv_lg", err);
        id<MTLBuffer> bpv = rt.alloc_shared(Mv * ntiles * 4u, "q8_uv_pv", err);
        id<MTLBuffer> bpi = rt.alloc_shared(Mv * ntiles * 4u, "q8_uv_pi", err);
        id<MTLBuffer> bov = rt.alloc_shared(Mv * 4u, "q8_uv_ov", err);
        id<MTLBuffer> boi = rt.alloc_shared(Mv * 4u, "q8_uv_oi", err);
        std::memcpy(bwv.contents, wv.data(), wv.size() * 2u);
        rt.commit_residency(err);

        id<MTLComputePipelineState> pp = rt.pipeline("pack_bf16_to_q8g64_tiled", err);
        id<MTLComputePipelineState> pu1 = rt.pipeline("unembed_q8_softcap_partial_m1", err);
        id<MTLComputePipelineState> pu16 = rt.pipeline("unembed_q8_softcap_partial_nax_m16", err);
        id<MTLComputePipelineState> pf = rt.pipeline("argmax_finalize_kernel", err);

        // Pack + run M=1
        {
            id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Q8PackParams pk{V, K, 0ull, 0ull, 0ull};
            [enc setComputePipelineState:pp];
            [enc setBuffer:bwv offset:0 atIndex:0];
            [enc setBuffer:bq8v offset:0 atIndex:1];
            [enc setBuffer:bscv offset:0 atIndex:2];
            [enc setBytes:&pk length:sizeof(pk) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(vt, n_groups, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

            Q8UnembedArgmaxParams up{1u, V, K, 30.0f, 1u, 0u, 0ull, 0ull};
            [enc setComputePipelineState:pu1];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bq8v offset:0 atIndex:1];
            [enc setBuffer:bscv offset:0 atIndex:2];
            [enc setBuffer:blg offset:0 atIndex:3];
            [enc setBuffer:bpv offset:0 atIndex:4];
            [enc setBuffer:bpi offset:0 atIndex:5];
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pf];
            [enc setBuffer:bpv offset:0 atIndex:0];
            [enc setBuffer:bpi offset:0 atIndex:1];
            [enc setBuffer:bov offset:0 atIndex:2];
            [enc setBuffer:boi offset:0 atIndex:3];
            [enc setBytes:&ntiles length:sizeof(ntiles) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const int32_t m1_idx = static_cast<const int32_t*>(boi.contents)[0];
        const float m1_val = static_cast<const float*>(bov.contents)[0];

        // Run M=11 NAX
        {
            id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            Q8UnembedArgmaxParams up{Mv, V, K, 30.0f, 1u, 0u, 0ull, 0ull};
            [enc setComputePipelineState:pu16];
            [enc setBuffer:bx offset:0 atIndex:0];
            [enc setBuffer:bq8v offset:0 atIndex:1];
            [enc setBuffer:bscv offset:0 atIndex:2];
            [enc setBuffer:blg offset:0 atIndex:3];
            [enc setBuffer:bpv offset:0 atIndex:4];
            [enc setBuffer:bpi offset:0 atIndex:5];
            [enc setBytes:&up length:sizeof(up) atIndex:6];
            [enc dispatchThreadgroups:MTLSizeMake(ntiles, 1, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:pf];
            [enc setBuffer:bpv offset:0 atIndex:0];
            [enc setBuffer:bpi offset:0 atIndex:1];
            [enc setBuffer:bov offset:0 atIndex:2];
            [enc setBuffer:boi offset:0 atIndex:3];
            [enc setBytes:&ntiles length:sizeof(ntiles) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(Mv, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
        const int32_t* gi = static_cast<const int32_t*>(boi.contents);
        const float* gv = static_cast<const float*>(bov.contents);
        int mis = 0;
        float md = 0.0f;
        for (uint32_t m = 0; m < Mv; ++m) {
            if (gi[m] != ref_idx[m]) ++mis;
            md = std::max(md, std::fabs(gv[m] - ref_val[m]));
        }
        const float m1_vs_m11 = std::fabs(m1_val - gv[0]);
        std::snprintf(detail, sizeof(detail), "m1_id=%d/%d m11_mis=%d/%u max_d=%.4f m1_vs_nax=%.6f",
                      m1_idx, ref_idx[0], mis, Mv, md, m1_vs_m11);
        check("Q8G64 Unembed+Softcap+Argmax (M=1 & M=11 NAX)", m1_idx == ref_idx[0] && mis == 0 && m1_vs_m11 < 1e-3f, detail);
    }
}

// ---------------------------------------------------------------------------
// Test 6: Walk Plan & Tokenizer Round-Trip
// ---------------------------------------------------------------------------
void test_walk_and_tokenizer() {
    auto w = inkling2::build_inkling2_walk();
    bool ok_walk = (w.steps.size() == 48u &&
                    w.steps[5].layer == 5 && w.steps[5].tap_slot == 0 &&
                    w.steps[23].layer == 11 && w.steps[23].pass == 1 && w.steps[23].tap_slot == 1 &&
                    w.steps[41].layer == 17 && w.steps[41].pass == 2 && w.steps[41].tap_slot == 2 &&
                    w.steps[47].layer == 23 && w.n_blocks == 4);
    check("Looped Core 48-Visit Walk & Taps", ok_walk, "48 visits, taps=[5,23,41,48], blocks=4");

    inkling2::Tokenizer tok;
    std::string err;
    const char* ckpt = std::getenv("INKLING2_MODEL_DIR");
    if (!ckpt || ckpt[0] == '\0') {
        std::printf("[SKIP] Tiktoken o200k Tokenizer Round-Trip (set INKLING2_MODEL_DIR to enable)\n");
        return;
    }
    bool loaded = tok.load_from_checkpoint_dir(ckpt, err);
    if (!loaded) {
        check("Tiktoken o200k Tokenizer", false, err.c_str());
        return;
    }
    const std::string sample = "<|begin_of_text|><|message_user|><|content_text|>Hello, world! 12345 foo_bar\n<|end_message|>";
    auto ids = tok.encode(sample, true);
    auto rt_str = tok.decode(ids);
    char detail[96];
    std::snprintf(detail, sizeof(detail), "vocab=%zu encoded=%zu roundtrip=%s",
                  tok.vocab_size(), ids.size(), (rt_str == sample ? "EXACT" : "DIFF"));
    check("Tiktoken o200k Tokenizer Round-Trip", rt_str == sample && ids[0] == 200028 && ids[1] == 200000, detail);
}

// ---------------------------------------------------------------------------
// Test 7: Batch-Shared M=8 & M=16 Split-KV Decode Parity up to 128K
// ---------------------------------------------------------------------------
static uint16_t f32_to_f16_fast(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16u) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23u) & 0xFFu) - 127 + 15;
    uint32_t mant = (x >> 13u) & 0x3FFu;
    if (exp <= 0) return static_cast<uint16_t>(sign);
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7BFFu);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10u) | mant);
}

void test_long_context_attention_parity(inkling2::MetalRuntime& rt) {
    std::string err;
    const uint32_t kMaxCtx = 131072u;
    const uint32_t kv_dim = 8u * 128u;
    const uint32_t max_rows = 128u;
    const uint32_t rows_pad = 128u;
    const float sc = 1.0f / std::sqrt(128.0f);

    // Allocate ONE shared 128K KV cache (2 x 256 MiB) reused across all decode & prefill tests
    id<MTLBuffer> b_kc = rt.alloc_shared(static_cast<uint64_t>(kMaxCtx) * kv_dim * 2u, "t_kc_128k", err);
    id<MTLBuffer> b_vc = rt.alloc_shared(static_cast<uint64_t>(kMaxCtx) * kv_dim * 2u, "t_vc_128k", err);
    id<MTLBuffer> b_tk = rt.alloc_shared(32u * kv_dim * 2u, "t_tk", err);
    id<MTLBuffer> b_tv = rt.alloc_shared(32u * kv_dim * 2u, "t_tv", err);
    id<MTLBuffer> b_q = rt.alloc_shared(max_rows * 24u * 128u * 4u, "t_q", err);
    id<MTLBuffer> b_qh = rt.alloc_shared(24u * rows_pad * 128u * 2u, "t_qh", err);
    id<MTLBuffer> b_r = rt.alloc_shared(max_rows * 24u * 16u * 4u, "t_r", err);
    id<MTLBuffer> b_sink = rt.alloc_shared(max_rows * 24u * 4u, "t_sink", err);
    id<MTLBuffer> b_rt = rt.alloc_shared(16u * 1024u * 4u, "t_rt", err);
    id<MTLBuffer> b_yq = rt.alloc_shared(max_rows * 6552u * 4u, "t_yq", err);
    id<MTLBuffer> b_pos = rt.alloc_shared(max_rows * 4u, "t_pos", err);
    id<MTLBuffer> b_mask = rt.alloc_shared(64u * 8u, "t_mask", err);
    id<MTLBuffer> b_pml = rt.alloc_shared(32u * 24u * 32u * 2u * 4u, "t_pml", err);
    id<MTLBuffer> b_pacc = rt.alloc_shared(32u * 24u * 32u * 128u * 4u, "t_pacc", err);
    id<MTLBuffer> b_out_ref = rt.alloc_shared(max_rows * 3072u * 2u, "t_out_ref", err);
    id<MTLBuffer> b_out_got = rt.alloc_shared(max_rows * 3072u * 2u, "t_out_got", err);

    // Fast deterministic xorshift fill for 128K KV cache + Q/R/sink/rel_table/gate
    {
        uint32_t s = 0x12345678u;
        auto next_f = [&]() -> float {
            s ^= s << 13u; s ^= s >> 17u; s ^= s << 5u;
            return (static_cast<float>(s & 0xFFFFu) / 32768.0f - 1.0f) * 0.35f;
        };
        uint16_t* kc = static_cast<uint16_t*>(b_kc.contents);
        uint16_t* vc = static_cast<uint16_t*>(b_vc.contents);
        // Precompute a small LUT of 256 FP16 values so filling 268M halfs takes < 0.08s
        uint16_t lut[256];
        for (int i = 0; i < 256; ++i) lut[i] = f32_to_f16_fast(next_f());
        const size_t total_kv = static_cast<size_t>(kMaxCtx) * kv_dim;
        for (size_t i = 0; i < total_kv; ++i) {
            uint32_t h1 = static_cast<uint32_t>(i * 2654435761u) >> 24u;
            uint32_t h2 = static_cast<uint32_t>((i + 17u) * 2246822519u) >> 24u;
            kc[i] = lut[h1];
            vc[i] = lut[h2];
        }
        uint16_t* tk = static_cast<uint16_t*>(b_tk.contents);
        uint16_t* tv = static_cast<uint16_t*>(b_tv.contents);
        for (size_t i = 0; i < 32u * kv_dim; ++i) {
            tk[i] = f32_to_f16_fast(next_f());
            tv[i] = f32_to_f16_fast(next_f());
        }
        float* qp = static_cast<float*>(b_q.contents);
        for (size_t i = 0; i < max_rows * 24u * 128u; ++i) qp[i] = next_f() * 2.0f;
        float* rp = static_cast<float*>(b_r.contents);
        for (size_t i = 0; i < max_rows * 24u * 16u; ++i) rp[i] = next_f();
        float* sp = static_cast<float*>(b_sink.contents);
        for (size_t i = 0; i < max_rows * 24u; ++i) sp[i] = next_f();
        float* rtp = static_cast<float*>(b_rt.contents);
        for (size_t i = 0; i < 16u * 1024u; ++i) rtp[i] = next_f();
        float* yqp = static_cast<float*>(b_yq.contents);
        for (size_t i = 0; i < max_rows * 6552u; ++i) yqp[i] = next_f();
    }
    rt.commit_residency(err);

    id<MTLComputePipelineState> p_dec_ref = rt.pipeline("attn_split_decode_kernel", err);
    id<MTLComputePipelineState> p_dec_m8 = rt.pipeline("attn_split_decode_shared_m8_kernel", err);
    id<MTLComputePipelineState> p_dec_m16 = rt.pipeline("attn_split_decode_shared_m16_kernel", err);
    id<MTLComputePipelineState> p_comb = rt.pipeline("attn_combine_gate_kernel", err);
    id<MTLComputePipelineState> p_pf_ref = rt.pipeline("attn_prefill_flash_kernel", err);
    id<MTLComputePipelineState> p_pack_q = rt.pipeline("attn_pack_q_half_kernel", err);
    id<MTLComputePipelineState> p_pf_nax = rt.pipeline("attn_prefill_flash_nax_kernel", err);

    // Part A: Batch-Shared Split-KV Decode (M=8, M=16, Tree M=8, Local Window M=8) at ctx = 128, 4096, 65536, 131072
    const uint32_t dec_ctxs[] = {128u, 4096u, 65536u, 131072u};
    for (uint32_t ctx : dec_ctxs) {
        for (int mode = 0; mode < 3; ++mode) {
            // mode 0: M=8 Full Linear, mode 1: M=16 Full Linear, mode 2: M=8 Tree (with branching mask + window at 4096)
            const uint32_t rows = (mode == 1) ? 16u : 8u;
            const bool tree = (mode == 2);
            const uint32_t win = (tree && ctx == 4096u) ? 1024u : 0u;
            const uint32_t base_pos = ctx - rows;
            const uint32_t splits = (ctx >= 4096u) ? 32u : 8u;

            int32_t* pos = static_cast<int32_t*>(b_pos.contents);
            uint64_t* mask = static_cast<uint64_t*>(b_mask.contents);
            if (!tree) {
                for (uint32_t r = 0; r < rows; ++r) pos[r] = static_cast<int32_t>(base_pos + r);
            } else {
                // Non-trivial branching tree of 8 nodes: 0 -> {1, 2}, 1 -> {3, 4}, 2 -> {5}, 3 -> {6, 7}
                const int32_t depths[8] = {0, 1, 1, 2, 2, 2, 3, 3};
                const uint64_t masks[8] = {
                    0x01ull, 0x03ull, 0x05ull, 0x0Bull, 0x13ull, 0x25ull, 0x4Bull, 0x8Bull
                };
                for (uint32_t r = 0; r < 8u; ++r) {
                    pos[r] = static_cast<int32_t>(base_pos) + depths[r];
                    mask[r] = masks[r];
                }
            }

            AttnDecodeParams adp{rows, win, kMaxCtx, splits, tree ? 1u : 0u, base_pos, 6552u, 3456u, sc, ctx, 0u, 0u};

            // Reference: attn_split_decode_kernel + combine
            double ref_ms = 0.0;
            std::vector<float> ref_f32(rows * 3072u);
            auto combine_f32_cpu = [&](std::vector<float>& dst) {
                const float* pml = static_cast<const float*>(b_pml.contents);
                const float* pacc = static_cast<const float*>(b_pacc.contents);
                const float* snk = static_cast<const float*>(b_sink.contents);
                const float* yqp = static_cast<const float*>(b_yq.contents);
                for (uint32_t r = 0; r < rows; ++r) {
                    for (uint32_t h = 0; h < 24u; ++h) {
                        const size_t base = (static_cast<size_t>(r) * 24u + h) * splits;
                        const float sv = snk[r * 24u + h];
                        float mm = sv;
                        for (uint32_t s = 0; s < splits; ++s) mm = std::max(mm, pml[(base + s) * 2u]);
                        float ll = std::exp(sv - mm);
                        for (uint32_t s = 0; s < splits; ++s) {
                            const float sm = pml[(base + s) * 2u];
                            if (sm == -INFINITY) continue;
                            ll += pml[(base + s) * 2u + 1u] * std::exp(sm - mm);
                        }
                        for (uint32_t d = 0; d < 128u; ++d) {
                            float aa = 0.0f;
                            for (uint32_t s = 0; s < splits; ++s) {
                                const float sm = pml[(base + s) * 2u];
                                if (sm == -INFINITY) continue;
                                aa += pacc[(base + s) * 128u + d] * std::exp(sm - mm);
                            }
                            const uint32_t c = h * 128u + d;
                            dst[r * 3072u + c] = (aa / ll) * cpu_sigmoid(yqp[r * 6552u + 3456u + c]);
                        }
                    }
                }
            };
            {
                id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_dec_ref];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_r offset:0 atIndex:1];
                [enc setBuffer:b_rt offset:0 atIndex:2];
                [enc setBuffer:b_pos offset:0 atIndex:3];
                [enc setBuffer:b_mask offset:0 atIndex:4];
                [enc setBuffer:b_kc offset:0 atIndex:5];
                [enc setBuffer:b_vc offset:0 atIndex:6];
                [enc setBuffer:b_tk offset:0 atIndex:7];
                [enc setBuffer:b_tv offset:0 atIndex:8];
                [enc setBuffer:b_pml offset:0 atIndex:9];
                [enc setBuffer:b_pacc offset:0 atIndex:10];
                [enc setBytes:&adp length:sizeof(adp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 8, splits) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

                [enc setComputePipelineState:p_comb];
                [enc setBuffer:b_pml offset:0 atIndex:0];
                [enc setBuffer:b_pacc offset:0 atIndex:1];
                [enc setBuffer:b_sink offset:0 atIndex:2];
                [enc setBuffer:b_yq offset:0 atIndex:3];
                [enc setBuffer:b_out_ref offset:0 atIndex:4];
                [enc setBytes:&adp length:sizeof(adp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                ref_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                combine_f32_cpu(ref_f32);
            }

            // Shared NAX kernel: attn_split_decode_shared_m8/m16 + combine
            double got_ms = 0.0;
            std::vector<float> got_f32(rows * 3072u);
            {
                id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:(rows <= 8u ? p_dec_m8 : p_dec_m16)];
                [enc setBuffer:b_q offset:0 atIndex:0];
                [enc setBuffer:b_r offset:0 atIndex:1];
                [enc setBuffer:b_rt offset:0 atIndex:2];
                [enc setBuffer:b_pos offset:0 atIndex:3];
                [enc setBuffer:b_mask offset:0 atIndex:4];
                [enc setBuffer:b_kc offset:0 atIndex:5];
                [enc setBuffer:b_vc offset:0 atIndex:6];
                [enc setBuffer:b_tk offset:0 atIndex:7];
                [enc setBuffer:b_tv offset:0 atIndex:8];
                [enc setBuffer:b_pml offset:0 atIndex:9];
                [enc setBuffer:b_pacc offset:0 atIndex:10];
                [enc setBytes:&adp length:sizeof(adp) atIndex:11];
                [enc dispatchThreadgroups:MTLSizeMake(1, 8, splits)
                    threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];

                [enc setComputePipelineState:p_comb];
                [enc setBuffer:b_pml offset:0 atIndex:0];
                [enc setBuffer:b_pacc offset:0 atIndex:1];
                [enc setBuffer:b_sink offset:0 atIndex:2];
                [enc setBuffer:b_yq offset:0 atIndex:3];
                [enc setBuffer:b_out_got offset:0 atIndex:4];
                [enc setBytes:&adp length:sizeof(adp) atIndex:5];
                [enc dispatchThreadgroups:MTLSizeMake(rows, 24, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
                got_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
                combine_f32_cpu(got_f32);
            }

            const float mad = max_abs_diff(ref_f32, got_f32);
            char label[64], detail[128];
            const char* mname = (mode == 0) ? "M=8" : (mode == 1 ? "M=16" : (win ? "M=8 Tree/Win" : "M=8 Tree"));
            std::snprintf(label, sizeof(label), "BatchShared Decode %s ctx=%u", mname, ctx);
            std::snprintf(detail, sizeof(detail), "f32_max_abs=%.7f (ref=%.2fms -> new=%.2fms, %.1fx)",
                          mad, ref_ms, got_ms, ref_ms / std::max(got_ms, 1e-4));
            check(label, mad < 1e-4f, detail);
        }
    }

    // Part B: Metal 4 NAX FlashAttention-2 Prefill Parity at ctx = 2048, 8192, 32768, 131072
    // Test both full attention and local sliding window (1024), including non-multiple-of-64 rows=80!
    struct PfCase { uint32_t ctx; uint32_t rows; uint32_t window; const char* tag; };
    const PfCase pf_cases[] = {
        {2048u,   128u, 0u,    "Full ctx=2K M=128"},
        {2048u,    80u, 1024u, "Win1024 ctx=2K M=80"},
        {8192u,   128u, 0u,    "Full ctx=8K M=128"},
        {32768u,  128u, 0u,    "Full ctx=32K M=128"},
        {131072u, 128u, 0u,    "Full ctx=128K M=128"},
    };
    for (const auto& pc : pf_cases) {
        const uint32_t base_pos = pc.ctx - pc.rows;
        const uint32_t rpad = ((pc.rows + 63u) / 64u) * 64u;
        int32_t* pos = static_cast<int32_t*>(b_pos.contents);
        for (uint32_t r = 0; r < pc.rows; ++r) pos[r] = static_cast<int32_t>(base_pos + r);

        AttnDecodeParams adp{pc.rows, pc.window, kMaxCtx, 1u, 0u, base_pos, 6552u, 3456u, sc, pc.ctx, rpad, 0u};

        double ref_ms = 0.0;
        {
            id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_pf_ref];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_r offset:0 atIndex:1];
            [enc setBuffer:b_sink offset:0 atIndex:2];
            [enc setBuffer:b_rt offset:0 atIndex:3];
            [enc setBuffer:b_pos offset:0 atIndex:4];
            [enc setBuffer:b_yq offset:0 atIndex:5];
            [enc setBuffer:b_kc offset:0 atIndex:6];
            [enc setBuffer:b_vc offset:0 atIndex:7];
            [enc setBuffer:b_out_ref offset:0 atIndex:8];
            [enc setBytes:&adp length:sizeof(adp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake((pc.rows + 3u) / 4u, 8, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            ref_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        double nax_ms = 0.0;
        {
            id<MTLCommandBuffer> cb = [rt.queue() commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:p_pack_q];
            [enc setBuffer:b_q offset:0 atIndex:0];
            [enc setBuffer:b_qh offset:0 atIndex:1];
            [enc setBytes:&adp length:sizeof(adp) atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake((rpad + 3u) / 4u, 24, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:p_pf_nax];
            [enc setBuffer:b_qh offset:0 atIndex:0];
            [enc setBuffer:b_r offset:0 atIndex:1];
            [enc setBuffer:b_sink offset:0 atIndex:2];
            [enc setBuffer:b_rt offset:0 atIndex:3];
            [enc setBuffer:b_pos offset:0 atIndex:4];
            [enc setBuffer:b_yq offset:0 atIndex:5];
            [enc setBuffer:b_kc offset:0 atIndex:6];
            [enc setBuffer:b_vc offset:0 atIndex:7];
            [enc setBuffer:b_out_got offset:0 atIndex:8];
            [enc setBytes:&adp length:sizeof(adp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(24, (pc.rows + 63u) / 64u, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            nax_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
        }

        std::vector<float> ref_v(pc.rows * 3072u), got_v(pc.rows * 3072u);
        const uint16_t* ob_ref = static_cast<const uint16_t*>(b_out_ref.contents);
        const uint16_t* ob_got = static_cast<const uint16_t*>(b_out_got.contents);
        for (size_t i = 0; i < ref_v.size(); ++i) {
            ref_v[i] = bf16_to_f32(ob_ref[i]);
            got_v[i] = bf16_to_f32(ob_got[i]);
        }
        const float mad = max_abs_diff(ref_v, got_v);
        const float rrms = rel_rms_diff(ref_v, got_v);
        char label[64], detail[128];
        std::snprintf(label, sizeof(label), "NAX FlashAttn Prefill %s", pc.tag);
        std::snprintf(detail, sizeof(detail), "max_abs=%.6f rel_rms=%.6f (ref=%.2fms -> nax=%.2fms, %.1fx)",
                      mad, rrms, ref_ms, nax_ms, ref_ms / std::max(nax_ms, 1e-4));
        check(label, mad < 1e-3f, detail);
    }
}

}  // namespace

int main(int argc, char** argv) {
    @autoreleasepool {
        const std::string metallib = (argc > 1) ? argv[1] : "build/inkling2.metallib";
        std::printf("=== Inkling-2-Mini Metal 4 Kernel Unit Tests ===\n");
        test_walk_and_tokenizer();

        inkling2::MetalRuntime rt;
        std::string err;
        if (!rt.init(metallib, err)) {
            std::fprintf(stderr, "MetalRuntime init failed: %s\n", err.c_str());
            return 1;
        }
        std::printf("Device: %s (%u cores, maxBuf=%.1f GiB)\n",
                    rt.device_name().c_str(), rt.gpu_core_count(),
                    static_cast<double>(rt.max_buffer_length()) / static_cast<double>(1ull << 30));

        test_nvfp4_grouped_moe(rt, 1u, 0);
        test_nvfp4_grouped_moe(rt, 8u, 0);
        test_nvfp4_grouped_moe(rt, 80u, 1);
        test_nvfp4_grouped_moe(rt, 50u, 2);
        test_nvfp4_grouped_moe(rt, 80u, 3);
        test_mxfp8_grouped_moe(rt, 1u, false);
        test_mxfp8_grouped_moe(rt, 8u, false);
        test_mxfp8_grouped_moe(rt, 80u, true);
        test_sconv_and_rel_attention(rt, false);
        test_sconv_and_rel_attention(rt, true);
        test_router_topk(rt);
        test_bf16_nax_vs_scalar(rt);
        test_q8g64_dense_and_unembed(rt);
        test_long_context_attention_parity(rt);

        std::printf("\nSummary: %s (%d failures)\n", g_failures == 0 ? "ALL PASS" : "FAILED", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
