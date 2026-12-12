#pragma once

#include <metal_stdlib>
using namespace metal;

#include "abi/kernel_abi.h"

constant constexpr uint kHidden = 2304u;
constant constexpr uint kHeads = 24u;
constant constexpr uint kKvHeads = 8u;
constant constexpr uint kHeadDim = 128u;
constant constexpr uint kGqaGroup = 3u;
constant constexpr uint kDRel = 16u;
constant constexpr uint kRelExtent = 1024u;
constant constexpr uint kSConvK = 4u;
constant constexpr uint kConvRing = 64u;
constant constexpr uint kMaxMixStates = 6u;
constant constexpr uint kIntermediate = 1152u;
constant constexpr uint kNumExperts = 128u;
constant constexpr uint kTopK = 8u;

// Q projection offsets within yq [rows][6552]
constant constexpr uint kOffQ = 0u;
constant constexpr uint kOffR = 3072u;
constant constexpr uint kOffGate = 3456u;
constant constexpr uint kOffSink = 6528u;
constant constexpr uint kProjQ = 6552u;
constant constexpr uint kOffTaps = 1024u;
constant constexpr uint kProjKV = 1056u;

// Exact FP4 E2M1 lookup table (IEEE / NVIDIA ModelOpt NVFP4).
constant constexpr float kE2M1[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
    -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Exact FP4 E2M1 -> FP16 LUT (0 precision loss, 1-cycle half mul for Metal 4 NAX prefill).
constant constexpr half kE2M1H[16] = {
    0.0h,  0.5h,  1.0h,  1.5h,  2.0h,  3.0h,  4.0h,  6.0h,
    -0.0h, -0.5h, -1.0h, -1.5h, -2.0h, -3.0h, -4.0h, -6.0h,
};

// Exact 128-entry FP16 LUT for unsigned E4M3FN magnitudes (0x7F NaN -> 0.0h).
constant constexpr half kUE4M3H[128] = {
    0.0h, 0.001953125h, 0.00390625h, 0.005859375h, 0.0078125h, 0.009765625h, 0.01171875h, 0.013671875h,
    0.015625h, 0.017578125h, 0.01953125h, 0.021484375h, 0.0234375h, 0.025390625h, 0.02734375h, 0.029296875h,
    0.03125h, 0.03515625h, 0.0390625h, 0.04296875h, 0.046875h, 0.05078125h, 0.0546875h, 0.05859375h,
    0.0625h, 0.0703125h, 0.078125h, 0.0859375h, 0.09375h, 0.1015625h, 0.109375h, 0.1171875h,
    0.125h, 0.140625h, 0.15625h, 0.171875h, 0.1875h, 0.203125h, 0.21875h, 0.234375h,
    0.25h, 0.28125h, 0.3125h, 0.34375h, 0.375h, 0.40625h, 0.4375h, 0.46875h,
    0.5h, 0.5625h, 0.625h, 0.6875h, 0.75h, 0.8125h, 0.875h, 0.9375h,
    1.0h, 1.125h, 1.25h, 1.375h, 1.5h, 1.625h, 1.75h, 1.875h,
    2.0h, 2.25h, 2.5h, 2.75h, 3.0h, 3.25h, 3.5h, 3.75h,
    4.0h, 4.5h, 5.0h, 5.5h, 6.0h, 6.5h, 7.0h, 7.5h,
    8.0h, 9.0h, 10.0h, 11.0h, 12.0h, 13.0h, 14.0h, 15.0h,
    16.0h, 18.0h, 20.0h, 22.0h, 24.0h, 26.0h, 28.0h, 30.0h,
    32.0h, 36.0h, 40.0h, 44.0h, 48.0h, 52.0h, 56.0h, 60.0h,
    64.0h, 72.0h, 80.0h, 88.0h, 96.0h, 104.0h, 112.0h, 120.0h,
    128.0h, 144.0h, 160.0h, 176.0h, 192.0h, 208.0h, 224.0h, 240.0h,
    256.0h, 288.0h, 320.0h, 352.0h, 384.0h, 416.0h, 448.0h, 0.0h,
};

inline half e4m3_signed_f16(uchar b) {
    const ushort mag = as_type<ushort>(kUE4M3H[b & 0x7Fu]);
    const ushort bits = ushort(mag | ushort((uint(b) & 0x80u) << 8u));
    return as_type<half>(bits);
}

// Prescaled UE8M0: half(2^(b - 127) * 256) = 2^(b - 119) to avoid FP16 subnormal loss; fold * (1/256) in FP32!
inline half ue8m0_prescale256_h(uchar b) {
    if (b >= 105u && b <= 134u) {
        return as_type<half>(ushort((uint(b) - 104u) << 10u));
    }
    if (b == 255u) return half(0.0h);
    const float sc = (b == 0u) ? as_type<float>(0x00400000u) : as_type<float>(uint(b) << 23u);
    return half(sc * 256.0f);
}

inline void decode_nvfp4_8_to_f16_vec(uint wv, half sc, threadgroup half* dst) {
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(kE2M1H[wv & 0xFu], kE2M1H[(wv >> 4u) & 0xFu],
                  kE2M1H[(wv >> 8u) & 0xFu], kE2M1H[(wv >> 12u) & 0xFu]) * sc;
    d4[1] = half4(kE2M1H[(wv >> 16u) & 0xFu], kE2M1H[(wv >> 20u) & 0xFu],
                  kE2M1H[(wv >> 24u) & 0xFu], kE2M1H[wv >> 28u]) * sc;
}

inline void decode_mxfp8_8_to_f16_vec(uint2 wv, half sc, threadgroup half* dst) {
    const uchar4 b0 = as_type<uchar4>(wv.x);
    const uchar4 b1 = as_type<uchar4>(wv.y);
    threadgroup half4* d4 = reinterpret_cast<threadgroup half4*>(dst);
    d4[0] = half4(e4m3_signed_f16(b0.x), e4m3_signed_f16(b0.y),
                  e4m3_signed_f16(b0.z), e4m3_signed_f16(b0.w)) * sc;
    d4[1] = half4(e4m3_signed_f16(b1.x), e4m3_signed_f16(b1.y),
                  e4m3_signed_f16(b1.z), e4m3_signed_f16(b1.w)) * sc;
}

// Exact branchless unsigned E4M3FN (NVFP4 block scale, sign bit ignored, 0x7F -> 0.0f).
// E4M3FN: 4-bit exponent bias 7, 3-bit mantissa.
inline float e4m3_unsigned_scale(uchar byte_val) {
    const uint v = uint(byte_val) & 0x7Fu;
    const uint e = v >> 3u;
    const uint m = v & 7u;
    const float norm = as_type<float>(((e + 120u) << 23u) | (m << 20u));
    const float sub = float(m) * (1.0f / 512.0f);
    const float val = (e == 0u) ? sub : norm;
    return (v == 0u || v == 0x7Fu) ? 0.0f : val;
}

// Exact branchless signed E4M3FN (MXFP8 weight code: finite-only, bias 7, 0x7F / 0xFF -> 0).
inline float e4m3_signed_val(uchar byte_val) {
    const uint s = uint(byte_val) & 0x80u;
    const uint v = uint(byte_val) & 0x7Fu;
    const uint e = v >> 3u;
    const uint m = v & 7u;
    const float norm = as_type<float>((s << 24u) | ((e + 120u) << 23u) | (m << 20u));
    const float sub_mag = float(m) * (1.0f / 512.0f);
    const float sub = s ? -sub_mag : sub_mag;
    const float val = (e == 0u) ? sub : norm;
    return (v == 0u || v == 0x7Fu) ? 0.0f : val;
}

// Exact branchless UE8M0 scale: 2^(byte - 127), 255 -> 0.0f.
inline float ue8m0_scale(uchar byte_val) {
    const uint s = uint(byte_val);
    const float f = (s == 0u) ? as_type<float>(0x00400000u) : as_type<float>(s << 23u);
    return (s == 255u) ? 0.0f : f;
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + exp(-x));
}

// Exact Inkling-2-Mini softcapped SwiGLU:
// h = (cg * tanh(g / cg)) * sigmoid(g) * (cu * tanh(u / cu))
inline float swiglu_softcap_f32(float g, float u, float cg, float cu) {
    const float g_cap = cg * tanh(g / cg);
    const float u_cap = cu * tanh(u / cu);
    return (g_cap * sigmoid_f32(g)) * u_cap;
}

inline float2 bf16x2_to_f32(uint packed) {
    return float2(as_type<float>(packed << 16u), as_type<float>(packed & 0xFFFF0000u));
}

inline float tau_log_scale(int pos, float log_floor, float log_alpha) {
    const float ratio = max(float(pos + 1) / log_floor, 1.0f);
    return 1.0f + log_alpha * log(ratio);
}

// Tree-aware & linear sconv4 input lookup for channel c at lag j in {0, 1, 2, 3}.
// parent_row[r] == -1 => parent is committed position pos[r] - 1 in ring.
// For linear sequences parent_row[r] = r - 1 (with parent_row[0] = -1).
inline float sconv_lookup(device const float* batch_data, uint ld,
                          device const float* ring, uint ring_w,
                          device const int* pos_buf, device const int* parent_buf,
                          uint r, uint j, uint c) {
    int cur = int(r);
    for (uint step = 0u; step < j; ++step) {
        if (cur < 0) break;
        cur = parent_buf[cur];
    }
    if (cur >= 0) {
        return batch_data[ulong(cur) * ld + c];
    }
    const int p = pos_buf[r] - int(j);
    if (p < 0) return 0.0f;
    return ring[ulong(uint(p) % kConvRing) * ring_w + c];
}
