#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace inkling2 {

// Fixed Inkling-2-Mini architectural constants matching config.json.
inline constexpr int kHiddenSize = 2304;
inline constexpr int kNumPhysicalLayers = 24;
inline constexpr int kNumVirtualLayers = 48;
inline constexpr int kVocabSizePadded = 201024;
inline constexpr int kVocabSize = 200058;
inline constexpr int kNumHeads = 24;
inline constexpr int kNumKvHeads = 8;
inline constexpr int kHeadDim = 128;
inline constexpr int kGqaGroup = kNumHeads / kNumKvHeads;  // 3
inline constexpr int kDRel = 16;
inline constexpr int kRelExtent = 1024;
inline constexpr int kSlidingWindow = 1024;
inline constexpr int kSConvK = 4;
inline constexpr int kConvRing = 64;   // >= max_verify_rows (32) + kSConvK - 1
inline constexpr int kAttnResBlock = 6;
inline constexpr int kMaxAttnResStates = 6;
inline constexpr int kNumExperts = 128;
inline constexpr int kTopK = 8;
inline constexpr int kIntermediateSize = 1152;
inline constexpr int kLoopStart = 6;
inline constexpr int kLoopEnd = 18;
inline constexpr int kLoopCoreLayers = kLoopEnd - kLoopStart;  // 12
inline constexpr int kLoopPasses = 3;
inline constexpr int kGateRank = 64;
inline constexpr int kEosTokenId = 200006;
inline constexpr int kPadTokenId = 199999;
inline constexpr int kBosTokenId = 200028;

inline constexpr float kRmsNormEps = 1.0e-6f;
inline constexpr float kQkL2Clip = 22.627416997969522f;
inline constexpr float kRelL2Clip = 8.0f;
inline constexpr float kLogScaleFloor = 8192.0f;
inline constexpr float kLogScaleAlpha = 0.1f;
inline constexpr float kRouteScale = 8.0f;
inline constexpr float kMlpGateSoftcap = 4.0f;
inline constexpr float kMlpUpSoftcap = 25.0f;
inline constexpr float kFinalLogitSoftcap = 30.0f;

// DSpark speculative target layers: inputs to visits 5, 23, 41, plus final normed hidden state (48).
inline constexpr std::array<int, 4> kDsparkTargetLayers = {5, 23, 41, 48};

inline constexpr bool is_full_attention_layer(int physical_layer) noexcept {
    return physical_layer == 5 || physical_layer == 11 || physical_layer == 17 || physical_layer == 23;
}

inline constexpr bool is_mxfp8_expert_layer(int physical_layer) noexcept {
    return physical_layer >= 20;
}

inline constexpr bool is_loop_core_layer(int physical_layer) noexcept {
    return physical_layer >= kLoopStart && physical_layer < kLoopEnd;
}

inline constexpr bool is_attn_res_boundary(int physical_layer) noexcept {
    return (physical_layer % kAttnResBlock) == 0;
}

enum class RoleBuf : uint8_t {
    X0 = 0,
    Pre = 1,
    I12a = 2,
    I12b = 3,
    BankOut = 4,
    I18 = 5,
    H0 = 6,
    H1 = 7,
    Count = 8,
};

struct VirtualStep {
    int visit = 0;         // 0..47
    int layer = 0;         // physical layer 0..23
    int pass = 0;          // 0 outside loop or first core pass; 1, 2 for core passes 2, 3
    int slot = 0;          // unique cache slot 0..47
    RoleBuf hid = RoleBuf::X0;
    RoleBuf out = RoleBuf::H0;
    int n_blocks = 0;
    RoleBuf blocks[kMaxAttnResStates] = {};
    bool has_msgs = false;
    RoleBuf bank[2] = {};
    int tap_slot = -1;     // 0, 1, 2 if this visit's input feeds DSpark target_layer_ids[0..2]
};

struct WalkPlan {
    std::vector<VirtualStep> steps;
    RoleBuf final_hid = RoleBuf::H0;
    int n_blocks = 0;
    RoleBuf blocks[kMaxAttnResStates] = {};
};

inline WalkPlan build_inkling2_walk() {
    WalkPlan w;
    std::vector<std::array<int, 3>> visits;  // {layer, pass, slot}
    visits.reserve(kNumVirtualLayers);
    int slot = 0;
    for (int l = 0; l < kLoopStart; ++l) visits.push_back({l, 0, slot++});
    for (int p = 0; p < kLoopPasses; ++p) {
        for (int l = kLoopStart; l < kLoopEnd; ++l) {
            visits.push_back({l, p, slot++});
        }
    }
    for (int l = kLoopEnd; l < kNumPhysicalLayers; ++l) visits.push_back({l, 0, slot++});

    std::vector<RoleBuf> blocks;
    std::vector<RoleBuf> pre_blocks;
    RoleBuf hid = RoleBuf::X0;
    auto mid_buf = [](int pass) -> RoleBuf { return (pass % 2) ? RoleBuf::I12b : RoleBuf::I12a; };

    w.steps.reserve(visits.size());
    for (size_t i = 0; i < visits.size(); ++i) {
        const int l = visits[i][0];
        const int p = visits[i][1];
        const int sl = visits[i][2];
        if (l == kLoopStart) {
            if (p == 0) pre_blocks = blocks;
            else blocks = pre_blocks;
        }
        VirtualStep s;
        s.visit = static_cast<int>(i);
        s.layer = l;
        s.pass = p;
        s.slot = sl;
        s.hid = hid;
        s.n_blocks = static_cast<int>(blocks.size());
        for (int b = 0; b < s.n_blocks; ++b) s.blocks[b] = blocks[static_cast<size_t>(b)];
        if (p > 0) {
            s.has_msgs = true;
            s.bank[0] = mid_buf(p - 1);
            s.bank[1] = RoleBuf::BankOut;
        }
        const bool has_next = (i + 1 < visits.size());
        const int nl = has_next ? visits[i + 1][0] : -1;
        const int np = has_next ? visits[i + 1][1] : -1;
        if (has_next && nl == kLoopStart) {
            s.out = (np == 0) ? RoleBuf::Pre : RoleBuf::BankOut;
        } else if (has_next && nl == kLoopStart + kAttnResBlock) {
            s.out = mid_buf(np);
        } else if (has_next && nl == kLoopEnd) {
            s.out = RoleBuf::I18;
        } else {
            s.out = (hid == RoleBuf::H0) ? RoleBuf::H1 : RoleBuf::H0;
        }
        for (int k = 0; k < 3; ++k) {
            if (kDsparkTargetLayers[static_cast<size_t>(k)] == s.visit) {
                s.tap_slot = k;
            }
        }
        w.steps.push_back(s);
        if (is_attn_res_boundary(l)) blocks.push_back(hid);
        hid = (has_next && nl == kLoopStart) ? RoleBuf::Pre : s.out;
    }
    w.final_hid = hid;
    w.n_blocks = static_cast<int>(blocks.size());
    for (int b = 0; b < w.n_blocks; ++b) w.blocks[b] = blocks[static_cast<size_t>(b)];
    return w;
}

}  // namespace inkling2
