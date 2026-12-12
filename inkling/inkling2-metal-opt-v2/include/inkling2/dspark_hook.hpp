#pragma once

#include "inkling2/config.hpp"

#include <array>
#include <cstdint>
#include <vector>

namespace inkling2 {

// Zero-copy Metal GPU buffer descriptor exposed to Wave 5B DSpark drafter (W5-07).
// Contains 4 contiguous FP32 tap planes matching mtp_config.target_layer_ids = [5, 23, 41, 48]:
//   slot 0: input hidden state to virtual visit 5  (layer 5, pass 0)
//   slot 1: input hidden state to virtual visit 23 (layer 11, pass 1)
//   slot 2: input hidden state to virtual visit 41 (layer 17, pass 2)
//   slot 3: final RMS-normed hidden state after virtual visit 47 (layer 23 + attn_res + norm)
// Layout: [4][max_tap_rows][2304] float32 in MTLResourceStorageModeShared.
struct DsparkTapBufferView {
    void* mtl_buffer = nullptr;          // Bridged id<MTLBuffer> (non-owning)
    float* cpu_ptr = nullptr;            // Direct unified-memory pointer
    uint32_t max_rows = 0;               // Stride in rows between tap planes
    uint32_t hidden_size = kHiddenSize;  // 2304
    uint32_t valid_rows = 0;             // Number of rows populated by last forward/verify
    std::array<uint64_t, 4> plane_byte_offsets = {0, 0, 0, 0};
    std::array<int, 4> target_layer_ids = kDsparkTargetLayers;
};

// Speculative verification request for M = 1..32 candidate tokens (linear chain OR branching tree).
struct VerifyBatchRequest {
    const int32_t* tokens = nullptr;        // [num_tokens]
    int32_t num_tokens = 0;                 // 1 <= num_tokens <= 32
    int32_t base_pos = 0;                   // Committed KV length prior to this batch

    // Optional tree topology (if nullptr, linear chain pos[r] = base_pos + r, parent[r] = r - 1):
    const int32_t* positions = nullptr;     // [num_tokens] absolute position of each tree node
    const int32_t* parent_row = nullptr;    // [num_tokens] parent index in [0..num_tokens-1], or -1 for committed base_pos-1
    const uint64_t* tree_mask = nullptr;    // [num_tokens] bit j=1 => node r attends to candidate node j (including j=r)

    bool want_logits = false;               // Copy [num_tokens][kVocabSize] FP32 logits to VerifyBatchResult::logits
    bool zero_copy_logits = false;          // If want_logits, expose zero-copy pointer (logits_ptr) without memcpy!
    float sparse_logit_window = 0.0f;       // If > 0 and want_logits, extract sparse (id, val) >= max - window on GPU!
    bool capture_dspark_taps = true;        // Populate DsparkTapBufferView on GPU for all num_tokens rows
    bool auto_commit_linear = true;         // When tree_mask == nullptr, advance committed_pos += num_tokens immediately
};

struct SparseLogitsView {
    const int32_t* ids = nullptr;           // [num_tokens][max_per_row]
    const float* vals = nullptr;            // [num_tokens][max_per_row]
    const uint32_t* counts = nullptr;       // [num_tokens] (if > max_per_row, caller falls back to logits_ptr)
    uint32_t max_per_row = 0;
};

struct VerifyBatchResult {
    std::vector<int32_t> argmax_tokens;     // [num_tokens] greedy argmax token for each verified row
    std::vector<float> argmax_logits;       // [num_tokens] max logit per row
    std::vector<float> logits;              // [num_tokens * kVocabSize] populated iff req.want_logits && !req.zero_copy_logits
    const float* logits_ptr = nullptr;      // Zero-copy [num_tokens * kVocabSize] pointer (valid until next forward)
    SparseLogitsView sparse_logits;         // Populated iff req.want_logits && req.sparse_logit_window > 0
    DsparkTapBufferView taps;               // GPU/unified-memory tap view populated iff req.capture_dspark_taps
    double gpu_ms = 0.0;                    // Wall-to-completion GPU command buffer time (ms)
    double cpu_encode_ms = 0.0;             // Host command buffer encoding overhead (ms)
};

}  // namespace inkling2
