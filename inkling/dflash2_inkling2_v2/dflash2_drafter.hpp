#pragma once

#include "inkling2/dspark_hook.hpp"

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace inkling2 {

struct DFlash2Config {
    std::string dflash2_dir;              // Directory containing incoai/Inkling-2-Mini-DFlash2 (config.json, model.safetensors)
    std::string target_safetensors_path;  // Target model-00001-of-00001.safetensors (for embed, embed_norm, unembed)
    std::string metallib_path;            // Path to dflash2_kernels.metallib
    void* mtl_device = nullptr;           // Optional shared id<MTLDevice>
    void* mtl_command_queue = nullptr;    // Optional shared id<MTLCommandQueue>
    bool use_embed_norm = true;           // Apply target model.llm.embed_norm (InklingNormedEmbedding)
    bool exact_head_bf16 = false;         // Bypass 2-bit screen and run exact BF16 unembed over all 200058 tokens (diagnostic)
    int quant_mode = 2;                   // 0 = Q6G64 (fused+SK), 1 = Hybrid MLP Q4G64, 2 = Backbone Q4G64 (Q6 fc/kv/conv), 3 = Full Q4G64
    int shortlist_k = 640;                // 320, 640 or 1280 candidates/row from 2-bit screen
    bool force_metal3 = false;            // Force Metal 3.2 simdgroup_matrix metallib even on Metal 4 GPUs
};

struct DFlash2DraftResult {
    std::array<int32_t, 7> tokens{};      // Selected 7-token linear chain
    std::array<float, 7> probs{};         // Selector softmax prob of each chosen token along path
    int32_t cand_ids[7][16]{};            // Top-16 candidate token IDs per draft slot
    float edge_scores[7][16][16]{};       // Post-softcap scores S[p][j][k] (p=0 uses j=0 for anchor)
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
};

struct DFlash2TreeResult {
    int num_nodes = 0;                    // Total nodes including root (anchor) at index 0
    std::vector<int32_t> tokens;          // [num_nodes]
    std::vector<int32_t> positions;       // [num_nodes]
    std::vector<int32_t> parent_row;      // [num_nodes], root = -1
    std::vector<uint64_t> tree_mask;      // [num_nodes]
    std::vector<int32_t> depth;           // [num_nodes], root = 0
    std::vector<float> node_prob;         // [num_nodes], cumulative path probability
    double gpu_ms = 0.0;
    double wall_ms = 0.0;
};

class DFlash2Drafter {
public:
    DFlash2Drafter();
    ~DFlash2Drafter();

    DFlash2Drafter(const DFlash2Drafter&) = delete;
    DFlash2Drafter& operator=(const DFlash2Drafter&) = delete;

    bool init(const DFlash2Config& cfg, std::string& err);
    void reset();

    // Commit `num_rows` target feature rows from Engine::dspark_tap_view() starting at `start_pos`.
    // If `row_indices != nullptr`, gathers tap row `row_indices[i]` for i in [0..num_rows-1].
    bool commit_target_features_gpu(const DsparkTapBufferView& taps,
                                    int start_pos,
                                    int num_rows,
                                    const int* row_indices,
                                    std::string& err);

    // Run full 5-layer DFlash2 block-8 draft + top-16 + rank-256 selector lattice.
    // Returns linear greedy/sampled path AND full 7x16x16 lattice in `out`.
    bool draft_block(int anchor_token,
                     int anchor_pos,
                     DFlash2DraftResult& out,
                     std::string& err,
                     float sel_temp = 1.0f);

    // Build a best-first branching tree of up to `max_nodes` (<= 32) directly from the DFlash2
    // 7x16x16 transition lattice (anchor at node 0, up to depth 7).
    static DFlash2TreeResult build_tree_from_lattice(int anchor_token,
                                                     int anchor_pos,
                                                     const DFlash2DraftResult& draft,
                                                     int max_nodes = 8,
                                                     float temp = 1.0f,
                                                     int max_branch = 4);

    size_t gpu_memory_bytes() const noexcept;
    double init_ms() const noexcept;
    double last_commit_ms() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace inkling2
