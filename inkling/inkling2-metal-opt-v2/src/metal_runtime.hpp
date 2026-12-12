#pragma once

#import <Metal/Metal.h>

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace inkling2 {

class MetalRuntime {
public:
    MetalRuntime() = default;
    ~MetalRuntime();

    bool init(const std::string& metallib_path, std::string& err);
    static bool device_supports_metal4() noexcept;

    id<MTLDevice> device() const noexcept { return device_; }
    id<MTLCommandQueue> queue() const noexcept { return queue_; }
    std::string device_name() const;
    uint32_t gpu_core_count() const noexcept { return gpu_cores_; }
    uint64_t max_buffer_length() const noexcept { return max_buffer_len_; }

    id<MTLComputePipelineState> pipeline(const std::string& name, std::string& err);

    // Allocate shared unified-memory Metal buffer and register with residency set.
    id<MTLBuffer> alloc_shared(uint64_t bytes, const char* label, std::string& err);

    // Wrap an existing page-aligned mmap region zero-copy (no copy, no dealloc) and register with residency set.
    id<MTLBuffer> wrap_nocopy(void* page_aligned_ptr, uint64_t page_aligned_bytes,
                              const char* label, std::string& err);

    // Commit current residency set to the command queue (must be called after allocations).
    bool commit_residency(std::string& err);

private:
    id<MTLDevice> device_ = nil;
    id<MTLCommandQueue> queue_ = nil;
    id<MTLLibrary> library_ = nil;
    id<MTLResidencySet> residency_set_ = nil;
    uint32_t gpu_cores_ = 0;
    uint64_t max_buffer_len_ = 0;
    std::unordered_map<std::string, id<MTLComputePipelineState>> pipelines_;
    std::vector<id<MTLAllocation>> resident_allocs_;
};

}  // namespace inkling2
