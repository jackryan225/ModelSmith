#import "metal_runtime.hpp"

#import <Foundation/Foundation.h>
#include <IOKit/IOKitLib.h>

#include <algorithm>
#include <unistd.h>

namespace inkling2 {
namespace {

uint32_t query_gpu_core_count(uint64_t registry_id) noexcept {
    uint32_t count = 0;
    auto read_prop = [&](io_registry_entry_t entry) {
        if (!entry) return false;
        CFTypeRef val = IORegistryEntryCreateCFProperty(entry, CFSTR("gpu-core-count"), kCFAllocatorDefault, 0);
        if (val) {
            int64_t n = 0;
            if (CFGetTypeID(val) == CFNumberGetTypeID() &&
                CFNumberGetValue(static_cast<CFNumberRef>(val), kCFNumberSInt64Type, &n) &&
                n > 0 && n <= 4096) {
                count = static_cast<uint32_t>(n);
            }
            CFRelease(val);
        }
        return count != 0;
    };
    io_registry_entry_t entry = IOServiceGetMatchingService(kIOMainPortDefault, IORegistryEntryIDMatching(registry_id));
    for (int depth = 0; entry && depth < 4 && !read_prop(entry); ++depth) {
        io_registry_entry_t parent = MACH_PORT_NULL;
        if (IORegistryEntryGetParentEntry(entry, kIOServicePlane, &parent) != KERN_SUCCESS) {
            parent = MACH_PORT_NULL;
        }
        IOObjectRelease(entry);
        entry = parent;
    }
    if (entry) IOObjectRelease(entry);
    if (!count) {
        io_registry_entry_t accel = IOServiceGetMatchingService(kIOMainPortDefault, IOServiceMatching("IOAccelerator"));
        if (accel) {
            read_prop(accel);
            IOObjectRelease(accel);
        }
    }
    return count;
}

std::string ns_str(NSString* s) {
    if (!s) return {};
    const char* p = s.UTF8String;
    return p ? std::string(p) : std::string{};
}

}  // namespace

bool MetalRuntime::device_supports_metal4() noexcept {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) return false;
#if defined(__MAC_26_0)
        if (@available(macOS 26.0, *)) {
            return [dev supportsFamily:MTLGPUFamilyMetal4];
        }
#endif
        return false;
    }
}

MetalRuntime::~MetalRuntime() {
    if (residency_set_ && queue_) {
        [queue_ removeResidencySet:residency_set_];
    }
    resident_allocs_.clear();
    pipelines_.clear();
    residency_set_ = nil;
    library_ = nil;
    queue_ = nil;
    device_ = nil;
}

bool MetalRuntime::init(const std::string& metallib_path, std::string& err) {
    @autoreleasepool {
        device_ = MTLCreateSystemDefaultDevice();
        if (!device_) {
            err = "MTLCreateSystemDefaultDevice() returned nil";
            return false;
        }
        gpu_cores_ = query_gpu_core_count(device_.registryID);
        max_buffer_len_ = static_cast<uint64_t>(device_.maxBufferLength);

        queue_ = [device_ newCommandQueue];
        if (!queue_) {
            err = "failed to create Metal command queue";
            return false;
        }

        NSError* error = nil;
        NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:metallib_path.c_str()]];
        library_ = [device_ newLibraryWithURL:url error:&error];
        if (!library_) {
            err = "failed to load metallib '" + metallib_path + "': " +
                  (error ? ns_str(error.localizedDescription) : "unknown");
            return false;
        }

        MTLResidencySetDescriptor* rdesc = [[MTLResidencySetDescriptor alloc] init];
        rdesc.label = @"inkling2-residency";
        rdesc.initialCapacity = 512;
        residency_set_ = [device_ newResidencySetWithDescriptor:rdesc error:&error];
        if (!residency_set_) {
            err = "failed to create MTLResidencySet: " +
                  (error ? ns_str(error.localizedDescription) : "unknown");
            return false;
        }
        [queue_ addResidencySet:residency_set_];
        return true;
    }
}

std::string MetalRuntime::device_name() const {
    if (!device_) return "none";
    return ns_str(device_.name);
}

id<MTLComputePipelineState> MetalRuntime::pipeline(const std::string& name, std::string& err) {
    auto it = pipelines_.find(name);
    if (it != pipelines_.end()) return it->second;

    @autoreleasepool {
        NSString* fn_name = [NSString stringWithUTF8String:name.c_str()];
        id<MTLFunction> fn = [library_ newFunctionWithName:fn_name];
        if (!fn) {
            err = "Metal kernel function not found: " + name;
            return nil;
        }
        NSError* error = nil;
        id<MTLComputePipelineState> pso = [device_ newComputePipelineStateWithFunction:fn error:&error];
        if (!pso) {
            err = "failed to compile Metal pipeline '" + name + "': " +
                  (error ? ns_str(error.localizedDescription) : "unknown");
            return nil;
        }
        pipelines_.emplace(name, pso);
        return pso;
    }
}

id<MTLBuffer> MetalRuntime::alloc_shared(uint64_t bytes, const char* label, std::string& err) {
    const uint64_t sz = std::max<uint64_t>(bytes, 64u);
    id<MTLBuffer> buf = [device_ newBufferWithLength:static_cast<NSUInteger>(sz)
                                             options:MTLResourceStorageModeShared];
    if (!buf) {
        err = std::string("failed to allocate shared MTLBuffer (") + label + ", " +
              std::to_string(sz) + " bytes)";
        return nil;
    }
    if (label) buf.label = [NSString stringWithUTF8String:label];
    if (residency_set_) {
        [residency_set_ addAllocation:buf];
        resident_allocs_.push_back(buf);
    }
    return buf;
}

id<MTLBuffer> MetalRuntime::wrap_nocopy(void* page_aligned_ptr, uint64_t page_aligned_bytes,
                                        const char* label, std::string& err) {
    const uint64_t ps = static_cast<uint64_t>(sysconf(_SC_PAGESIZE));
    if ((reinterpret_cast<uintptr_t>(page_aligned_ptr) % ps) != 0 || (page_aligned_bytes % ps) != 0) {
        err = "wrap_nocopy requires page-aligned address and length";
        return nil;
    }
    if (page_aligned_bytes > max_buffer_len_) {
        err = "wrap_nocopy length (" + std::to_string(page_aligned_bytes) +
              ") exceeds device.maxBufferLength (" + std::to_string(max_buffer_len_) + ")";
        return nil;
    }
    id<MTLBuffer> buf = [device_ newBufferWithBytesNoCopy:page_aligned_ptr
                                                   length:static_cast<NSUInteger>(page_aligned_bytes)
                                                  options:MTLResourceStorageModeShared
                                              deallocator:nil];
    if (!buf) {
        err = std::string("newBufferWithBytesNoCopy failed for ") + (label ? label : "buffer");
        return nil;
    }
    if (label) buf.label = [NSString stringWithUTF8String:label];
    if (residency_set_) {
        [residency_set_ addAllocation:buf];
        resident_allocs_.push_back(buf);
    }
    return buf;
}

bool MetalRuntime::commit_residency(std::string& err) {
    if (!residency_set_) return true;
    [residency_set_ commit];
    (void)err;
    return true;
}

}  // namespace inkling2
