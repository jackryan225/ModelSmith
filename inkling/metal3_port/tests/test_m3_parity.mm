// Comprehensive Metal 3.2 (simdgroup_matrix) vs Metal 4 (NAX matmul2d)
// Numerical Parity & GPU Efficiency Ratio Verification Harness.
// Covers all 28 ported kernels across inkling2_m3.metallib (20) and dflash2_kernels_m3.metallib (8).

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <sys/file.h>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "abi/kernel_abi.h"
#include "dflash2_abi.h"

namespace {

// RAII /tmp/modelsmith_gpu.lock guard
struct GpuLock {
    int fd = -1;
    GpuLock() {
        fd = ::open("/tmp/modelsmith_gpu.lock", O_CREAT | O_RDWR, 0666);
        if (fd >= 0) {
            ::flock(fd, LOCK_EX);
        }
    }
    ~GpuLock() {
        if (fd >= 0) {
            ::flock(fd, LOCK_UN);
            ::close(fd);
        }
    }
};

// BF16 / FP16 conversion helpers
inline uint16_t f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline float bf16_to_f32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline uint16_t f32_to_f16(float f) {
    __fp16 h = static_cast<__fp16>(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

struct ParityStats {
    double max_abs = 0.0;
    double cos_sim = 1.0;
    double rel_rms = 0.0;
    size_t count = 0;
};

ParityStats compare_f32(const float* a, const float* b, size_t n) {
    double max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = double(a[i]);
        double vb = double(b[i]);
        double d = std::fabs(va - vb);
        if (d > max_abs) max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff2 += d * d;
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    double cos_sim = (denom > 1e-20) ? (dot / denom) : 1.0;
    double rel_rms = (nb > 1e-20) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    return {max_abs, cos_sim, rel_rms, n};
}

ParityStats compare_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
    double max_abs = 0.0;
    double dot = 0.0, na = 0.0, nb = 0.0, diff2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        double va = double(bf16_to_f32(a[i]));
        double vb = double(bf16_to_f32(b[i]));
        double d = std::fabs(va - vb);
        if (d > max_abs) max_abs = d;
        dot += va * vb;
        na += va * va;
        nb += vb * vb;
        diff2 += d * d;
    }
    double denom = std::sqrt(na) * std::sqrt(nb);
    double cos_sim = (denom > 1e-20) ? (dot / denom) : 1.0;
    double rel_rms = (nb > 1e-20) ? std::sqrt(diff2 / nb) : std::sqrt(diff2);
    return {max_abs, cos_sim, rel_rms, n};
}

id<MTLLibrary> load_lib(id<MTLDevice> dev, const char* path) {
    NSError* err = nil;
    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:path]];
    id<MTLLibrary> lib = [dev newLibraryWithURL:url error:&err];
    if (!lib) {
        std::fprintf(stderr, "FATAL: failed to load %s: %s\n", path,
                     err ? err.localizedDescription.UTF8String : "unknown");
        std::exit(1);
    }
    return lib;
}

id<MTLComputePipelineState> load_pso(id<MTLDevice> dev, id<MTLLibrary> lib, const char* name) {
    id<MTLFunction> fn = [lib newFunctionWithName:[NSString stringWithUTF8String:name]];
    if (!fn) {
        std::fprintf(stderr, "FATAL: missing kernel %s\n", name);
        std::exit(1);
    }
    NSError* err = nil;
    id<MTLComputePipelineState> pso = [dev newComputePipelineStateWithFunction:fn error:&err];
    if (!pso) {
        std::fprintf(stderr, "FATAL: failed to build PSO %s: %s\n", name,
                     err ? err.localizedDescription.UTF8String : "unknown");
        std::exit(1);
    }
    return pso;
}

id<MTLBuffer> make_buf(id<MTLDevice> dev, size_t bytes) {
    size_t sz = std::max<size_t>(bytes, 64);
    id<MTLBuffer> b = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    if (!b) {
        std::fprintf(stderr, "FATAL: failed to allocate %zu bytes\n", sz);
        std::exit(1);
    }
    std::memset(b.contents, 0, sz);
    return b;
}

// Measures median GPU kernel execution time in milliseconds using Metal GPU timestamps.
template <typename EncodeFn>
double bench_gpu_ms(id<MTLCommandQueue> queue, EncodeFn&& encode, int warmup = 6, int iters = 20) {
    for (int i = 0; i < warmup; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    std::vector<double> times;
    times.reserve(iters);
    for (int i = 0; i < iters; ++i) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            encode(enc);
            [enc endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            double ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            times.push_back(ms);
        }
    }
    std::sort(times.begin(), times.end());
    return times[times.size() / 2];
}

struct SummaryRow {
    std::string name;
    std::string shape;
    double max_abs;
    double cos_sim;
    double m4_ms;
    double m3_ms;
    bool passed;
};

std::vector<SummaryRow> g_rows;
int g_failures = 0;

void record(const std::string& name, const std::string& shape,
            double max_abs, double cos_sim, double m4_ms, double m3_ms,
            double tol_abs = 1e-3, double tol_cos = 0.99999) {
    bool ok = (max_abs <= tol_abs) && (cos_sim >= tol_cos);
    if (!ok) ++g_failures;
    double ratio = (m4_ms > 1e-9) ? (m3_ms / m4_ms) : 0.0;
    double eff = (m3_ms > 1e-9) ? (100.0 * m4_ms / m3_ms) : 0.0;
    std::printf("%-36s | %-18s | max=%8.2e | cos=%.7f | M4=%7.3fms | M3=%7.3fms | ratio=%5.2fx (%5.1f%%) | %s\n",
                name.c_str(), shape.c_str(), max_abs, cos_sim, m4_ms, m3_ms, ratio, eff,
                ok ? "PASS" : "FAIL");
    std::fflush(stdout);
    g_rows.push_back({name, shape, max_abs, cos_sim, m4_ms, m3_ms, ok});
}

void fill_bf16_rand(id<MTLBuffer> buf, size_t n, uint32_t seed, float scale = 0.25f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    uint16_t* p = static_cast<uint16_t*>(buf.contents);
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_bf16(dist(rng));
}

void fill_f32_rand(id<MTLBuffer> buf, size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    float* p = static_cast<float*>(buf.contents);
    for (size_t i = 0; i < n; ++i) p[i] = dist(rng);
}

void fill_f16_rand(id<MTLBuffer> buf, size_t n, uint32_t seed, float scale = 0.5f) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, scale);
    uint16_t* p = static_cast<uint16_t*>(buf.contents);
    for (size_t i = 0; i < n; ++i) p[i] = f32_to_f16(dist(rng));
}

void fill_q8_acts(id<MTLBuffer> q8_buf, id<MTLBuffer> sc_buf, uint32_t rows, uint32_t K, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_int_distribution<int> qdist(-120, 120);
    std::uniform_real_distribution<float> sdist(0.005f, 0.03f);
    int8_t* q = static_cast<int8_t*>(q8_buf.contents);
    float* sc = static_cast<float*>(sc_buf.contents);
    for (size_t i = 0; i < size_t(rows) * K; ++i) q[i] = int8_t(qdist(rng));
    uint32_t ng = K / 64u;
    for (size_t i = 0; i < size_t(rows) * ng; ++i) sc[i] = sdist(rng);
}

}  // namespace

int main(int argc, char** argv) {
    GpuLock gpu_lock;
    @autoreleasepool {
        if (argc < 5) {
            std::fprintf(stderr,
                         "Usage: %s <inkling2_m4.metallib> <inkling2_m3.metallib> "
                         "<dflash2_m4.metallib> <dflash2_m3.metallib>\n", argv[0]);
            return 2;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            std::fprintf(stderr, "FATAL: no Metal device\n");
            return 1;
        }
        bool has_m4 = [dev supportsFamily:MTLGPUFamilyMetal4];
        std::printf("Device: %s | supportsFamily(Metal4): %s\n",
                    dev.name.UTF8String, has_m4 ? "YES" : "NO");
        if (!has_m4) {
            std::fprintf(stderr, "ERROR: Reference parity test requires a Metal 4 GPU to run NAX reference.\n");
            return 1;
        }

        id<MTLCommandQueue> queue = [dev newCommandQueue];
        id<MTLLibrary> lib_ink_m4 = load_lib(dev, argv[1]);
        id<MTLLibrary> lib_ink_m3 = load_lib(dev, argv[2]);
        id<MTLLibrary> lib_df2_m4 = load_lib(dev, argv[3]);
        id<MTLLibrary> lib_df2_m3 = load_lib(dev, argv[4]);

        std::printf("=============================================================================================================================\n");
        std::printf("%-36s | %-18s | %-12s | %-13s | %-10s | %-10s | %-17s | %s\n",
                    "Kernel", "Shape", "MaxAbsDiff", "CosineSim", "Metal 4", "Metal 3", "M3/M4 Ratio", "Status");
        std::printf("=============================================================================================================================\n");

        // =====================================================================
        // PART 1: inkling2 BF16 Linear Kernels (5 kernels)
        // =====================================================================
        {
            const uint32_t K = 2304u;
            const uint32_t N_single = 2304u;
            const uint32_t max_M = 512u;
            id<MTLBuffer> x_buf = make_buf(dev, size_t(max_M) * K * 2);
            id<MTLBuffer> w_buf = make_buf(dev, size_t(N_single) * K * 2);
            id<MTLBuffer> y_m4 = make_buf(dev, size_t(max_M) * N_single * 4);
            id<MTLBuffer> y_m3 = make_buf(dev, size_t(max_M) * N_single * 4);
            fill_bf16_rand(x_buf, size_t(max_M) * K, 101, 0.2f);
            fill_bf16_rand(w_buf, size_t(N_single) * K, 102, 0.05f);

            // 1. bf16_gemm_nax_single (M = 1, 8, 64, 512 + tail N=24)
            auto p4 = load_pso(dev, lib_ink_m4, "bf16_gemm_nax_single");
            auto p3 = load_pso(dev, lib_ink_m3, "bf16_gemm_nax_single");
            for (uint32_t M : {1u, 8u, 64u, 512u}) {
                Bf16LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:w_buf offset:0 atIndex:1];
                        [enc setBuffer:out offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 63u) / 64u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("bf16_gemm_nax_single", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }
            // Tail test N=24 (wsink)
            {
                const uint32_t M = 64u, Nt = 24u;
                Bf16LinearParams p {M, Nt, K, Nt, 0u, 0u, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:w_buf offset:0 atIndex:1];
                        [enc setBuffer:out offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((Nt + 63u) / 64u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * Nt);
                record("bf16_gemm_nax_single", "M=64,N=24(tail)", st.max_abs, st.cos_sim, t4, t3);
            }

            // 2. bf16_gemm_nax_single_m16 (M = 1, 8, 16)
            p4 = load_pso(dev, lib_ink_m4, "bf16_gemm_nax_single_m16");
            p3 = load_pso(dev, lib_ink_m3, "bf16_gemm_nax_single_m16");
            for (uint32_t M : {1u, 8u, 16u}) {
                Bf16LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:w_buf offset:0 atIndex:1];
                        [enc setBuffer:out offset:0 atIndex:2];
                        [enc setBytes:&p length:sizeof(p) atIndex:3];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 63u) / 64u, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("bf16_gemm_nax_single_m16", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 3 & 4. bf16_gemm_nax_multiseg & bf16_gemm_nax_multiseg_m16
            // 6 segments: 3072, 384, 3072, 24 (into y0 ld=6552), 1056 (y1), 1056 (y2)
            const uint32_t seg_rows[6] = {3072u, 384u, 3072u, 24u, 1056u, 1056u};
            const uint32_t seg_col_off[6] = {0u, 3072u, 3456u, 6528u, 0u, 0u};
            const uint32_t seg_buf[6] = {0u, 0u, 0u, 0u, 1u, 2u};
            uint64_t total_w_rows = 0;
            uint32_t tile_start[6];
            uint32_t total_tiles = 0;
            uint64_t w_off[6];
            for (int s = 0; s < 6; ++s) {
                w_off[s] = total_w_rows * K * 2ul;
                total_w_rows += seg_rows[s];
                tile_start[s] = total_tiles;
                total_tiles += (seg_rows[s] + 31u) / 32u;
            }
            id<MTLBuffer> wm_buf = make_buf(dev, size_t(total_w_rows) * K * 2);
            fill_bf16_rand(wm_buf, size_t(total_w_rows) * K, 103, 0.05f);
            id<MTLBuffer> y0_m4 = make_buf(dev, size_t(max_M) * 6552 * 4);
            id<MTLBuffer> y1_m4 = make_buf(dev, size_t(max_M) * 1056 * 4);
            id<MTLBuffer> y2_m4 = make_buf(dev, size_t(max_M) * 1056 * 4);
            id<MTLBuffer> y0_m3 = make_buf(dev, size_t(max_M) * 6552 * 4);
            id<MTLBuffer> y1_m3 = make_buf(dev, size_t(max_M) * 1056 * 4);
            id<MTLBuffer> y2_m3 = make_buf(dev, size_t(max_M) * 1056 * 4);

            auto make_ms_params = [&](uint32_t M) {
                Bf16MultiSegParams p {};
                p.M = M; p.K = K; p.n_segs = 6u; p.total_n_tiles = total_tiles;
                for (int s = 0; s < 6; ++s) {
                    p.weight_off[s] = w_off[s];
                    p.seg_rows[s] = seg_rows[s];
                    p.seg_tile_start[s] = tile_start[s];
                    p.seg_out_col_off[s] = seg_col_off[s];
                    p.seg_out_buf[s] = seg_buf[s];
                }
                p.ld_out[0] = 6552u; p.ld_out[1] = 1056u; p.ld_out[2] = 1056u;
                return p;
            };

            p4 = load_pso(dev, lib_ink_m4, "bf16_gemm_nax_multiseg");
            p3 = load_pso(dev, lib_ink_m3, "bf16_gemm_nax_multiseg");
            for (uint32_t M : {64u, 512u}) {
                auto p = make_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:wm_buf offset:0 atIndex:1];
                        [enc setBuffer:o0 offset:0 atIndex:2];
                        [enc setBuffer:o1 offset:0 atIndex:3];
                        [enc setBuffer:o2 offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 1u) / 2u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("bf16_gemm_nax_multiseg", "M=" + std::to_string(M) + ",6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            p4 = load_pso(dev, lib_ink_m4, "bf16_gemm_nax_multiseg_m16");
            p3 = load_pso(dev, lib_ink_m3, "bf16_gemm_nax_multiseg_m16");
            for (uint32_t M : {1u, 8u, 16u}) {
                auto p = make_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:wm_buf offset:0 atIndex:1];
                        [enc setBuffer:o0 offset:0 atIndex:2];
                        [enc setBuffer:o1 offset:0 atIndex:3];
                        [enc setBuffer:o2 offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 3u) / 4u, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("bf16_gemm_nax_multiseg_m16", "M=" + std::to_string(M) + ",6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            // 5. unembed_softcap_partial_nax_m16 (Real vocab 200058 -> padded 201024, M = 1, 8, 16)
            const uint32_t vocab = 200058u;
            const uint32_t vocab_pad = 201024u;
            const uint32_t num_vtiles = (vocab + 127u) / 128u;
            id<MTLBuffer> w_unembed = make_buf(dev, size_t(vocab_pad) * K * 2);
            fill_bf16_rand(w_unembed, size_t(vocab) * K, 104, 0.04f);
            id<MTLBuffer> logits_m4 = make_buf(dev, size_t(16) * vocab * 4);
            id<MTLBuffer> logits_m3 = make_buf(dev, size_t(16) * vocab * 4);
            id<MTLBuffer> pv_m4 = make_buf(dev, size_t(16) * num_vtiles * 4);
            id<MTLBuffer> pi_m4 = make_buf(dev, size_t(16) * num_vtiles * 4);
            id<MTLBuffer> pv_m3 = make_buf(dev, size_t(16) * num_vtiles * 4);
            id<MTLBuffer> pi_m3 = make_buf(dev, size_t(16) * num_vtiles * 4);

            p4 = load_pso(dev, lib_ink_m4, "unembed_softcap_partial_nax_m16");
            p3 = load_pso(dev, lib_ink_m3, "unembed_softcap_partial_nax_m16");
            for (uint32_t M : {1u, 8u, 16u}) {
                UnembedArgmaxParams p {M, vocab, K, 30.0f, 1u, 0u, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> lg, id<MTLBuffer> pv, id<MTLBuffer> pi) {
                    return [&, pso, lg, pv, pi](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:w_unembed offset:0 atIndex:1];
                        [enc setBuffer:lg offset:0 atIndex:2];
                        [enc setBuffer:pv offset:0 atIndex:3];
                        [enc setBuffer:pi offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(num_vtiles, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, logits_m4, pv_m4, pi_m4), 3, 10);
                double t3 = bench_gpu_ms(queue, enc_fn(p3, logits_m3, pv_m3, pi_m3), 3, 10);
                auto st = compare_f32((float*)logits_m3.contents, (float*)logits_m4.contents, size_t(M) * vocab);
                auto sp = compare_f32((float*)pv_m3.contents, (float*)pv_m4.contents, size_t(M) * num_vtiles);
                record("unembed_softcap_partial_nax_m16", "M=" + std::to_string(M) + ",V=200058",
                       std::max(st.max_abs, sp.max_abs), std::min(st.cos_sim, sp.cos_sim), t4, t3);
            }

            // =====================================================================
            // PART 2: inkling2 Q8G64 Linear & Unembed Kernels (9 kernels)
            // =====================================================================
            auto p_pack = load_pso(dev, lib_ink_m4, "pack_bf16_to_q8g64_tiled");
            auto pack_q8 = [&](id<MTLBuffer> src_bf16, uint64_t src_off, uint32_t N, uint32_t KK,
                               __strong id<MTLBuffer>& dst_q8, __strong id<MTLBuffer>& dst_sc) {
                uint32_t nt = (N + 31u) / 32u;
                uint32_t ng = KK / 64u;
                dst_q8 = make_buf(dev, size_t(nt) * ng * 2048);
                dst_sc = make_buf(dev, size_t(nt) * ng * 64);
                Q8PackParams qp {N, KK, src_off, 0ul, 0ul};
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_pack];
                [enc setBuffer:src_bf16 offset:0 atIndex:0];
                [enc setBuffer:dst_q8 offset:0 atIndex:1];
                [enc setBuffer:dst_sc offset:0 atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nt, ng, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };

            id<MTLBuffer> q8_single, sc_single;
            pack_q8(w_buf, 0ul, N_single, K, q8_single, sc_single);

            // Pack 6-segment weights into one contiguous q8 + sc buffer
            uint64_t q8_ms_off[6], sc_ms_off[6];
            size_t total_q8_bytes = 0, total_sc_bytes = 0;
            const uint32_t ng = K / 64u;
            for (int s = 0; s < 6; ++s) {
                uint32_t nt = (seg_rows[s] + 31u) / 32u;
                q8_ms_off[s] = total_q8_bytes;
                sc_ms_off[s] = total_sc_bytes;
                total_q8_bytes += size_t(nt) * ng * 2048;
                total_sc_bytes += size_t(nt) * ng * 64;
            }
            id<MTLBuffer> q8_ms = make_buf(dev, total_q8_bytes);
            id<MTLBuffer> sc_ms = make_buf(dev, total_sc_bytes);
            {
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:p_pack];
                for (int s = 0; s < 6; ++s) {
                    uint32_t nt = (seg_rows[s] + 31u) / 32u;
                    Q8PackParams qp {seg_rows[s], K, w_off[s], q8_ms_off[s], sc_ms_off[s]};
                    [enc setBuffer:wm_buf offset:0 atIndex:0];
                    [enc setBuffer:q8_ms offset:0 atIndex:1];
                    [enc setBuffer:sc_ms offset:0 atIndex:2];
                    [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                    [enc dispatchThreadgroups:MTLSizeMake(nt, ng, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                }
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            }

            // 6. q8_gemm_nax_single_sk_m8
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_single_sk_m8");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_single_sk_m8");
            for (uint32_t M : {1u, 8u}) {
                Q8LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_single offset:0 atIndex:1];
                        [enc setBuffer:sc_single offset:0 atIndex:2];
                        [enc setBuffer:out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 31u) / 32u, (M + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("q8_gemm_nax_single_sk_m8", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 7. q8_gemm_nax_single_sk_m16
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_single_sk_m16");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_single_sk_m16");
            for (uint32_t M : {8u, 16u}) {
                Q8LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_single offset:0 atIndex:1];
                        [enc setBuffer:sc_single offset:0 atIndex:2];
                        [enc setBuffer:out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 31u) / 32u, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("q8_gemm_nax_single_sk_m16", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 8. q8_gemm_nax_single_m16
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_single_m16");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_single_m16");
            for (uint32_t M : {8u, 16u}) {
                Q8LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_single offset:0 atIndex:1];
                        [enc setBuffer:sc_single offset:0 atIndex:2];
                        [enc setBuffer:out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 63u) / 64u, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("q8_gemm_nax_single_m16", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 9. q8_gemm_nax_single (M = 64, 512)
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_single");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_single");
            for (uint32_t M : {64u, 512u}) {
                Q8LinearParams p {M, N_single, K, N_single, 0u, 0u, 0ul, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_single offset:0 atIndex:1];
                        [enc setBuffer:sc_single offset:0 atIndex:2];
                        [enc setBuffer:out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((N_single + 63u) / 64u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y_m3));
                auto st = compare_f32((float*)y_m3.contents, (float*)y_m4.contents, size_t(M) * N_single);
                record("q8_gemm_nax_single", "M=" + std::to_string(M) + ",2304x2304",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            auto make_q8_ms_params = [&](uint32_t M) {
                Q8MultiSegParams p {};
                p.M = M; p.K = K; p.n_segs = 6u; p.total_n_tiles = total_tiles;
                for (int s = 0; s < 6; ++s) {
                    p.q8_off[s] = q8_ms_off[s];
                    p.sc_off[s] = sc_ms_off[s];
                    p.seg_rows[s] = seg_rows[s];
                    p.seg_tile_start[s] = tile_start[s];
                    p.seg_out_col_off[s] = seg_col_off[s];
                    p.seg_out_buf[s] = seg_buf[s];
                }
                p.ld_out[0] = 6552u; p.ld_out[1] = 1056u; p.ld_out[2] = 1056u;
                return p;
            };

            // 10. q8_gemm_nax_multiseg_sk_m8
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_multiseg_sk_m8");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_multiseg_sk_m8");
            for (uint32_t M : {1u, 8u}) {
                auto p = make_q8_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_ms offset:0 atIndex:1];
                        [enc setBuffer:sc_ms offset:0 atIndex:2];
                        [enc setBuffer:o0 offset:0 atIndex:3];
                        [enc setBuffer:o1 offset:0 atIndex:4];
                        [enc setBuffer:o2 offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(total_tiles, (M + 7u) / 8u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("q8_gemm_nax_multiseg_sk_m8", "M=" + std::to_string(M) + ",6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            // 11. q8_gemm_nax_multiseg_sk_m16
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_multiseg_sk_m16");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_multiseg_sk_m16");
            {
                const uint32_t M = 16u;
                auto p = make_q8_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_ms offset:0 atIndex:1];
                        [enc setBuffer:sc_ms offset:0 atIndex:2];
                        [enc setBuffer:o0 offset:0 atIndex:3];
                        [enc setBuffer:o1 offset:0 atIndex:4];
                        [enc setBuffer:o2 offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(total_tiles, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("q8_gemm_nax_multiseg_sk_m16", "M=16,6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            // 12. q8_gemm_nax_multiseg_m16
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_multiseg_m16");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_multiseg_m16");
            {
                const uint32_t M = 16u;
                auto p = make_q8_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_ms offset:0 atIndex:1];
                        [enc setBuffer:sc_ms offset:0 atIndex:2];
                        [enc setBuffer:o0 offset:0 atIndex:3];
                        [enc setBuffer:o1 offset:0 atIndex:4];
                        [enc setBuffer:o2 offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 3u) / 4u, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("q8_gemm_nax_multiseg_m16", "M=16,6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            // 13. q8_gemm_nax_multiseg (M = 64, 512)
            p4 = load_pso(dev, lib_ink_m4, "q8_gemm_nax_multiseg");
            p3 = load_pso(dev, lib_ink_m3, "q8_gemm_nax_multiseg");
            for (uint32_t M : {64u, 512u}) {
                auto p = make_q8_ms_params(M);
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o0, id<MTLBuffer> o1, id<MTLBuffer> o2) {
                    return [&, pso, o0, o1, o2](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_ms offset:0 atIndex:1];
                        [enc setBuffer:sc_ms offset:0 atIndex:2];
                        [enc setBuffer:o0 offset:0 atIndex:3];
                        [enc setBuffer:o1 offset:0 atIndex:4];
                        [enc setBuffer:o2 offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((total_tiles + 1u) / 2u, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, y0_m4, y1_m4, y2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, y0_m3, y1_m3, y2_m3));
                auto s0 = compare_f32((float*)y0_m3.contents, (float*)y0_m4.contents, size_t(M) * 6552);
                auto s1 = compare_f32((float*)y1_m3.contents, (float*)y1_m4.contents, size_t(M) * 1056);
                auto s2 = compare_f32((float*)y2_m3.contents, (float*)y2_m4.contents, size_t(M) * 1056);
                record("q8_gemm_nax_multiseg", "M=" + std::to_string(M) + ",6seg(8664)",
                       std::max({s0.max_abs, s1.max_abs, s2.max_abs}),
                       std::min({s0.cos_sim, s1.cos_sim, s2.cos_sim}), t4, t3);
            }

            // 14. unembed_q8_softcap_partial_nax_m16 (M = 1, 8, 16)
            id<MTLBuffer> q8_unembed, sc_unembed;
            pack_q8(w_unembed, 0ul, vocab, K, q8_unembed, sc_unembed);
            p4 = load_pso(dev, lib_ink_m4, "unembed_q8_softcap_partial_nax_m16");
            p3 = load_pso(dev, lib_ink_m3, "unembed_q8_softcap_partial_nax_m16");
            for (uint32_t M : {1u, 8u, 16u}) {
                Q8UnembedArgmaxParams p {M, vocab, K, 30.0f, 1u, 0u, 0ul, 0ul};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> lg, id<MTLBuffer> pv, id<MTLBuffer> pi) {
                    return [&, pso, lg, pv, pi](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_buf offset:0 atIndex:0];
                        [enc setBuffer:q8_unembed offset:0 atIndex:1];
                        [enc setBuffer:sc_unembed offset:0 atIndex:2];
                        [enc setBuffer:lg offset:0 atIndex:3];
                        [enc setBuffer:pv offset:0 atIndex:4];
                        [enc setBuffer:pi offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake(num_vtiles, (M + 15u) / 16u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, logits_m4, pv_m4, pi_m4), 3, 10);
                double t3 = bench_gpu_ms(queue, enc_fn(p3, logits_m3, pv_m3, pi_m3), 3, 10);
                auto st = compare_f32((float*)logits_m3.contents, (float*)logits_m4.contents, size_t(M) * vocab);
                auto sp = compare_f32((float*)pv_m3.contents, (float*)pv_m4.contents, size_t(M) * num_vtiles);
                record("unembed_q8_softcap_partial_nax_m16", "M=" + std::to_string(M) + ",V=200058",
                       std::max(st.max_abs, sp.max_abs), std::min(st.cos_sim, sp.cos_sim), t4, t3);
            }
        }

        // =====================================================================
        // PART 3: Controller & FlashAttention Prefill (2 kernels)
        // =====================================================================
        {
            // 15. ctrl_up_blend_nax_kernel (M = 8, 64, 512; n_streams=3, hidden=2304, rank=64)
            const uint32_t max_M = 512u, H = 2304u, R = 64u, S = 3u;
            id<MTLBuffer> dest = make_buf(dev, size_t(S) * max_M * H * 4);
            id<MTLBuffer> msg = make_buf(dev, size_t(S) * max_M * H * 4);
            id<MTLBuffer> hid = make_buf(dev, size_t(S) * max_M * R * 4);
            const size_t mat_bytes = size_t(H) * R * 2;
            id<MTLBuffer> w_ctrl = make_buf(dev, size_t(S) * 2 * mat_bytes);
            id<MTLBuffer> out_m4 = make_buf(dev, size_t(S) * max_M * H * 4);
            id<MTLBuffer> out_m3 = make_buf(dev, size_t(S) * max_M * H * 4);
            fill_f32_rand(dest, size_t(S) * max_M * H, 201, 0.5f);
            fill_f32_rand(msg, size_t(S) * max_M * H, 202, 0.5f);
            fill_f32_rand(hid, size_t(S) * max_M * R, 203, 0.25f);
            fill_bf16_rand(w_ctrl, size_t(S) * 2 * H * R, 204, 0.1f);

            auto p4 = load_pso(dev, lib_ink_m4, "ctrl_up_blend_nax_kernel");
            auto p3 = load_pso(dev, lib_ink_m3, "ctrl_up_blend_nax_kernel");
            for (uint32_t M : {8u, 64u, 512u}) {
                CtrlUpBlendNormParams p {};
                p.rows = M; p.hidden = H; p.rank = R; p.n_streams = S; p.eps = 1e-6f; p.full_layer = 1u;
                for (uint32_t s = 0; s < S; ++s) {
                    p.gain_off[s] = uint64_t(s * 2) * mat_bytes;
                    p.forget_off[s] = uint64_t(s * 2 + 1) * mat_bytes;
                }
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:dest offset:0 atIndex:0];
                        [enc setBuffer:msg offset:0 atIndex:1];
                        [enc setBuffer:hid offset:0 atIndex:2];
                        [enc setBuffer:w_ctrl offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, (M + 63u) / 64u, S)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, out_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, out_m3));
                auto st = compare_f32((float*)out_m3.contents, (float*)out_m4.contents, size_t(S) * M * H);
                record("ctrl_up_blend_nax_kernel", "M=" + std::to_string(M) + ",3x2304x64",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 16. attn_prefill_flash_nax_kernel (M = 64, 512, 1536 covering local rel_bias + bulk dist>=1024!)
            const uint32_t max_A = 1536u;
            const uint32_t cap = 2048u;
            const uint32_t nH = 24u, nKV = 8u, hD = 128u, ldq = 6552u;
            id<MTLBuffer> q_half = make_buf(dev, size_t(nH) * max_A * hD * 2);
            id<MTLBuffer> r_buf = make_buf(dev, size_t(max_A) * nH * 16 * 4);
            id<MTLBuffer> sink_buf = make_buf(dev, size_t(max_A) * nH * 4);
            id<MTLBuffer> rel_tab = make_buf(dev, size_t(16) * 1024 * 4);
            id<MTLBuffer> pos_buf = make_buf(dev, size_t(max_A) * 4);
            id<MTLBuffer> yq_buf = make_buf(dev, size_t(max_A) * ldq * 4);
            id<MTLBuffer> k_cache = make_buf(dev, size_t(cap) * nKV * hD * 2);
            id<MTLBuffer> v_cache = make_buf(dev, size_t(cap) * nKV * hD * 2);
            id<MTLBuffer> ao_m4 = make_buf(dev, size_t(max_A) * 3072 * 2);
            id<MTLBuffer> ao_m3 = make_buf(dev, size_t(max_A) * 3072 * 2);
            fill_f16_rand(q_half, size_t(nH) * max_A * hD, 301, 0.15f);
            fill_f32_rand(r_buf, size_t(max_A) * nH * 16, 302, 0.1f);
            fill_f32_rand(sink_buf, size_t(max_A) * nH, 303, 0.5f);
            fill_f32_rand(rel_tab, size_t(16) * 1024, 304, 0.1f);
            fill_f32_rand(yq_buf, size_t(max_A) * ldq, 305, 0.5f);
            fill_f16_rand(k_cache, size_t(cap) * nKV * hD, 306, 0.2f);
            fill_f16_rand(v_cache, size_t(cap) * nKV * hD, 307, 0.2f);
            {
                int32_t* pp = static_cast<int32_t*>(pos_buf.contents);
                for (uint32_t i = 0; i < max_A; ++i) pp[i] = int32_t(i);
            }

            p4 = load_pso(dev, lib_ink_m4, "attn_prefill_flash_nax_kernel");
            p3 = load_pso(dev, lib_ink_m3, "attn_prefill_flash_nax_kernel");
            for (uint32_t M : {64u, 512u, 1536u}) {
                uint32_t rows_pad = ((M + 63u) / 64u) * 64u;
                AttnDecodeParams p {M, 0u, cap, 1u, 0u, 0u, ldq, 3456u, 1.0f / std::sqrt(128.0f), 0u, rows_pad, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:q_half offset:0 atIndex:0];
                        [enc setBuffer:r_buf offset:0 atIndex:1];
                        [enc setBuffer:sink_buf offset:0 atIndex:2];
                        [enc setBuffer:rel_tab offset:0 atIndex:3];
                        [enc setBuffer:pos_buf offset:0 atIndex:4];
                        [enc setBuffer:yq_buf offset:0 atIndex:5];
                        [enc setBuffer:k_cache offset:0 atIndex:6];
                        [enc setBuffer:v_cache offset:0 atIndex:7];
                        [enc setBuffer:out offset:0 atIndex:8];
                        [enc setBytes:&p length:sizeof(p) atIndex:9];
                        [enc dispatchThreadgroups:MTLSizeMake(nH, (M + 63u) / 64u, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ao_m4), 4, 15);
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ao_m3), 4, 15);
                auto st = compare_bf16((uint16_t*)ao_m3.contents, (uint16_t*)ao_m4.contents, size_t(M) * 3072);
                record("attn_prefill_flash_nax_kernel", "M=" + std::to_string(M) + ",24H,full",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 16b & 16c. attn_split_decode_shared_m8_kernel & _m16_kernel (Split-KV Verify/Decode, 2048 ctx, splits=4)
            {
                const uint32_t splits = 4u;
                const uint32_t ctx_len = 1536u;
                id<MTLBuffer> q_f32 = make_buf(dev, size_t(16) * nH * hD * 4);
                id<MTLBuffer> tree_mask = make_buf(dev, size_t(16) * 8);
                id<MTLBuffer> tree_k = make_buf(dev, size_t(16) * nKV * hD * 2);
                id<MTLBuffer> tree_v = make_buf(dev, size_t(16) * nKV * hD * 2);
                id<MTLBuffer> pml_m4 = make_buf(dev, size_t(16) * nH * splits * 2 * 4);
                id<MTLBuffer> pacc_m4 = make_buf(dev, size_t(16) * nH * splits * hD * 4);
                id<MTLBuffer> pml_m3 = make_buf(dev, size_t(16) * nH * splits * 2 * 4);
                id<MTLBuffer> pacc_m3 = make_buf(dev, size_t(16) * nH * splits * hD * 4);
                id<MTLBuffer> pos_dec = make_buf(dev, size_t(16) * 4);
                fill_f32_rand(q_f32, size_t(16) * nH * hD, 311, 0.2f);
                fill_f16_rand(tree_k, size_t(16) * nKV * hD, 312, 0.2f);
                fill_f16_rand(tree_v, size_t(16) * nKV * hD, 313, 0.2f);
                for (uint32_t i = 0; i < 16u; ++i) {
                    ((int32_t*)pos_dec.contents)[i] = int32_t(ctx_len + i);
                    ((uint64_t*)tree_mask.contents)[i] = (1ull << (i + 1u)) - 1ull;
                }

                for (int mode = 0; mode < 2; ++mode) {
                    const char* kname = (mode == 0) ? "attn_split_decode_shared_m8_kernel" : "attn_split_decode_shared_m16_kernel";
                    const uint32_t M = (mode == 0) ? 8u : 16u;
                    auto ps4 = load_pso(dev, lib_ink_m4, kname);
                    auto ps3 = load_pso(dev, lib_ink_m3, kname);
                    AttnDecodeParams p {M, 0u, cap, splits, 0u, ctx_len, ldq, 3456u, 1.0f / std::sqrt(128.0f), 0u, 0u, 0u};
                    auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> pml, id<MTLBuffer> pacc) {
                        return [&, pso, pml, pacc](id<MTLComputeCommandEncoder> enc) {
                            [enc setComputePipelineState:pso];
                            [enc setBuffer:q_f32 offset:0 atIndex:0];
                            [enc setBuffer:r_buf offset:0 atIndex:1];
                            [enc setBuffer:rel_tab offset:0 atIndex:2];
                            [enc setBuffer:pos_dec offset:0 atIndex:3];
                            [enc setBuffer:tree_mask offset:0 atIndex:4];
                            [enc setBuffer:k_cache offset:0 atIndex:5];
                            [enc setBuffer:v_cache offset:0 atIndex:6];
                            [enc setBuffer:tree_k offset:0 atIndex:7];
                            [enc setBuffer:tree_v offset:0 atIndex:8];
                            [enc setBuffer:pml offset:0 atIndex:9];
                            [enc setBuffer:pacc offset:0 atIndex:10];
                            [enc setBytes:&p length:sizeof(p) atIndex:11];
                            [enc dispatchThreadgroups:MTLSizeMake(1, nKV, splits)
                                threadsPerThreadgroup:MTLSizeMake(96, 1, 1)];
                        };
                    };
                    double t4 = bench_gpu_ms(queue, enc_fn(ps4, pml_m4, pacc_m4), 4, 15);
                    double t3 = bench_gpu_ms(queue, enc_fn(ps3, pml_m3, pacc_m3), 4, 15);
                    auto s1 = compare_f32((float*)pml_m3.contents, (float*)pml_m4.contents, size_t(M) * nH * splits * 2);
                    auto s2 = compare_f32((float*)pacc_m3.contents, (float*)pacc_m4.contents, size_t(M) * nH * splits * hD);
                    record(kname, "M=" + std::to_string(M) + ",ctx=1536,s4",
                           std::max(s1.max_abs, s2.max_abs), std::min(s1.cos_sim, s2.cos_sim), t4, t3);
                }
            }
        }

        // =====================================================================
        // PART 4: MoE NVFP4 & MXFP8 Prefill (4 kernels)
        // =====================================================================
        {
            const uint32_t H = 2304u, I = 1152u, nE = 8u;
            const uint32_t max_rows = 512u;
            id<MTLBuffer> x_sorted = make_buf(dev, size_t(max_rows) * H * 2);
            id<MTLBuffer> h_in = make_buf(dev, size_t(max_rows) * I * 2);
            id<MTLBuffer> h_m4 = make_buf(dev, size_t(max_rows) * I * 2);
            id<MTLBuffer> h_m3 = make_buf(dev, size_t(max_rows) * I * 2);
            id<MTLBuffer> ex_m4 = make_buf(dev, size_t(max_rows) * H * 4);
            id<MTLBuffer> ex_m3 = make_buf(dev, size_t(max_rows) * H * 4);
            id<MTLBuffer> ent_dst = make_buf(dev, size_t(max_rows) * 4);
            id<MTLBuffer> oscale = make_buf(dev, size_t(nE) * 4);
            fill_bf16_rand(x_sorted, size_t(max_rows) * H, 401, 0.25f);
            fill_bf16_rand(h_in, size_t(max_rows) * I, 402, 0.25f);
            {
                int32_t* d = static_cast<int32_t*>(ent_dst.contents);
                for (uint32_t i = 0; i < max_rows; ++i) d[i] = int32_t(i);
                float* os = static_cast<float*>(oscale.contents);
                for (uint32_t e = 0; e < nE; ++e) os[e] = 0.002f + 0.0003f * float(e);
            }

            // Build tiles for M=64 (2 tiles: 37 + 27 rows to test partial tiles!) and M=512 (8 tiles x 64)
            auto make_tiles = [&](uint32_t M, uint32_t& n_tiles) {
                std::vector<MoeTileDesc> tv;
                if (M == 64u) {
                    tv.push_back({0u, 0u, 37u, 0u});
                    tv.push_back({1u, 37u, 27u, 0u});
                } else {
                    for (uint32_t e = 0; e < 8u; ++e) {
                        tv.push_back({e, e * 64u, 64u, 0u});
                    }
                }
                n_tiles = uint32_t(tv.size());
                id<MTLBuffer> tb = make_buf(dev, tv.size() * sizeof(MoeTileDesc));
                std::memcpy(tb.contents, tv.data(), tv.size() * sizeof(MoeTileDesc));
                return tb;
            };

            // NVFP4 weights: w13 [nE][2*I][H/2] + scale [nE][2*I][H/16]; w2 [nE][H][I/2] + scale [nE][H][I/16]
            const size_t nv_w13_b = size_t(nE) * (2u * I) * (H / 2u);
            const size_t nv_s13_b = size_t(nE) * (2u * I) * (H / 16u);
            const size_t nv_w2_b = size_t(nE) * H * (I / 2u);
            const size_t nv_s2_b = size_t(nE) * H * (I / 16u);
            const size_t nv_s13_off = (nv_w13_b + 63) & ~size_t(63);
            const size_t nv_w2_off = (nv_s13_off + nv_s13_b + 63) & ~size_t(63);
            const size_t nv_s2_off = (nv_w2_off + nv_w2_b + 63) & ~size_t(63);
            id<MTLBuffer> nv_buf = make_buf(dev, nv_s2_off + nv_s2_b + 64);
            {
                std::mt19937 rng(403);
                uint8_t* p = static_cast<uint8_t*>(nv_buf.contents);
                for (size_t i = 0; i < nv_w13_b; ++i) p[i] = uint8_t(rng() & 0xFF);
                for (size_t i = 0; i < nv_s13_b; ++i) p[nv_s13_off + i] = uint8_t(32 + (rng() % 32)); // valid E4M3 scales
                for (size_t i = 0; i < nv_w2_b; ++i) p[nv_w2_off + i] = uint8_t(rng() & 0xFF);
                for (size_t i = 0; i < nv_s2_b; ++i) p[nv_s2_off + i] = uint8_t(32 + (rng() % 32));
            }

            // 17. moe_nvfp4_w13_swiglu_nax
            auto p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w13_swiglu_nax");
            auto p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w13_swiglu_nax");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, 0ul, nv_s13_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_sorted offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, h_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, h_m3));
                auto st = compare_bf16((uint16_t*)h_m3.contents, (uint16_t*)h_m4.contents, size_t(M) * I);
                record("moe_nvfp4_w13_swiglu_nax", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 18. moe_nvfp4_w2_nax
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w2_nax");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w2_nax");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, nv_w2_off, nv_s2_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:h_in offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:ent_dst offset:0 atIndex:4];
                        [enc setBuffer:out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ex_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ex_m3));
                auto st = compare_f32((float*)ex_m3.contents, (float*)ex_m4.contents, size_t(M) * H);
                record("moe_nvfp4_w2_nax", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // Build m32 tiles: M=64 (3 partial tiles: 21 + 19 + 24) and M=512 (16 tiles x 32)
            auto make_tiles_m32 = [&](uint32_t M, uint32_t& n_tiles) {
                std::vector<MoeTileDesc> tv;
                if (M == 64u) {
                    tv.push_back({0u, 0u, 21u, 0u});
                    tv.push_back({1u, 21u, 19u, 0u});
                    tv.push_back({2u, 40u, 24u, 0u});
                } else {
                    for (uint32_t t = 0; t < 16u; ++t) {
                        tv.push_back({t % nE, t * 32u, 32u, 0u});
                    }
                }
                n_tiles = uint32_t(tv.size());
                id<MTLBuffer> tb = make_buf(dev, tv.size() * sizeof(MoeTileDesc));
                std::memcpy(tb.contents, tv.data(), tv.size() * sizeof(MoeTileDesc));
                return tb;
            };

            // 18b. moe_nvfp4_w13_swiglu_nax_m32
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w13_swiglu_nax_m32");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w13_swiglu_nax_m32");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles_m32(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, 0ul, nv_s13_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_sorted offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, h_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, h_m3));
                auto st = compare_bf16((uint16_t*)h_m3.contents, (uint16_t*)h_m4.contents, size_t(M) * I);
                record("moe_nvfp4_w13_swiglu_nax_m32", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 18c. moe_nvfp4_w2_nax_m32
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w2_nax_m32");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w2_nax_m32");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles_m32(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, nv_w2_off, nv_s2_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:h_in offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:ent_dst offset:0 atIndex:4];
                        [enc setBuffer:out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ex_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ex_m3));
                auto st = compare_f32((float*)ex_m3.contents, (float*)ex_m4.contents, size_t(M) * H);
                record("moe_nvfp4_w2_nax_m32", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 18d. moe_nvfp4_w13_swiglu_nax_m64
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w13_swiglu_nax_m64");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w13_swiglu_nax_m64");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, 0ul, nv_s13_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_sorted offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, h_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, h_m3));
                auto st = compare_bf16((uint16_t*)h_m3.contents, (uint16_t*)h_m4.contents, size_t(M) * I);
                record("moe_nvfp4_w13_swiglu_nax_m64", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 18e. moe_nvfp4_w2_nax_m64
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w2_nax_m64");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w2_nax_m64");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, nv_w2_off, nv_s2_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:h_in offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:ent_dst offset:0 atIndex:4];
                        [enc setBuffer:out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ex_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ex_m3));
                auto st = compare_f32((float*)ex_m3.contents, (float*)ex_m4.contents, size_t(M) * H);
                record("moe_nvfp4_w2_nax_m64", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // Build m128 tiles: M=97 (1 partial tile of 97 rows) and M=512 (4 tiles x 128)
            auto make_tiles_m128 = [&](uint32_t M, uint32_t& n_tiles) {
                std::vector<MoeTileDesc> tv;
                if (M == 97u) {
                    tv.push_back({0u, 0u, 97u, 0u});
                } else {
                    for (uint32_t t = 0; t < 4u; ++t) {
                        tv.push_back({t % nE, t * 128u, 128u, 0u});
                    }
                }
                n_tiles = uint32_t(tv.size());
                id<MTLBuffer> tb = make_buf(dev, tv.size() * sizeof(MoeTileDesc));
                std::memcpy(tb.contents, tv.data(), tv.size() * sizeof(MoeTileDesc));
                return tb;
            };

            // 18f. moe_nvfp4_w13_swiglu_nax_m128
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w13_swiglu_nax_m128");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w13_swiglu_nax_m128");
            for (uint32_t M : {97u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles_m128(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, 0ul, nv_s13_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_sorted offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 31u) / 32u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, h_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, h_m3));
                auto st = compare_bf16((uint16_t*)h_m3.contents, (uint16_t*)h_m4.contents, size_t(M) * I);
                record("moe_nvfp4_w13_swiglu_nax_m128", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 18g. moe_nvfp4_w2_nax_m128
            p4 = load_pso(dev, lib_ink_m4, "moe_nvfp4_w2_nax_m128");
            p3 = load_pso(dev, lib_ink_m3, "moe_nvfp4_w2_nax_m128");
            for (uint32_t M : {97u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles_m128(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, nv_w2_off, nv_s2_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:h_in offset:0 atIndex:0];
                        [enc setBuffer:nv_buf offset:0 atIndex:1];
                        [enc setBuffer:oscale offset:0 atIndex:2];
                        [enc setBuffer:tiles offset:0 atIndex:3];
                        [enc setBuffer:ent_dst offset:0 atIndex:4];
                        [enc setBuffer:out offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 63u) / 64u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ex_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ex_m3));
                auto st = compare_f32((float*)ex_m3.contents, (float*)ex_m4.contents, size_t(M) * H);
                record("moe_nvfp4_w2_nax_m128", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // MXFP8 weights: w13 [nE][2*I][H] + scale [nE][2*I][H/32]; w2 [nE][H][I] + scale [nE][H][I/32]
            const size_t mx_w13_b = size_t(nE) * (2u * I) * H;
            const size_t mx_s13_b = size_t(nE) * (2u * I) * (H / 32u);
            const size_t mx_w2_b = size_t(nE) * H * I;
            const size_t mx_s2_b = size_t(nE) * H * (I / 32u);
            const size_t mx_s13_off = (mx_w13_b + 63) & ~size_t(63);
            const size_t mx_w2_off = (mx_s13_off + mx_s13_b + 63) & ~size_t(63);
            const size_t mx_s2_off = (mx_w2_off + mx_w2_b + 63) & ~size_t(63);
            id<MTLBuffer> mx_buf = make_buf(dev, mx_s2_off + mx_s2_b + 64);
            {
                std::mt19937 rng(404);
                uint8_t* p = static_cast<uint8_t*>(mx_buf.contents);
                for (size_t i = 0; i < mx_w13_b; ++i) {
                    uint8_t b = uint8_t(rng() & 0x7F);
                    if (b == 0x7F) b = 0x38;
                    p[i] = b | uint8_t((rng() & 1) << 7);
                }
                for (size_t i = 0; i < mx_s13_b; ++i) p[mx_s13_off + i] = uint8_t(110 + (rng() % 4)); // ~2^-17..2^-14 (realistic MXFP8 weights ~0.01..0.05)
                for (size_t i = 0; i < mx_w2_b; ++i) {
                    uint8_t b = uint8_t(rng() & 0x7F);
                    if (b == 0x7F) b = 0x38;
                    p[mx_w2_off + i] = b | uint8_t((rng() & 1) << 7);
                }
                for (size_t i = 0; i < mx_s2_b; ++i) p[mx_s2_off + i] = uint8_t(110 + (rng() % 4));
            }

            // 19. moe_mxfp8_w13_swiglu_nax
            p4 = load_pso(dev, lib_ink_m4, "moe_mxfp8_w13_swiglu_nax");
            p3 = load_pso(dev, lib_ink_m3, "moe_mxfp8_w13_swiglu_nax");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, 0ul, mx_s13_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:x_sorted offset:0 atIndex:0];
                        [enc setBuffer:mx_buf offset:0 atIndex:1];
                        [enc setBuffer:tiles offset:0 atIndex:2];
                        [enc setBuffer:out offset:0 atIndex:3];
                        [enc setBytes:&p length:sizeof(p) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake((I + 15u) / 16u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, h_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, h_m3));
                auto st = compare_bf16((uint16_t*)h_m3.contents, (uint16_t*)h_m4.contents, size_t(M) * I);
                record("moe_mxfp8_w13_swiglu_nax", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 20. moe_mxfp8_w2_nax
            p4 = load_pso(dev, lib_ink_m4, "moe_mxfp8_w2_nax");
            p3 = load_pso(dev, lib_ink_m3, "moe_mxfp8_w2_nax");
            for (uint32_t M : {64u, 512u}) {
                uint32_t nt = 0;
                id<MTLBuffer> tiles = make_tiles(M, nt);
                MoeExpertParams p {M, H, I, 8u, 4.0f, 25.0f, mx_w2_off, mx_s2_off};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> out) {
                    return [&, pso, out](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:h_in offset:0 atIndex:0];
                        [enc setBuffer:mx_buf offset:0 atIndex:1];
                        [enc setBuffer:tiles offset:0 atIndex:2];
                        [enc setBuffer:ent_dst offset:0 atIndex:3];
                        [enc setBuffer:out offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake((H + 31u) / 32u, nt, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, ex_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, ex_m3));
                auto st = compare_f32((float*)ex_m3.contents, (float*)ex_m4.contents, size_t(M) * H);
                record("moe_mxfp8_w2_nax", "rows=" + std::to_string(M) + ",nt=" + std::to_string(nt),
                       st.max_abs, st.cos_sim, t4, t3);
            }
        }

        // =====================================================================
        // PART 5: DFlash2 Q6 / Q4 / Screen2b Kernels (8 kernels)
        // =====================================================================
        {
            auto p_pack_q6 = load_pso(dev, lib_df2_m4, "df2_pack_q6g64");
            auto p_pack_q4 = load_pso(dev, lib_df2_m4, "df2_pack_q4g64");
            auto p_pack_2b = load_pso(dev, lib_df2_m4, "df2_pack_screen2b");

            auto pack_df2 = [&](id<MTLComputePipelineState> pso, uint32_t N, uint32_t K, uint32_t u4_per_tg,
                                uint32_t seed, __strong id<MTLBuffer>& w_q, __strong id<MTLBuffer>& w_sc) {
                id<MTLBuffer> raw = make_buf(dev, size_t(N) * K * 2);
                fill_bf16_rand(raw, size_t(N) * K, seed, 0.05f);
                uint32_t nt = (N + 31u) / 32u;
                uint32_t ng = K / 64u;
                w_q = make_buf(dev, size_t(nt) * ng * u4_per_tg * 16);
                w_sc = make_buf(dev, size_t(nt) * ng * 32 * 2);
                Df2QuantPackParams qp {N, K, nt, 1u};
                id<MTLCommandBuffer> cb = [queue commandBuffer];
                id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
                [enc setComputePipelineState:pso];
                [enc setBuffer:raw offset:0 atIndex:0];
                [enc setBuffer:w_q offset:0 atIndex:1];
                [enc setBuffer:w_sc offset:0 atIndex:2];
                [enc setBytes:&qp length:sizeof(qp) atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(nt, ng, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [enc endEncoding];
                [cb commit];
                [cb waitUntilCompleted];
            };

            // Pack Q6 [6144, 2304] (QKV), Q6 [2304, 9216] (fc), Q6 gate+up [6912, 2304]
            id<MTLBuffer> q6_qkv, sc6_qkv, q6_fc, sc6_fc, q6_g, sc6_g, q6_u, sc6_u;
            pack_df2(p_pack_q6, 6144u, 2304u, 96u, 501, q6_qkv, sc6_qkv);
            pack_df2(p_pack_q6, 2304u, 9216u, 96u, 502, q6_fc, sc6_fc);
            pack_df2(p_pack_q6, 6912u, 2304u, 96u, 503, q6_g, sc6_g);
            pack_df2(p_pack_q6, 6912u, 2304u, 96u, 504, q6_u, sc6_u);

            // Pack Q4 [6144, 2304], Q4 [2304, 6912] (down), Q4 gate+up [6912, 2304]
            id<MTLBuffer> q4_qkv, sc4_qkv, q4_dn, sc4_dn, q4_g, sc4_g, q4_u, sc4_u;
            pack_df2(p_pack_q4, 6144u, 2304u, 64u, 505, q4_qkv, sc4_qkv);
            pack_df2(p_pack_q4, 2304u, 6912u, 64u, 506, q4_dn, sc4_dn);
            pack_df2(p_pack_q4, 6912u, 2304u, 64u, 507, q4_g, sc4_g);
            pack_df2(p_pack_q4, 6912u, 2304u, 64u, 508, q4_u, sc4_u);

            id<MTLBuffer> xq8_2k = make_buf(dev, size_t(64) * 2304);
            id<MTLBuffer> xsc_2k = make_buf(dev, size_t(64) * 36 * 4);
            fill_q8_acts(xq8_2k, xsc_2k, 64u, 2304u, 510);

            id<MTLBuffer> xq8_9k = make_buf(dev, size_t(8) * 9216);
            id<MTLBuffer> xsc_9k = make_buf(dev, size_t(8) * 144 * 4);
            fill_q8_acts(xq8_9k, xsc_9k, 8u, 9216u, 511);

            id<MTLBuffer> xq8_6k = make_buf(dev, size_t(8) * 6912);
            id<MTLBuffer> xsc_6k = make_buf(dev, size_t(8) * 108 * 4);
            fill_q8_acts(xq8_6k, xsc_6k, 8u, 6912u, 512);

            id<MTLBuffer> out_m4 = make_buf(dev, size_t(64) * 6912 * 4);
            id<MTLBuffer> out_m3 = make_buf(dev, size_t(64) * 6912 * 4);
            id<MTLBuffer> part_m4 = make_buf(dev, size_t(4) * 64 * 6912 * 4);
            id<MTLBuffer> part_m3 = make_buf(dev, size_t(4) * 64 * 6912 * 4);
            id<MTLBuffer> part2_m4 = make_buf(dev, size_t(4) * 8 * 6912 * 4);
            id<MTLBuffer> part2_m3 = make_buf(dev, size_t(4) * 8 * 6912 * 4);

            // 21. df2_q6_nax_gemm (M = 1, 8, 64)
            auto p4 = load_pso(dev, lib_df2_m4, "df2_q6_nax_gemm");
            auto p3 = load_pso(dev, lib_df2_m3, "df2_q6_nax_gemm");
            for (uint32_t M : {1u, 8u, 64u}) {
                uint32_t splits = (M == 64u) ? 2u : 1u;
                Df2GemmParams p {M, 6144u, 2304u, 6144u, 0u, splits, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o, id<MTLBuffer> pt) {
                    return [&, pso, o, pt](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:q6_qkv offset:0 atIndex:2];
                        [enc setBuffer:sc6_qkv offset:0 atIndex:3];
                        [enc setBuffer:o offset:0 atIndex:4];
                        [enc setBuffer:pt offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((6144u + 127u) / 128u, splits, (M + 15u) / 16u)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, out_m4, part_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, out_m3, part_m3));
                id<MTLBuffer> cmp4 = (splits == 1u) ? out_m4 : part_m4;
                id<MTLBuffer> cmp3 = (splits == 1u) ? out_m3 : part_m3;
                auto st = compare_f32((float*)cmp3.contents, (float*)cmp4.contents, size_t(splits) * M * 6144u);
                record("df2_q6_nax_gemm", "M=" + std::to_string(M) + ",6144x2304,s" + std::to_string(splits),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 22. df2_q6_nax_gemm_sk_m8 (M = 1, 8, fc 2304x9216)
            p4 = load_pso(dev, lib_df2_m4, "df2_q6_nax_gemm_sk_m8");
            p3 = load_pso(dev, lib_df2_m3, "df2_q6_nax_gemm_sk_m8");
            for (uint32_t M : {1u, 8u}) {
                Df2GemmParams p {M, 2304u, 9216u, 2304u, 0u, 1u, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o) {
                    return [&, pso, o](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_9k offset:0 atIndex:0];
                        [enc setBuffer:xsc_9k offset:0 atIndex:1];
                        [enc setBuffer:q6_fc offset:0 atIndex:2];
                        [enc setBuffer:sc6_fc offset:0 atIndex:3];
                        [enc setBuffer:o offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(2304u / 32u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, out_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, out_m3));
                auto st = compare_f32((float*)out_m3.contents, (float*)out_m4.contents, size_t(M) * 2304u);
                record("df2_q6_nax_gemm_sk_m8", "M=" + std::to_string(M) + ",2304x9216",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 23. df2_q6_nax_swiglu_m8 (M = 8, 6912x2304, splits=2)
            p4 = load_pso(dev, lib_df2_m4, "df2_q6_nax_swiglu_m8");
            p3 = load_pso(dev, lib_df2_m3, "df2_q6_nax_swiglu_m8");
            {
                const uint32_t M = 8u, splits = 2u;
                Df2GemmParams p {M, 6912u, 2304u, 6912u, 0u, splits, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> pg, id<MTLBuffer> pu) {
                    return [&, pso, pg, pu](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:q6_g offset:0 atIndex:2];
                        [enc setBuffer:sc6_g offset:0 atIndex:3];
                        [enc setBuffer:q6_u offset:0 atIndex:4];
                        [enc setBuffer:sc6_u offset:0 atIndex:5];
                        [enc setBuffer:pg offset:0 atIndex:6];
                        [enc setBuffer:pu offset:0 atIndex:7];
                        [enc setBytes:&p length:sizeof(p) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(6912u / 128u, splits, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, part_m4, part2_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, part_m3, part2_m3));
                auto sg_st = compare_f32((float*)part_m3.contents, (float*)part_m4.contents, size_t(splits) * M * 6912u);
                auto su_st = compare_f32((float*)part2_m3.contents, (float*)part2_m4.contents, size_t(splits) * M * 6912u);
                record("df2_q6_nax_swiglu_m8", "M=8,6912x2304,s2",
                       std::max(sg_st.max_abs, su_st.max_abs), std::min(sg_st.cos_sim, su_st.cos_sim), t4, t3);
            }

            // 24. df2_q6_nax_swiglu_q8_m8 (M = 8, 6912x2304 -> Q8G64)
            id<MTLBuffer> mq8_m4 = make_buf(dev, size_t(8) * 6912);
            id<MTLBuffer> msc_m4 = make_buf(dev, size_t(8) * 108 * 4);
            id<MTLBuffer> mq8_m3 = make_buf(dev, size_t(8) * 6912);
            id<MTLBuffer> msc_m3 = make_buf(dev, size_t(8) * 108 * 4);

            auto compare_q8_dequant = [&](id<MTLBuffer> q3, id<MTLBuffer> s3, id<MTLBuffer> q4, id<MTLBuffer> s4,
                                          uint32_t M, uint32_t N) {
                std::vector<float> a(size_t(M) * N), b(size_t(M) * N);
                const int8_t* p3q = (const int8_t*)q3.contents;
                const float* p3s = (const float*)s3.contents;
                const int8_t* p4q = (const int8_t*)q4.contents;
                const float* p4s = (const float*)s4.contents;
                uint32_t ng = N / 64u;
                for (uint32_t r = 0; r < M; ++r) {
                    for (uint32_t c = 0; c < N; ++c) {
                        size_t idx = size_t(r) * N + c;
                        size_t gidx = size_t(r) * ng + (c / 64u);
                        a[idx] = float(p3q[idx]) * p3s[gidx];
                        b[idx] = float(p4q[idx]) * p4s[gidx];
                    }
                }
                return compare_f32(a.data(), b.data(), a.size());
            };

            p4 = load_pso(dev, lib_df2_m4, "df2_q6_nax_swiglu_q8_m8");
            p3 = load_pso(dev, lib_df2_m3, "df2_q6_nax_swiglu_q8_m8");
            {
                const uint32_t M = 8u;
                Df2GemmParams p {M, 6912u, 2304u, 6912u, 0u, 1u, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> oq, id<MTLBuffer> os) {
                    return [&, pso, oq, os](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:q6_g offset:0 atIndex:2];
                        [enc setBuffer:sc6_g offset:0 atIndex:3];
                        [enc setBuffer:q6_u offset:0 atIndex:4];
                        [enc setBuffer:sc6_u offset:0 atIndex:5];
                        [enc setBuffer:oq offset:0 atIndex:6];
                        [enc setBuffer:os offset:0 atIndex:7];
                        [enc setBytes:&p length:sizeof(p) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(6912u / 128u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, mq8_m4, msc_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, mq8_m3, msc_m3));
                auto st = compare_q8_dequant(mq8_m3, msc_m3, mq8_m4, msc_m4, M, 6912u);
                record("df2_q6_nax_swiglu_q8_m8", "M=8,6912x2304", st.max_abs, st.cos_sim, t4, t3);
            }

            // 25. df2_q4_nax_gemm (M = 1, 8, 64)
            p4 = load_pso(dev, lib_df2_m4, "df2_q4_nax_gemm");
            p3 = load_pso(dev, lib_df2_m3, "df2_q4_nax_gemm");
            for (uint32_t M : {1u, 8u, 64u}) {
                uint32_t splits = (M == 64u) ? 2u : 1u;
                Df2GemmParams p {M, 6144u, 2304u, 6144u, 0u, splits, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o, id<MTLBuffer> pt) {
                    return [&, pso, o, pt](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:q4_qkv offset:0 atIndex:2];
                        [enc setBuffer:sc4_qkv offset:0 atIndex:3];
                        [enc setBuffer:o offset:0 atIndex:4];
                        [enc setBuffer:pt offset:0 atIndex:5];
                        [enc setBytes:&p length:sizeof(p) atIndex:6];
                        [enc dispatchThreadgroups:MTLSizeMake((6144u + 127u) / 128u, splits, (M + 15u) / 16u)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, out_m4, part_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, out_m3, part_m3));
                id<MTLBuffer> cmp4 = (splits == 1u) ? out_m4 : part_m4;
                id<MTLBuffer> cmp3 = (splits == 1u) ? out_m3 : part_m3;
                auto st = compare_f32((float*)cmp3.contents, (float*)cmp4.contents, size_t(splits) * M * 6144u);
                record("df2_q4_nax_gemm", "M=" + std::to_string(M) + ",6144x2304,s" + std::to_string(splits),
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 26. df2_q4_nax_gemm_sk_m8 (M = 1, 8, down 2304x6912)
            p4 = load_pso(dev, lib_df2_m4, "df2_q4_nax_gemm_sk_m8");
            p3 = load_pso(dev, lib_df2_m3, "df2_q4_nax_gemm_sk_m8");
            for (uint32_t M : {1u, 8u}) {
                Df2GemmParams p {M, 2304u, 6912u, 2304u, 0u, 1u, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> o) {
                    return [&, pso, o](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_6k offset:0 atIndex:0];
                        [enc setBuffer:xsc_6k offset:0 atIndex:1];
                        [enc setBuffer:q4_dn offset:0 atIndex:2];
                        [enc setBuffer:sc4_dn offset:0 atIndex:3];
                        [enc setBuffer:o offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(2304u / 32u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, out_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, out_m3));
                auto st = compare_f32((float*)out_m3.contents, (float*)out_m4.contents, size_t(M) * 2304u);
                record("df2_q4_nax_gemm_sk_m8", "M=" + std::to_string(M) + ",2304x6912",
                       st.max_abs, st.cos_sim, t4, t3);
            }

            // 27. df2_q4_nax_swiglu_q8_m8 (M = 8, 6912x2304 -> Q8G64)
            p4 = load_pso(dev, lib_df2_m4, "df2_q4_nax_swiglu_q8_m8");
            p3 = load_pso(dev, lib_df2_m3, "df2_q4_nax_swiglu_q8_m8");
            {
                const uint32_t M = 8u;
                Df2GemmParams p {M, 6912u, 2304u, 6912u, 0u, 1u, 0u, 0u};
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> oq, id<MTLBuffer> os) {
                    return [&, pso, oq, os](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:q4_g offset:0 atIndex:2];
                        [enc setBuffer:sc4_g offset:0 atIndex:3];
                        [enc setBuffer:q4_u offset:0 atIndex:4];
                        [enc setBuffer:sc4_u offset:0 atIndex:5];
                        [enc setBuffer:oq offset:0 atIndex:6];
                        [enc setBuffer:os offset:0 atIndex:7];
                        [enc setBytes:&p length:sizeof(p) atIndex:8];
                        [enc dispatchThreadgroups:MTLSizeMake(6912u / 128u, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, mq8_m4, msc_m4));
                double t3 = bench_gpu_ms(queue, enc_fn(p3, mq8_m3, msc_m3));
                auto st = compare_q8_dequant(mq8_m3, msc_m3, mq8_m4, msc_m4, M, 6912u);
                record("df2_q4_nax_swiglu_q8_m8", "M=8,6912x2304", st.max_abs, st.cos_sim, t4, t3);
            }

            // 28. df2_head_screen2b (Real vocab 200058, 7 drafts, 160 groups, shortlist 1280)
            {
                const uint32_t n_vocab = DF2_VOCAB_VALID;
                const uint32_t n_tiles = (n_vocab + 31u) / 32u;
                id<MTLBuffer> hq2, hsc;
                pack_df2(p_pack_2b, n_vocab, DF2_HIDDEN, 32u, 520, hq2, hsc);
                id<MTLBuffer> sl_m4 = make_buf(dev, size_t(DF2_DRAFTS) * 1280 * 4);
                id<MTLBuffer> sl_m3 = make_buf(dev, size_t(DF2_DRAFTS) * 1280 * 4);
                Df2HeadScreenParams p {n_vocab, n_tiles, DF2_SCREEN_GROUPS, 1280u};
                p4 = load_pso(dev, lib_df2_m4, "df2_head_screen2b");
                p3 = load_pso(dev, lib_df2_m3, "df2_head_screen2b");
                auto enc_fn = [&](id<MTLComputePipelineState> pso, id<MTLBuffer> sl) {
                    return [&, pso, sl](id<MTLComputeCommandEncoder> enc) {
                        [enc setComputePipelineState:pso];
                        [enc setBuffer:xq8_2k offset:0 atIndex:0];
                        [enc setBuffer:xsc_2k offset:0 atIndex:1];
                        [enc setBuffer:hq2 offset:0 atIndex:2];
                        [enc setBuffer:hsc offset:0 atIndex:3];
                        [enc setBuffer:sl offset:0 atIndex:4];
                        [enc setBytes:&p length:sizeof(p) atIndex:5];
                        [enc dispatchThreadgroups:MTLSizeMake(DF2_SCREEN_GROUPS, 1, 1)
                            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    };
                };
                double t4 = bench_gpu_ms(queue, enc_fn(p4, sl_m4), 4, 15);
                double t3 = bench_gpu_ms(queue, enc_fn(p3, sl_m3), 4, 15);
                const uint32_t* a = (const uint32_t*)sl_m3.contents;
                const uint32_t* b = (const uint32_t*)sl_m4.contents;
                size_t total_ids = size_t(DF2_DRAFTS) * 1280u;
                size_t exact = 0;
                for (size_t i = 0; i < total_ids; ++i) {
                    if (a[i] == b[i]) ++exact;
                }
                double match_frac = double(exact) / double(total_ids);
                double diff_metric = 1.0 - match_frac;
                record("df2_head_screen2b", "M=8(7d),V=200058", diff_metric, match_frac, t4, t3, 1e-3, 0.99999);
            }
        }

        std::printf("=============================================================================================================================\n");
        std::printf("TOTAL CASES: %zu | PASSED: %zu | FAILED: %d\n",
                    g_rows.size(), g_rows.size() - size_t(g_failures), g_failures);
        return (g_failures == 0) ? 0 : 1;
    }
}
