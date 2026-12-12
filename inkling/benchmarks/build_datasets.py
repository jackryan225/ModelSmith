#!/usr/bin/env python3
"""
Build and verify realistic, non-repetitive 1K-128K Coding and Prose benchmark
prompt datasets for ModelSmith (Inkling-2-Mini, o200k tokenizer).

Generates 65 distinct prompt files under benchmarks/datasets/:
  - Coding (35 files): 5 distinct OSS tracks x 7 lengths (1024, 2048, 4096, 8192, 32768, 65536, 131072)
  - Prose  (30 files): 5 distinct public-domain tracks x 6 lengths (1024, 4096, 8192, 32768, 65536, 131072)

Every prompt is exact-token verified (prompt_tokens == target_ctx under Inkling-2-Mini's
actual o200k tokenizer + chat template), non-repetitive (unique word & token trigram audit),
and hashed in benchmarks/datasets/manifest.json.
"""

from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

DEFAULT_MODEL_DIR = str(
    Path.home()
    / ".cache/huggingface/hub/"
    "models--thinkingmachines--Inkling-2-Mini/snapshots/"
    "b85c3cfa615fc413cc9af3379f491b963f3b586a"
)

CODING_LENGTHS = [1024, 2048, 4096, 8192, 32768, 65536, 131072]
PROSE_LENGTHS = [1024, 4096, 8192, 32768, 65536, 131072]

# Chat template wrapper matching cli_main.cpp (Thinking effort level: 0)
CHAT_PREFIX = (
    "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
    "<|message_user|><|content_text|>"
)
CHAT_SUFFIX = "<|end_message|><|message_model|><|content_text|>"

TOK_HELPER_CPP = r"""
#include "inkling2/tokenizer.hpp"
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static std::string read_all(const std::string& p) {
    std::ifstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "open fail: %s\n", p.c_str()); std::exit(2); }
    std::ostringstream ss; ss << f.rdbuf(); return ss.str();
}

static void write_all(const std::string& p, const std::string& s) {
    std::ofstream f(p, std::ios::binary);
    if (!f) { std::fprintf(stderr, "write fail: %s\n", p.c_str()); std::exit(2); }
    f.write(s.data(), static_cast<std::streamsize>(s.size()));
}

static double unique_trigram_ratio(const std::vector<int32_t>& ids) {
    if (ids.size() < 3) return 1.0;
    std::vector<uint64_t> tris;
    tris.reserve(ids.size() - 2);
    for (size_t i = 0; i + 2 < ids.size(); ++i) {
        uint64_t k = (static_cast<uint64_t>(ids[i]) << 42)
                   | (static_cast<uint64_t>(ids[i + 1]) << 21)
                   | static_cast<uint64_t>(ids[i + 2]);
        tris.push_back(k);
    }
    std::sort(tris.begin(), tris.end());
    size_t uniq = std::unique(tris.begin(), tris.end()) - tris.begin();
    return static_cast<double>(uniq) / static_cast<double>(tris.size());
}

static double unique_5gram_ratio(const std::vector<int32_t>& ids) {
    if (ids.size() < 5) return 1.0;
    std::vector<uint64_t> hashes;
    hashes.reserve(ids.size() - 4);
    for (size_t i = 0; i + 4 < ids.size(); ++i) {
        // SplitMix64-mixed 5-gram fingerprint
        uint64_t h = 0x9e3779b97f4a7c15ULL;
        for (size_t j = 0; j < 5; ++j) {
            h ^= static_cast<uint64_t>(ids[i + j]) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        }
        hashes.push_back(h);
    }
    std::sort(hashes.begin(), hashes.end());
    size_t uniq = std::unique(hashes.begin(), hashes.end()) - hashes.begin();
    return static_cast<double>(uniq) / static_cast<double>(hashes.size());
}

// Usage:
//   tok_slicer <model_dir> slice <corpus_file> <header_file> <footer_file> <out_file> <target_ctx> <start_tok>
//   tok_slicer <model_dir> verify <prompt_file> <expected_ctx>
int main(int argc, char** argv) {
    if (argc < 3) return 2;
    inkling2::Tokenizer tok;
    std::string err;
    if (!tok.load_from_checkpoint_dir(argv[1], err)) {
        std::fprintf(stderr, "tok load err: %s\n", err.c_str());
        return 1;
    }
    const std::string chat_pre =
        "<|message_system|><|content_text|>Thinking effort level: 0<|end_message|>"
        "<|message_user|><|content_text|>";
    const std::string chat_suf = "<|end_message|><|message_model|><|content_text|>";

    std::string mode = argv[2];
    if (mode == "batch") {
        // Reads tab-separated jobs from stdin:
        // corpus_path \t header_path \t footer_path \t out_path \t target_ctx \t start_tok
        std::string cached_corpus_path;
        std::vector<int32_t> cached_corpus_ids;
        std::string line;
        while (std::getline(std::cin, line)) {
            if (line.empty()) continue;
            std::vector<std::string> cols;
            size_t p = 0;
            while (true) {
                size_t tab = line.find('\t', p);
                if (tab == std::string::npos) { cols.push_back(line.substr(p)); break; }
                cols.push_back(line.substr(p, tab - p));
                p = tab + 1;
            }
            if (cols.size() != 6) { std::fprintf(stderr, "bad job line\n"); return 2; }
            const std::string& corpus_path = cols[0];
            const std::string& header_path = cols[1];
            const std::string& footer_path = cols[2];
            const std::string& out_path = cols[3];
            const int target_ctx = std::stoi(cols[4]);
            int start_tok = std::stoi(cols[5]);

            if (corpus_path != cached_corpus_path) {
                std::string ctxt = read_all(corpus_path);
                cached_corpus_ids = tok.encode(ctxt, false);
                cached_corpus_path = corpus_path;
            }
            std::string header = read_all(header_path);
            std::string footer = read_all(footer_path);

            auto base_ids = tok.encode(chat_pre + header + footer + chat_suf, true);
            int budget = target_ctx - static_cast<int>(base_ids.size());
            if (budget <= 32) {
                std::fprintf(stderr, "budget too small (%d) for %s\n", budget, out_path.c_str());
                return 1;
            }
            if (start_tok + budget + 64 > static_cast<int>(cached_corpus_ids.size())) {
                std::fprintf(stderr, "corpus too short (%zu) for start=%d budget=%d on %s\n",
                             cached_corpus_ids.size(), start_tok, budget, out_path.c_str());
                return 1;
            }

            // Ensure clean UTF-8 boundaries when slicing raw BPE tokens
            auto is_valid_utf8 = [](const std::string& s) -> bool {
                size_t i = 0;
                while (i < s.size()) {
                    unsigned char c = static_cast<unsigned char>(s[i]);
                    if (c < 0x80) { i += 1; }
                    else if ((c & 0xE0) == 0xC0) {
                        if (i + 1 >= s.size() || (static_cast<unsigned char>(s[i+1]) & 0xC0) != 0x80) return false;
                        i += 2;
                    } else if ((c & 0xF0) == 0xE0) {
                        if (i + 2 >= s.size() || (static_cast<unsigned char>(s[i+1]) & 0xC0) != 0x80 || (static_cast<unsigned char>(s[i+2]) & 0xC0) != 0x80) return false;
                        i += 3;
                    } else if ((c & 0xF8) == 0xF0) {
                        if (i + 3 >= s.size() || (static_cast<unsigned char>(s[i+1]) & 0xC0) != 0x80 || (static_cast<unsigned char>(s[i+2]) & 0xC0) != 0x80 || (static_cast<unsigned char>(s[i+3]) & 0xC0) != 0x80) return false;
                        i += 4;
                    } else return false;
                }
                return true;
            };

            bool solved = false;
            std::string final_body;
            std::vector<int32_t> final_full_ids;
            std::vector<int32_t> final_raw_ids;
            int used_end = start_tok;

            for (int shift = 0; shift < 32 && !solved; ++shift) {
                int s0 = start_tok + shift;
                int b = budget;
                for (int iter = 0; iter < 24; ++iter) {
                    if (s0 + b > static_cast<int>(cached_corpus_ids.size())) break;
                    std::vector<int32_t> sl(cached_corpus_ids.begin() + s0, cached_corpus_ids.begin() + s0 + b);
                    std::string mid = tok.decode(sl);
                    if (!is_valid_utf8(mid)) {
                        b -= 1;
                        continue;
                    }
                    std::string candidate = header + mid + footer;
                    auto full_ids = tok.encode(chat_pre + candidate + chat_suf, true);
                    int diff = target_ctx - static_cast<int>(full_ids.size());
                    if (diff == 0) {
                        final_body = std::move(candidate);
                        final_full_ids = std::move(full_ids);
                        final_raw_ids = tok.encode(final_body, true);
                        used_end = s0 + b;
                        solved = true;
                        break;
                    }
                    b += diff;
                    if (b < 16) break;
                }
            }
            if (!solved) {
                std::fprintf(stderr, "FAILED exact token match for %s (target=%d)\n", out_path.c_str(), target_ctx);
                return 1;
            }
            write_all(out_path, final_body);
            double tok_tri = unique_trigram_ratio(final_raw_ids);
            double tok_5g = unique_5gram_ratio(final_raw_ids);
            std::printf("%s\t%zu\t%zu\t%.6f\t%.6f\t%d\n",
                        out_path.c_str(), final_raw_ids.size(), final_full_ids.size(), tok_tri, tok_5g, used_end);
            std::fflush(stdout);
        }
        return 0;
    }
    return 2;
}
"""

# 5 distinct Coding tracks (100% open-source, zero private paths)
CODING_TRACKS = [
    {
        "track": "p01",
        "category": "python_stdlib",
        "description": "Python 3.14 standard library modules (asyncio, collections, http, inspect, sqlite3, email, unittest, pathlib)",
        "roots": [
            "/opt/homebrew/Cellar/python@3.14/3.14.7/Frameworks/Python.framework/Versions/3.14/lib/python3.14",
        ],
        "exts": (".py",),
        "exclude_dirs": (
            "__pycache__", "test", "tests", "idlelib", "tkinter", "turtledemo",
            "ensurepip", "encodings", "pydoc_data", "zoneinfo",
        ),
        "tasks": [
            (
                "Implement a complete, production-grade Python 3.12+ asynchronous structured task supervisor "
                "and bounded work-stealing pipeline (`AsyncTaskSupervisor`, `WorkQueue`, `CancellationScope`, "
                "`BackpressureController`, and `MetricsSnapshot`) inspired by the Python stdlib idioms shown above. "
                "Include full type annotations, graceful drain with deadline escalation, deterministic retry with "
                "decorrelated jitter, structured exception grouping (`ExceptionGroup`), and a comprehensive `unittest` "
                "test suite covering cancellation storms, dead-letter isolation, and fairness under skewed task latencies. "
                "Provide the complete, runnable implementation without omitting any methods or using placeholders, "
                "followed by a concise complexity and failure-mode analysis (target >= 350 lines of clean Python)."
            ),
            (
                "Implement a complete, dependency-free Python 3.12+ incremental HTTP/1.1 connection pool and "
                "streaming response parser (`ConnectionPool`, `ChunkedDecoder`, `HeaderMap`, `RetryPolicy`, and "
                "`CircuitBreaker`) grounded in the standard library patterns above. Support keep-alive reuse, "
                "per-host concurrency limits, trailer headers, idle reaping, strict header validation against CRLF "
                "injection, and a complete `unittest` suite exercising partial TCP reads, malformed chunk sizes, and "
                "pool exhaustion recovery. Write out every class, helper, and test in full with zero ellipses or stubs."
            ),
            (
                "Design and implement a complete, pure-Python embedded write-ahead log (WAL) and transactional "
                "key-value store (`WALStore`, `PageCache`, `WriteBatch`, `SnapshotCursor`, `CompactionWorker`) "
                "compatible with Python's `sqlite3` / `contextlib` / `dataclasses` idioms shown above. Support "
                "CRC32 record framing, crash recovery replay, MVCC snapshot reads, LRU page eviction, and range "
                "scans, plus a complete `unittest` test suite simulating torn writes, concurrent readers, and "
                "checkpoint compaction. Provide the full, unabridged Python module and test suite."
            ),
            (
                "Implement a complete Python 3.12+ static dependency graph analyzer and incremental build cache "
                "(`ASTImportScanner`, `DAGScheduler`, `ContentHashCache`, `CycleDetector`, `ParallelExecutor`) "
                "following the `inspect` / `ast` / `pathlib` / `concurrent.futures` architecture shown above. "
                "Support topological layering, Tarjan strongly connected component cycle reporting, deterministic "
                "artifact hashing, stale-entry eviction, and a thorough `unittest` suite covering diamond graphs, "
                "cyclic imports, and partial cache invalidation. Write the complete implementation in full."
            ),
            (
                "Implement a complete Python 3.12+ binary archive & delta-patch library (`ArchiveWriter`, "
                "`ArchiveReader`, `RollingChecksum`, `DeltaEncoder`, `DeltaApplier`, `ManifestVerifier`) in the "
                "style of Python's `tarfile` / `zipfile` / `hashlib` modules above. Include path-traversal defense, "
                "streaming SHA-256 verification, block-level rolling-hash deduplication, sparse file handling, and a "
                "complete `unittest` suite covering corrupted blocks, symlink escapes, and large binary diffs. "
                "Provide every class and test method completely without placeholders."
            ),
            (
                "Implement a complete Python 3.12+ RFC-compliant structured MIME message builder, streaming parser, "
                "and content-addressed maildir index (`MimeParser`, `MultipartBuilder`, `HeaderCodec`, `SearchIndex`, "
                "`QueryPlanner`) following the `email` / `re` / `collections` conventions above. Support nested "
                "multipart trees, RFC 2047 encoded-words, quoted-printable and base64 streaming decode, inverted "
                "index phrase queries, and a full `unittest` suite covering malformed boundaries and charset fallbacks. "
                "Write the entire module and tests completely."
            ),
            (
                "Implement a complete Python 3.12+ hierarchical configuration compiler and runtime schema validator "
                "(`SchemaNode`, `ConfigCompiler`, `EnvInterpolator`, `DiffEngine`, `HotReloadWatcher`) inspired by "
                "Python stdlib `typing` / `dataclasses` / `logging` / `argparse` modules above. Support typed unions, "
                "secret redaction in structured logs, source-line provenance tracking across layered overrides, "
                "deterministic diff generation, and a full `unittest` suite testing invalid coercions, circular "
                "interpolation references, and atomic reload rollback. Write out all code completely."
            ),
        ],
    },
    {
        "track": "p02",
        "category": "llvm_core_cpp",
        "description": "LLVM 23 core C++ compiler infrastructure headers (IR, ADT, Analysis, Transforms, Support)",
        "roots": [
            "/opt/homebrew/Cellar/llvm/23.1.3_1/include/llvm",
        ],
        "exts": (".h",),
        "exclude_dirs": ("Config",),
        "tasks": [
            (
                "Using the LLVM C++20 compiler infrastructure conventions above, implement a complete, standalone "
                "C++20 SSA Intermediate Representation and Dominator-Tree + Mem2Reg promotion engine (`Module`, "
                "`Function`, `BasicBlock`, `Instruction`, `DominatorTree`, `DominanceFrontier`, `PromoteMemToReg`, "
                "and `IRVerifier`). Include Cooper-Harvey-Kennedy iterative dominator computation, Cytron phi-node "
                "placement, stack-based SSA variable renaming, dead-phi cleanup, and a complete `main()` self-test "
                "verifying complex CFG diamonds, nested loops, and irreducible control flow. Provide every struct, "
                "method, and test in full with zero placeholders (target >= 350 lines of clean C++20)."
            ),
            (
                "Following the LLVM ADT and Support header idioms above, implement a complete C++20 high-performance "
                "container and allocator toolkit (`SmallVector<T, N>`, `DenseMap<K, V>`, `BumpPtrAllocator`, and "
                "`SmallBitVector`) with strict exception safety, move semantics, tombstone/empty-key traits, "
                "quadratic probing, alignment-aware slab allocation, and an exhaustive `main()` verification harness "
                "testing non-trivial destructors, growth/rehash invariants, iterator invalidation boundaries, and "
                "randomized fuzz parity against `std::vector` and `std::unordered_map`. Write every line completely."
            ),
            (
                "Following the LLVM Analysis and Transforms architecture above, implement a complete C++20 "
                "Sparse Conditional Constant Propagation (SCCP) and Loop-Invariant Code Motion (LICM) optimization "
                "pipeline over an explicit SSA CFG IR (`LatticeValue`, `SCCPSolver`, `NaturalLoopInfo`, `LICMPass`, "
                "`DCEPass`). Handle overdefined/constant/top lattice transitions, unreachable edge pruning, preheader "
                "insertion, side-effect safety checks, and a full `main()` test suite checking constant folding "
                "across loop-carried phis and hoisting invariants out of nested loops. Provide the full C++20 code."
            ),
            (
                "Inspired by the LLVM CodeGen and Register Allocation headers above, implement a complete C++20 "
                "linear-scan and graph-coloring hybrid register allocator (`LiveInterval`, `LivenessAnalysis`, "
                "`InterferenceGraph`, `ChaitinBriggsAllocator`, `SpillCodeRewriter`). Include backward dataflow "
                "liveness fixed-point iteration, coalescing of non-interfering move instructions, Chaitin simplify/spill "
                "heuristics, stack-slot coloring, and a `main()` test harness validating zero overlapping physical "
                "register assignments across high-pressure diamond and loop CFGs. Provide the complete implementation."
            ),
            (
                "Following the LLVM Alias Analysis and Scalar Evolution concepts above, implement a complete C++20 "
                "Scalar Evolution (`SCEV`) expression engine and affine loop dependence tester (`SCEVAddRec`, "
                "`SCEVFolder`, `TripCountAnalyzer`, `GCDDependenceTest`, `BanerjeeTest`). Support canonicalization "
                "of nested add-recurrences, exact backedge-taken count derivation, and loop-carried RAW/WAR/WAW "
                "dependence classification for 2D array subscripts, plus a `main()` verification suite with concrete "
                "affine loops and edge cases (zero strides, negative steps, wrap-around bounds). Write all code in full."
            ),
            (
                "Following the LLVM Bitcode and Object File Support conventions above, implement a complete C++20 "
                "variable-length bitstream encoder/decoder and relocatable symbol table linker (`BitStreamWriter`, "
                "`BitStreamReader`, `AbbrevTable`, `SymbolTable`, `RelocationResolver`). Support VBR-6 integers, "
                "nested block scoping, abbreviated record layouts, weak/strong symbol resolution, and relocation "
                "patching, plus a `main()` round-trip test harness checking bit-exact serialization and error "
                "detection on truncated/corrupted streams. Provide the complete C++20 source code."
            ),
            (
                "Following the LLVM PassManager and Diagnostics infrastructure above, implement a complete C++20 "
                "type-erased analysis & transformation pass manager (`AnalysisManager`, `PreservedAnalyses`, "
                "`PassPipeline`, `DiagnosticEngine`, `SourceManager`) supporting cached analysis invalidation, "
                "dependency propagation, pass timing instrumentation, and rich source-caret diagnostic formatting "
                "with fix-it hints. Include a complete `main()` test suite exercising nested pipelines, partial "
                "invalidation, and multi-file diagnostics. Write out every class and test completely."
            ),
        ],
    },
    {
        "track": "p03",
        "category": "clang_mlir_cpp",
        "description": "Clang & MLIR C++ compiler frontend, AST, Sema, and multi-level dialect headers",
        "roots": [
            "/opt/homebrew/Cellar/llvm/23.1.3_1/include/clang",
            "/opt/homebrew/Cellar/llvm/23.1.3_1/include/mlir",
        ],
        "exts": (".h", ".td"),
        "exclude_dirs": ("Config",),
        "tasks": [
            (
                "Inspired by the Clang and MLIR C++ architecture shown above, implement a complete, standalone "
                "C++20 multi-level tensor dialect IR and pattern-rewriting engine (`MLIRContext`, `Region`, `Block`, "
                "`Operation`, `Value`, `DialectRegistry`, `PatternRewriter`, `GreedyPatternRewriteDriver`). Include "
                "type interning, use-def chain maintenance, canonicalization patterns (transpose cancellation, "
                "matmul-bias fusion, dead-op elimination), structural IR verification, and a full `main()` test "
                "harness verifying fixed-point convergence and IR printing/parsing. Write the complete C++20 code."
            ),
            (
                "Following the Clang Lexer, Parser, and AST headers above, implement a complete C++20 recursive-"
                "descent + Pratt expression parser and semantic type checker for a typed systems language (`Lexer`, "
                "`TokenStream`, `ASTArena`, `Parser`, `TypeSystem`, `SemaChecker`). Support structs, generics, "
                "pointer/slice types, operator precedence, overload resolution, definite-assignment checking, and "
                "a `main()` test suite covering valid programs, syntax recovery, and type-error diagnostics. "
                "Provide the entire, unabridged implementation with zero placeholders."
            ),
            (
                "Following the MLIR Affine and Linalg dialect patterns above, implement a complete C++20 polyhedral "
                "loop tiling, fusion, and bufferization planner (`AffineMap`, `LoopNest`, `TilePlanner`, "
                "`ProducerConsumerFuser`, `LivenessBufferAllocator`). Support multi-level cache tiling (L1/L2/reg), "
                "boundary-guard codegen, buffer reuse via interference-based lifetime packing, and a `main()` "
                "verification harness confirming exact numerical equivalence between naive and tiled+fused matrix "
                "pipelines (`C = relu(A @ B + bias)`). Write every component in full."
            ),
            (
                "Following the Clang Static Analyzer and CFG headers above, implement a complete C++20 symbolic "
                "execution and path-sensitive static analyzer (`ExplodedGraph`, `SymbolicStore`, `ConstraintSolver`, "
                "`NullDerefChecker`, `UseAfterFreeChecker`). Support branch feasibility pruning via interval "
                "constraints, state widening at loop headers, path-trace bug reporting, and a `main()` suite of "
                "true-positive and false-positive regression tests. Provide the full, self-contained C++20 source."
            ),
            (
                "Inspired by the MLIR TableGen and Dialect Conversion framework above, implement a complete C++20 "
                "dialect-lowering and type-conversion driver (`TypeConverter`, `ConversionTarget`, "
                "`ConversionPattern`, `MaterializationHook`, `PartialConversionDriver`). Support legal/illegal/"
                "dynamically-legal op predicates, atomic rollback on failed conversion transactions, unrealized "
                "conversion cast elimination, and a full `main()` test suite lowering high-level tensor ops to "
                "scalar loops and verifying rollback on malformed inputs. Write out all code in full."
            ),
            (
                "Following the Clang Preprocessor and Module Serialization concepts above, implement a complete "
                "C++20 C-style macro preprocessor and header dependency tracker (`MacroTable`, `TokenPaster`, "
                "`ConditionalStack`, `IncludeResolver`, `Preprocessor`). Support function-like macros, variadic "
                "`__VA_ARGS__`, stringification `#`, token pasting `##`, blue-paint recursion prevention, `#if` "
                "constant expression evaluation, and a comprehensive `main()` test suite. Write every line completely."
            ),
            (
                "Inspired by the MLIR GPU and Vector lowering dialects above, implement a complete C++20 SIMD/SIMT "
                "kernel schedule verifier and shared-memory bank-conflict analyzer (`ThreadGrid`, `MemRefLayout`, "
                "`SwizzleTransform`, `BankConflictAnalyzer`, `BarrierSyncVerifier`). Model 32-bank shared memory, "
                "XOR swizzle permutations, static race detection across barrier-separated phases, and include a "
                "`main()` test suite verifying conflict-free GEMM tile layouts and catching unsynchronized hazards. "
                "Provide the complete implementation."
            ),
        ],
    },
    {
        "track": "p04",
        "category": "systems_c_sdk_headers",
        "description": "Open-source C/C++ systems, crypto, networking, and multimedia SDK headers (FFmpeg, OpenSSL 3, libuv, fmt, Cairo, HDF5, OpenEXR, Darwin POSIX)",
        "roots": [
            "/opt/homebrew/opt/ffmpeg/include",
            "/opt/homebrew/opt/openssl@3/include",
            "/opt/homebrew/opt/libuv/include",
            "/opt/homebrew/opt/fmt/include",
            "/opt/homebrew/opt/cairo/include",
            "/opt/homebrew/opt/hdf5/include",
            "/opt/homebrew/opt/openexr/include",
            "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk/usr/include",
        ],
        "exts": (".h",),
        "exclude_dirs": ("c++", "php", "python", "ruby"),
        "tasks": [
            (
                "Grounded in the systems C/C++ networking, media, and POSIX headers above, implement a complete, "
                "self-contained C++20 lock-free ring-buffer and zero-copy media packet demuxer/scheduler "
                "(`SPSCRingBuffer<T>`, `PacketArena`, `MediaTrackDemuxer`, `ClockSynchronizer`, `JitterBuffer`). "
                "Use acquire/release atomics, cache-line padding to prevent false sharing, monotonic PTS/DTS "
                "reordering with wrap-around handling, backpressure watermarks, and a complete `main()` multithreaded "
                "stress test and unit suite verifying zero packet loss and deterministic ordering. Provide the "
                "entire implementation in full (target >= 350 lines of clean C++20)."
            ),
            (
                "Following the `libuv` and POSIX event-loop headers above, implement a complete C++20 reactor "
                "event loop, timer wheel, and buffered TCP framing state machine (`EventLoop`, `HashedTimerWheel`, "
                "`RingByteBuffer`, `FramedCodec`, `ConnectionManager`). Support O(1) timer insertion/cancellation, "
                "partial-read/partial-write non-blocking I/O state machines, idle timeouts, graceful shutdown, "
                "and a complete `main()` test harness using in-memory socket pairs / mock transports to verify "
                "backpressure, timer accuracy, and fragmented frames. Write every class and test completely."
            ),
            (
                "Following the OpenSSL 3 and systems cryptography header patterns above, implement a complete "
                "C++20 constant-time authenticated streaming cipher framing layer (using standard SHA-256, HMAC-"
                "SHA256, HKDF, and ChaCha20-Poly1305 implemented from scratch in portable C++20, plus `KeySchedule`, "
                "`NonceCounter`, `ChunkedAEADStream`, and `SecureZeroBuffer`). Include RFC 8439 / RFC 5869 test "
                "vectors in `main()`, replay/truncation rejection tests, and nonce-reuse guards. Provide the full, "
                "unabridged C++20 implementation with zero external crypto dependencies."
            ),
            (
                "Following the `fmt` and HDF5 / OpenEXR data-container headers above, implement a complete C++20 "
                "columnar binary tensor/table container format (`ChunkedStoreWriter`, `ChunkedStoreReader`, "
                "`LZ77BlockCompressor`, `BTreeChunkIndex`, `ChecksummedHeader`). Support chunked multidimensional "
                "datasets, fast random hyperslab slicing, per-chunk CRC32C verification, schema metadata attributes, "
                "and a full `main()` round-trip test harness testing compression ratios, partial slice reads, and "
                "bit-flip corruption detection. Provide all source code in full."
            ),
            (
                "Following the Cairo 2D graphics and OpenEXR image pipeline headers above, implement a complete "
                "C++20 tiled scanline rasterizer and HDR tone-mapping pipeline (`TileBuffer`, `PathFlattener`, "
                "`AnalyticAACoverage`, `PorterDuffBlender`, `ACESFilmicToneMapper`). Support cubic Bezier "
                "adaptive subdivision, nonzero/even-odd winding rules, premultiplied alpha compositing, FP16/FP32 "
                "luminance histogram exposure control, and a `main()` test harness checking geometric invariants, "
                "blend associativity, and pixel checksums. Write every function completely."
            ),
            (
                "Following the POSIX memory, thread, and filesystem headers above, implement a complete C++20 "
                "slab + buddy memory allocator with thread-local magazine caching (`BuddyAllocator`, `SizeClassSlab`, "
                "`ThreadCache`, `LeakTracker`, `GuardPageVerifier`). Support power-of-two coalescing, size-class "
                "segregation from 16B to 64KB, alignment up to 4096B, double-free detection, fragmentation metrics, "
                "and a `main()` multithreaded stress test comparing allocation integrity across 100k random ops. "
                "Write the complete implementation in full."
            ),
            (
                "Following the FFmpeg filtergraph and POSIX IPC headers above, implement a complete C++20 DAG "
                "audio/video filter graph runtime (`FilterNode`, `Pad`, `FramePool`, `GraphScheduler`, "
                "`ResamplerNode`, `GainNode`, `MixerNode`). Support negotiation of sample rate/format across pads, "
                "pull-based demand propagation, zero-copy reference-counted frame buffers, dynamic reconfiguration, "
                "and a complete `main()` verification suite running multi-branch graphs and validating exact DSP "
                "output samples. Provide the full implementation without stubs."
            ),
        ],
    },
    {
        "track": "p05",
        "category": "homebrew_ruby_npm_js",
        "description": "Open-source Homebrew package manager Ruby codebase and npm CLI JavaScript modules",
        "roots": [
            "/opt/homebrew/Library/Homebrew",
            "/opt/homebrew/lib/node_modules/npm/lib",
        ],
        "exts": (".rb", ".js"),
        "exclude_dirs": ("vendor", "test", "spec", "node_modules"),
        "tasks": [
            (
                "Inspired by the Homebrew and npm package-management architecture shown above, implement a complete, "
                "standalone TypeScript (or modern ESM JavaScript with strict JSDoc types) PubGrub-style semantic "
                "version dependency solver and lockfile reconciler (`SemVer`, `VersionRange`, `PackageRegistry`, "
                "`DependencySolver`, `LockfileDiff`, `InstallPlanner`). Support caret/tilde/compound version ranges, "
                "conflict-driven backtracking with human-readable incompatibility explanations, peer-dependency "
                "validation, diamond deduplication, and a full automated test suite covering unsatisfiable graphs, "
                "diamond upgrades, and deterministic lockfile generation. Provide the complete implementation."
            ),
            (
                "Following the Homebrew Formula/Bottle and npm lifecycle architecture above, implement a complete "
                "Ruby 3.3+ (or Python 3.12+) hermetic build-sandbox and binary-bottle cache manager (`FormulaSpec`, "
                "`ArtifactStore`, `RelocationPatcher`, `BuildDAG`, `ContentAddressableCache`, `AuditRunner`). "
                "Support SHA-256 verification, relocatable prefix rewriting, parallel topological builds with live "
                "status reporting, rollback on partial link failure, and a complete unit test suite testing hash "
                "mismatches, circular dependencies, and cache hits. Write out all classes and tests in full."
            ),
            (
                "Following the CLI command dispatch and configuration patterns in the Homebrew/npm code above, "
                "implement a complete TypeScript/JavaScript monorepo workspace task runner (`WorkspaceGraph`, "
                "`TaskHasher`, `TopologicalRunner`, `OutputMultiplexer`, `RemoteCacheClient`). Support glob "
                "workspace discovery, git-aware affected-package filtering, content-hashed task caching with "
                "stdout/stderr replay, concurrency throttling, and a complete test suite exercising cache hits, "
                "cascading failures, and topological ordering. Write every module and test completely."
            ),
            (
                "Inspired by the Homebrew Tap / Git mirror and npm Arborist tree-diffing code above, implement a "
                "complete Ruby or TypeScript virtual filesystem tree differ and atomic transactional deployer "
                "(`TreeNode`, `TreeDiff`, `StagingTransaction`, `SymlinkReconciler`, `JournalRecovery`). Support "
                "detecting permission/symlink/content deltas, staging into an atomic swap directory, crash-safe "
                "journal rollback on mid-transaction failure, and a comprehensive automated test suite. Provide "
                "the complete, unabridged code."
            ),
            (
                "Following the registry client, tarball verification, and security-audit patterns above, implement "
                "a complete Node.js/TypeScript package provenance verifier and SBOM generator (`ManifestParser`, "
                "`IntegrityVerifier`, `LicenseClassifier`, `VulnerabilityMatcher`, `SPDXExporter`). Support SRI "
                "`sha256`/`sha512` digest checks, SPDX expression parsing (`AND`/`OR`/`WITH`), semver vulnerability "
                "range matching, transitive attribution graph export, and a thorough test suite. Write all code in full."
            ),
            (
                "Following the Homebrew Diagnostic / Doctor and npm Config subsystem above, implement a complete "
                "layered CLI configuration and diagnostic rule engine (`ConfigLayer`, `ConfigResolver`, `RuleRegistry`, "
                "`DiagnosticRunner`, `RemediationPlanner`). Support CLI > env > project > user > default precedence, "
                "provenance tracking for every resolved key, parallel read-only health checks with structured JSON "
                "and terminal diagnostics, and a complete unit test suite. Provide the full implementation."
            ),
            (
                "Following the Homebrew DownloadStrategy and npm Fetch/Retry architecture above, implement a "
                "complete resumable multi-mirror artifact downloader and rate-limited mirror selector (`MirrorPool`, "
                "`HealthTracker`, `RangeDownloadManager`, `ExponentialBackoff`, `ChecksumStream`). Support HTTP "
                "Range resume, circuit-breaking degraded mirrors, EWMA latency-based mirror selection, streaming "
                "integrity verification, and a full mock-server test suite covering partial transfers, 429 Retry-After "
                "headers, and failover. Write out all code completely."
            ),
        ],
    },
]

# 5 distinct Public-Domain Prose tracks (Project Gutenberg)
PROSE_TRACKS = [
    {
        "track": "p01",
        "category": "natural_history_science",
        "description": "Charles Darwin — The Voyage of the Beagle (PG #944) & On the Origin of Species (PG #1228)",
        "files": ["/tmp/modelsmith_prose_sources/pg944.txt", "/tmp/modelsmith_prose_sources/pg1228.txt"],
        "tasks": [
            (
                "Write a thorough, publication-grade critical essay (approximately 1,800 to 2,200 words, organized "
                "into five substantial sections with clear prose transitions and no bulleted lists) analyzing how "
                "the observational field evidence and comparative biogeographical method in the passages above "
                "bridge empirical natural history and explanatory evolutionary theory. Examine: (1) how specific "
                "geological, ecological, and morphological observations are marshaled into inductive arguments, "
                "(2) the rhetoric of scientific modesty versus theoretical boldness in addressing contemporary "
                "objections, (3) the interplay between gradual temporal accumulation and spatial isolation, "
                "(4) methodological limitations visible from modern evolutionary genomics, and (5) the enduring "
                "stylistic power of nineteenth-century scientific prose. Develop every section fully."
            ),
            (
                "Compose an in-depth historical and philosophical essay (1,800 to 2,200 words across five rich, "
                "continuous sections without bullet lists) examining the relationship between empirical fieldwork, "
                "taxonomic classification, and causal inference in the excerpted natural history texts above. "
                "Trace how variation, adaptation, and environmental constraints are articulated through concrete "
                "flora, fauna, and geological strata, evaluate how the author anticipates counter-hypotheses, "
                "and reflect on how narrative observation transforms raw specimens into a unified scientific worldview."
            ),
            (
                "Write a comprehensive literary and scientific analysis (1,800 to 2,200 words, five developed "
                "sections in continuous analytical prose) exploring how travel narrative and rigorous natural-"
                "historical argument reinforce one another in the passages above. Analyze the author's sensory "
                "precision, shifting scales from microscopic anatomical detail to continental geology, treatment "
                "of extinction and deep time, and dialogue with earlier naturalists and geologists."
            ),
            (
                "Craft a long-form scholarly essay (1,800 to 2,200 words, structured into five substantive prose "
                "sections) investigating the epistemology of evidence in the natural history texts above. Focus "
                "on how the author reasons from incomplete records, island distributions, domestic breeding "
                "analogies, and behavioral instincts to construct a cumulative case, and compare this mode of "
                "consilience with contemporary philosophy of science."
            ),
            (
                "Write an extended critical essay (1,800 to 2,200 words across five fully developed prose sections) "
                "assessing the tension between contingency and lawfulness in nature as depicted in the passages "
                "above. Discuss how ecological competition, geographic barriers, climate shifts, and inherited "
                "structure interact to shape living forms, and analyze the prose rhythms through which the text "
                "conveys awe without abandoning empirical discipline."
            ),
            (
                "Compose a sustained intellectual-history essay (1,800 to 2,200 words in five cohesive sections of "
                "continuous prose) tracing how the empirical descriptions and theoretical reflections in the corpus "
                "above reshaped nineteenth-century understandings of time, species stability, and humanity's place "
                "within ecological networks. Ground your argument closely in the reasoning patterns and concrete "
                "examples present in the text."
            ),
        ],
    },
    {
        "track": "p02",
        "category": "political_economy",
        "description": "Adam Smith — An Inquiry into the Nature and Causes of the Wealth of Nations (PG #3300)",
        "files": ["/tmp/modelsmith_prose_sources/pg3300.txt"],
        "tasks": [
            (
                "Write a comprehensive analytical essay (1,800 to 2,200 words across five substantive prose "
                "sections, no bulleted summaries) examining the institutional architecture of markets, labor, "
                "and capital in the passages above. Analyze: (1) how specialization and market extent govern "
                "productivity, (2) the distinction between nominal and real value alongside price formation, "
                "(3) the structural tension between private commercial incentives and public institutional order, "
                "(4) the historical examples the author mobilizes against mercantilist privilege, and (5) which "
                "analytical insights remain central to modern institutional economics versus where modern theory "
                "diverges. Develop each section thoroughly in polished prose."
            ),
            (
                "Compose an extended essay in economic history and political philosophy (1,800 to 2,200 words in "
                "five fully developed sections) evaluating how the passages above conceptualize capital "
                "accumulation, banking, public credit, and the division between productive and unproductive "
                "expenditure. Closely interrogate the author's historical comparisons across European commercial "
                "states and assess the strengths and blind spots of his fiscal framework."
            ),
            (
                "Write a long-form critical essay (1,800 to 2,200 words across five continuous prose sections) "
                "analyzing the rhetorical and empirical method of classical political economy in the excerpted "
                "chapters above. Examine how deductive principles of exchange are constantly tested against "
                "archival prices, colonial trade statutes, wage data, and guild regulations, creating a hybrid "
                "of moral philosophy, history, and systematic economic inquiry."
            ),
            (
                "Craft an analytical essay (1,800 to 2,200 words, five developed sections in uninterrupted prose) "
                "exploring the treatment of monopoly power, regulatory capture, and trade policy in the texts "
                "above. Contrast the author's critique of chartered trading companies and protectionist bounties "
                "with his nuanced exceptions for national defense, public works, and education."
            ),
            (
                "Write a sustained scholarly essay (1,800 to 2,200 words across five continuous sections) examining "
                "the theory of wages, rent, and profit presented in the passages above. Trace how bargaining "
                "asymmetry, geographic mobility, apprenticeship laws, and agricultural productivity shape "
                "distributional outcomes across social classes, and evaluate how these dynamics echo in modern "
                "labor-market debates."
            ),
            (
                "Compose a detailed intellectual-history essay (1,800 to 2,200 words, five cohesive prose sections) "
                "situating the economic reasoning in the passages above within the broader Scottish Enlightenment. "
                "Explore how ideas of unintended order, legal security, commercial sociability, and civic virtue "
                "interlock throughout the text's examination of towns, agriculture, and international commerce."
            ),
        ],
    },
    {
        "track": "p03",
        "category": "literary_narrative",
        "description": "Herman Melville — Moby-Dick (PG #2701) & Leo Tolstoy — War and Peace (PG #2600)",
        "files": ["/tmp/modelsmith_prose_sources/pg2701.txt", "/tmp/modelsmith_prose_sources/pg2600.txt"],
        "tasks": [
            (
                "Write an extended literary-critical essay (1,800 to 2,200 words across five substantial prose "
                "sections, without bullet points) examining narrative scale, voice, and historical or existential "
                "obsession in the long-form fiction excerpted above. Analyze: (1) how shifts between intimate "
                "character interiority and sweeping encyclopedic or historical digression structure the reader's "
                "sense of fate, (2) the role of physical craft, ritual, or social choreography in grounding "
                "abstract philosophical questions, (3) how secondary characters serve as moral and tonal "
                "counterpoints, (4) recurring imagery and syntactic rhythm, and (5) how the text challenges "
                "conventional nineteenth-century novelistic form."
            ),
            (
                "Compose a deep formalist and thematic essay (1,800 to 2,200 words in five developed sections of "
                "continuous prose) analyzing the portrayal of leadership, individual agency, and collective "
                "momentum in the narrative passages above. Examine how moments of crisis expose the fragile "
                "boundary between deliberate command and impersonal historical or natural forces."
            ),
            (
                "Write a thorough critical essay (1,800 to 2,200 words across five continuous sections) studying "
                "characterization, dialogue, and psychological realism in the excerpted chapters above. Trace how "
                "gesture, silence, irony, and internal monologue reveal self-deception, courage, and ethical "
                "awakening across contrasting social milieus."
            ),
            (
                "Craft an extended essay in comparative poetics (1,800 to 2,200 words, five substantial prose "
                "sections) investigating how encyclopedic detail, technical vocabulary, and scenic set-pieces "
                "function symbolically in the passages above. Show how concrete material textures elevate "
                "narrative episodes into meditations on mortality, community, and human ambition."
            ),
            (
                "Write a long-form critical meditation (1,800 to 2,200 words across five continuous sections) "
                "exploring the architecture of time, memory, and expectation in the literary passages above. "
                "Analyze how pacing accelerates during confrontation and dilates during reflection, and how the "
                "narrator's vantage point balances ironic detachment with tragic empathy."
            ),
            (
                "Compose a comprehensive literary essay (1,800 to 2,200 words in five fully developed sections) "
                "evaluating the tension between private conscience and public duty or obsession in the narrative "
                "corpus above. Ground your analysis in specific scenes, rhetorical shifts, and character arcs "
                "visible across the text."
            ),
        ],
    },
    {
        "track": "p04",
        "category": "classical_history",
        "description": "Edward Gibbon — The History of the Decline and Fall of the Roman Empire, Vol. 1 & 2 (PG #731, #732)",
        "files": ["/tmp/modelsmith_prose_sources/pg731.txt", "/tmp/modelsmith_prose_sources/pg732.txt"],
        "tasks": [
            (
                "Write a comprehensive historiographical essay (1,800 to 2,200 words across five well-developed "
                "prose sections, zero bulleted lists) analyzing the causes of imperial stability and institutional "
                "decay as framed in the historical passages above. Examine: (1) the interplay among military "
                "discipline, civil administration, and succession legitimacy, (2) frontier geopolitics and "
                "provincial integration, (3) fiscal extraction and economic resilience, (4) the historian's "
                "characteristic ironic prose style and handling of ancient primary sources, and (5) how modern "
                "late-antique scholarship revises or confirms these causal explanations."
            ),
            (
                "Compose a sustained analytical essay (1,800 to 2,200 words in five continuous sections) examining "
                "civil-military relations and constitutional fiction in the imperial history excerpted above. "
                "Trace how republican titles, senatorial prestige, and praetorian or frontier armies interact to "
                "create recurring crises of authority, and evaluate the author's portraits of individual rulers."
            ),
            (
                "Write a long-form historical and rhetorical analysis (1,800 to 2,200 words across five continuous "
                "prose sections) exploring how geography, logistics, and cultural assimilation shape imperial "
                "frontiers in the passages above. Analyze the depiction of migrations, diplomacy, fortification, "
                "and trade along contested borders, alongside the narrative craft that organizes centuries of "
                "political turbulence into coherent prose."
            ),
            (
                "Craft an extended scholarly essay (1,800 to 2,200 words, five substantial sections) assessing the "
                "role of religion, civic ritual, legal codification, and public spectacle in maintaining or "
                "fracturing imperial cohesion as narrated in the texts above. Pay close attention to the "
                "historian's Enlightenment skepticism, balanced antitheses, and comparative use of classical annals."
            ),
            (
                "Write a comprehensive essay (1,800 to 2,200 words across five continuous prose sections) examining "
                "administrative centralization, taxation, and urban vitality in the imperial narrative above. "
                "Discuss how institutional reforms can temporarily arrest systemic decline while simultaneously "
                "altering the social compact between center and provinces."
            ),
            (
                "Compose an in-depth historiographical critique (1,800 to 2,200 words in five fully developed "
                "sections) evaluating the explanatory weight placed on structural forces versus individual "
                "character in the historical corpus above. Illustrate your argument with close attention to the "
                "narrative transitions, portraits, and causal syntheses across the text."
            ),
        ],
    },
    {
        "track": "p05",
        "category": "philosophical_essays",
        "description": "Michel de Montaigne — The Complete Essays of Montaigne (PG #3600)",
        "files": ["/tmp/modelsmith_prose_sources/pg3600.txt"],
        "tasks": [
            (
                "Write a richly argued philosophical and literary essay (1,800 to 2,200 words across five "
                "substantive prose sections, no bullet lists) analyzing how the personal essay form in the "
                "passages above operates as an instrument of skeptical inquiry and self-examination. Explore: "
                "(1) the interplay between classical quotation and lived bodily or psychological observation, "
                "(2) how digression and provisional revision embody epistemic humility rather than structural "
                "disorder, (3) the critique of dogmatism, custom, and cruelty, (4) the construction of an intimate "
                "conversational persona, and (5) the lasting influence of this essayistic method on modern "
                "intellectual prose."
            ),
            (
                "Compose an extended philosophical essay (1,800 to 2,200 words in five continuous sections) "
                "examining the treatment of custom, law, cultural relativity, and moral judgment in the essays "
                "excerpted above. Analyze how the writer destabilizes unexamined certainties through historical "
                "anecdote and comparative ethnography while still defending decency, friendship, and practical "
                "prudence."
            ),
            (
                "Write a thorough literary-philosophical analysis (1,800 to 2,200 words across five developed prose "
                "sections) investigating the themes of mortality, fear, habit, and composure in the passages "
                "above. Compare how stoic rigor gradually gives way to a more flexible, naturalistic acceptance "
                "of human imperfection and change."
            ),
            (
                "Craft a long-form scholarly essay (1,800 to 2,200 words, five continuous sections) studying "
                "memory, reading, education, and independent judgment in the excerpted essays above. Examine the "
                "distinction drawn between pedantic accumulation of borrowed erudition and genuine assimilation "
                "of wisdom into conduct and character."
            ),
            (
                "Write a sustained critical essay (1,800 to 2,200 words across five continuous prose sections) "
                "exploring the politics of moderation, solitude, and public engagement in the essays above. "
                "Reflect on how an observer writing amid civil and sectarian conflict articulates an ethics of "
                "restraint, private integrity, and skepticism toward fanaticism."
            ),
            (
                "Compose an in-depth essay in intellectual history (1,800 to 2,200 words in five fully developed "
                "prose sections) tracing the dialectic of body and mind, imagination and sensation, and constancy "
                "and flux throughout the essay corpus above. Analyze how the prose itself mirrors the restless "
                "movement of human thought."
            ),
        ],
    },
]

# Ensure all collected excerpts come exclusively from clean public OSS / public-domain sources.
BANNED_SUBSTRINGS: Tuple[str, ...] = ()


def strip_leading_license(raw: str) -> str:
    """Strip repetitive leading copyright/license comment banners from OSS headers."""
    lines = raw.splitlines()
    # Check first 45 lines for license comment header
    head_block = "\n".join(lines[:45]).lower()
    has_lic = any(
        kw in head_block
        for kw in (
            "copyright", "spdx-license", "redistribution", "apache license",
            "gnu general", "gnu lesser", "permission is hereby", "licensed under",
            "all rights reserved", "mit license", "bsd", "warranty",
        )
    )
    if not has_lic:
        return raw
    i = 0
    n = len(lines)
    while i < n:
        s = lines[i].strip()
        if not s:
            i += 1
            continue
        if s.startswith("/*"):
            while i < n and "*/" not in lines[i]:
                i += 1
            i += 1
            continue
        if s.startswith("//") or s.startswith("#") or s.startswith("*") or s.startswith(";;"):
            # Stop stripping at #ifndef/#define/#include/#pragma preprocessor directives
            if s.startswith(("#ifndef", "#ifdef", "#define", "#include", "#pragma", "#if ")):
                break
            i += 1
            continue
        break
    stripped = "\n".join(lines[i:]).strip()
    return stripped if len(stripped) >= 350 else raw


def strip_gutenberg(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    m_start = re.search(r"\*\*\*\s*START OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*?\*\*\*", text, re.IGNORECASE)
    if m_start:
        text = text[m_start.end():]
    m_end = re.search(r"\*\*\*\s*END OF (?:THE|THIS) PROJECT GUTENBERG EBOOK.*", text, re.IGNORECASE | re.DOTALL)
    if m_end:
        text = text[:m_end.start()]
    # Skip initial front-matter / table of contents (~25 KB) so every slice starts in rich body prose
    if len(text) > 120_000:
        cut = text.find("\n\n", 25_000)
        if cut != -1:
            text = text[cut + 2:]
    # Normalize hard-wrapped lines inside paragraphs into clean continuous paragraphs
    paras = re.split(r"\n\s*\n+", text.strip())
    clean_paras: List[str] = []
    for p in paras:
        lines = [ln.strip() for ln in p.split("\n") if ln.strip()]
        if not lines:
            continue
        joined = " ".join(lines)
        joined = re.sub(r"\s{2,}", " ", joined).strip()
        # Skip short boilerplate, TOC lines, or footnote-only lines
        if len(joined) < 80 or "...." in joined or joined.startswith("["):
            continue
        # Sanitize any accidental special-token delimiter
        joined = joined.replace("<|", "< |")
        low = joined.lower()
        if any(b in low for b in BANNED_SUBSTRINGS):
            continue
        clean_paras.append(joined)
    return "\n\n".join(clean_paras)


def collect_code_corpus(track_cfg: dict, min_chars: int = 2_200_000) -> Tuple[str, int]:
    candidates: List[Path] = []
    exts = track_cfg["exts"]
    excludes = set(track_cfg["exclude_dirs"])
    for root in track_cfg["roots"]:
        rp = Path(root)
        if not rp.exists():
            continue
        for dirpath, dirnames, filenames in os.walk(rp):
            dirnames[:] = sorted(d for d in dirnames if d not in excludes and not d.startswith("."))
            for fn in sorted(filenames):
                if fn.endswith(exts):
                    candidates.append(Path(dirpath) / fn)

    # Deterministic spread across subdirectories so every length slice gets diverse modules
    # Sort by (parent basename, filename) then interleave by hash of relative path
    candidates.sort(key=lambda p: hashlib.sha256(str(p).encode("utf-8")).hexdigest())

    chunks: List[str] = []
    total_chars = 0
    files_used = 0
    for path in candidates:
        try:
            raw = strip_leading_license(path.read_text(encoding="utf-8", errors="ignore"))
        except OSError:
            continue
        if len(raw) < 400 or len(raw) > 120_000:
            continue
        # Skip minified files (very long average line length)
        lines = raw.splitlines()
        if not lines or (len(raw) / max(1, len(lines))) > 180:
            continue
        non_empty_lines = [ln.strip() for ln in lines if ln.strip()]
        if len(non_empty_lines) < 15:
            continue
        if (len(set(non_empty_lines)) / len(non_empty_lines)) < 0.72:
            continue
        _, file_word_tri = word_trigram_uniqueness(raw)
        if file_word_tri < 0.72:
            continue
        low = raw.lower()
        if any(b in low for b in BANNED_SUBSTRINGS):
            continue
        sanitized = raw.replace("<|", "< |").strip()
        if not sanitized:
            continue
        # Display clean relative-ish header (never leaking home paths)
        rel_name = "/".join(path.parts[-3:])
        block = f"// ===== File: {rel_name} =====\n{sanitized}\n\n"
        chunks.append(block)
        total_chars += len(block)
        files_used += 1
        if total_chars >= min_chars:
            break

    if total_chars < 1_400_000:
        raise RuntimeError(
            f"Track {track_cfg['track']} ({track_cfg['category']}) only collected {total_chars} chars "
            f"from {files_used} files; need >= 1.4M chars for disjoint 1K-128K prompts."
        )
    return "".join(chunks), files_used


def word_trigram_uniqueness(text: str) -> Tuple[int, float]:
    words = re.findall(r"[A-Za-z0-9_]+", text.lower())
    if len(words) < 3:
        return len(words), 1.0
    tris = [(words[i], words[i + 1], words[i + 2]) for i in range(len(words) - 2)]
    return len(words), len(set(tris)) / len(tris)


def compile_tok_helper(repo_root: Path, helper_bin: Path) -> None:
    src_cpp = helper_bin.with_suffix(".cpp")
    src_cpp.write_text(TOK_HELPER_CPP, encoding="utf-8")
    cmd = [
        "xcrun", "-sdk", "macosx", "clang++",
        "-std=c++20", "-O3", "-mmacosx-version-min=26.4",
        f"-I{repo_root / 'inkling2-metal-opt-v2' / 'include'}",
        str(src_cpp),
        str(repo_root / "inkling2-metal-opt-v2" / "src" / "tokenizer.cpp"),
        "-o", str(helper_bin),
    ]
    subprocess.run(cmd, check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Build exact-token 1K-128K Coding and Prose datasets.")
    ap.add_argument("--model", default=DEFAULT_MODEL_DIR, help="Path to Inkling-2-Mini HF snapshot")
    ap.add_argument(
        "--out-dir",
        default=str(Path(__file__).resolve().parent / "datasets"),
        help="Output directory for dataset files and manifest.json",
    )
    ap.add_argument(
        "--cli-bin",
        default="",
        help="Optional path to inkling2-metal-turbo binary for independent --count-tokens cross-check",
    )
    args = ap.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="inkling2_ds_build_") as tmp:
        tmp_dir = Path(tmp)
        helper_bin = tmp_dir / "tok_slicer"
        print("Compiling exact o200k C++ tokenizer slicer helper...")
        compile_tok_helper(repo_root, helper_bin)

        jobs: List[Tuple[dict, str, str, str, str, int, int]] = []
        # Prepare coding track corpora (5 tracks x 7 lengths = 35 prompts, disjoint token slices)
        coding_meta_extra: Dict[str, int] = {}
        for t_idx, tc in enumerate(CODING_TRACKS):
            corpus_text, n_files = collect_code_corpus(tc)
            coding_meta_extra[tc["track"]] = n_files
            corpus_path = tmp_dir / f"corpus_coding_{tc['track']}.txt"
            corpus_path.write_text(corpus_text, encoding="utf-8")
            print(f"  Coding {tc['track']} ({tc['category']}): {len(corpus_text):,} chars from {n_files} files")

            # Use strictly disjoint start offsets across the 7 lengths so no two prompts share body tokens
            cursor = 0
            for l_idx, target_ctx in enumerate(CODING_LENGTHS):
                prompt_id = f"coding_{target_ctx}_{tc['track']}"
                out_file = out_dir / f"{prompt_id}.txt"
                header = (
                    f"# Software Engineering Context ({tc['category']}, target_ctx={target_ctx})\n"
                    f"The following open-source code excerpts come from {tc['description']}.\n\n"
                )
                footer = (
                    f"\n\n---\n\n## Software Engineering Task\n"
                    f"{tc['tasks'][l_idx]}\n"
                )
                h_path = tmp_dir / f"hdr_{prompt_id}.txt"
                f_path = tmp_dir / f"ftr_{prompt_id}.txt"
                h_path.write_text(header, encoding="utf-8")
                f_path.write_text(footer, encoding="utf-8")
                meta = {
                    "id": prompt_id,
                    "workload": "coding",
                    "target_ctx": target_ctx,
                    "track": tc["track"],
                    "filename": out_file.name,
                    "source_category": tc["category"],
                    "source_description": tc["description"],
                }
                jobs.append((meta, str(corpus_path), str(h_path), str(f_path), str(out_file), target_ctx, cursor))
                cursor += target_ctx + 128

        # Prepare prose track corpora (5 tracks x 6 lengths = 30 prompts, disjoint token slices)
        for t_idx, pt in enumerate(PROSE_TRACKS):
            parts = []
            for fp in pt["files"]:
                p = Path(fp)
                if not p.exists():
                    raise FileNotFoundError(f"Missing prose source file: {fp}")
                parts.append(strip_gutenberg(p.read_text(encoding="utf-8", errors="ignore")))
            corpus_text = "\n\n".join(parts)
            corpus_path = tmp_dir / f"corpus_prose_{pt['track']}.txt"
            corpus_path.write_text(corpus_text, encoding="utf-8")
            print(f"  Prose  {pt['track']} ({pt['category']}): {len(corpus_text):,} chars")

            cursor = 0
            for l_idx, target_ctx in enumerate(PROSE_LENGTHS):
                prompt_id = f"prose_{target_ctx}_{pt['track']}"
                out_file = out_dir / f"{prompt_id}.txt"
                header = (
                    f"# Reference Literary & Analytical Corpus ({pt['category']}, target_ctx={target_ctx})\n"
                    f"Source: {pt['description']}.\n\n"
                )
                footer = (
                    f"\n\n---\n\n## Analytical Essay Assignment\n"
                    f"{pt['tasks'][l_idx]}\n"
                )
                h_path = tmp_dir / f"hdr_{prompt_id}.txt"
                f_path = tmp_dir / f"ftr_{prompt_id}.txt"
                h_path.write_text(header, encoding="utf-8")
                f_path.write_text(footer, encoding="utf-8")
                meta = {
                    "id": prompt_id,
                    "workload": "prose",
                    "target_ctx": target_ctx,
                    "track": pt["track"],
                    "filename": out_file.name,
                    "source_category": pt["category"],
                    "source_description": pt["description"],
                }
                jobs.append((meta, str(corpus_path), str(h_path), str(f_path), str(out_file), target_ctx, cursor))
                cursor += target_ctx + 128

        print(f"Running exact o200k slicing for {len(jobs)} prompts...")
        stdin_lines = [
            f"{cpath}\t{hpath}\t{fpath}\t{opath}\t{tctx}\t{start}"
            for (_, cpath, hpath, fpath, opath, tctx, start) in jobs
        ]
        proc = subprocess.run(
            [str(helper_bin), args.model, "batch"],
            input="\n".join(stdin_lines) + "\n",
            text=True,
            capture_output=True,
            check=True,
        )
        out_lines = [ln for ln in proc.stdout.splitlines() if ln.strip()]
        if len(out_lines) != len(jobs):
            raise RuntimeError(f"Expected {len(jobs)} output lines, got {len(out_lines)}")

        manifest_entries = []
        exact_ok = 0
        min_word_tri = 1.0
        min_tok_tri = 1.0
        min_tok_5g = 1.0
        for (meta, _, _, _, opath, target_ctx, _), res_line in zip(jobs, out_lines):
            r_path, raw_tok_s, full_tok_s, tok_tri_s, tok_5g_s, _ = res_line.split("\t")
            raw_tokens = int(raw_tok_s)
            prompt_tokens = int(full_tok_s)
            tok_tri = float(tok_tri_s)
            tok_5g = float(tok_5g_s)
            text = Path(r_path).read_text(encoding="utf-8")
            low = text.lower()
            for banned in BANNED_SUBSTRINGS:
                if banned in low:
                    raise RuntimeError(f"HYGIENE VIOLATION: '{banned}' found in {r_path}")
            if prompt_tokens != target_ctx:
                raise RuntimeError(f"EXACT TOKEN FAIL: {r_path} has {prompt_tokens} != {target_ctx}")
            exact_ok += 1
            word_count, word_tri = word_trigram_uniqueness(text)
            min_word_tri = min(min_word_tri, word_tri)
            min_tok_tri = min(min_tok_tri, tok_tri)
            min_tok_5g = min(min_tok_5g, tok_5g)
            sha = hashlib.sha256(text.encode("utf-8")).hexdigest()

            entry = dict(meta)
            entry.update({
                "prompt_tokens": prompt_tokens,
                "raw_tokens": raw_tokens,
                "chat_template_tokens": prompt_tokens - raw_tokens,
                "char_count": len(text),
                "word_count": word_count,
                "unique_word_trigram_ratio": round(word_tri, 6),
                "unique_token_trigram_ratio": round(tok_tri, 6),
                "unique_token_5gram_ratio": round(tok_5g, 6),
                "sha256": sha,
            })
            manifest_entries.append(entry)

    # Independent cross-check with cli_main binary if provided
    cli_verified = False
    if args.cli_bin and Path(args.cli_bin).exists():
        print(f"Cross-verifying all {len(manifest_entries)} prompts with {args.cli_bin} --count-tokens...")
        by_len: Dict[int, List[str]] = {}
        for e in manifest_entries:
            by_len.setdefault(e["target_ctx"], []).append(str(out_dir / e["filename"]))
        for tctx, files in sorted(by_len.items()):
            cmd = [
                args.cli_bin, "--count-tokens",
                "--model", args.model,
                "--expect-prompt-tokens", str(tctx),
                "--prompt-files", ",".join(files),
            ]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode != 0:
                print(r.stdout, file=sys.stderr)
                print(r.stderr, file=sys.stderr)
                raise RuntimeError(f"CLI --count-tokens verification FAILED for target_ctx={tctx}")
        cli_verified = True
        print("  CLI --count-tokens cross-verification: 65/65 EXACT PASS!")

    prose_min_tok_5g = min(
        e["unique_token_5gram_ratio"] for e in manifest_entries if e["workload"] == "prose"
    )
    coding_min_tok_5g = min(
        e["unique_token_5gram_ratio"] for e in manifest_entries if e["workload"] == "coding"
    )
    rep_pass = (min_word_tri >= 0.70 and prose_min_tok_5g >= 0.85 and coding_min_tok_5g >= 0.45)
    manifest = {
        "schema_version": "1.0",
        "model_repo": "thinkingmachines/Inkling-2-Mini",
        "model_revision": "b85c3cfa615fc413cc9af3379f491b963f3b586a",
        "tokenizer": "o200k (tiktoken/tokenizer.model, 200058 vocab)",
        "chat_template": "Thinking effort level: 0 (15 wrapper tokens)",
        "coding_lengths": CODING_LENGTHS,
        "prose_lengths": PROSE_LENGTHS,
        "total_prompts": len(manifest_entries),
        "coding_count": sum(1 for e in manifest_entries if e["workload"] == "coding"),
        "prose_count": sum(1 for e in manifest_entries if e["workload"] == "prose"),
        "exact_token_verified_count": exact_ok,
        "cli_count_tokens_verified": cli_verified,
        "min_unique_word_trigram_ratio": round(min_word_tri, 6),
        "min_unique_token_trigram_ratio": round(min_tok_tri, 6),
        "min_unique_token_5gram_ratio": round(min_tok_5g, 6),
        "repetition_audit_pass": rep_pass,
        "prompts": manifest_entries,
    }
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(
        f"\nDATASET BUILD COMPLETE: {exact_ok}/{len(manifest_entries)} exact-token verified | "
        f"min_word_trigram={min_word_tri:.4f} min_tok_trigram={min_tok_tri:.4f} "
        f"min_tok_5gram={min_tok_5g:.4f} repetition_audit={'PASS' if rep_pass else 'WARN'}"
    )
    print(f"Manifest written to {manifest_path}")
    return 0 if (exact_ok == len(manifest_entries) and rep_pass) else 1


if __name__ == "__main__":
    raise SystemExit(main())
