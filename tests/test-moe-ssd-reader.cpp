// test-moe-ssd-reader.cpp
//
// Tests for the llama_moe_ssd reader: byte-exact, synthetic, concurrency,
// error injection, page-cache, fallback, mutation, and throughput tests.
//
// Compile with: -DLLAMA_MOE_SSD_TESTING
// Link: pthreads + vendor::nlohmann_json (for facts parsing)
//
// Usage:
//   test-moe-ssd-reader [--facts=PATH] [--case=CASE] [--mutate=MODE] [--size=MB]
// Cases: exact | synthetic | concurrency | errors | fallback | cache | throughput | throughput-sweep | mutations | all
// Mutations: ignore-skew | no-pread-loop | fail-staging-alloc | eof-no-fix | none

#define LLAMA_MOE_SSD_TESTING
#include "../src/llama-moe-ssd-reader.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <iostream>
#include <mutex>
#include <random>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <thread>
#include <unistd.h>
#include <vector>

using json = nlohmann::json;

enum Case {
    CASE_EXACT = 1,
    CASE_SYNTHETIC = 2,
    CASE_CONCURRENCY = 4,
    CASE_ERRORS = 8,
    CASE_FALLBACK = 16,
    CASE_CACHE = 32,
    CASE_THROUGHPUT = 64,
    CASE_MUTATIONS = 128,
    // Not part of CASE_ALL: it requires a Release build and a longer cold run
    CASE_THROUGHPUT_SWEEP = 256,
    CASE_EOF_CROSS = 512,
    CASE_EOF_SHORT = 1024,
    CASE_EOF_EXACT = 2048,
    CASE_EOF_START = 4096,
    CASE_ALL = 255 | CASE_EOF_CROSS | CASE_EOF_SHORT | CASE_EOF_EXACT | CASE_EOF_START
};

enum Mutation {
    MUT_NONE = 0,
    MUT_IGNORE_SKEW = 1,
    MUT_NO_PREAD_LOOP = 2,
    MUT_FAIL_STAGING_ALLOC = 4,
    MUT_EOF_NO_FIX = 8,
    MUT_EOF_OLD_GUARD = 16
};

static const char * mutation_name(int m) {
    switch (m) {
        case MUT_IGNORE_SKEW: return "ignore-skew";
        case MUT_NO_PREAD_LOOP: return "no-pread-loop";
        case MUT_FAIL_STAGING_ALLOC: return "fail-staging-alloc";
        case MUT_EOF_NO_FIX: return "eof-no-fix";
        case MUT_EOF_OLD_GUARD: return "eof-old-guard";
        default: return "none";
    }
}

static std::string g_facts_path;
static int g_case_mask = CASE_ALL;
static int g_mutation = MUT_NONE;
static size_t g_test_size_mb = 64;

static void print_usage(const char * prog) {
    std::fprintf(stderr,
        "Usage: %s [--facts=PATH] [--case=CASE] [--mutate=MODE] [--size=MB]\n"
        "  CASE: exact, synthetic, concurrency, errors, fallback, cache, throughput, throughput-sweep, mutations, eof-cross, eof-short, eof-exact, eof-start, all\n"
        "  MODE: none, ignore-skew, no-pread-loop, fail-staging-alloc, eof-no-fix, eof-old-guard\n"
        "  SIZE: test file size in MiB (default 64)\n", prog);
}

static bool parse_args(int argc, char ** argv) {
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg.rfind("--facts=", 0) == 0) {
            g_facts_path = arg.substr(8);
        } else if (arg.rfind("--case=", 0) == 0) {
            std::string v = arg.substr(7);
            if (v == "exact") g_case_mask = CASE_EXACT;
            else if (v == "synthetic") g_case_mask = CASE_SYNTHETIC;
            else if (v == "concurrency") g_case_mask = CASE_CONCURRENCY;
            else if (v == "errors") g_case_mask = CASE_ERRORS;
            else if (v == "fallback") g_case_mask = CASE_FALLBACK;
            else if (v == "cache") g_case_mask = CASE_CACHE;
            else if (v == "throughput") g_case_mask = CASE_THROUGHPUT;
            else if (v == "throughput-sweep") g_case_mask = CASE_THROUGHPUT_SWEEP;
            else if (v == "mutations") g_case_mask = CASE_MUTATIONS;
            else if (v == "eof-cross") g_case_mask = CASE_EOF_CROSS;
            else if (v == "eof-short") g_case_mask = CASE_EOF_SHORT;
            else if (v == "eof-exact") g_case_mask = CASE_EOF_EXACT;
            else if (v == "eof-start") g_case_mask = CASE_EOF_START;
            else if (v == "all") g_case_mask = CASE_ALL;
            else { std::fprintf(stderr, "Unknown case: %s\n", v.c_str()); return false; }
        } else if (arg.rfind("--mutate=", 0) == 0) {
            std::string v = arg.substr(9);
            if (v == "none") g_mutation = MUT_NONE;
            else if (v == "ignore-skew") g_mutation = MUT_IGNORE_SKEW;
            else if (v == "no-pread-loop") g_mutation = MUT_NO_PREAD_LOOP;
            else if (v == "fail-staging-alloc") g_mutation = MUT_FAIL_STAGING_ALLOC;
            else if (v == "eof-no-fix") g_mutation = MUT_EOF_NO_FIX;
            else if (v == "eof-old-guard") g_mutation = MUT_EOF_OLD_GUARD;
            else { std::fprintf(stderr, "Unknown mutation: %s\n", v.c_str()); return false; }
        } else if (arg.rfind("--size=", 0) == 0) {
            g_test_size_mb = std::stoull(arg.substr(7));
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg.c_str());
            return false;
        }
    }
    return true;
}

static void run_checks(int * checks, int * failed, const char * tag, bool ok, const char * msg) {
    (*checks)++;
    if (ok) return;
    (*failed)++;
    std::printf("CHECK-%s FAILED: %s\n", tag, msg);
    std::fflush(stdout);
}

#define CHECK(tag, cond, ...) run_checks(&checks, &failed, tag, (cond), #cond)

// Read entire file into vector
static std::vector<uint8_t> read_file(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    f.seekg(0, std::ios::end);
    size_t sz = f.tellg();
    f.seekg(0, std::ios::beg);
    std::vector<uint8_t> data(sz);
    f.read(reinterpret_cast<char *>(data.data()), sz);
    return data;
}

// Create synthetic test file with known pattern (based on absolute file offset)
static bool create_synthetic_file(const char * path, size_t size_mb) {
    size_t size = size_mb * 1024 * 1024;
    int fd = open(path, O_CREAT | O_RDWR | O_TRUNC, 0644);
    if (fd < 0) return false;

    std::vector<uint8_t> buf(1024 * 1024);
    size_t written = 0;
    while (written < size) {
        size_t n = std::min(buf.size(), size - written);
        // Fill buffer with pattern based on absolute offset
        for (size_t i = 0; i < n; ++i) {
            size_t abs_idx = written + i;
            buf[i] = (uint8_t)(abs_idx ^ (abs_idx >> 8) ^ (abs_idx >> 16) ^ (abs_idx >> 24));
        }
        ssize_t r = write(fd, buf.data(), n);
        if (r <= 0) { close(fd); return false; }
        written += r;
    }
    close(fd);
    return true;
}

// Verify file contents match expected pattern
static bool verify_synthetic_file(const char * path, size_t size_mb) {
    size_t size = size_mb * 1024 * 1024;
    std::vector<uint8_t> data = read_file(path);
    if (data.size() != size) return false;
    for (size_t i = 0; i < size; ++i) {
        uint8_t expected = (uint8_t)(i ^ (i >> 8) ^ (i >> 16) ^ (i >> 24));
        if (data[i] != expected) return false;
    }
    return true;
}

// Evict page cache for a file
static void evict_cache(const char * path) {
    int fd = open(path, O_RDONLY);
    if (fd >= 0) {
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
        close(fd);
    }
}

// Count resident pages via mincore
static size_t count_resident(const char * path) {
    int fd = open(path, O_RDONLY);
    if (fd < 0) return 0;
    struct stat st;
    fstat(fd, &st);
    size_t len = st.st_size;
    void * m = mmap(nullptr, len, PROT_READ, MAP_SHARED, fd, 0);
    close(fd);
    if (m == MAP_FAILED) return 0;
    long ps = sysconf(_SC_PAGESIZE);
    size_t np = (len + ps - 1) / ps;
    std::vector<unsigned char> vec(np);
    if (mincore(m, len, vec.data()) != 0) {
        munmap(m, len);
        return 0;
    }
    size_t resident = 0;
    for (size_t i = 0; i < np; ++i) if (vec[i] & 1) resident++;
    munmap(m, len);
    return resident * ps;
}

// Wait a bit for page cache to settle
static void settle() {
    usleep(500000); // 500ms
}

// ---------------------------------------------------------------- Test: Byte-exact with model facts
static bool test_exact(const json & facts) {
    std::printf("=== CASE: exact ===\n");
    int checks = 0, failed = 0;

    std::string model_path;
    if (facts.contains("model") && facts["model"].contains("path")) {
        model_path = facts["model"]["path"];
    } else if (facts.contains("model_path")) {
        model_path = facts["model_path"];
    } else {
        std::printf("SKIP: no model.path or model_path in facts\n");
        return failed == 0;
    }

    int n_shards = facts.value("n_shards", 0);
    if (!n_shards && facts.contains("model")) {
        n_shards = facts["model"].value("n_shards", 0);
    }
    if (n_shards != 1) {
        std::printf("FAIL: n_shards=%d, expected 1 (single shard required)\n", n_shards);
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 4;
    cfg.staging_bytes = 1024 * 1024;

    auto * r = llama_moe_ssd::open(model_path.c_str(), cfg);
    if (!r) {
        std::printf("FAIL: open failed: %s\n", llama_moe_ssd::get_last_error());
        return false;
    }

    CHECK("open", r != nullptr);
    CHECK("is_direct", llama_moe_ssd::is_direct(r));
    CHECK("alignment", llama_moe_ssd::get_alignment(r) >= 4096);

    // Read expert tensors and verify byte-exact against mmap
    if (facts.contains("expert_tensors")) {
        for (const auto & et : facts["expert_tensors"]) {
            // Each entry has expert_abs array with per-expert offsets and bytes_per_expert
            size_t bytes_per_expert = et.value("bytes_per_expert", 0);
            if (bytes_per_expert == 0) continue;
            
            if (et.contains("expert_abs")) {
                for (const auto & offset_val : et["expert_abs"]) {
                    uint64_t offset = offset_val.get<uint64_t>();
                    size_t size = bytes_per_expert;

                    std::vector<uint8_t> buf_direct(size);
                    std::vector<uint8_t> buf_mmap(size);

                    // Read via direct I/O
                    auto st = llama_moe_ssd::read(r, offset, size, buf_direct.data());
                    CHECK("read_ok", st == llama_moe_ssd::status::ok);
                    if (st != llama_moe_ssd::status::ok) continue;

                    // Read via mmap for comparison (mmap offset must be page-aligned)
                    int fd = open(model_path.c_str(), O_RDONLY);
                    if (fd >= 0) {
                        long page_size = sysconf(_SC_PAGESIZE);
                        off_t mmap_offset = offset & ~(page_size - 1);
                        size_t mmap_size = size + (offset - mmap_offset);
                        void * m = mmap(nullptr, mmap_size, PROT_READ, MAP_SHARED, fd, mmap_offset);
                        if (m != MAP_FAILED) {
                            std::memcpy(buf_mmap.data(), static_cast<char *>(m) + (offset - mmap_offset), size);
                            munmap(m, mmap_size);
                        }
                        close(fd);
                    }

                    CHECK("byte_exact", std::memcmp(buf_direct.data(), buf_mmap.data(), size) == 0);
                    if (std::memcmp(buf_direct.data(), buf_mmap.data(), size) != 0) {
                        std::printf("  mismatch at offset %llu size %zu\n", (unsigned long long)offset, size);
                    }
                }
            }
        }
    }

    auto stats = llama_moe_ssd::get_stats(r);
    CHECK("stats_bytes_direct_gt_0", stats.bytes_direct > 0);
    CHECK("stats_pread_calls_gt_0", stats.pread_calls > 0);
    CHECK("stats_fallbacks_0", stats.fallbacks == 0);

    std::printf("  stats: bytes_direct=%llu pread_calls=%llu fallbacks=%llu eintr_retries=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.pread_calls,
                (unsigned long long)stats.fallbacks, (unsigned long long)stats.eintr_retries);

    llama_moe_ssd::close(r);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Synthetic file
static bool test_synthetic() {
    std::printf("=== CASE: synthetic ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/synthetic_test.bin";
    size_t size_mb = std::min<size_t>(g_test_size_mb, 256);

    if (!create_synthetic_file(test_file, size_mb)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 8;
    cfg.staging_bytes = 1024 * 1024;

    auto * r = llama_moe_ssd::open(test_file, cfg);
    CHECK("open", r != nullptr);
    if (!r) { unlink(test_file); return false; }

    CHECK("is_direct", llama_moe_ssd::is_direct(r));

    // Read entire file in chunks and verify
    const size_t chunk = 4 * 1024 * 1024;
    std::vector<uint8_t> buf(chunk);
    size_t total_read = 0;
    for (size_t off = 0; off < size_mb * 1024 * 1024; off += chunk) {
        size_t n = std::min(chunk, size_mb * 1024 * 1024 - off);
        auto st = llama_moe_ssd::read(r, off, n, buf.data());
        CHECK("read_ok", st == llama_moe_ssd::status::ok);
        if (st != llama_moe_ssd::status::ok) break;

        // Verify pattern
        for (size_t i = 0; i < n; ++i) {
            uint64_t idx = off + i;
            uint8_t expected = (uint8_t)(idx ^ (idx >> 8) ^ (idx >> 16) ^ (idx >> 24));
            if (buf[i] != expected) {
                CHECK("pattern", false);
                std::printf("  mismatch at offset %llu: got %02x expected %02x\n",
                            (unsigned long long)(off + i), buf[i], expected);
                break;
            }
        }
        total_read += n;
    }
    CHECK("total_read", total_read == size_mb * 1024 * 1024);

    auto stats = llama_moe_ssd::get_stats(r);
    CHECK("stats_bytes_direct", stats.bytes_direct == total_read);
    CHECK("stats_fallbacks_0", stats.fallbacks == 0);
    std::printf("  stats: bytes_direct=%llu bytes_buffered=%llu pread_calls=%llu fallbacks=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.bytes_buffered,
                (unsigned long long)stats.pread_calls, (unsigned long long)stats.fallbacks);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Concurrency
static bool test_concurrency() {
    std::printf("=== CASE: concurrency ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/concurrent_test.bin";
    size_t size_mb = std::min<size_t>(g_test_size_mb, 256);

    if (!create_synthetic_file(test_file, size_mb)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 16;
    cfg.staging_bytes = 1024 * 1024;

    auto * r = llama_moe_ssd::open(test_file, cfg);
    CHECK("open", r != nullptr);
    if (!r) { unlink(test_file); return false; }

    const int n_threads = 8;
    const int reads_per_thread = 100;
    std::atomic<int> errors{0};
    std::atomic<uint64_t> total_bytes{0};

    auto worker = [&](int tid) {
        std::mt19937 rng(0xC0FFEE + tid);
        std::uniform_int_distribution<uint64_t> off_dist(0, (size_mb * 1024 * 1024) - 4096);
        std::uniform_int_distribution<size_t> size_dist(4096, 1024 * 1024);
        std::vector<uint8_t> buf(1024 * 1024);

        for (int i = 0; i < reads_per_thread; ++i) {
            uint64_t off = off_dist(rng) & ~4095ull;
            size_t sz = (size_dist(rng) + 4095) & ~4095ull;
            if (off + sz > size_mb * 1024 * 1024) sz = size_mb * 1024 * 1024 - off;

            auto st = llama_moe_ssd::read(r, off, sz, buf.data());
            if (st != llama_moe_ssd::status::ok) {
                errors++;
                continue;
            }
            total_bytes += sz;

            // Verify pattern
            for (size_t j = 0; j < sz; ++j) {
                uint64_t idx = off + j;
                uint8_t expected = (uint8_t)(idx ^ (idx >> 8) ^ (idx >> 16) ^ (idx >> 24));
                if (buf[j] != expected) {
                    errors++;
                    break;
                }
            }
        }
    };

    std::vector<std::thread> threads;
    for (int i = 0; i < n_threads; ++i) {
        threads.emplace_back(worker, i);
    }
    for (auto & t : threads) t.join();

    CHECK("no_errors", errors.load() == 0);
    CHECK("total_bytes", total_bytes.load() > 0);

    auto stats = llama_moe_ssd::get_stats(r);
    std::printf("  stats: bytes_direct=%llu bytes_buffered=%llu pread_calls=%llu fallbacks=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.bytes_buffered,
                (unsigned long long)stats.pread_calls, (unsigned long long)stats.fallbacks);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Error injection
static bool test_errors() {
    std::printf("=== CASE: errors ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/error_test.bin";
    if (!create_synthetic_file(test_file, 16)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    // Test 1: EIO injection
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = true;
        cfg.inject_eio_once = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_eio", r != nullptr);
        if (r) {
            std::vector<uint8_t> buf(4096);
            auto st = llama_moe_ssd::read(r, 0, 4096, buf.data());
            CHECK("eio_status", st == llama_moe_ssd::status::io_error);
            auto stats = llama_moe_ssd::get_stats(r);
            CHECK("eio_counted", stats.io_errors >= 1);
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    // Test 2: EINTR injection
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = true;
        cfg.inject_eintr_once = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_eintr", r != nullptr);
        if (r) {
            std::vector<uint8_t> buf(4096);
            auto st = llama_moe_ssd::read(r, 0, 4096, buf.data());
            CHECK("eintr_status", st == llama_moe_ssd::status::ok); // Should retry and succeed
            auto stats = llama_moe_ssd::get_stats(r);
            CHECK("eintr_retried", stats.eintr_retries >= 1);
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    // Test 3: Short read injection
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = true;
        cfg.inject_short_read_once = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_short", r != nullptr);
        if (r) {
            std::vector<uint8_t> buf(4096);
            auto st = llama_moe_ssd::read(r, 0, 4096, buf.data());
            CHECK("short_status", st == llama_moe_ssd::status::ok);
            auto stats = llama_moe_ssd::get_stats(r);
            CHECK("short_counted", stats.short_reads >= 1);
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    // Test 4: EIO after N bytes
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = true;
        cfg.inject_eio_after_bytes = 8192;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_eio_after", r != nullptr);
        if (r) {
            std::vector<uint8_t> buf(64 * 1024);
            auto st = llama_moe_ssd::read(r, 0, 64 * 1024, buf.data());
            CHECK("eio_after_status", st == llama_moe_ssd::status::io_error);
            auto stats = llama_moe_ssd::get_stats(r);
            CHECK("eio_after_counted", stats.io_errors >= 1);
            CHECK("eio_after_bytes", stats.bytes_direct >= 8192);
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    // Test 5: a direct read rounded up past EOF still returns all requested bytes
    {
        const char * eof_file = "/home/kuchibachisa/moe-ssd-bench/tmp/eof_round_test.bin";
        if (!create_synthetic_file(eof_file, 1) || truncate(eof_file, 10000) != 0) {
            std::printf("FAIL: create eof_round_test.bin\n");
            failed++;
        } else {
            llama_moe_ssd::config cfg;
            cfg.require_direct = true;

            auto * r = llama_moe_ssd::open(eof_file, cfg);
            CHECK("open_eof_round", r != nullptr);
            if (r) {
                std::vector<uint8_t> buf(4096);
                // offset 5000 + size 4096 ends at 9096; the aligned read ends at 12288
                auto st = llama_moe_ssd::read(r, 5000, 4096, buf.data());
                CHECK("eof_round_status", st == llama_moe_ssd::status::ok);
                bool data_ok = true;
                for (size_t i = 0; i < buf.size(); ++i) {
                    uint64_t idx = 5000 + i;
                    uint8_t expected = (uint8_t)(idx ^ (idx >> 8) ^ (idx >> 16) ^ (idx >> 24));
                    if (buf[i] != expected) { data_ok = false; break; }
                }
                CHECK("eof_round_data", data_ok);
                auto stats = llama_moe_ssd::get_stats(r);
                CHECK("eof_round_no_io_error", stats.io_errors == 0);
                llama_moe_ssd::close(r);
            }
            unlink(eof_file);
        }
    }

    // Test 6: a read whose range ends past EOF is an error
    {
        const char * short_file = "/home/kuchibachisa/moe-ssd-bench/tmp/short_eof_test.bin";
        if (!create_synthetic_file(short_file, 1) || truncate(short_file, 4096) != 0) {
            std::printf("FAIL: create short_eof_test.bin\n");
            failed++;
        } else {
            llama_moe_ssd::config cfg;
            cfg.require_direct = true;

            auto * r = llama_moe_ssd::open(short_file, cfg);
            CHECK("open_eof_short", r != nullptr);
            if (r) {
                std::vector<uint8_t> buf(8192);
                auto st = llama_moe_ssd::read(r, 0, 8192, buf.data());
                CHECK("eof_short_status", st == llama_moe_ssd::status::io_error);
                const char * err = llama_moe_ssd::get_last_error();
                CHECK("eof_short_message", err && std::strstr(err, "past EOF") != nullptr);
                if (err) {
                    std::printf("  short read error: %s\n", err);
                }
                llama_moe_ssd::close(r);
            }
            unlink(short_file);
        }
    }

    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: reads at or past EOF
enum eof_case {
    EOF_CROSS,
    EOF_SHORT,
    EOF_EXACT,
    EOF_START
};

static bool test_eof(eof_case which) {
    const char * names[] = {"cross", "short", "exact", "start"};
    std::printf("=== CASE: eof-%s ===\n", names[which]);
    int checks = 0, failed = 0;

    const char * path = "/home/kuchibachisa/moe-ssd-bench/tmp/eof_case_test.bin";
    const size_t file_size = which == EOF_SHORT ? 4096 : 8000;
    if (!create_synthetic_file(path, 1) || truncate(path, (off_t) file_size) != 0) {
        std::printf("FAIL: create eof_case_test.bin\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 1;

    auto * r = llama_moe_ssd::open(path, cfg);
    CHECK("open_eof", r != nullptr);
    if (r) {
        auto expect_error = [&](const char * tag, uint64_t offset, size_t size) {
            std::vector<uint8_t> buf(size, 0xAA);
            const auto st = llama_moe_ssd::read(r, offset, size, buf.data());
            CHECK(tag, st == llama_moe_ssd::status::io_error);
            const char * err = llama_moe_ssd::get_last_error();
            run_checks(&checks, &failed, "eof_message",
                    err != nullptr && std::strstr(err, "past EOF") != nullptr, "error names EOF");
            bool untouched = true;
            for (uint8_t b : buf) {
                if (b != 0xAA) { untouched = false; break; }
            }
            run_checks(&checks, &failed, "eof_dst_untouched", untouched, "dst changed on error");
            if (err) {
                std::printf("  %s: status=%d error='%s'\n", tag, (int) st, err);
            }
        };

        switch (which) {
            case EOF_CROSS:
                // range [4000, 8096) crosses the 8000-byte EOF
                expect_error("eof_cross_status", 4000, 4096);
                break;
            case EOF_SHORT:
                // range [0, 8192) extends past the 4096-byte EOF
                expect_error("eof_short_status", 0, 8192);
                break;
            case EOF_EXACT:
                {
                    // range [4000, 8000) ends exactly at EOF and must succeed
                    std::vector<uint8_t> buf(4000);
                    const auto st = llama_moe_ssd::read(r, 4000, buf.size(), buf.data());
                    CHECK("eof_exact_status", st == llama_moe_ssd::status::ok);
                    bool data_ok = true;
                    for (size_t i = 0; i < buf.size(); ++i) {
                        const uint64_t idx = 4000 + i;
                        const uint8_t expected = (uint8_t)(idx ^ (idx >> 8) ^ (idx >> 16) ^ (idx >> 24));
                        if (buf[i] != expected) { data_ok = false; break; }
                    }
                    CHECK("eof_exact_data", data_ok);
                    const auto stats = llama_moe_ssd::get_stats(r);
                    CHECK("eof_exact_no_io_error", stats.io_errors == 0);
                }
                break;
            case EOF_START:
                // a range starting at EOF, and one starting past EOF
                expect_error("eof_start_status", 8000, 4096);
                expect_error("eof_past_status", 8100, 4096);
                break;
        }

        const auto stats = llama_moe_ssd::get_stats(r);
        if (which != EOF_EXACT) {
            CHECK("eof_io_error_counted", stats.io_errors >= 1);
        }
        llama_moe_ssd::close(r);
    } else {
        failed++;
    }

    unlink(path);
    std::printf("  checks=%d failed=%d\n", checks, failed);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Fallback
static bool test_fallback() {
    std::printf("=== CASE: fallback ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/fallback_test.bin";
    if (!create_synthetic_file(test_file, 16)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    // Test 1: require_direct=false with force_buffered=true -> explicit buffered I/O
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = false;
        cfg.force_buffered = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_buffered", r != nullptr);
        if (r) {
            CHECK("not_direct", !llama_moe_ssd::is_direct(r));
            CHECK("alignment_1", llama_moe_ssd::get_alignment(r) == 1);

            std::vector<uint8_t> buf(4096);
            auto st = llama_moe_ssd::read(r, 0, 4096, buf.data());
            CHECK("read_ok", st == llama_moe_ssd::status::ok);
            auto stats = llama_moe_ssd::get_stats(r);
            CHECK("bytes_buffered", stats.bytes_buffered == 4096);
            CHECK("bytes_direct_0", stats.bytes_direct == 0);
            // force_buffered is explicit choice, not a fallback
            CHECK("fallbacks_0", stats.fallbacks == 0);
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    // Test 2: force open EINVAL -> unsupported_direct when require_direct=true
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = true;
        cfg.force_open_einval = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_einval_null", r == nullptr);
        const char * err = llama_moe_ssd::get_last_error();
        // Error message contains "forced EINVAL" from test hook
        CHECK("err_contains", err && std::strstr(err, "forced") != nullptr);
    }

    // Test 3: require_direct=false with force_open_einval -> buffered fallback
    {
        llama_moe_ssd::config cfg;
        cfg.require_direct = false;
        cfg.force_open_einval = true;

        auto * r = llama_moe_ssd::open(test_file, cfg);
        CHECK("open_einval_fallback", r != nullptr);
        if (r) {
            auto stats = llama_moe_ssd::get_stats(r);
            std::printf("  fallback stats: fallbacks=%llu bytes_direct=%llu bytes_buffered=%llu\n",
                        (unsigned long long)stats.fallbacks,
                        (unsigned long long)stats.bytes_direct,
                        (unsigned long long)stats.bytes_buffered);
            CHECK("fallbacks_counted", stats.fallbacks == 1);
            CHECK("not_direct2", !llama_moe_ssd::is_direct(r));
            llama_moe_ssd::close(r);
        } else {
            failed++;
        }
    }

    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Page cache
static bool test_cache() {
    std::printf("=== CASE: cache ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/cache_test.bin";
    size_t size_mb = 64;

    if (!create_synthetic_file(test_file, size_mb)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 4;
    cfg.staging_bytes = 1024 * 1024;

    auto * r = llama_moe_ssd::open(test_file, cfg);
    CHECK("open", r != nullptr);
    if (!r) { unlink(test_file); return false; }

    // Evict cache
    evict_cache(test_file);
    settle();

    size_t resident_before = count_resident(test_file);
    std::printf("  resident before: %zu bytes (%.2f MiB)\n",
                resident_before, resident_before / 1048576.0);

    // Read 64 MiB via O_DIRECT
    std::vector<uint8_t> buf(16 * 1024 * 1024);
    for (size_t off = 0; off < size_mb * 1024 * 1024; off += buf.size()) {
        auto st = llama_moe_ssd::read(r, off, buf.size(), buf.data());
        CHECK("read_ok", st == llama_moe_ssd::status::ok);
    }

    settle();
    size_t resident_after = count_resident(test_file);
    std::printf("  resident after: %zu bytes (%.2f MiB)\n",
                resident_after, resident_after / 1048576.0);

    // On btrfs with compression, O_DIRECT reads may leave some pages resident
    // (compressed extent readahead). The key assertion is that growth is small.
    size_t growth = resident_after > resident_before ? resident_after - resident_before : 0;
    std::printf("  growth: %zu bytes (%.2f MiB)\n", growth, growth / 1048576.0);

    // Growth should be <= 2 MiB (allows for btrfs compressed extent readahead)
    CHECK("growth_small", growth <= 2 * 1024 * 1024);

    auto stats = llama_moe_ssd::get_stats(r);
    CHECK("all_direct", stats.bytes_direct == size_mb * 1024 * 1024);
    CHECK("no_buffered", stats.bytes_buffered == 0);
    std::printf("  stats: bytes_direct=%llu bytes_buffered=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.bytes_buffered);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Throughput
static bool test_throughput() {
    std::printf("=== CASE: throughput ===\n");
    int checks = 0, failed = 0;

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/throughput_test.bin";
    size_t size_mb = std::min<size_t>(g_test_size_mb, 256);

    if (!create_synthetic_file(test_file, size_mb)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 8;
    cfg.staging_bytes = 1024 * 1024;

    auto * r = llama_moe_ssd::open(test_file, cfg);
    CHECK("open", r != nullptr);
    if (!r) { unlink(test_file); return false; }

    // Warm up
    std::vector<uint8_t> buf(16 * 1024 * 1024);
    for (size_t off = 0; off < std::min<size_t>(size_mb, 64) * 1024 * 1024; off += buf.size()) {
        llama_moe_ssd::read(r, off, buf.size(), buf.data());
    }

    // 3 timed runs
    double best_mib_s = 0;
    for (int run = 0; run < 3; ++run) {
        evict_cache(test_file);
        settle();

        struct timespec t0, t1;
        clock_gettime(CLOCK_MONOTONIC, &t0);

        for (size_t off = 0; off < size_mb * 1024 * 1024; off += buf.size()) {
            size_t n = std::min(buf.size(), size_mb * 1024 * 1024 - off);
            auto st = llama_moe_ssd::read(r, off, n, buf.data());
            if (st != llama_moe_ssd::status::ok) { failed++; break; }
        }

        clock_gettime(CLOCK_MONOTONIC, &t1);
        double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
        double mib_s = (size_mb) / elapsed;
        std::printf("  run %d: %.2f MiB/s (%.3f s)\n", run + 1, mib_s, elapsed);
        if (mib_s > best_mib_s) best_mib_s = mib_s;
    }

    auto stats = llama_moe_ssd::get_stats(r);
    std::printf("  best: %.2f MiB/s\n", best_mib_s);
    std::printf("  stats: bytes_direct=%llu pread_calls=%llu fallbacks=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.pread_calls,
                (unsigned long long)stats.fallbacks);

    // Must achieve at least 100 MiB/s (very conservative for NVMe)
    CHECK("throughput_min", best_mib_s >= 100.0);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
}

// ---------------------------------------------------------------- Test: Mutations
static bool test_mutations() {
    std::printf("=== CASE: mutations ===\n");
    int checks = 0, failed = 0;

    if (g_mutation == MUT_NONE) {
        std::printf("  no mutation selected (--mutate=...)\n");
        return true;
    }

    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/mutation_test.bin";
    if (!create_synthetic_file(test_file, 16)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }
    if (g_mutation == MUT_EOF_NO_FIX && truncate(test_file, 10000) != 0) {
        std::printf("FAIL: truncate mutation file\n");
        unlink(test_file);
        return false;
    }
    if (g_mutation == MUT_EOF_OLD_GUARD && truncate(test_file, 4096) != 0) {
        std::printf("FAIL: truncate mutation file\n");
        unlink(test_file);
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 4;
    cfg.staging_bytes = 1024 * 1024;

    switch (g_mutation) {
        case MUT_IGNORE_SKEW:
            cfg.mutation_ignore_skew = true;
            std::printf("  mutation: ignore-skew\n");
            break;
        case MUT_NO_PREAD_LOOP:
            cfg.mutation_no_pread_loop = true;
            std::printf("  mutation: no-pread-loop\n");
            break;
        case MUT_FAIL_STAGING_ALLOC:
            cfg.mutation_fail_staging_alloc = true;
            std::printf("  mutation: fail-staging-alloc\n");
            break;
        case MUT_EOF_NO_FIX:
            cfg.mutation_eof_no_fix = true;
            std::printf("  mutation: eof-no-fix\n");
            break;
        case MUT_EOF_OLD_GUARD:
            cfg.mutation_eof_old_guard = true;
            std::printf("  mutation: eof-old-guard\n");
            break;
        default:
            break;
    }

    auto * r = llama_moe_ssd::open(test_file, cfg);
    if (!r) {
        std::printf("  open failed (mutation detected): %s\n", llama_moe_ssd::get_last_error());
        unlink(test_file);
        return true; // Mutation detected at open
    }

    // Use 2 MiB read to require multiple pread calls (staging buffer is 1 MiB).
    // The EOF mutations read a small range that rounds past EOF.
    const size_t test_size = g_mutation == MUT_EOF_NO_FIX ? 4096 :
                             g_mutation == MUT_EOF_OLD_GUARD ? 8192 : 2 * 1024 * 1024;
    std::vector<uint8_t> buf(test_size);
    // Use offset 5000 which is not 4096-aligned (skew = 5000 % 4096 = 904)
    const uint64_t test_offset = g_mutation == MUT_EOF_OLD_GUARD ? 0 : 5000;
    auto st = llama_moe_ssd::read(r, test_offset, test_size, buf.data()); // Offset with skew

    bool detected = false;
    if (st != llama_moe_ssd::status::ok) {
        if (g_mutation == MUT_EOF_OLD_GUARD) {
            // The range check is gone, so a past-EOF read reports the vague short-read error
            const char * err = llama_moe_ssd::get_last_error();
            if (err && std::strstr(err, "past EOF") == nullptr) {
                detected = true;
                std::printf("  mutation eof-old-guard: past-EOF read reported '%s' instead of an EOF range error\n", err);
            } else {
                std::printf("  unexpected error: %s\n", err ? err : "(none)");
            }
        } else if (g_mutation == MUT_EOF_NO_FIX) {
            const char * err = llama_moe_ssd::get_last_error();
            if (err && std::strstr(err, "short read did not advance") != nullptr) {
                detected = true;
                std::printf("  read failed with '%s' (mutation detected)\n", err);
            } else {
                std::printf("  unexpected error: %s\n", err ? err : "(none)");
            }
        } else {
            detected = true;
            std::printf("  read failed with status %d (mutation detected)\n", (int)st);
        }
    } else {
        // Verify data correctness
        bool ok = true;
        for (size_t i = 0; i < buf.size(); ++i) {
            uint64_t idx = test_offset + i;
            uint8_t expected = (uint8_t)(idx ^ (idx >> 8) ^ (idx >> 16) ^ (idx >> 24));
            if (buf[i] != expected) { ok = false; break; }
        }
        if (!ok) {
            detected = true;
            std::printf("  data mismatch (mutation detected)\n");
        }
    }

    CHECK("mutation_detected", detected);

    auto stats = llama_moe_ssd::get_stats(r);
    std::printf("  stats: bytes_direct=%llu bytes_buffered=%llu io_errors=%llu\n",
                (unsigned long long)stats.bytes_direct, (unsigned long long)stats.bytes_buffered,
                (unsigned long long)stats.io_errors);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
}

// fio ceiling from facts/baseline.json next to the facts file (max bw_mib_s)
static bool load_fio_ceiling(double & ceiling_mib_s, std::string & source, std::string & key) {
    std::string path = "/home/kuchibachisa/moe-ssd-bench/facts/baseline.json";
    if (!g_facts_path.empty()) {
        size_t pos = g_facts_path.find_last_of('/');
        if (pos != std::string::npos) {
            path = g_facts_path.substr(0, pos + 1) + "baseline.json";
        }
    }
    std::ifstream f(path);
    if (!f) return false;
    json j;
    try {
        f >> j;
    } catch (...) {
        return false;
    }
    auto exp = j.find("experiments");
    if (exp == j.end()) return false;
    auto fio = exp->find("E6_fio");
    if (fio == exp->end()) return false;
    auto results = fio->find("results");
    if (results == fio->end() || !results->is_object()) return false;

    double best = 0.0;
    std::string best_key;
    for (auto it = results->begin(); it != results->end(); ++it) {
        double v = it.value().value("bw_mib_s", 0.0);
        if (v > best) {
            best = v;
            best_key = it.key();
        }
    }
    if (best <= 0.0) return false;
    ceiling_mib_s = best;
    source = path;
    key = best_key;
    return true;
}

// ---------------------------------------------------------------- Test: throughput sweep
static bool test_throughput_sweep() {
    std::printf("=== CASE: throughput-sweep ===\n");
#ifdef NDEBUG
    const char * test_file = "/home/kuchibachisa/moe-ssd-bench/tmp/throughput_sweep.bin";
    size_t size_mb = std::min<size_t>(g_test_size_mb, 256);

    if (!create_synthetic_file(test_file, size_mb)) {
        std::printf("FAIL: create synthetic file\n");
        return false;
    }

    llama_moe_ssd::config cfg;
    cfg.require_direct = true;
    cfg.max_inflight_reads = 16;
    cfg.staging_bytes = 1024 * 1024;

    int checks = 0, failed = 0;
    auto * r = llama_moe_ssd::open(test_file, cfg);
    CHECK("open", r != nullptr);
    if (!r) { unlink(test_file); return false; }

    const size_t total = size_mb * 1024 * 1024;

    double ceiling_mib_s = 0.0;
    std::string baseline_path, baseline_key;
    const bool have_ceiling = load_fio_ceiling(ceiling_mib_s, baseline_path, baseline_key);
    if (have_ceiling) {
        std::printf("  fio ceiling: %.2f MiB/s (%s in %s)\n",
                    ceiling_mib_s, baseline_key.c_str(), baseline_path.c_str());
    } else {
        std::printf("  fio ceiling: not available\n");
    }

    for (int n_threads : {1, 2, 4, 8}) {
        std::vector<double> mib_s_runs;

        for (int run = 0; run < 3; ++run) {
            evict_cache(test_file);
            settle();

            std::atomic<int> errors{0};
            std::atomic<uint64_t> bytes_read{0};
            struct timespec t0, t1;
            clock_gettime(CLOCK_MONOTONIC, &t0);

            std::vector<std::thread> threads;
            for (int t = 0; t < n_threads; ++t) {
                threads.emplace_back([&, t]() {
                    const size_t begin = total * (size_t)t / (size_t)n_threads;
                    const size_t end = total * (size_t)(t + 1) / (size_t)n_threads;
                    std::vector<uint8_t> buf(1024 * 1024);
                    for (size_t off = begin; off < end; ) {
                        const size_t n = std::min(buf.size(), end - off);
                        auto st = llama_moe_ssd::read(r, off, n, buf.data());
                        if (st != llama_moe_ssd::status::ok) {
                            errors.fetch_add(1, std::memory_order_relaxed);
                            break;
                        }
                        off += n;
                        bytes_read.fetch_add(n, std::memory_order_relaxed);
                    }
                });
            }
            for (auto & th : threads) th.join();

            clock_gettime(CLOCK_MONOTONIC, &t1);
            const double elapsed = (t1.tv_sec - t0.tv_sec) + (t1.tv_nsec - t0.tv_nsec) * 1e-9;
            const double mib_s = (bytes_read.load() / 1048576.0) / elapsed;
            mib_s_runs.push_back(mib_s);

            std::printf("  threads=%d run=%d: %.3f GB/s (%.2f MiB/s, %.3f s)\n",
                        n_threads, run + 1, mib_s * 1048576.0 / 1e9, mib_s, elapsed);
            CHECK("sweep_read_ok", errors.load() == 0);
            CHECK("sweep_bytes", bytes_read.load() == total);
        }

        std::sort(mib_s_runs.begin(), mib_s_runs.end());
        const double median = mib_s_runs[1];
        std::printf("  threads=%d: min=%.3f median=%.3f max=%.3f GB/s (queue depth=%d, one synchronous read per thread)\n",
                    n_threads,
                    mib_s_runs.front() * 1048576.0 / 1e9,
                    median * 1048576.0 / 1e9,
                    mib_s_runs.back() * 1048576.0 / 1e9,
                    n_threads);
        if (have_ceiling) {
            std::printf("  threads=%d: ratio median/ceiling=%.3fx\n",
                        n_threads, median / ceiling_mib_s);
        }
    }

    auto stats = llama_moe_ssd::get_stats(r);
    std::printf("  stats: bytes_direct=%llu bytes_buffered=%llu pread_calls=%llu\n",
                (unsigned long long)stats.bytes_direct,
                (unsigned long long)stats.bytes_buffered,
                (unsigned long long)stats.pread_calls);

    llama_moe_ssd::close(r);
    unlink(test_file);
    return failed == 0;
#else
    std::printf("  FAIL: throughput-sweep requires a Release build (NDEBUG not defined)\n");
    return false;
#endif
}

// ---------------------------------------------------------------- Main
int main(int argc, char ** argv) {
    if (!parse_args(argc, argv)) {
        print_usage(argv[0]);
        return 2;
    }

    // Load facts
    json facts;
    if (!g_facts_path.empty()) {
        std::ifstream f(g_facts_path);
        if (f) {
            f >> facts;
        } else {
            std::printf("WARNING: could not open facts file: %s\n", g_facts_path.c_str());
        }
    }

    bool all_ok = true;
    int total_checks = 0, total_failed = 0;

    auto run_case = [&](const char * name, bool (*fn)()) {
        std::printf("\n");
        int checks = 0, failed = 0;
        // We need to capture checks/failed from the test function
        // For simplicity, each test prints its own summary
        bool ok = fn();
        if (!ok) all_ok = false;
    };

    if (g_case_mask & CASE_EXACT) {
        if (!test_exact(facts)) all_ok = false;
    }
    if (g_case_mask & CASE_SYNTHETIC) {
        if (!test_synthetic()) all_ok = false;
    }
    if (g_case_mask & CASE_CONCURRENCY) {
        if (!test_concurrency()) all_ok = false;
    }
    if (g_case_mask & CASE_ERRORS) {
        if (!test_errors()) all_ok = false;
    }
    if (g_case_mask & CASE_FALLBACK) {
        if (!test_fallback()) all_ok = false;
    }
    if (g_case_mask & CASE_CACHE) {
        if (!test_cache()) all_ok = false;
    }
    if (g_case_mask & CASE_THROUGHPUT) {
        if (!test_throughput()) all_ok = false;
    }
    if (g_case_mask & CASE_THROUGHPUT_SWEEP) {
        if (!test_throughput_sweep()) all_ok = false;
    }
    if (g_case_mask & CASE_MUTATIONS) {
        bool detected = test_mutations();
        if (g_mutation != MUT_NONE) {
            if (detected) {
                std::printf("\nMUTATION DETECTED (mode=%s)\n", mutation_name(g_mutation));
                return 1;
            }
            std::printf("\nMUTATION NOT DETECTED (mode=%s)\n", mutation_name(g_mutation));
            return 3;
        }
        if (!detected) all_ok = false;
    }
    if (g_case_mask & CASE_EOF_CROSS) {
        if (!test_eof(EOF_CROSS)) all_ok = false;
    }
    if (g_case_mask & CASE_EOF_SHORT) {
        if (!test_eof(EOF_SHORT)) all_ok = false;
    }
    if (g_case_mask & CASE_EOF_EXACT) {
        if (!test_eof(EOF_EXACT)) all_ok = false;
    }
    if (g_case_mask & CASE_EOF_START) {
        if (!test_eof(EOF_START)) all_ok = false;
    }

    std::printf("\n=== SUMMARY ===\n");
    if (all_ok) {
        std::printf("ALL CHECKS PASSED\n");
        return 0;
    } else {
        std::printf("SOME CHECKS FAILED\n");
        return 1;
    }
}