#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <optional>

namespace llama_moe_ssd {

// Status enum for read operations - no exceptions across boundary
enum class status : int {
    ok                = 0,
    io_error          = 1,    // read error (EIO, EFAULT, short read at EOF)
    invalid_argument  = 2,    // bad offset/size/dst
    unsupported_direct = 3,   // O_DIRECT not supported on this file/fs
    alignment_error   = 4,    // misaligned buffer/offset for O_DIRECT
};

// Configuration for the reader
struct config {
    // Require O_DIRECT; if false, will use buffered I/O silently
    // If true and O_DIRECT fails at open, returns unsupported_direct
    bool require_direct = true;

    // Maximum number of concurrent in-flight reads (staging slots)
    size_t max_inflight_reads = 8;

    // Staging buffer size per slot (bytes), must be multiple of alignment
    size_t staging_bytes = 1024 * 1024; // 1 MiB default

    // Force fallback to buffered I/O (for testing)
    bool force_buffered = false;

    // Test hooks (only available when LLAMA_MOE_SSD_TESTING is defined)
#ifdef LLAMA_MOE_SSD_TESTING
    // Inject EIO once on the next read
    bool inject_eio_once = false;
    // Inject EINTR once on the next read
    bool inject_eintr_once = false;
    // Inject a short aligned read once (return less than requested)
    bool inject_short_read_once = false;
    // Inject EIO after N bytes have been read successfully
    size_t inject_eio_after_bytes = 0;
    // Force open(O_DIRECT) to fail with EINVAL
    bool force_open_einval = false;
    // Mutation (a): ignore skew in aligned superset read
    bool mutation_ignore_skew = false;
    // Mutation (b): drop the pread loop (single pread call)
    bool mutation_no_pread_loop = false;
    // Mutation (c): fail staging allocation at open
    bool mutation_fail_staging_alloc = false;
    // Mutation (d): keep the old error on a read rounded past EOF
    bool mutation_eof_no_fix = false;
    // Mutation (e): skip the up-front past-EOF range check (restores the old guard)
    bool mutation_eof_old_guard = false;
#endif
};

// Statistics for monitoring
struct stats {
    uint64_t bytes_direct = 0;       // bytes read via O_DIRECT
    uint64_t bytes_buffered = 0;     // bytes read via buffered fallback
    uint64_t read_calls = 0;         // number of read() calls
    uint64_t pread_calls = 0;        // number of pread() calls
    uint64_t eintr_retries = 0;      // EINTR retries
    uint64_t short_pread_retries = 0;// short pread retries
    uint64_t fallbacks = 0;          // explicit counted fallbacks
    uint64_t short_reads = 0;        // short reads (less than requested)
    uint64_t io_errors = 0;          // I/O errors
    size_t staging_bytes_allocated = 0; // total staging memory allocated
    size_t max_inflight_reads = 0;   // configured max inflight
};

// Opaque handle
struct reader;

// Open a file for direct I/O reading
// Returns nullptr on failure; check errno or use get_last_error()
reader * open(const char * path, const config & cfg = {});

// Close the reader
void close(reader * r);

// Read from the file at offset into dst
// Returns status; on error, dst contents are undefined
status read(reader * r, uint64_t offset, size_t size, void * dst);

// Get current statistics (thread-safe)
stats get_stats(const reader * r);

// Get last error message (thread-local)
const char * get_last_error();

// Alignment used by this reader (0 if not open or buffered)
size_t get_alignment(const reader * r);

// Whether the reader is using O_DIRECT
bool is_direct(const reader * r);

} // namespace llama_moe_ssd