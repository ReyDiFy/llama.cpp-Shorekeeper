#include "llama-moe-ssd-reader.h"

#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <vector>
#include <thread>
#include <atomic>
#include <algorithm>
#include <memory>
#include <sys/types.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#if defined(__linux__) && defined(__has_include)
#if __has_include(<sys/statx.h>)
#include <sys/statx.h>
#endif
#endif

namespace llama_moe_ssd {

// Thread-local error storage
thread_local std::string tl_last_error;

static void set_error(const char * msg) {
    tl_last_error = msg;
}

static void set_error_errno(const char * prefix) {
    char buf[256];
    std::snprintf(buf, sizeof(buf), "%s: %s", prefix, std::strerror(errno));
    tl_last_error = buf;
}

const char * get_last_error() {
    return tl_last_error.empty() ? nullptr : tl_last_error.c_str();
}

// Staging slot for in-flight reads
struct staging_slot {
    void * buffer = nullptr;
    size_t size = 0;
    std::atomic<bool> in_use{false};

    staging_slot() = default;
    ~staging_slot() = default;
    staging_slot(const staging_slot &) = delete;
    staging_slot & operator=(const staging_slot &) = delete;
    staging_slot(staging_slot && other) noexcept
        : buffer(other.buffer), size(other.size), in_use(other.in_use.load()) {
        other.buffer = nullptr;
        other.size = 0;
    }
    staging_slot & operator=(staging_slot && other) noexcept {
        if (this != &other) {
            buffer = other.buffer;
            size = other.size;
            in_use.store(other.in_use.load());
            other.buffer = nullptr;
            other.size = 0;
        }
        return *this;
    }
};

// Counters updated by concurrent read() calls
struct stat_counters {
    std::atomic<uint64_t> bytes_direct{0};
    std::atomic<uint64_t> bytes_buffered{0};
    std::atomic<uint64_t> read_calls{0};
    std::atomic<uint64_t> pread_calls{0};
    std::atomic<uint64_t> eintr_retries{0};
    std::atomic<uint64_t> short_pread_retries{0};
    std::atomic<uint64_t> fallbacks{0};
    std::atomic<uint64_t> short_reads{0};
    std::atomic<uint64_t> io_errors{0};
};

// Reader implementation
struct reader {
    int fd = -1;
    uint64_t file_size = 0;
    config cfg;
    stats st;              // immutable after open (staging accounting)
    stat_counters stc;     // atomic counters
    size_t alignment = 0;
    bool direct_io = false;
    std::vector<staging_slot> staging;
    std::mutex staging_mutex;
    std::atomic<bool> closed{false};
    std::atomic<bool> fallback_logged{false};

    // Test hook state
#ifdef LLAMA_MOE_SSD_TESTING
    std::atomic<bool> eio_injected{false};
    std::atomic<bool> eintr_injected{false};
    std::atomic<bool> short_read_injected{false};
    std::atomic<uint64_t> bytes_since_eio_inject{0};
#endif
};

static void note_fallback(reader * r, const char * reason) {
    r->stc.fallbacks.fetch_add(1, std::memory_order_relaxed);
    if (!r->fallback_logged.exchange(true)) {
        std::fprintf(stderr, "llama_moe_ssd: fallback to buffered I/O: %s\n", reason);
    }
}

static size_t get_dio_alignment(int fd) {
#if defined(__linux__) && defined(__has_include)
#if __has_include(<sys/statx.h>)
    // Try statx first for STATX_DIOALIGN (Linux 5.10+)
    struct statx stx{};
    int res = statx(fd, "", AT_EMPTY_PATH | AT_STATX_SYNC_AS_STAT, STATX_DIOALIGN, &stx);
    if (res == 0 && (stx.stx_mask & STATX_DIOALIGN)) {
        size_t mem_align = stx.stx_dio_mem_align;
        size_t off_align = stx.stx_dio_offset_align;
        if (mem_align > 0 && off_align > 0) {
            return std::max(mem_align, off_align);
        }
    }
#endif
#endif

    // Fallback: use st_blksize
    struct stat st{};
    if (fstat(fd, &st) == 0 && st.st_blksize > 0) {
        return (size_t)st.st_blksize;
    }

    // Ultimate fallback
    return 4096;
}

static bool probe_direct_io(int fd, size_t alignment) {
    // Allocate aligned buffer
    void * buf = nullptr;
    if (posix_memalign(&buf, alignment, alignment) != 0) {
        return false;
    }

    // Try a single aligned pread of one block
    ssize_t n = pread(fd, buf, alignment, 0);
    free(buf);

    if (n == (ssize_t)alignment) {
        return true;
    }
    if (n < 0 && (errno == EINVAL || errno == EIO || errno == EFAULT)) {
        return false;
    }
    return n > 0;
}

reader * open(const char * path, const config & cfg) {
    if (!path) {
        set_error("null path");
        return nullptr;
    }

    reader * r = new reader();
    r->cfg = cfg;

    // If force_buffered is set, skip O_DIRECT entirely
    if (cfg.force_buffered) {
        r->fd = ::open(path, O_RDONLY);
        if (r->fd < 0) {
            set_error_errno("open(O_RDONLY) failed");
            delete r;
            return nullptr;
        }
        r->direct_io = false;
        r->alignment = 1;
    } else {
        bool test_hook_handled = false;
        bool skip_probe = false;
#ifdef LLAMA_MOE_SSD_TESTING
        if (cfg.force_open_einval) {
            test_hook_handled = true;
            skip_probe = true;  // Test hook explicitly sets up buffered I/O
            set_error("test hook: forced EINVAL on open");
            r->fd = -1;
            errno = EINVAL;
            // Return early to preserve test hook error
            if (cfg.require_direct) {
                delete r;
                return nullptr;
            }
            // Fallback to buffered for require_direct=false
            r->fd = ::open(path, O_RDONLY);
            if (r->fd < 0) {
                set_error_errno("open(O_RDONLY) failed");
                delete r;
                return nullptr;
            }
            r->direct_io = false;
            r->alignment = 1;
            note_fallback(r, "test hook: forced EINVAL on open");
        }
#endif
        if (!test_hook_handled) {
            r->fd = ::open(path, O_RDONLY | O_DIRECT);
        }

        if (r->fd < 0) {
            int err = errno;
            if (cfg.require_direct) {
                set_error_errno("open(O_DIRECT) failed");
                delete r;
                errno = err;
                return nullptr;
            }
            // Fallback to buffered
            r->fd = ::open(path, O_RDONLY);
            if (r->fd < 0) {
                set_error_errno("open(O_RDONLY) failed");
                delete r;
                return nullptr;
            }
            r->direct_io = false;
            r->alignment = 1;
            note_fallback(r, "open(O_DIRECT) rejected");
        } else {
            // Determine alignment
            r->alignment = get_dio_alignment(r->fd);

            // Skip probe if test hook explicitly set up buffered I/O
            if (!skip_probe) {
                // Probe that O_DIRECT actually works
                if (!probe_direct_io(r->fd, r->alignment)) {
                    int err = errno;
                    if (cfg.require_direct) {
                        set_error_errno("O_DIRECT probe failed");
                        ::close(r->fd);
                        delete r;
                        errno = err;
                        return nullptr;
                    }
                    // Fallback to buffered
                    ::close(r->fd);
                    r->fd = ::open(path, O_RDONLY);
                    if (r->fd < 0) {
                        set_error_errno("open(O_RDONLY) fallback failed");
                        delete r;
                        return nullptr;
                    }
                    r->direct_io = false;
                    r->alignment = 1;
                    note_fallback(r, "O_DIRECT probe rejected");
                } else {
                    r->direct_io = true;
                }
            } else {
                // skip_probe is true: test hook already set up buffered I/O
                r->direct_io = false;
            }
        }
    }

    struct stat file_stat{};
    if (fstat(r->fd, &file_stat) != 0) {
        set_error_errno("fstat failed");
        ::close(r->fd);
        delete r;
        return nullptr;
    }
    r->file_size = (uint64_t) file_stat.st_size;

    // Allocate staging pool
    size_t slot_size = cfg.staging_bytes;
    if (r->direct_io) {
        // Round up to alignment
        slot_size = (slot_size + r->alignment - 1) & ~(r->alignment - 1);
    }

    r->staging.resize(cfg.max_inflight_reads);
    for (size_t i = 0; i < cfg.max_inflight_reads; ++i) {
        void * buf = nullptr;
        // posix_memalign requires alignment >= sizeof(void*) and power of 2
        size_t min_align = sizeof(void *);
        size_t align = r->direct_io ? r->alignment : min_align;

#ifdef LLAMA_MOE_SSD_TESTING
        // Fail the last slot so cleanup of earlier slots is exercised too
        if (cfg.mutation_fail_staging_alloc && i + 1 == cfg.max_inflight_reads) {
            for (size_t j = 0; j < i; ++j) {
                free(r->staging[j].buffer);
            }
            if (r->fd >= 0) ::close(r->fd);
            set_error("test hook: injected staging allocation failure (mutation)");
            delete r;
            return nullptr;
        }
#endif

        if (posix_memalign(&buf, align, slot_size) != 0) {
            // Clean up already allocated
            for (size_t j = 0; j < i; ++j) {
                free(r->staging[j].buffer);
            }
            if (r->fd >= 0) ::close(r->fd);
            set_error("posix_memalign failed for staging buffer");
            delete r;
            return nullptr;
        }
        r->staging[i].buffer = buf;
        r->staging[i].size = slot_size;
    }
    r->st.max_inflight_reads = cfg.max_inflight_reads;
    r->st.staging_bytes_allocated = slot_size * cfg.max_inflight_reads;

    return r;
}

void close(reader * r) {
    if (!r) return;
    if (r->closed.exchange(true)) return;

    for (auto & slot : r->staging) {
        if (slot.buffer) {
            free(slot.buffer);
            slot.buffer = nullptr;
        }
    }
    if (r->fd >= 0) {
        ::close(r->fd);
        r->fd = -1;
    }
    delete r;
}

static status do_pread_loop(reader * r, uint64_t offset, size_t size, void * dst, staging_slot * slot) {
    size_t done = 0;
    char * dst_ptr = static_cast<char *>(dst);

    while (done < size) {
        size_t remaining = size - done;
        size_t to_read = remaining;

        // Use staging buffer if direct I/O and we have a slot
        void * read_buf = dst_ptr + done;
        size_t read_align = 1;
        off_t read_off = (off_t)(offset + done);

        if (r->direct_io && slot) {
            read_buf = slot->buffer;
            read_align = r->alignment;
            to_read = std::min(remaining, slot->size);

            // Align the read offset and size for O_DIRECT
            read_off = (off_t)((offset + done) & ~(uint64_t)(r->alignment - 1));
            size_t skew = (offset + done) - (uint64_t)read_off;
            to_read = (skew + remaining + r->alignment - 1) & ~(r->alignment - 1);
            to_read = std::min(to_read, slot->size);
        }

#ifdef LLAMA_MOE_SSD_TESTING
        if (r->cfg.mutation_no_pread_loop) {
            // Single pread call only
            ssize_t n = pread(r->fd, read_buf, to_read, read_off);
            if (n < 0) {
                if (errno == EINTR) {
                    r->stc.eintr_retries.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                set_error_errno("pread failed");
                return status::io_error;
            }
            if (n == 0) {
                // EOF
                if (done == 0) {
                    r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                    set_error("unexpected EOF");
                    return status::io_error;
                }
                break;
            }
            if (r->direct_io && slot) {
                // Copy from staging to dst
                size_t skew = (offset + done) - (uint64_t)read_off;
                if (r->cfg.mutation_ignore_skew) {
                    skew = 0;
                }
                size_t copy_n = std::min((size_t)n - skew, remaining);
                std::memcpy(dst_ptr + done, static_cast<char *>(read_buf) + skew, copy_n);
                done += copy_n;
                r->stc.bytes_direct.fetch_add(copy_n, std::memory_order_relaxed);
            } else {
                done += (size_t)n;
                r->stc.bytes_buffered.fetch_add((size_t)n, std::memory_order_relaxed);
            }
            r->stc.pread_calls.fetch_add(1, std::memory_order_relaxed);
            if ((size_t)n < to_read) {
                r->stc.short_reads.fetch_add(1, std::memory_order_relaxed);
                r->stc.short_pread_retries.fetch_add(1, std::memory_order_relaxed);
            }
            break;
        }
#endif

        ssize_t n = pread(r->fd, read_buf, to_read, read_off);
        r->stc.pread_calls.fetch_add(1, std::memory_order_relaxed);

#ifdef LLAMA_MOE_SSD_TESTING
        // Inject EIO on first pread call (simulate disk error)
        if (r->cfg.inject_eio_once && !r->eio_injected.exchange(true)) {
            errno = EIO;
            n = -1;
            r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
        }
        // Inject EINTR on first pread call (simulate interrupt)
        if (r->cfg.inject_eintr_once && !r->eintr_injected.exchange(true)) {
            errno = EINTR;
            n = -1;
            r->stc.eintr_retries.fetch_add(1, std::memory_order_relaxed);
        }
        // Inject short read on first pread call (return fewer bytes than requested)
        if (r->cfg.inject_short_read_once && !r->short_read_injected.exchange(true) && n > 0) {
            n = std::min<ssize_t>(n, (ssize_t)(to_read / 2));
            r->stc.short_reads.fetch_add(1, std::memory_order_relaxed);
            r->stc.short_pread_retries.fetch_add(1, std::memory_order_relaxed);
        }
#endif

        if (n < 0) {
            if (errno == EINTR) {
                r->stc.eintr_retries.fetch_add(1, std::memory_order_relaxed);
                continue;
            }
            r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
            set_error_errno("pread failed");
            return status::io_error;
        }

        if (n == 0) {
            // EOF
            if (done == 0) {
                r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                set_error("unexpected EOF");
                return status::io_error;
            }
            break;
        }

        if (r->direct_io && slot) {
            // Copy from staging to dst, accounting for skew
            size_t skew = (offset + done) - (uint64_t)read_off;
#ifdef LLAMA_MOE_SSD_TESTING
            if (r->cfg.mutation_ignore_skew) {
                skew = 0;
            }
#endif
            size_t copy_n = std::min((size_t)n - skew, remaining);
            if (copy_n > 0) {
                std::memcpy(dst_ptr + done, static_cast<char *>(read_buf) + skew, copy_n);
            }
            done += copy_n;
            r->stc.bytes_direct.fetch_add(copy_n, std::memory_order_relaxed);

            if (copy_n == 0) {
                r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                set_error("short read did not advance");
                return status::io_error;
            }

            // A read that rounds up past EOF is short but still correct when it
            // returned every requested byte. Only fail if bytes are missing.
            if ((size_t)n < to_read) {
                r->stc.short_reads.fetch_add(1, std::memory_order_relaxed);
                bool need_more = done < size;
#ifdef LLAMA_MOE_SSD_TESTING
                if (r->cfg.mutation_eof_no_fix) {
                    need_more = true;
                }
#endif
                if (need_more) {
                    // Round up to next aligned boundary for next iteration
                    size_t next_aligned = (done + r->alignment - 1) & ~(r->alignment - 1);
                    if (next_aligned <= done) {
                        r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                        set_error("short read did not advance");
                        return status::io_error;
                    }
                    // Note: we already advanced 'done' by copy_n, which may be less than n-skew
                    // The loop continues from the new 'done' position
                }
            }
        } else {
            done += (size_t)n;
            r->stc.bytes_buffered.fetch_add((size_t)n, std::memory_order_relaxed);
        }

#ifdef LLAMA_MOE_SSD_TESTING
        // Inject EIO after N bytes have been successfully copied to destination
        if (r->cfg.inject_eio_after_bytes > 0 && r->stc.bytes_direct.load(std::memory_order_relaxed) >= r->cfg.inject_eio_after_bytes) {
            errno = EIO;
            r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
            set_error_errno("test hook: injected EIO after bytes");
            return status::io_error;
        }
        if (r->cfg.inject_short_read_once && !r->short_read_injected.exchange(true)) {
            // Force a short read by breaking early
            r->stc.short_reads.fetch_add(1, std::memory_order_relaxed);
            r->stc.short_pread_retries.fetch_add(1, std::memory_order_relaxed);
            break;
        }
#endif
    }

    if (done < size) {
        r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
        set_error("short read did not advance");
        return status::io_error;
    }

    r->stc.read_calls.fetch_add(1, std::memory_order_relaxed);
    return status::ok;
}

status read(reader * r, uint64_t offset, size_t size, void * dst) {
    if (!r) {
        set_error("null reader");
        return status::invalid_argument;
    }
    if (r->closed.load()) {
        set_error("reader closed");
        return status::invalid_argument;
    }
    if (!dst && size > 0) {
        set_error("null dst");
        return status::invalid_argument;
    }
    if (size == 0) {
        return status::ok;
    }

    bool range_ok = offset <= r->file_size && (uint64_t) size <= r->file_size - offset;
#ifdef LLAMA_MOE_SSD_TESTING
    if (r->cfg.mutation_eof_old_guard) {
        range_ok = true;
    }
#endif
    if (!range_ok) {
        r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
        char msg[192];
        std::snprintf(msg, sizeof(msg), "read of %zu bytes at offset %llu is past EOF of %llu bytes",
                size, (unsigned long long) offset, (unsigned long long) r->file_size);
        set_error(msg);
        return status::io_error;
    }

    // For buffered I/O or small reads, read directly into dst
    if (!r->direct_io || size < r->alignment) {
        // Use pread for buffered too (no lseek)
        size_t done = 0;
        char * dst_ptr = static_cast<char *>(dst);
        while (done < size) {
            ssize_t n = pread(r->fd, dst_ptr + done, size - done, (off_t)(offset + done));
            if (n < 0) {
                if (errno == EINTR) {
                    r->stc.eintr_retries.fetch_add(1, std::memory_order_relaxed);
                    continue;
                }
                r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
                set_error_errno("pread failed");
                return status::io_error;
            }
            if (n == 0) break;
            done += (size_t)n;
            r->stc.bytes_buffered.fetch_add((size_t)n, std::memory_order_relaxed);
            r->stc.pread_calls.fetch_add(1, std::memory_order_relaxed);
            if ((size_t)n < size - done) {
                r->stc.short_reads.fetch_add(1, std::memory_order_relaxed);
            }
        }
        if (done < size) {
            r->stc.io_errors.fetch_add(1, std::memory_order_relaxed);
            set_error("short read did not advance");
            return status::io_error;
        }
        r->stc.read_calls.fetch_add(1, std::memory_order_relaxed);
        return status::ok;
    }

    // Direct I/O: acquire staging slot
    staging_slot * slot = nullptr;
    {
        std::lock_guard<std::mutex> lock(r->staging_mutex);
        for (auto & s : r->staging) {
            if (!s.in_use.exchange(true)) {
                slot = &s;
                break;
            }
        }
    }

    // If no slot available, fall back to direct read into dst (requires aligned dst)
    // For simplicity and correctness, we'll do a buffered read if no slot
    if (!slot) {
        r->stc.fallbacks.fetch_add(1, std::memory_order_relaxed);
        return read(r, offset, size, dst); // Recursive call will take buffered path
    }

    status result = do_pread_loop(r, offset, size, dst, slot);

    slot->in_use.store(false);
    return result;
}

stats get_stats(const reader * r) {
    if (!r) return {};
    stats out = r->st;
    out.bytes_direct = r->stc.bytes_direct.load(std::memory_order_relaxed);
    out.bytes_buffered = r->stc.bytes_buffered.load(std::memory_order_relaxed);
    out.read_calls = r->stc.read_calls.load(std::memory_order_relaxed);
    out.pread_calls = r->stc.pread_calls.load(std::memory_order_relaxed);
    out.eintr_retries = r->stc.eintr_retries.load(std::memory_order_relaxed);
    out.short_pread_retries = r->stc.short_pread_retries.load(std::memory_order_relaxed);
    out.fallbacks = r->stc.fallbacks.load(std::memory_order_relaxed);
    out.short_reads = r->stc.short_reads.load(std::memory_order_relaxed);
    out.io_errors = r->stc.io_errors.load(std::memory_order_relaxed);
    return out;
}

size_t get_alignment(const reader * r) {
    if (!r) return 0;
    return r->alignment;
}

bool is_direct(const reader * r) {
    if (!r) return false;
    return r->direct_io;
}

} // namespace llama_moe_ssd