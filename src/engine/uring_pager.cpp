#if defined(__linux__) && !defined(_GNU_SOURCE)
#define _GNU_SOURCE
#endif

#include "kettle/uring_pager.hpp"

#include <algorithm>
#include <array>
#include <cerrno>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <fstream>
#include <limits>
#include <mutex>
#include <thread>
#include <unordered_map>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/uio.h>
#include <unistd.h>

#if defined(__linux__) && defined(KETTLE_HAS_LIBURING) && KETTLE_HAS_LIBURING
#include <liburing.h>
#define KETTLE_USE_LIBURING 1
#ifndef IORING_SETUP_COOP_TASKRUN
#define IORING_SETUP_COOP_TASKRUN (1U << 8)
#endif
#ifndef IORING_SETUP_SINGLE_ISSUER
#define IORING_SETUP_SINGLE_ISSUER (1U << 12)
#endif
#ifndef IORING_SETUP_DEFER_TASKRUN
#define IORING_SETUP_DEFER_TASKRUN (1U << 13)
#endif
#else
#define KETTLE_USE_LIBURING 0
#endif

namespace kettle {

namespace {

// Compile-time slicing-by-4 Castagnoli CRC32C table (reflected polynomial 0x82F63B78).
struct Crc32cTables {
    uint32_t t[4][256]{};

    constexpr Crc32cTables() noexcept {
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = i;
            for (int bit = 0; bit < 8; ++bit) {
                c = (c & 1u) ? ((c >> 1) ^ 0x82F63B78u) : (c >> 1);
            }
            t[0][i] = c;
        }
        for (uint32_t i = 0; i < 256u; ++i) {
            uint32_t c = t[0][i];
            for (int s = 1; s < 4; ++s) {
                c = t[0][c & 0xFFu] ^ (c >> 8);
                t[s][i] = c;
            }
        }
    }
};

constexpr Crc32cTables kCrc32c{};

#if defined(MAP_ANONYMOUS)
constexpr int kMapAnonFlag = MAP_ANONYMOUS;
#else
constexpr int kMapAnonFlag = MAP_ANON;
#endif

uint64_t make_expert_key(uint32_t layer, int32_t expert_id) noexcept {
    return (static_cast<uint64_t>(layer) << 32) | static_cast<uint32_t>(expert_id);
}

int32_t pread_exact(int fd, uint8_t* dst, uint32_t len, uint64_t offset) noexcept {
    uint32_t done = 0;
    while (done < len) {
        const ssize_t n = ::pread(fd,
                                  dst + done,
                                  static_cast<size_t>(len - done),
                                  static_cast<off_t>(offset + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            return -errno;
        }
        if (n == 0) {
            return static_cast<int32_t>(done); // unexpected EOF (short read)
        }
        done += static_cast<uint32_t>(n);
    }
    return static_cast<int32_t>(done);
}

struct BankState {
    uint32_t active_layer = 0;
    bool     initialized  = false;
    std::array<ColdSlotState, KettleUringExpertPager::kSlotsPerBank> slots{};
};

struct FallbackSqe {
    uint64_t tag    = 0;
    uint8_t* buf    = nullptr;
    uint64_t offset = 0;
    uint32_t len    = 0;
};

struct FallbackCqe {
    uint64_t tag = 0;
    int32_t  res = 0;
};

} // namespace

const char* pager_backend_name(PagerBackend backend) noexcept {
    switch (backend) {
        case PagerBackend::IoUring:       return "io_uring";
        case PagerBackend::PreadFallback: return "pread-fallback";
        case PagerBackend::None:          return "none";
    }
    return "unknown";
}

uint32_t crc32c(const void* data, size_t bytes, uint32_t init) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint32_t crc = ~init;
    while (bytes >= 4u) {
        const uint32_t w = static_cast<uint32_t>(p[0]) |
                           (static_cast<uint32_t>(p[1]) << 8) |
                           (static_cast<uint32_t>(p[2]) << 16) |
                           (static_cast<uint32_t>(p[3]) << 24);
        crc ^= w;
        crc = kCrc32c.t[3][crc & 0xFFu] ^
              kCrc32c.t[2][(crc >> 8) & 0xFFu] ^
              kCrc32c.t[1][(crc >> 16) & 0xFFu] ^
              kCrc32c.t[0][(crc >> 24) & 0xFFu];
        p += 4;
        bytes -= 4u;
    }
    while (bytes > 0u) {
        crc = kCrc32c.t[0][(crc ^ *p++) & 0xFFu] ^ (crc >> 8);
        --bytes;
    }
    return ~crc;
}

bool load_cold_manifest(const std::string& idx_path,
                        ColdManifestHeader& header,
                        std::vector<ColdBrickMeta>& bricks,
                        std::string* err) {
    std::ifstream in(idx_path, std::ios::binary);
    if (!in) {
        if (err) *err = "Failed to open cold manifest: " + idx_path;
        return false;
    }

    ColdManifestHeader hdr{};
    in.read(reinterpret_cast<char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!in || static_cast<size_t>(in.gcount()) != sizeof(hdr)) {
        if (err) *err = "Truncated ColdManifestHeader in: " + idx_path;
        return false;
    }
    if (hdr.magic != kColdManifestMagic) {
        if (err) *err = "Invalid ColdManifestHeader magic in: " + idx_path;
        return false;
    }
    if (hdr.version != kColdManifestVersion) {
        if (err) *err = "Unsupported ColdManifestHeader version in: " + idx_path;
        return false;
    }
    if (hdr.align_bytes != kColdAlign4K) {
        if (err) *err = "Unsupported ColdManifestHeader alignment (expected 4096)";
        return false;
    }

    std::vector<ColdBrickMeta> table(hdr.num_cold_bricks);
    if (hdr.num_cold_bricks > 0u) {
        const size_t table_bytes = static_cast<size_t>(hdr.num_cold_bricks) * sizeof(ColdBrickMeta);
        in.read(reinterpret_cast<char*>(table.data()), static_cast<std::streamsize>(table_bytes));
        if (!in || static_cast<size_t>(in.gcount()) != table_bytes) {
            if (err) *err = "Truncated ColdBrickMeta table in: " + idx_path;
            return false;
        }
        const uint32_t got_crc = crc32c(table.data(), table_bytes);
        if (got_crc != hdr.table_crc32c) {
            if (err) *err = "ColdManifestHeader table CRC32C mismatch";
            return false;
        }
    }

    header = hdr;
    bricks = std::move(table);
    return true;
}

bool write_cold_manifest(const std::string& idx_path,
                         const ColdManifestHeader& header_in,
                         const std::vector<ColdBrickMeta>& bricks,
                         std::string* err) {
    ColdManifestHeader hdr = header_in;
    hdr.magic = kColdManifestMagic;
    hdr.version = kColdManifestVersion;
    hdr.align_bytes = static_cast<uint32_t>(kColdAlign4K);
    hdr.num_cold_bricks = static_cast<uint32_t>(bricks.size());

    uint32_t max_b = 0;
    for (const auto& b : bricks) {
        max_b = std::max(max_b, b.aligned_bytes_4k);
    }
    if (hdr.max_brick_bytes_4k == 0u) {
        hdr.max_brick_bytes_4k = max_b;
    }
    hdr.table_crc32c = bricks.empty()
                           ? 0u
                           : crc32c(bricks.data(), bricks.size() * sizeof(ColdBrickMeta));

    std::ofstream out(idx_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        if (err) *err = "Failed to open cold manifest for writing: " + idx_path;
        return false;
    }
    out.write(reinterpret_cast<const char*>(&hdr), static_cast<std::streamsize>(sizeof(hdr)));
    if (!bricks.empty()) {
        out.write(reinterpret_cast<const char*>(bricks.data()),
                  static_cast<std::streamsize>(bricks.size() * sizeof(ColdBrickMeta)));
    }
    if (!out) {
        if (err) *err = "Failed to write cold manifest: " + idx_path;
        return false;
    }
    return true;
}

struct KettleUringExpertPager::Impl {
    PagerConfig  cfg{};
    PagerBackend backend = PagerBackend::None;
    bool         opened  = false;
    int          fd      = -1;
    uint64_t     file_size = 0;

    bool     direct_io_active    = false;
    bool     registered_files    = false;
    bool     registered_buffers  = false;
    bool     hugetlb_active      = false;
    bool     thp_active          = false;
    bool     mlock_active        = false;
    bool     sqpoll_active       = false;
    uint32_t active_ring_flags   = 0;

    // Bounce arena
    void*    arena_raw_ptr   = nullptr;
    size_t   arena_raw_bytes = 0;
    uint8_t* arena_base      = nullptr;
    size_t   arena_bytes     = 0;
    bool     arena_mmap      = false;
    size_t   max_brick_bytes = 0;
    size_t   slot_stride     = 0;

    // Brick catalog
    std::vector<ColdBrickMeta> bricks;
    uint32_t num_layers     = 0;
    uint32_t expert_stride  = 0;
    std::vector<int32_t> dense_index; // -1 if absent
    std::unordered_map<uint64_t, uint32_t> sparse_index;
    bool use_dense_index = false;

    // Double-buffered slot state
    std::array<BankState, KettleUringExpertPager::kBanks> banks{};
    uint32_t next_gen       = 1;
    size_t   outstanding_io = 0;
    PagerStats stats{};
    std::string last_error;

#if KETTLE_USE_LIBURING
    struct io_uring ring{};
    bool ring_initialized = false;
#endif

    // Portable async pread worker fallback
    std::mutex              sq_mtx;
    std::condition_variable sq_cv;
    std::deque<FallbackSqe> sq_queue;
    bool                    worker_stop = false;

    std::mutex              cq_mtx;
    std::condition_variable cq_cv;
    std::deque<FallbackCqe> cq_queue;
    std::thread             worker_thread;

    uint32_t alloc_generation() noexcept {
        uint32_t g = next_gen++;
        if (g == 0u) g = next_gen++;
        return g;
    }

    const ColdBrickMeta* find_brick(uint32_t layer, int32_t expert_id) const noexcept {
        if (expert_id < 0) return nullptr;
        if (use_dense_index) {
            if (layer >= num_layers || static_cast<uint32_t>(expert_id) >= expert_stride) {
                return nullptr;
            }
            const int32_t idx = dense_index[static_cast<size_t>(layer) * expert_stride +
                                            static_cast<size_t>(expert_id)];
            return (idx >= 0) ? &bricks[static_cast<size_t>(idx)] : nullptr;
        }
        const auto it = sparse_index.find(make_expert_key(layer, expert_id));
        return (it != sparse_index.end()) ? &bricks[it->second] : nullptr;
    }

    bool allocate_bounce_arena(size_t bytes) {
        const size_t rounded = ((bytes + kColdHugePageBytes - 1u) / kColdHugePageBytes) * kColdHugePageBytes;
        const size_t alloc_bytes = std::max(rounded, kColdHugePageBytes);

#if defined(__linux__)
        if (cfg.use_hugepages) {
#if defined(MAP_HUGETLB)
            int huge_flags = MAP_PRIVATE | kMapAnonFlag | MAP_HUGETLB;
#if defined(MAP_HUGE_2MB)
            huge_flags |= MAP_HUGE_2MB;
#elif defined(MAP_HUGE_SHIFT)
            huge_flags |= (21 << MAP_HUGE_SHIFT);
#endif
            void* p = ::mmap(nullptr, alloc_bytes, PROT_READ | PROT_WRITE, huge_flags, -1, 0);
            if (p != MAP_FAILED) {
                std::memset(p, 0, alloc_bytes);
                arena_raw_ptr   = p;
                arena_raw_bytes = alloc_bytes;
                arena_base      = static_cast<uint8_t*>(p);
                arena_bytes     = alloc_bytes;
                arena_mmap      = true;
                hugetlb_active  = true;
                mlock_active    = true; // Explicit hugetlb pages are kernel-pinned (non-swappable).
                return true;
            }
#endif
        }

        // Fallback on Linux: guaranteed 2 MiB-aligned VMA via over-allocate + trim,
        // then MADV_HUGEPAGE + fault-in + mlock().
        const size_t over_bytes = alloc_bytes + kColdHugePageBytes;
        void* raw = ::mmap(nullptr, over_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | kMapAnonFlag, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned_addr = (raw_addr + kColdHugePageBytes - 1u) &
                                           ~(kColdHugePageBytes - 1u);
            const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
            const size_t suffix = over_bytes - prefix - alloc_bytes;
            if (prefix > 0u) (void)::munmap(raw, prefix);
            if (suffix > 0u) (void)::munmap(reinterpret_cast<void*>(aligned_addr + alloc_bytes), suffix);

            void* aligned = reinterpret_cast<void*>(aligned_addr);
#if defined(MADV_HUGEPAGE)
            if (cfg.use_hugepages) {
                thp_active = (::madvise(aligned, alloc_bytes, MADV_HUGEPAGE) == 0);
            }
#endif
            bool populated = false;
#if defined(MADV_POPULATE_WRITE)
            populated = (::madvise(aligned, alloc_bytes, MADV_POPULATE_WRITE) == 0);
#endif
            if (!populated) {
                auto* b = static_cast<volatile uint8_t*>(aligned);
                for (size_t off = 0; off < alloc_bytes; off += kColdAlign4K) {
                    b[off] = 0;
                }
            }
            if (cfg.lock_bounce_arena) {
                mlock_active = (::mlock(aligned, alloc_bytes) == 0);
            }
            arena_raw_ptr   = aligned;
            arena_raw_bytes = alloc_bytes;
            arena_base      = static_cast<uint8_t*>(aligned);
            arena_bytes     = alloc_bytes;
            arena_mmap      = true;
            return true;
        }
#else
        // macOS / POSIX fallback: 2 MiB-aligned anonymous mmap (over-allocate + trim).
        const size_t over_bytes = alloc_bytes + kColdHugePageBytes;
        void* raw = ::mmap(nullptr, over_bytes, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | kMapAnonFlag, -1, 0);
        if (raw != MAP_FAILED) {
            const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
            const uintptr_t aligned_addr = (raw_addr + kColdHugePageBytes - 1u) &
                                           ~(kColdHugePageBytes - 1u);
            const size_t prefix = static_cast<size_t>(aligned_addr - raw_addr);
            const size_t suffix = over_bytes - prefix - alloc_bytes;
            if (prefix > 0u) (void)::munmap(raw, prefix);
            if (suffix > 0u) (void)::munmap(reinterpret_cast<void*>(aligned_addr + alloc_bytes), suffix);

            void* aligned = reinterpret_cast<void*>(aligned_addr);
            auto* b = static_cast<volatile uint8_t*>(aligned);
            for (size_t off = 0; off < alloc_bytes; off += kColdAlign4K) {
                b[off] = 0;
            }
            if (cfg.lock_bounce_arena) {
                mlock_active = (::mlock(aligned, alloc_bytes) == 0);
            }
            arena_raw_ptr   = aligned;
            arena_raw_bytes = alloc_bytes;
            arena_base      = static_cast<uint8_t*>(aligned);
            arena_bytes     = alloc_bytes;
            arena_mmap      = true;
            return true;
        }
#endif

        // Last-resort posix_memalign fallback (still 4 KiB-aligned).
        void* p = nullptr;
        if (::posix_memalign(&p, kColdAlign4K, alloc_bytes) == 0 && p != nullptr) {
            std::memset(p, 0, alloc_bytes);
            arena_raw_ptr   = p;
            arena_raw_bytes = alloc_bytes;
            arena_base      = static_cast<uint8_t*>(p);
            arena_bytes     = alloc_bytes;
            arena_mmap      = false;
            return true;
        }

        last_error = "Failed to allocate bounce arena (" + std::to_string(alloc_bytes) + " bytes)";
        return false;
    }

    void release_bounce_arena() noexcept {
        if (!arena_raw_ptr) return;
        if (mlock_active && !hugetlb_active && arena_base) {
            (void)::munlock(arena_base, arena_bytes);
        }
        if (arena_mmap) {
            (void)::munmap(arena_raw_ptr, arena_raw_bytes);
        } else {
            std::free(arena_raw_ptr);
        }
        arena_raw_ptr   = nullptr;
        arena_raw_bytes = 0;
        arena_base      = nullptr;
        arena_bytes     = 0;
        arena_mmap      = false;
        hugetlb_active  = false;
        thp_active      = false;
        mlock_active    = false;
    }

#if KETTLE_USE_LIBURING
    bool init_uring_backend() {
        const uint32_t sq_n = std::max<uint32_t>(cfg.sq_entries, 16u);
        const uint32_t cq_n = std::max<uint32_t>(cfg.cq_entries, sq_n * 2u);

        auto try_init = [&](uint32_t flags, bool set_cqsize) -> int {
            struct io_uring_params params{};
            params.flags = flags;
            if (set_cqsize) {
                params.flags |= IORING_SETUP_CQSIZE;
                params.cq_entries = cq_n;
            }
            if (cfg.enable_sqpoll) {
                params.sq_thread_cpu  = static_cast<uint32_t>(cfg.sq_thread_cpu);
                params.sq_thread_idle = cfg.sq_thread_idle_ms;
            }
            const int rc = io_uring_queue_init_params(sq_n, &ring, &params);
            if (rc == 0) {
                ring_initialized  = true;
                active_ring_flags = params.flags;
                sqpoll_active     = (params.flags & IORING_SETUP_SQPOLL) != 0u;
            }
            return rc;
        };

        int rc = -EINVAL;
        if (cfg.enable_sqpoll) {
            // Note: Linux rejects SQPOLL combined with COOP_TASKRUN or DEFER_TASKRUN.
            // Never drop IORING_SETUP_SQ_AFF!
            const uint32_t sqpoll_base = IORING_SETUP_SQPOLL | IORING_SETUP_SQ_AFF;
            rc = try_init(sqpoll_base | IORING_SETUP_SINGLE_ISSUER, true);
            if (rc == -EINVAL) {
                rc = try_init(sqpoll_base, true);
            }
            if (rc == -EINVAL) {
                rc = try_init(sqpoll_base, false);
            }
        } else {
            // Preferred dual-bus coexistence flags (Linux 6.1+): zero cross-core task_work IPIs.
            const uint32_t ideal = IORING_SETUP_COOP_TASKRUN |
                                   IORING_SETUP_SINGLE_ISSUER |
                                   IORING_SETUP_DEFER_TASKRUN;
            const std::array<uint32_t, 4> attempts = {
                ideal,
                IORING_SETUP_COOP_TASKRUN | IORING_SETUP_SINGLE_ISSUER,
                IORING_SETUP_COOP_TASKRUN,
                0u
            };
            for (uint32_t fl : attempts) {
                rc = try_init(fl, true);
                if (rc == 0) break;
                if (rc != -EINVAL) break;
            }
            if (rc == -EINVAL) {
                rc = try_init(0u, false);
            }
        }

        if (rc != 0) {
            last_error = std::string("io_uring_queue_init_params failed: ") + std::strerror(-rc);
            return false;
        }

        // Register cold brick fd for IOSQE_FIXED_FILE (avoids fget/fput per SQE).
        int reg_fd = fd;
        registered_files = (io_uring_register_files(&ring, &reg_fd, 1u) == 0);

        // Register single contiguous bounce arena as iovec[0] for IORING_OP_READ_FIXED.
        constexpr size_t kMaxSingleIovBytes = 1ULL << 30; // 1 GiB Linux io_uring iovec cap
        if (arena_bytes <= kMaxSingleIovBytes) {
            struct iovec iov{};
            iov.iov_base = arena_base;
            iov.iov_len  = arena_bytes;
            registered_buffers = (io_uring_register_buffers(&ring, &iov, 1u) == 0);
        } else {
            registered_buffers = false;
        }

        if (!registered_buffers && cfg.require_registered_bufs) {
            if (registered_files) {
                (void)io_uring_unregister_files(&ring);
                registered_files = false;
            }
            io_uring_queue_exit(&ring);
            ring_initialized = false;
            last_error = "io_uring_register_buffers failed (check LimitMEMLOCK=infinity)";
            return false;
        }

        backend = PagerBackend::IoUring;
        return true;
    }
#endif

    void fallback_worker_loop() {
        while (true) {
            std::vector<FallbackSqe> batch;
            {
                std::unique_lock<std::mutex> lk(sq_mtx);
                sq_cv.wait(lk, [&]() { return worker_stop || !sq_queue.empty(); });
                if (worker_stop && sq_queue.empty()) return;
                batch.reserve(sq_queue.size());
                while (!sq_queue.empty()) {
                    batch.push_back(sq_queue.front());
                    sq_queue.pop_front();
                }
            }

            for (const auto& sqe : batch) {
                const int32_t res = pread_exact(fd, sqe.buf, sqe.len, sqe.offset);
                {
                    std::lock_guard<std::mutex> lk(cq_mtx);
                    cq_queue.push_back(FallbackCqe{sqe.tag, res});
                }
                cq_cv.notify_one();
            }
        }
    }

    void init_pread_fallback_backend() {
        worker_stop = false;
        sq_queue.clear();
        cq_queue.clear();
        worker_thread = std::thread([this]() { fallback_worker_loop(); });
        backend = PagerBackend::PreadFallback;
    }

    void handle_cqe(uint64_t tag, int32_t res) noexcept {
        if (outstanding_io > 0u) {
            --outstanding_io;
        }
        const uint32_t bank     = KettleUringExpertPager::unpack_bank(tag);
        const uint32_t slot_idx = KettleUringExpertPager::unpack_slot(tag);
        const uint32_t gen      = KettleUringExpertPager::unpack_gen(tag);

        if (bank >= KettleUringExpertPager::kBanks ||
            slot_idx >= KettleUringExpertPager::kSlotsPerBank) {
            ++stats.stale_cqes_discarded;
            return;
        }

        ColdSlotState& st = banks[bank].slots[slot_idx];
        if (st.dma_pending && st.dma_pending_gen == gen) {
            st.dma_pending     = false;
            st.dma_pending_gen = 0u;
        }

        if (gen != st.generation) {
            ++stats.stale_cqes_discarded;
            return;
        }

        st.in_flight = false;
        st.last_res  = res;
        if (res < 0 || static_cast<uint32_t>(res) != st.expected_bytes) {
            st.io_error = true;
            st.ready    = false;
            ++stats.io_errors;
        } else {
            st.io_error = false;
            st.ready    = true;
            ++stats.cqes_completed;
            stats.bytes_read += static_cast<uint64_t>(res);
        }
    }

    size_t drain_completions_nonblocking() {
        size_t count = 0;
#if KETTLE_USE_LIBURING
        if (backend == PagerBackend::IoUring) {
            struct io_uring_cqe* cqe = nullptr;
            while (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
                const uint64_t tag = cqe->user_data;
                const int32_t  res = cqe->res;
                io_uring_cqe_seen(&ring, cqe);
                handle_cqe(tag, res);
                ++count;
                cqe = nullptr;
            }
            return count;
        }
#endif
        if (backend == PagerBackend::PreadFallback) {
            std::deque<FallbackCqe> local;
            {
                std::lock_guard<std::mutex> lk(cq_mtx);
                local.swap(cq_queue);
            }
            for (const auto& cqe : local) {
                handle_cqe(cqe.tag, cqe.res);
                ++count;
            }
        }
        return count;
    }

    bool wait_one_completion() {
#if KETTLE_USE_LIBURING
        if (backend == PagerBackend::IoUring) {
            struct io_uring_cqe* cqe = nullptr;
            int rc = 0;
            do {
                rc = io_uring_wait_cqe(&ring, &cqe);
            } while (rc == -EINTR);
            if (rc < 0 || cqe == nullptr) {
                last_error = std::string("io_uring_wait_cqe failed: ") + std::strerror(-rc);
                return false;
            }
            const uint64_t tag = cqe->user_data;
            const int32_t  res = cqe->res;
            io_uring_cqe_seen(&ring, cqe);
            handle_cqe(tag, res);
            // Harvest any sibling CQEs flushed by the same GETEVENTS / DEFER_TASKRUN call.
            (void)drain_completions_nonblocking();
            return true;
        }
#endif
        if (backend == PagerBackend::PreadFallback) {
            std::deque<FallbackCqe> local;
            {
                std::unique_lock<std::mutex> lk(cq_mtx);
                cq_cv.wait(lk, [&]() { return !cq_queue.empty() || worker_stop; });
                if (cq_queue.empty()) return false;
                local.swap(cq_queue);
            }
            for (const auto& cqe : local) {
                handle_cqe(cqe.tag, cqe.res);
            }
            return true;
        }
        return false;
    }

    void retire_bank_internal(uint32_t bank) noexcept {
        if (bank >= KettleUringExpertPager::kBanks) return;
        for (auto& st : banks[bank].slots) {
            if (st.in_flight) {
                st.dma_pending     = true;
                st.dma_pending_gen = st.generation;
                st.in_flight       = false;
            }
            st.generation     = alloc_generation();
            st.expert_id      = -1;
            st.expected_bytes = 0;
            st.ready          = false;
            st.speculative    = false;
            st.io_error       = false;
            st.last_res       = 0;
        }
        banks[bank].initialized = false;
    }

    int allocate_slot_for_bank(uint32_t bank) {
        auto& slots = banks[bank].slots;
        while (true) {
            // 1. Prefer completely idle slot with no DMA in flight.
            for (size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].expert_id < 0 && !slots[s].dma_pending) {
                    return static_cast<int>(s);
                }
            }
            // 2. Evict a completed unused speculative slot if bank is tight.
            for (size_t s = 0; s < slots.size(); ++s) {
                if (slots[s].speculative && slots[s].ready && !slots[s].dma_pending) {
                    slots[s].expert_id      = -1;
                    slots[s].ready          = false;
                    slots[s].speculative    = false;
                    slots[s].expected_bytes = 0;
                    slots[s].generation     = alloc_generation();
                    ++stats.speculative_discarded;
                    return static_cast<int>(s);
                }
            }
            // 3. If retired slots are still waiting on old DMAs, wait for one CQE to free a buffer.
            bool has_retired_dma = false;
            for (const auto& st : slots) {
                if (st.expert_id < 0 && st.dma_pending) {
                    has_retired_dma = true;
                    break;
                }
            }
            if (has_retired_dma && outstanding_io > 0u) {
                if (!wait_one_completion()) return -1;
                continue;
            }
            // All kSlotsPerBank slots hold active experts for the current layer.
            return -1;
        }
    }
};

KettleUringExpertPager::KettleUringExpertPager()
    : impl_(std::make_unique<Impl>()) {}

KettleUringExpertPager::~KettleUringExpertPager() {
    close();
}

bool KettleUringExpertPager::open_with_manifest(const std::string& cold_file_path,
                                                const std::string& manifest_idx_path,
                                                const PagerConfig& cfg) {
    ColdManifestHeader hdr{};
    std::vector<ColdBrickMeta> table;
    std::string err;
    if (!load_cold_manifest(manifest_idx_path, hdr, table, &err)) {
        impl_->last_error = err;
        return false;
    }
    return open(cold_file_path, table, cfg);
}

bool KettleUringExpertPager::open(const std::string& cold_file_path,
                                  const std::vector<ColdBrickMeta>& bricks,
                                  const PagerConfig& cfg) {
    close();
    impl_->cfg = cfg;
    impl_->last_error.clear();

    // 1. Strict SQPOLL safety guard (enforced identically on all platforms before resource setup).
    if (cfg.enable_sqpoll) {
        if (cfg.sq_thread_cpu < 0) {
            impl_->last_error = "SQPOLL strictly requires sq_thread_cpu >= 0 (IORING_SETUP_SQ_AFF)";
            return false;
        }
        for (int gpu_cpu : cfg.reserved_gpu_cpus) {
            if (gpu_cpu == cfg.sq_thread_cpu) {
                impl_->last_error = "SQPOLL sq_thread_cpu (" + std::to_string(cfg.sq_thread_cpu) +
                                    ") collides with reserved_gpu_cpus";
                return false;
            }
        }
        const unsigned hw = std::thread::hardware_concurrency();
        if (hw > 0u && static_cast<unsigned>(cfg.sq_thread_cpu) >= hw) {
            impl_->last_error = "SQPOLL sq_thread_cpu exceeds available hardware CPUs";
            return false;
        }
    }

    if (bricks.empty()) {
        impl_->last_error = "Cold brick catalog is empty";
        return false;
    }

    // 2. Validate cold brick catalog & build O(1) lookup index.
    uint32_t max_layer = 0;
    int32_t  max_eid   = 0;
    size_t   max_brick = 0;
    for (const auto& b : bricks) {
        if ((b.flags & kColdBrickFlagValid) == 0u) continue;
        if (b.expert_id < 0) {
            impl_->last_error = "ColdBrickMeta has negative expert_id";
            return false;
        }
        if ((b.file_offset_4k % kColdAlign4K) != 0u ||
            b.aligned_bytes_4k == 0u ||
            (b.aligned_bytes_4k % kColdAlign4K) != 0u) {
            impl_->last_error = "ColdBrickMeta offset/length violates 4 KiB O_DIRECT alignment";
            return false;
        }
        if (static_cast<uint64_t>(b.gate_off) + b.gate_bytes > b.aligned_bytes_4k ||
            static_cast<uint64_t>(b.up_off) + b.up_bytes > b.aligned_bytes_4k ||
            static_cast<uint64_t>(b.down_off) + b.down_bytes > b.aligned_bytes_4k) {
            impl_->last_error = "ColdBrickMeta [gate|up|down] slice exceeds aligned_bytes_4k";
            return false;
        }
        max_layer = std::max(max_layer, b.layer);
        max_eid   = std::max(max_eid, b.expert_id);
        max_brick = std::max<size_t>(max_brick, b.aligned_bytes_4k);
    }
    if (max_brick == 0u) {
        impl_->last_error = "Cold brick catalog contains no valid bricks";
        return false;
    }

    // 3. Open cold brick backing file (O_DIRECT on Linux with graceful fallback; plain O_RDONLY on macOS).
    int fd = -1;
    bool direct_active = false;
#if defined(__linux__)
    if (cfg.use_o_direct) {
        int o_flags = O_RDONLY | O_DIRECT;
#if defined(O_NOATIME)
        fd = ::open(cold_file_path.c_str(), o_flags | O_NOATIME);
        if (fd < 0 && (errno == EPERM || errno == EACCES)) {
            fd = ::open(cold_file_path.c_str(), o_flags);
        }
#else
        fd = ::open(cold_file_path.c_str(), o_flags);
#endif
        if (fd >= 0) {
            direct_active = true;
        } else if (cfg.allow_o_direct_fallback && (errno == EINVAL || errno == EOPNOTSUPP)) {
            fd = ::open(cold_file_path.c_str(), O_RDONLY);
            direct_active = false;
        }
    } else {
        fd = ::open(cold_file_path.c_str(), O_RDONLY);
    }
#else
    fd = ::open(cold_file_path.c_str(), O_RDONLY);
#endif

    if (fd < 0) {
        impl_->last_error = "Failed to open cold brick file '" + cold_file_path +
                            "': " + std::strerror(errno);
        return false;
    }

    struct stat st{};
    if (::fstat(fd, &st) != 0 || !S_ISREG(st.st_mode)) {
        impl_->last_error = "Cold brick path is not a regular file: " + cold_file_path;
        ::close(fd);
        return false;
    }
    const uint64_t fsize = static_cast<uint64_t>(st.st_size);
    for (const auto& b : bricks) {
        if ((b.flags & kColdBrickFlagValid) == 0u) continue;
        if (b.file_offset_4k > fsize || b.aligned_bytes_4k > fsize - b.file_offset_4k) {
            impl_->last_error = "ColdBrickMeta extent exceeds cold file size";
            ::close(fd);
            return false;
        }
    }

    impl_->fd               = fd;
    impl_->file_size        = fsize;
    impl_->direct_io_active = direct_active;
    impl_->bricks           = bricks;
    impl_->max_brick_bytes  = max_brick;
    impl_->slot_stride      = compute_slot_stride(max_brick);

    const uint64_t num_layers = static_cast<uint64_t>(max_layer) + 1u;
    const uint64_t stride_e   = static_cast<uint64_t>(max_eid) + 1u;
    constexpr uint64_t kMaxDenseEntries = 1048576ULL;
    if (num_layers <= kMaxDenseEntries && stride_e <= kMaxDenseEntries &&
        num_layers * stride_e <= kMaxDenseEntries) {
        impl_->use_dense_index = true;
        impl_->num_layers      = static_cast<uint32_t>(num_layers);
        impl_->expert_stride   = static_cast<uint32_t>(stride_e);
        impl_->dense_index.assign(static_cast<size_t>(num_layers * stride_e), -1);
        for (size_t i = 0; i < impl_->bricks.size(); ++i) {
            const auto& b = impl_->bricks[i];
            if ((b.flags & kColdBrickFlagValid) == 0u) continue;
            impl_->dense_index[static_cast<size_t>(b.layer) * impl_->expert_stride +
                               static_cast<size_t>(b.expert_id)] = static_cast<int32_t>(i);
        }
    } else {
        impl_->use_dense_index = false;
        impl_->sparse_index.clear();
        impl_->sparse_index.reserve(impl_->bricks.size());
        for (size_t i = 0; i < impl_->bricks.size(); ++i) {
            const auto& b = impl_->bricks[i];
            if ((b.flags & kColdBrickFlagValid) == 0u) continue;
            impl_->sparse_index[make_expert_key(b.layer, b.expert_id)] = static_cast<uint32_t>(i);
        }
    }

    // 4. Allocate single hugepage-backed, bank-colored bounce arena.
    const size_t min_arena_bytes = kTotalSlots * impl_->slot_stride;
    if (!impl_->allocate_bounce_arena(min_arena_bytes)) {
        close();
        return false;
    }

    for (size_t b = 0; b < kBanks; ++b) {
        impl_->banks[b].active_layer = 0;
        impl_->banks[b].initialized  = false;
        for (size_t s = 0; s < kSlotsPerBank; ++s) {
            ColdSlotState& slot = impl_->banks[b].slots[s];
            slot = ColdSlotState{};
            slot.arena_offset = (b * kSlotsPerBank + s) * impl_->slot_stride;
            slot.buf_ptr      = impl_->arena_base + slot.arena_offset;
            slot.generation   = impl_->alloc_generation();
        }
    }

    // 5. Initialize Linux io_uring backend or portable async pread fallback.
#if KETTLE_USE_LIBURING
    if (!impl_->init_uring_backend()) {
        if (!cfg.allow_pread_fallback || cfg.enable_sqpoll) {
            close();
            return false;
        }
        impl_->last_error.clear();
        impl_->init_pread_fallback_backend();
    }
#else
    if (cfg.enable_sqpoll) {
        impl_->last_error = "SQPOLL requires Linux liburing support";
        close();
        return false;
    }
    impl_->init_pread_fallback_backend();
#endif

    impl_->opened = true;
    return true;
}

void KettleUringExpertPager::close() noexcept {
    if (!impl_) return;

    if (impl_->backend != PagerBackend::None) {
        drain_all_inflight();
    }

    if (impl_->backend == PagerBackend::PreadFallback) {
        {
            std::lock_guard<std::mutex> lk(impl_->sq_mtx);
            impl_->worker_stop = true;
        }
        impl_->sq_cv.notify_all();
        if (impl_->worker_thread.joinable()) {
            impl_->worker_thread.join();
        }
        impl_->sq_queue.clear();
        impl_->cq_queue.clear();
    }

#if KETTLE_USE_LIBURING
    if (impl_->ring_initialized) {
        if (impl_->registered_buffers) {
            (void)io_uring_unregister_buffers(&impl_->ring);
            impl_->registered_buffers = false;
        }
        if (impl_->registered_files) {
            (void)io_uring_unregister_files(&impl_->ring);
            impl_->registered_files = false;
        }
        io_uring_queue_exit(&impl_->ring);
        impl_->ring_initialized = false;
    }
#endif

    impl_->release_bounce_arena();

    if (impl_->fd >= 0) {
        ::close(impl_->fd);
        impl_->fd = -1;
    }

    impl_->backend           = PagerBackend::None;
    impl_->opened            = false;
    impl_->file_size         = 0;
    impl_->direct_io_active  = false;
    impl_->sqpoll_active     = false;
    impl_->active_ring_flags = 0;
    impl_->max_brick_bytes   = 0;
    impl_->slot_stride       = 0;
    impl_->outstanding_io    = 0;
    impl_->bricks.clear();
    impl_->dense_index.clear();
    impl_->sparse_index.clear();
    impl_->use_dense_index = false;
    for (auto& b : impl_->banks) {
        b.initialized  = false;
        b.active_layer = 0;
        for (auto& st : b.slots) {
            st = ColdSlotState{};
        }
    }
}

int KettleUringExpertPager::submit_layer_cold_experts(uint32_t layer,
                                                      const int32_t* cold_eids,
                                                      int n_cold,
                                                      bool speculative) {
    if (!impl_->opened || n_cold < 0) return -EINVAL;
    if (n_cold == 0) return 0;
    if (cold_eids == nullptr) return -EINVAL;

    const uint32_t bank = layer & 1u;

    // Retire the bank BEFORE reaping completions if we are rolling over to a new layer,
    // so any unconsumed CQEs from the previous layer on this bank are cleanly discarded as stale.
    if (impl_->banks[bank].initialized && impl_->banks[bank].active_layer != layer) {
        impl_->retire_bank_internal(bank);
    }
    impl_->banks[bank].initialized  = true;
    impl_->banks[bank].active_layer = layer;

    (void)impl_->drain_completions_nonblocking();

    std::array<uint32_t, kSlotsPerBank> staged_slots{};
    std::array<FallbackSqe, kSlotsPerBank> fallback_batch{};
    int staged = 0;

    for (int i = 0; i < n_cold; ++i) {
        const int32_t eid = cold_eids[i];
        const ColdBrickMeta* meta = impl_->find_brick(layer, eid);
        if (!meta) {
            ++impl_->stats.missing_brick_skips;
            continue;
        }

        // Deduplicate against already in-flight or ready slots in Bank[layer & 1].
        bool duplicate = false;
        for (auto& st : impl_->banks[bank].slots) {
            if (st.layer == layer && st.expert_id == eid &&
                (st.in_flight || st.ready) && !st.io_error) {
                if (!speculative && st.speculative) {
                    st.speculative = false;
                    ++impl_->stats.speculative_hits;
                }
                ++impl_->stats.dedup_hits;
                duplicate = true;
                break;
            }
        }
        if (duplicate) continue;

        const int slot_i = impl_->allocate_slot_for_bank(bank);
        if (slot_i < 0) {
            // Bank reached kSlotsPerBank active capacity for this layer.
            break;
        }
        const uint32_t slot_idx = static_cast<uint32_t>(slot_i);
        ColdSlotState& st = impl_->banks[bank].slots[slot_idx];
        const uint32_t gen = impl_->alloc_generation();

        st.layer           = layer;
        st.expert_id       = eid;
        st.generation      = gen;
        st.expected_bytes  = meta->aligned_bytes_4k;
        st.ready           = false;
        st.in_flight       = true;
        st.speculative     = speculative;
        st.io_error        = false;
        st.dma_pending     = true;
        st.dma_pending_gen = gen;
        st.last_res        = 0;

        const uint64_t tag = pack_tag(bank, slot_idx, gen);

#if KETTLE_USE_LIBURING
        if (impl_->backend == PagerBackend::IoUring) {
            struct io_uring_sqe* sqe = io_uring_get_sqe(&impl_->ring);
            if (!sqe) {
                const int flush_rc = io_uring_submit(&impl_->ring);
                if (flush_rc < 0) {
                    st.in_flight       = false;
                    st.dma_pending     = false;
                    st.dma_pending_gen = 0u;
                    st.io_error        = true;
                    st.last_res        = flush_rc;
                    impl_->last_error  = std::string("io_uring_submit failed: ") + std::strerror(-flush_rc);
                    return flush_rc;
                }
                ++impl_->stats.submit_syscalls;
                sqe = io_uring_get_sqe(&impl_->ring);
                if (!sqe) {
                    st.in_flight       = false;
                    st.dma_pending     = false;
                    st.dma_pending_gen = 0u;
                    st.io_error        = true;
                    return -EBUSY;
                }
            }

            const int file_arg = impl_->registered_files ? 0 : impl_->fd;
            if (impl_->registered_buffers) {
                io_uring_prep_read_fixed(sqe,
                                         file_arg,
                                         st.buf_ptr,
                                         static_cast<unsigned>(meta->aligned_bytes_4k),
                                         meta->file_offset_4k,
                                         /*buf_index=*/0);
            } else {
                io_uring_prep_read(sqe,
                                   file_arg,
                                   st.buf_ptr,
                                   static_cast<unsigned>(meta->aligned_bytes_4k),
                                   meta->file_offset_4k);
            }
            if (impl_->registered_files) {
                sqe->flags |= IOSQE_FIXED_FILE;
            }
            sqe->user_data = tag;
            staged_slots[static_cast<size_t>(staged)] = slot_idx;
            ++staged;
            continue;
        }
#endif

        fallback_batch[static_cast<size_t>(staged)] =
            FallbackSqe{tag, st.buf_ptr, meta->file_offset_4k, meta->aligned_bytes_4k};
        staged_slots[static_cast<size_t>(staged)] = slot_idx;
        ++staged;
    }

    if (staged == 0) return 0;

    // Single batched submission call for all newly queued cold experts in this layer.
#if KETTLE_USE_LIBURING
    if (impl_->backend == PagerBackend::IoUring) {
        int total_sub = 0;
        while (total_sub < staged) {
            const int rc = io_uring_submit(&impl_->ring);
            if (rc < 0) {
                if (rc == -EINTR) continue;
                for (int j = total_sub; j < staged; ++j) {
                    ColdSlotState& st = impl_->banks[bank].slots[staged_slots[static_cast<size_t>(j)]];
                    st.in_flight       = false;
                    st.dma_pending     = false;
                    st.dma_pending_gen = 0u;
                    st.io_error        = true;
                    st.last_res        = rc;
                }
                impl_->outstanding_io += static_cast<size_t>(total_sub);
                impl_->last_error = std::string("io_uring_submit failed: ") + std::strerror(-rc);
                return rc;
            }
            total_sub += rc;
            ++impl_->stats.submit_syscalls;
            if (rc == 0) break;
        }
        impl_->outstanding_io += static_cast<size_t>(total_sub);
        impl_->stats.sqes_submitted += static_cast<uint64_t>(total_sub);
        if (speculative) {
            impl_->stats.speculative_submitted += static_cast<uint64_t>(total_sub);
        }
        return total_sub;
    }
#endif

    {
        std::lock_guard<std::mutex> lk(impl_->sq_mtx);
        for (int j = 0; j < staged; ++j) {
            impl_->sq_queue.push_back(fallback_batch[static_cast<size_t>(j)]);
        }
    }
    impl_->sq_cv.notify_one();
    ++impl_->stats.submit_syscalls;
    impl_->outstanding_io += static_cast<size_t>(staged);
    impl_->stats.sqes_submitted += static_cast<uint64_t>(staged);
    if (speculative) {
        impl_->stats.speculative_submitted += static_cast<uint64_t>(staged);
    }
    return staged;
}

const uint8_t* KettleUringExpertPager::wait_exact_slot(uint32_t layer, int32_t expert_id) {
    if (!impl_->opened || expert_id < 0) return nullptr;
    const uint32_t bank = layer & 1u;
    if (!impl_->banks[bank].initialized || impl_->banks[bank].active_layer != layer) {
        return nullptr;
    }

    ColdSlotState* target = nullptr;
    for (auto& st : impl_->banks[bank].slots) {
        if (st.layer == layer && st.expert_id == expert_id) {
            target = &st;
            break;
        }
    }
    if (!target) return nullptr;

    if (target->ready && !target->io_error) {
        return target->buf_ptr;
    }
    if (target->io_error) {
        return nullptr;
    }

    (void)impl_->drain_completions_nonblocking();
    while (target->in_flight && !target->ready && !target->io_error) {
        if (!impl_->wait_one_completion()) {
            return nullptr;
        }
    }
    return (target->ready && !target->io_error) ? target->buf_ptr : nullptr;
}

bool KettleUringExpertPager::wait_layer_all(uint32_t layer) {
    if (!impl_->opened) return false;
    const uint32_t bank = layer & 1u;
    if (!impl_->banks[bank].initialized || impl_->banks[bank].active_layer != layer) {
        return true;
    }

    (void)impl_->drain_completions_nonblocking();
    while (true) {
        bool any_inflight = false;
        bool any_error    = false;
        for (const auto& st : impl_->banks[bank].slots) {
            if (st.layer == layer && st.expert_id >= 0 && !st.speculative) {
                if (st.io_error) any_error = true;
                if (st.in_flight) any_inflight = true;
            }
        }
        if (!any_inflight) return !any_error;
        if (!impl_->wait_one_completion()) return false;
    }
}

size_t KettleUringExpertPager::discard_speculative(uint32_t layer) {
    if (!impl_->opened) return 0u;
    const uint32_t bank = layer & 1u;
    if (!impl_->banks[bank].initialized || impl_->banks[bank].active_layer != layer) {
        return 0u;
    }

    size_t discarded = 0u;
    for (auto& st : impl_->banks[bank].slots) {
        if (st.layer == layer && st.expert_id >= 0 && st.speculative) {
            if (st.in_flight) {
                // Keep dma_pending locked to old generation until its CQE drains.
                st.dma_pending     = true;
                st.dma_pending_gen = st.generation;
                st.in_flight       = false;
            }
            st.generation     = impl_->alloc_generation();
            st.expert_id      = -1;
            st.expected_bytes = 0;
            st.ready          = false;
            st.speculative    = false;
            st.io_error       = false;
            st.last_res       = 0;
            ++discarded;
            ++impl_->stats.speculative_discarded;
        }
    }
    return discarded;
}

void KettleUringExpertPager::retire_bank(uint32_t bank) {
    if (!impl_->opened || bank >= kBanks) return;
    impl_->retire_bank_internal(bank);
}

size_t KettleUringExpertPager::poll_completions() {
    if (!impl_->opened) return 0u;
    return impl_->drain_completions_nonblocking();
}

void KettleUringExpertPager::drain_all_inflight() {
    if (impl_->backend == PagerBackend::None) return;
    (void)impl_->drain_completions_nonblocking();
    while (impl_->outstanding_io > 0u) {
        if (!impl_->wait_one_completion()) break;
    }
}

bool KettleUringExpertPager::is_cold_expert(uint32_t layer, int32_t expert_id) const noexcept {
    return impl_->find_brick(layer, expert_id) != nullptr;
}

const ColdBrickMeta* KettleUringExpertPager::brick_meta(uint32_t layer, int32_t expert_id) const noexcept {
    return impl_->find_brick(layer, expert_id);
}

bool KettleUringExpertPager::is_open() const noexcept { return impl_->opened; }
PagerBackend KettleUringExpertPager::backend() const noexcept { return impl_->backend; }
const char* KettleUringExpertPager::backend_name() const noexcept { return pager_backend_name(impl_->backend); }
bool KettleUringExpertPager::direct_io_active() const noexcept { return impl_->direct_io_active; }
bool KettleUringExpertPager::registered_files_active() const noexcept { return impl_->registered_files; }
bool KettleUringExpertPager::registered_buffers_active() const noexcept { return impl_->registered_buffers; }
bool KettleUringExpertPager::hugetlb_active() const noexcept { return impl_->hugetlb_active; }
bool KettleUringExpertPager::thp_active() const noexcept { return impl_->thp_active; }
bool KettleUringExpertPager::mlock_active() const noexcept { return impl_->mlock_active; }
bool KettleUringExpertPager::sqpoll_active() const noexcept { return impl_->sqpoll_active; }
uint32_t KettleUringExpertPager::active_ring_flags() const noexcept { return impl_->active_ring_flags; }

size_t KettleUringExpertPager::slot_stride() const noexcept { return impl_->slot_stride; }
size_t KettleUringExpertPager::max_brick_bytes() const noexcept { return impl_->max_brick_bytes; }
size_t KettleUringExpertPager::bounce_arena_bytes() const noexcept { return impl_->arena_bytes; }
const uint8_t* KettleUringExpertPager::bounce_arena_base() const noexcept { return impl_->arena_base; }

uint32_t KettleUringExpertPager::bank_active_layer(uint32_t bank) const noexcept {
    return (bank < kBanks) ? impl_->banks[bank].active_layer : 0u;
}

const ColdSlotState& KettleUringExpertPager::slot_state(uint32_t bank, uint32_t slot) const noexcept {
    static const ColdSlotState kEmptySlot{};
    if (bank >= kBanks || slot >= kSlotsPerBank) return kEmptySlot;
    return impl_->banks[bank].slots[slot];
}

const PagerStats& KettleUringExpertPager::stats() const noexcept { return impl_->stats; }
void KettleUringExpertPager::reset_stats() noexcept { impl_->stats = PagerStats{}; }
const std::string& KettleUringExpertPager::last_error() const noexcept { return impl_->last_error; }

} // namespace kettle
