#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

namespace kettle {

inline constexpr size_t   kColdAlign4K         = 4096u;
inline constexpr size_t   kColdTensorAlign     = 64u;
inline constexpr size_t   kColdHugePageBytes   = 2ULL * 1024ULL * 1024ULL;
inline constexpr uint64_t kColdManifestMagic   = 0x31444C4F43544B55ULL; // "UKTCOLD1" (little-endian)
inline constexpr uint32_t kColdManifestVersion = 1u;
inline constexpr uint32_t kColdBrickFlagValid  = 1u << 0;

enum class ColdQuantFormat : uint32_t {
    Raw            = 0,
    R4K4_KQ3S      = 1,
    R4K4_KQ2_128S  = 2,
    R8K4_KQ3S      = 3,
    R8K4_KQ2_128S  = 4,
    KQ2_128_SYM    = 5,
    KQ3_64_GFNI    = 6,
    TC64_WHT64     = 7,
    KLAT_E8_GOSSET = 8
};

enum class PagerBackend : uint8_t {
    None          = 0,
    IoUring       = 1,
    PreadFallback = 2
};

const char* pager_backend_name(PagerBackend backend) noexcept;

// Castagnoli CRC32C (reflected polynomial 0x82F63B78; crc32c("123456789", 9) == 0xE3069283).
uint32_t crc32c(const void* data, size_t bytes, uint32_t init = 0u) noexcept;

// 64-byte binary manifest header (.kettle.cold.idx).
struct alignas(64) ColdManifestHeader {
    uint64_t magic                 = kColdManifestMagic;
    uint32_t version               = kColdManifestVersion;
    uint32_t num_layers            = 0;
    uint32_t num_experts_per_layer = 0;
    uint32_t num_cold_bricks       = 0;
    uint32_t max_brick_bytes_4k    = 0;
    uint32_t align_bytes           = static_cast<uint32_t>(kColdAlign4K);
    uint64_t cold_file_bytes       = 0;
    uint32_t table_crc32c          = 0;
    uint32_t header_flags          = 0;
    uint8_t  reserved[16]{};
};
static_assert(sizeof(ColdManifestHeader) == 64, "ColdManifestHeader must be 64 bytes");
static_assert(alignof(ColdManifestHeader) == 64, "ColdManifestHeader must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<ColdManifestHeader>, "ColdManifestHeader must be trivially copyable");

// 64-byte cache-line-aligned per-brick metadata (identical binary layout in .kettle.cold.idx).
struct alignas(64) ColdBrickMeta {
    uint64_t file_offset_4k   = 0;  // % 4096 == 0
    uint32_t aligned_bytes_4k = 0;  // % 4096 == 0 (single READ_FIXED transfer length)
    uint32_t gate_off         = 0;  // byte offset of repacked W_gate inside brick (64B-aligned)
    uint32_t up_off           = 0;  // byte offset of repacked W_up inside brick (64B-aligned)
    uint32_t down_off         = 0;  // byte offset of repacked W_down inside brick (64B-aligned)
    uint32_t gate_bytes       = 0;  // byte length of W_gate
    uint32_t up_bytes         = 0;  // byte length of W_up
    uint32_t down_bytes       = 0;  // byte length of W_down
    uint32_t payload_bytes    = 0;  // down_off + down_bytes <= aligned_bytes_4k
    uint32_t crc32c           = 0;  // Castagnoli CRC32C over [0, aligned_bytes_4k)
    uint32_t layer            = 0;
    int32_t  expert_id        = -1;
    uint32_t quant_format     = 0;  // ColdQuantFormat tag
    uint32_t flags            = 0;  // kColdBrickFlagValid
    uint32_t reserved         = 0;
};
static_assert(sizeof(ColdBrickMeta) == 64, "ColdBrickMeta must be 64 bytes");
static_assert(alignof(ColdBrickMeta) == 64, "ColdBrickMeta must be 64-byte aligned");
static_assert(std::is_trivially_copyable_v<ColdBrickMeta>, "ColdBrickMeta must be trivially copyable");

bool load_cold_manifest(const std::string& idx_path,
                        ColdManifestHeader& header,
                        std::vector<ColdBrickMeta>& bricks,
                        std::string* err = nullptr);

bool write_cold_manifest(const std::string& idx_path,
                         const ColdManifestHeader& header,
                         const std::vector<ColdBrickMeta>& bricks,
                         std::string* err = nullptr);

// Per-slot double-buffered DMA and logical ownership state.
struct ColdSlotState {
    uint32_t layer           = 0;
    int32_t  expert_id       = -1;
    uint32_t generation      = 0;
    uint32_t expected_bytes  = 0;
    bool     ready           = false;
    bool     in_flight       = false;
    bool     speculative     = false;
    bool     io_error        = false;
    bool     dma_pending     = false;  // physical buffer locked until dma_pending_gen CQE arrives
    uint32_t dma_pending_gen = 0;
    int32_t  last_res        = 0;
    uint8_t* buf_ptr         = nullptr; // % 4096 == 0 inside registered 2 MiB hugepage arena
    size_t   arena_offset    = 0;
};

struct PagerConfig {
    uint32_t sq_entries              = 32;
    uint32_t cq_entries              = 64;
    bool     use_o_direct            = true;
    bool     allow_o_direct_fallback = true;  // fallback to buffered if filesystem (e.g. tmpfs) rejects O_DIRECT
    bool     allow_pread_fallback    = true;  // fallback to async pread worker if io_uring is absent/blocked
    bool     use_hugepages           = true;  // try MAP_HUGETLB (2 MiB), else 2 MiB-aligned MADV_HUGEPAGE + mlock
    bool     lock_bounce_arena       = true;  // attempt mlock() to prevent swap/pageout
    bool     require_registered_bufs = false; // if true, fail open() if io_uring_register_buffers fails

    // Optional SQPOLL mode: STRICTLY requires sq_thread_cpu >= 0 (IORING_SETUP_SQ_AFF)
    // and sq_thread_cpu MUST NOT appear in reserved_gpu_cpus.
    bool             enable_sqpoll     = false;
    int              sq_thread_cpu     = -1;
    uint32_t         sq_thread_idle_ms = 2;
    std::vector<int> reserved_gpu_cpus;
};

struct PagerStats {
    uint64_t sqes_submitted        = 0;
    uint64_t submit_syscalls       = 0;
    uint64_t cqes_completed        = 0;
    uint64_t bytes_read            = 0;
    uint64_t dedup_hits            = 0;
    uint64_t speculative_submitted = 0;
    uint64_t speculative_hits      = 0;
    uint64_t speculative_discarded = 0;
    uint64_t stale_cqes_discarded  = 0;
    uint64_t io_errors             = 0;
    uint64_t missing_brick_skips   = 0;
};

class KettleUringExpertPager {
public:
    static constexpr size_t kBanks        = 2;
    static constexpr size_t kSlotsPerBank = 8; // covers K<=8..10 cold hits + speculative tail
    static constexpr size_t kTotalSlots   = kBanks * kSlotsPerBank;

    KettleUringExpertPager();
    ~KettleUringExpertPager();

    KettleUringExpertPager(const KettleUringExpertPager&) = delete;
    KettleUringExpertPager& operator=(const KettleUringExpertPager&) = delete;

    // Bank-colored slot offset inside single registered iovec[0] hugepage arena:
    // +0xB000 (11 * 4 KiB) maintains 4 KiB O_DIRECT alignment while breaking 64K/2M DDR4 bank aliasing.
    static constexpr size_t compute_slot_stride(size_t max_brick_bytes) noexcept {
        return ((max_brick_bytes + 0xFFFFu) & ~size_t{0xFFFFu}) + 0xB000u;
    }

    // Encode (bank, slot, generation) in sqe->user_data so late/speculative CQEs never alias.
    static constexpr uint64_t pack_tag(uint32_t bank, uint32_t slot, uint32_t gen) noexcept {
        return (static_cast<uint64_t>(gen) << 8) |
               ((static_cast<uint64_t>(bank) & 1ULL) << 4) |
               (static_cast<uint64_t>(slot) & 0xFULL);
    }

    static constexpr uint32_t unpack_bank(uint64_t tag) noexcept {
        return static_cast<uint32_t>((tag >> 4) & 1ULL);
    }

    static constexpr uint32_t unpack_slot(uint64_t tag) noexcept {
        return static_cast<uint32_t>(tag & 0xFULL);
    }

    static constexpr uint32_t unpack_gen(uint64_t tag) noexcept {
        return static_cast<uint32_t>(tag >> 8);
    }

    bool open(const std::string& cold_file_path,
              const std::vector<ColdBrickMeta>& bricks,
              const PagerConfig& cfg = {});

    bool open_with_manifest(const std::string& cold_file_path,
                            const std::string& manifest_idx_path,
                            const PagerConfig& cfg = {});

    void close() noexcept;

    // Stage A (pre-SSM speculative probe, speculative=true) & Stage B (exact router, speculative=false):
    // Deduplicates against already in-flight/ready slots in Bank[layer & 1]; batches 1 submit call.
    // Returns number of newly submitted reads (>= 0), or negative errno on fatal submission error.
    int submit_layer_cold_experts(uint32_t layer,
                                  const int32_t* cold_eids,
                                  int n_cold,
                                  bool speculative = false);

    // Stage C (after shexp + hot RAM experts finish): reaps CQEs until (layer, expert_id) is ready.
    // Returns 4 KiB-aligned pointer into the bounce arena, or nullptr if not submitted / I/O failed.
    const uint8_t* wait_exact_slot(uint32_t layer, int32_t expert_id);

    // Waits until all non-speculative in-flight slots for `layer` in Bank[layer & 1] complete.
    bool wait_layer_all(uint32_t layer);

    // Invalidates unpromoted speculative slots in Bank[layer & 1]. Any still-in-flight DMA remains
    // protected by dma_pending and its late CQE is safely discarded upon arrival.
    size_t discard_speculative(uint32_t layer);

    // Explicitly retires Bank[bank] (bumping slot generations; late CQEs are discarded).
    void retire_bank(uint32_t bank);

    // Non-blocking CQE harvest; returns count of CQEs processed.
    size_t poll_completions();

    // Blocks until every outstanding kernel/worker I/O across both banks has completed.
    void drain_all_inflight();

    // Cold brick catalog queries.
    bool is_cold_expert(uint32_t layer, int32_t expert_id) const noexcept;
    const ColdBrickMeta* brick_meta(uint32_t layer, int32_t expert_id) const noexcept;

    // State & capability inspection.
    bool is_open() const noexcept;
    PagerBackend backend() const noexcept;
    const char* backend_name() const noexcept;
    bool direct_io_active() const noexcept;
    bool registered_files_active() const noexcept;
    bool registered_buffers_active() const noexcept;
    bool hugetlb_active() const noexcept;
    bool thp_active() const noexcept;
    bool mlock_active() const noexcept;
    bool sqpoll_active() const noexcept;
    uint32_t active_ring_flags() const noexcept;

    size_t slot_stride() const noexcept;
    size_t max_brick_bytes() const noexcept;
    size_t bounce_arena_bytes() const noexcept;
    const uint8_t* bounce_arena_base() const noexcept;
    uint32_t bank_active_layer(uint32_t bank) const noexcept;
    const ColdSlotState& slot_state(uint32_t bank, uint32_t slot) const noexcept;

    const PagerStats& stats() const noexcept;
    void reset_stats() noexcept;
    const std::string& last_error() const noexcept;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace kettle
