#include "kettle/uring_pager.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include <unistd.h>

namespace {

void check_fail(const char* expr, int line) {
    std::cerr << "TEST FAILED at line " << line << ": " << expr << "\n";
    std::exit(1);
}
#define KETTLE_CHECK(expr) do { if (!(expr)) check_fail(#expr, __LINE__); } while (0)

size_t align_up(size_t v, size_t a) noexcept {
    return (v + a - 1u) & ~(a - 1u);
}

struct TempColdDataset {
    std::filesystem::path cold_path;
    std::filesystem::path idx_path;
    uint32_t num_layers = 6;
    uint32_t num_experts = 64;
    int32_t  cold_start = 52; // 12 cold experts/layer (52..63)
    std::vector<kettle::ColdBrickMeta> bricks;
    std::vector<std::vector<uint8_t>> expected_blobs;

    ~TempColdDataset() {
        std::error_code ec;
        if (!cold_path.empty()) std::filesystem::remove(cold_path, ec);
        if (!idx_path.empty()) std::filesystem::remove(idx_path, ec);
    }

    size_t brick_index(uint32_t layer, int32_t eid) const {
        const size_t cold_per_layer = static_cast<size_t>(num_experts - static_cast<uint32_t>(cold_start));
        return static_cast<size_t>(layer) * cold_per_layer + static_cast<size_t>(eid - cold_start);
    }
};

TempColdDataset generate_temp_cold_dataset() {
    TempColdDataset ds;
    const auto tmp_dir = std::filesystem::temp_directory_path();
    const auto now_ns = std::chrono::steady_clock::now().time_since_epoch().count();
    const std::string stem = "kettle_uring_test_" + std::to_string(::getpid()) + "_" + std::to_string(now_ns);
    ds.cold_path = tmp_dir / (stem + ".kettle.cold");
    ds.idx_path  = tmp_dir / (stem + ".kettle.cold.idx");

    std::ofstream out(ds.cold_path, std::ios::binary | std::ios::trunc);
    KETTLE_CHECK(static_cast<bool>(out));

    uint64_t file_off = 0;
    uint32_t max_brick_4k = 0;

    for (uint32_t layer = 0; layer < ds.num_layers; ++layer) {
        for (int32_t eid = ds.cold_start; eid < static_cast<int32_t>(ds.num_experts); ++eid) {
            // Heterogeneous realistic non-power-of-two [gate|up|down] payload sizes (64 KiB .. ~188 KiB).
            const uint32_t variant = (layer * 7u + static_cast<uint32_t>(eid)) % 4u;
            const uint32_t gate_bytes = 24576u + variant * 11264u + 19u;
            const uint32_t up_bytes   = 24576u + variant * 11264u + 37u;
            const uint32_t down_bytes = 20480u + variant * 10240u + 53u;

            const uint32_t gate_off = 0u;
            const uint32_t up_off   = static_cast<uint32_t>(align_up(gate_off + gate_bytes, kettle::kColdTensorAlign));
            const uint32_t down_off = static_cast<uint32_t>(align_up(up_off + up_bytes, kettle::kColdTensorAlign));
            const uint32_t payload_bytes = down_off + down_bytes;
            const uint32_t aligned_4k = static_cast<uint32_t>(align_up(payload_bytes, kettle::kColdAlign4K));

            std::vector<uint8_t> blob(aligned_4k, 0u);
            std::mt19937 rng(0x9E3779B9u ^ (layer * 1009u + static_cast<uint32_t>(eid) * 9176u));
            auto fill_region = [&](uint32_t off, uint32_t len, uint8_t salt) {
                for (uint32_t i = 0; i < len; ++i) {
                    blob[off + i] = static_cast<uint8_t>((rng() ^ (i * 131u) ^ salt) & 0xFFu);
                }
            };
            fill_region(gate_off, gate_bytes, 0x11u);
            fill_region(up_off,   up_bytes,   0x22u);
            fill_region(down_off, down_bytes, 0x33u);

            const uint32_t crc = kettle::crc32c(blob.data(), blob.size());
            out.write(reinterpret_cast<const char*>(blob.data()), static_cast<std::streamsize>(blob.size()));
            KETTLE_CHECK(static_cast<bool>(out));

            kettle::ColdBrickMeta meta{};
            meta.file_offset_4k   = file_off;
            meta.aligned_bytes_4k = aligned_4k;
            meta.gate_off         = gate_off;
            meta.up_off           = up_off;
            meta.down_off         = down_off;
            meta.gate_bytes       = gate_bytes;
            meta.up_bytes         = up_bytes;
            meta.down_bytes       = down_bytes;
            meta.payload_bytes    = payload_bytes;
            meta.crc32c           = crc;
            meta.layer            = layer;
            meta.expert_id        = eid;
            meta.quant_format     = static_cast<uint32_t>(kettle::ColdQuantFormat::R4K4_KQ2_128S);
            meta.flags            = kettle::kColdBrickFlagValid;
            meta.reserved         = 0u;

            ds.bricks.push_back(meta);
            ds.expected_blobs.push_back(std::move(blob));

            file_off += aligned_4k;
            max_brick_4k = std::max(max_brick_4k, aligned_4k);
        }
    }
    out.close();

    kettle::ColdManifestHeader hdr{};
    hdr.num_layers            = ds.num_layers;
    hdr.num_experts_per_layer = ds.num_experts;
    hdr.max_brick_bytes_4k    = max_brick_4k;
    hdr.cold_file_bytes       = file_off;

    std::string err;
    KETTLE_CHECK(kettle::write_cold_manifest(ds.idx_path.string(), hdr, ds.bricks, &err));
    return ds;
}

void verify_brick_exact(const kettle::KettleUringExpertPager& pager,
                        const TempColdDataset& ds,
                        uint32_t layer,
                        int32_t eid,
                        const uint8_t* ptr) {
    KETTLE_CHECK(ptr != nullptr);
    KETTLE_CHECK((reinterpret_cast<uintptr_t>(ptr) % kettle::kColdAlign4K) == 0u);

    const kettle::ColdBrickMeta* meta = pager.brick_meta(layer, eid);
    KETTLE_CHECK(meta != nullptr);
    const uint32_t got_crc = kettle::crc32c(ptr, meta->aligned_bytes_4k);
    KETTLE_CHECK(got_crc == meta->crc32c);

    const auto& ref = ds.expected_blobs[ds.brick_index(layer, eid)];
    KETTLE_CHECK(ref.size() == meta->aligned_bytes_4k);
    KETTLE_CHECK(std::memcmp(ptr + meta->gate_off, ref.data() + meta->gate_off, meta->gate_bytes) == 0);
    KETTLE_CHECK(std::memcmp(ptr + meta->up_off,   ref.data() + meta->up_off,   meta->up_bytes) == 0);
    KETTLE_CHECK(std::memcmp(ptr + meta->down_off, ref.data() + meta->down_off, meta->down_bytes) == 0);
}

void test_crc32c_and_geometry() {
    // Standard Castagnoli test vector: "123456789" -> 0xE3069283.
    const char* vec = "123456789";
    KETTLE_CHECK(kettle::crc32c(vec, 9u) == 0xE3069283u);

    // Chained incremental CRC32C parity.
    const uint32_t p1 = kettle::crc32c(vec, 4u);
    const uint32_t p2 = kettle::crc32c(vec + 4, 5u, p1);
    KETTLE_CHECK(p2 == 0xE3069283u);

    // DDR4 bank-colored slot stride invariants across realistic MoE brick sizes.
    for (size_t sz : {size_t{4096}, size_t{65536}, size_t{812 * 1024}, size_t{2460 * 1024}, size_t{3340 * 1024}}) {
        const size_t stride = kettle::KettleUringExpertPager::compute_slot_stride(sz);
        KETTLE_CHECK(stride >= sz);
        KETTLE_CHECK((stride % kettle::kColdAlign4K) == 0u);
        KETTLE_CHECK((stride & 0xFFFFu) == 0xB000u);

        // Verify all 16 slots hit 16 distinct 4K color classes mod 64 KiB (zero aliasing!).
        std::array<bool, 16> seen_color{};
        for (size_t s = 0; s < kettle::KettleUringExpertPager::kTotalSlots; ++s) {
            const size_t off = s * stride;
            const size_t color = (off >> 12) & 0xFu;
            KETTLE_CHECK(!seen_color[color]);
            seen_color[color] = true;
        }
    }

    // Generation-tagged user_data pack/unpack round-trip.
    for (uint32_t bank : {0u, 1u}) {
        for (uint32_t slot : {0u, 3u, 7u}) {
            for (uint32_t gen : {1u, 42u, 0x12345678u, 0xFFFFFFFFu}) {
                const uint64_t tag = kettle::KettleUringExpertPager::pack_tag(bank, slot, gen);
                KETTLE_CHECK(kettle::KettleUringExpertPager::unpack_bank(tag) == bank);
                KETTLE_CHECK(kettle::KettleUringExpertPager::unpack_slot(tag) == slot);
                KETTLE_CHECK(kettle::KettleUringExpertPager::unpack_gen(tag) == gen);
            }
        }
    }
    std::cout << "[PASS] CRC32C Castagnoli, +0xB000 DDR4 bank coloring, and user_data tag packing\n";
}

void test_sqpoll_safety_guard(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;

    // 1. SQPOLL without sq_thread_cpu >= 0 (missing IORING_SETUP_SQ_AFF) MUST fail.
    {
        kettle::PagerConfig cfg{};
        cfg.enable_sqpoll = true;
        cfg.sq_thread_cpu = -1;
        KETTLE_CHECK(!pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string(), cfg));
        KETTLE_CHECK(pager.last_error().find("SQ_AFF") != std::string::npos);
    }

    // 2. SQPOLL pinned to a reserved GPU host CPU MUST fail.
    {
        kettle::PagerConfig cfg{};
        cfg.enable_sqpoll = true;
        cfg.sq_thread_cpu = 14;
        cfg.reserved_gpu_cpus = {14, 15};
        KETTLE_CHECK(!pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string(), cfg));
        KETTLE_CHECK(pager.last_error().find("reserved_gpu_cpus") != std::string::npos);
    }

    std::cout << "[PASS] SQPOLL strict SQ_AFF & non-GPU CPU guardrails\n";
}

void test_roundtrip_and_alignment(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;
    kettle::PagerConfig cfg{};
    KETTLE_CHECK(pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string(), cfg));
    KETTLE_CHECK(pager.is_open());

    // Verify 2 MiB hugepage arena alignment & exact bank-colored slot stride.
    const auto base_addr = reinterpret_cast<uintptr_t>(pager.bounce_arena_base());
    KETTLE_CHECK(base_addr != 0u);
    KETTLE_CHECK((base_addr % kettle::kColdAlign4K) == 0u);
    KETTLE_CHECK((pager.slot_stride() & 0xFFFFu) == 0xB000u);

    for (uint32_t b = 0; b < kettle::KettleUringExpertPager::kBanks; ++b) {
        for (uint32_t s = 0; s < kettle::KettleUringExpertPager::kSlotsPerBank; ++s) {
            const auto& st = pager.slot_state(b, s);
            const size_t expected_off = (static_cast<size_t>(b) * kettle::KettleUringExpertPager::kSlotsPerBank + s) *
                                        pager.slot_stride();
            KETTLE_CHECK(st.arena_offset == expected_off);
            KETTLE_CHECK(st.buf_ptr == pager.bounce_arena_base() + expected_off);
            KETTLE_CHECK((reinterpret_cast<uintptr_t>(st.buf_ptr) % kettle::kColdAlign4K) == 0u);
        }
    }

    // Verify single batched submit call for 4 cold experts + byte-exact CRC32C across all layers.
    for (uint32_t layer = 0; layer < ds.num_layers; ++layer) {
        const std::array<int32_t, 4> eids = {52, 55, 59, 63};
        const uint64_t sub_before = pager.stats().submit_syscalls;
        const int submitted = pager.submit_layer_cold_experts(layer, eids.data(), static_cast<int>(eids.size()));
        KETTLE_CHECK(submitted == 4);
        KETTLE_CHECK(pager.stats().submit_syscalls == sub_before + 1u); // 1 batched submit call!

        for (int32_t eid : eids) {
            const uint8_t* ptr = pager.wait_exact_slot(layer, eid);
            verify_brick_exact(pager, ds, layer, eid, ptr);
        }
    }
    KETTLE_CHECK(pager.stats().io_errors == 0u);

    std::cout << "[PASS] Cold brick manifest round-trip & 1-call batched submit ("
              << pager.backend_name()
              << ", O_DIRECT=" << (pager.direct_io_active() ? "on" : "off")
              << ", reg_files=" << (pager.registered_files_active() ? "on" : "off")
              << ", reg_bufs=" << (pager.registered_buffers_active() ? "on" : "off")
              << ", hugetlb=" << (pager.hugetlb_active() ? "on" : "off")
              << ", thp=" << (pager.thp_active() ? "on" : "off")
              << ", mlock=" << (pager.mlock_active() ? "on" : "off") << ")\n";
}

void test_deduplication(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;
    KETTLE_CHECK(pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string()));

    // Stage A: speculative probe submits {52, 53, 54} into Layer 0 (Bank 0).
    const std::array<int32_t, 3> spec_eids = {52, 53, 54};
    KETTLE_CHECK(pager.submit_layer_cold_experts(0u, spec_eids.data(), 3, /*speculative=*/true) == 3);

    // Stage B: exact router selects {53, 54, 55, 55} (2 overlap existing slots + 1 intra-call dup + 1 miss).
    const std::array<int32_t, 4> exact_eids = {53, 54, 55, 55};
    const uint64_t dedup_before = pager.stats().dedup_hits;
    const uint64_t spec_hits_before = pager.stats().speculative_hits;
    const uint64_t sub_before = pager.stats().submit_syscalls;

    const int newly_sub = pager.submit_layer_cold_experts(0u, exact_eids.data(), 4, /*speculative=*/false);
    KETTLE_CHECK(newly_sub == 1); // ONLY expert 55 submitted!
    KETTLE_CHECK(pager.stats().dedup_hits == dedup_before + 3u);
    KETTLE_CHECK(pager.stats().speculative_hits == spec_hits_before + 2u);
    KETTLE_CHECK(pager.stats().submit_syscalls == sub_before + 1u);

    KETTLE_CHECK(pager.wait_layer_all(0u));
    for (int32_t eid : {52, 53, 54, 55}) {
        verify_brick_exact(pager, ds, 0u, eid, pager.wait_exact_slot(0u, eid));
    }

    // Re-submitting already-ready slots must submit 0 SQEs and 0 syscalls.
    const uint64_t sub_before2 = pager.stats().submit_syscalls;
    const uint64_t dedup_before2 = pager.stats().dedup_hits;
    const std::array<int32_t, 2> repeat_eids = {53, 55};
    KETTLE_CHECK(pager.submit_layer_cold_experts(0u, repeat_eids.data(), 2, false) == 0);
    KETTLE_CHECK(pager.stats().submit_syscalls == sub_before2);
    KETTLE_CHECK(pager.stats().dedup_hits == dedup_before2 + 2u);

    std::cout << "[PASS] Deduplicated in-flight & ready slot tracking (speculative promotion verified)\n";
}

void test_double_buffered_bank_overlap(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;
    KETTLE_CHECK(pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string()));

    // Pipeline Layer L (Bank L&1) with speculative pre-SSM probe of Layer L+1 (Bank (L+1)&1).
    const std::array<int32_t, 4> init_l0 = {52, 54, 56, 58};
    KETTLE_CHECK(pager.submit_layer_cold_experts(0u, init_l0.data(), 4, /*speculative=*/true) == 4);

    for (uint32_t layer = 0; layer < ds.num_layers; ++layer) {
        const std::array<int32_t, 4> exact_cur = {
            52 + static_cast<int32_t>(layer % 4u),
            54 + static_cast<int32_t>(layer % 4u),
            56 + static_cast<int32_t>(layer % 4u),
            60
        };
        const int miss_sub = pager.submit_layer_cold_experts(layer, exact_cur.data(), 4, /*speculative=*/false);
        KETTLE_CHECK(miss_sub >= 0);

        // Before waiting on Bank[layer & 1], launch Layer L+1 into the OPPOSITE bank!
        if (layer + 1u < ds.num_layers) {
            const std::array<int32_t, 4> spec_next = {
                52 + static_cast<int32_t>((layer + 1u) % 4u),
                54 + static_cast<int32_t>((layer + 1u) % 4u),
                56 + static_cast<int32_t>((layer + 1u) % 4u),
                61
            };
            const int next_sub = pager.submit_layer_cold_experts(
                layer + 1u, spec_next.data(), 4, /*speculative=*/true);
            KETTLE_CHECK(next_sub == 4);

            // Verify both banks are simultaneously active for distinct consecutive layers!
            KETTLE_CHECK(pager.bank_active_layer(layer & 1u) == layer);
            KETTLE_CHECK(pager.bank_active_layer((layer + 1u) & 1u) == layer + 1u);
        }

        // Now wait & verify byte-exact CRC32C for Layer L while Layer L+1 DMAs in opposite bank.
        const uint8_t* bank0_lo = pager.slot_state(0u, 0u).buf_ptr;
        const uint8_t* bank1_lo = pager.slot_state(1u, 0u).buf_ptr;
        for (int32_t eid : exact_cur) {
            const uint8_t* ptr = pager.wait_exact_slot(layer, eid);
            verify_brick_exact(pager, ds, layer, eid, ptr);
            if ((layer & 1u) == 0u) {
                KETTLE_CHECK(ptr >= bank0_lo && ptr < bank1_lo);
            } else {
                KETTLE_CHECK(ptr >= bank1_lo);
            }
        }
    }
    pager.drain_all_inflight();
    KETTLE_CHECK(pager.stats().io_errors == 0u);
    std::cout << "[PASS] Double-buffered Bank 0 / Bank 1 overlap across " << ds.num_layers
              << " layers (zero aliasing, byte-exact CRC32C)\n";
}

void test_late_speculative_cqe_discard(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;
    KETTLE_CHECK(pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string()));

    // Subtest A: Explicit discard_speculative() before CQEs are reaped.
    {
        const uint64_t stale_before = pager.stats().stale_cqes_discarded;
        const std::array<int32_t, 3> spec_eids = {52, 53, 54};
        KETTLE_CHECK(pager.submit_layer_cold_experts(0u, spec_eids.data(), 3, /*speculative=*/true) == 3);

        // Immediately abandon speculative slots before reaping CQEs; generation bumps while dma_pending protects buffers.
        const size_t discarded = pager.discard_speculative(0u);
        KETTLE_CHECK(discarded == 3u);

        // Submit 3 distinct exact cold experts on the SAME bank (must land on free slots, never clobbering dma_pending).
        const std::array<int32_t, 3> exact_eids = {55, 56, 57};
        KETTLE_CHECK(pager.submit_layer_cold_experts(0u, exact_eids.data(), 3, /*speculative=*/false) == 3);

        // Discarded speculative experts must not be returned by wait_exact_slot.
        KETTLE_CHECK(pager.wait_exact_slot(0u, 52) == nullptr);

        for (int32_t eid : exact_eids) {
            verify_brick_exact(pager, ds, 0u, eid, pager.wait_exact_slot(0u, eid));
        }
        pager.drain_all_inflight();
        KETTLE_CHECK(pager.stats().stale_cqes_discarded == stale_before + 3u);
        KETTLE_CHECK(pager.stats().io_errors == 0u);
    }

    // Subtest B: Bank rollover (Layer 0 -> Layer 2 on Bank 0) abandoning unwaited Layer 0 speculative reads.
    {
        const uint64_t stale_before = pager.stats().stale_cqes_discarded;
        const std::array<int32_t, 2> old_l0 = {58, 59};
        KETTLE_CHECK(pager.submit_layer_cold_experts(0u, old_l0.data(), 2, /*speculative=*/true) == 2);

        const std::array<int32_t, 2> new_l2 = {60, 61};
        KETTLE_CHECK(pager.submit_layer_cold_experts(2u, new_l2.data(), 2, /*speculative=*/false) == 2);

        for (int32_t eid : new_l2) {
            verify_brick_exact(pager, ds, 2u, eid, pager.wait_exact_slot(2u, eid));
        }
        pager.drain_all_inflight();
        KETTLE_CHECK(pager.stats().stale_cqes_discarded == stale_before + 2u);
        KETTLE_CHECK(pager.stats().io_errors == 0u);
    }

    std::cout << "[PASS] Late/speculative CQE discard (generation-tagged, DMA-safe, total stale discarded="
              << pager.stats().stale_cqes_discarded << ")\n";
}

void test_latency_and_throughput(const TempColdDataset& ds) {
    kettle::KettleUringExpertPager pager;
    KETTLE_CHECK(pager.open_with_manifest(ds.cold_path.string(), ds.idx_path.string()));

    constexpr int kIters = 60;
    std::vector<double> layer_lat_us;
    layer_lat_us.reserve(kIters);

    uint64_t total_bytes = 0;
    double total_io_us = 0.0;

    // Prime Bank 0 with Layer 0 before timed pipelined loop.
    std::array<int32_t, 4> cur_eids = {52, 55, 58, 61};
    KETTLE_CHECK(pager.submit_layer_cold_experts(0u, cur_eids.data(), 4, false) == 4);

    for (int step = 0; step < kIters; ++step) {
        const uint32_t layer = static_cast<uint32_t>(step) % ds.num_layers;
        const uint32_t next_layer = static_cast<uint32_t>(step + 1) % ds.num_layers;
        const std::array<int32_t, 4> next_eids = {
            52 + ((step + 1) % 3),
            55 + ((step + 1) % 3),
            58 + ((step + 1) % 3),
            61 + ((step + 1) % 3)
        };

        const auto t0 = std::chrono::steady_clock::now();
        if (step + 1 < kIters) {
            KETTLE_CHECK(pager.submit_layer_cold_experts(next_layer, next_eids.data(), 4, false) >= 0);
        }
        std::array<const uint8_t*, 4> ptrs{};
        for (size_t i = 0; i < 4; ++i) {
            ptrs[i] = pager.wait_exact_slot(layer, cur_eids[i]);
            KETTLE_CHECK(ptrs[i] != nullptr);
        }
        const auto t1 = std::chrono::steady_clock::now();

        const double dt_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        layer_lat_us.push_back(dt_us);
        total_io_us += dt_us;

        // Verify byte-exact CRC32C outside the timed I/O window.
        for (size_t i = 0; i < 4; ++i) {
            const auto* meta = pager.brick_meta(layer, cur_eids[i]);
            KETTLE_CHECK(meta != nullptr);
            KETTLE_CHECK(kettle::crc32c(ptrs[i], meta->aligned_bytes_4k) == meta->crc32c);
            total_bytes += meta->aligned_bytes_4k;
        }
        cur_eids = next_eids;
    }

    pager.drain_all_inflight();
    KETTLE_CHECK(pager.stats().io_errors == 0u);

    std::sort(layer_lat_us.begin(), layer_lat_us.end());
    const double p50_us = layer_lat_us[layer_lat_us.size() / 2];
    const double p95_us = layer_lat_us[static_cast<size_t>(layer_lat_us.size() * 95 / 100)];
    const double gbps = (total_io_us > 0.0)
                            ? (static_cast<double>(total_bytes) / (total_io_us * 1000.0))
                            : 0.0;

    std::cout << std::fixed << std::setprecision(2)
              << "[BENCH] " << pager.backend_name()
              << " | " << kIters << " pipelined layers (240 cold bricks, "
              << (static_cast<double>(total_bytes) / (1024.0 * 1024.0)) << " MiB)"
              << " | p50=" << p50_us << " us, p95=" << p95_us << " us"
              << " | eff_bw=" << gbps << " GB/s\n";
}

} // namespace

int main() {
    test_crc32c_and_geometry();
    const TempColdDataset ds = generate_temp_cold_dataset();
    test_sqpoll_safety_guard(ds);
    test_roundtrip_and_alignment(ds);
    test_deduplication(ds);
    test_double_buffered_bank_overlap(ds);
    test_late_speculative_cqe_discard(ds);
    test_latency_and_throughput(ds);
    std::cout << "ALL test_kettle_uring CHECKS PASSED\n";
    return 0;
}
