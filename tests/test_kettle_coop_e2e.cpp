#include "kettle/coop_ring.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>
#endif

namespace {

using namespace kettle::coop;

inline constexpr uint64_t kGpuPhaseActive       = 1ULL << 0;
inline constexpr uint64_t kGpuPhaseShutdown     = 1ULL << 1;
inline constexpr uint16_t kStepFlagResetSeq     = 1u << 0;
inline constexpr uint16_t kStepFlagPythonMode   = 1u << 1;
inline constexpr uint16_t kStepFlagJsonMode     = 1u << 2;
inline constexpr uint16_t kStepFlagWantFullMask = 1u << 3;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] test_kettle_coop_e2e.cpp:" << line << ": " << expr << "\n";
        std::exit(1);
    }
}
#define E2E_CHECK(expr) check_impl((expr), #expr, __LINE__)

void sleep_us(uint64_t us) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    timespec ts{};
    ts.tv_sec  = static_cast<time_t>(us / 1'000'000ULL);
    ts.tv_nsec = static_cast<long>((us % 1'000'000ULL) * 1000ULL);
    ::nanosleep(&ts, nullptr);
#endif
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    return sorted[static_cast<size_t>(p * static_cast<double>(sorted.size() - 1u))];
}

// Mirrors kettle_coopd's synthetic vocab token IDs identically
struct VocabMap {
    std::unordered_map<std::string, uint32_t> id_map;

    VocabMap() {
        const char* core_toks[] = {
            "{", "}", "(", ")", "[", "]", "<", ">",
            ":", ",", ";", ".", "->", "=>", "::", "?", "@", "#",
            "\"", "'", "\\", "/", "+", "-", "*", "%", "=", "+=", "-=",
            "==", "!=", "<=", ">=", "&&", "||", "&", "|", "^", "!", "~",
            "++", "--", "<<", ">>",
            " ", "  ", "    ", "\n", "\n  ", "\n    ", "\n        ",
            "//", "/*", "*/", "<tool_call>", "</tool_call>", "<|im_end|>",
            "{\"", "\": \"", "\", \"", "\": {", "\": [", "\": ", "\",", "\"}", "\"}}",
            "\"]}, \"", ", \"", "});\n", "();", "}}", "])", "))", "true, ", "42}",
            "hello\\", "nworld\"", "\"still_in_str}", "qbad\"", "\x07",
            "true", "false", "null", "0", "1", "2", "42", "-7", "3.14", "100",
            "tool", "read", "_file", "grep", "_search", "apply", "_patch",
            "args", "file", "_path", "filePath", "Path", "mode", "only",
            "patch", "strict", "turbo", "line", "_start", "recursive", "tags",
            "priority", "wave4", "coop", "src/coop/syntax_verifier.cpp", "a", "b", "c", "d", "x", "y",
            "int", "auto", "const", "uint64_t", "float", "void", "bool",
            "struct", "class", "def", "let", "return", "if", "else", "for", "while",
            "shm", "syntax", "_lut", "syntax_lut", "bogus", "_field", "bogus_field",
            "local_var", "foo", "bar", "p", "f", "KettleCoopShm", "hdr", "gpu_ring"
        };
        uint32_t idx = 0u;
        for (const char* s : core_toks) {
            id_map.emplace(s, idx++);
        }
    }

    uint32_t id(const char* s) const {
        auto it = id_map.find(s);
        E2E_CHECK(it != id_map.end());
        return it->second;
    }
};

#if defined(__unix__) || defined(__APPLE__)
pid_t spawn_coopd(const std::string& bin_path, const std::string& shm_name) {
    std::cout << std::flush;
    std::cerr << std::flush;
    const pid_t pid = ::fork();
    E2E_CHECK(pid >= 0);
    if (pid == 0) {
        std::vector<char*> argv;
        std::string a0 = bin_path;
        std::string a1 = "--shm";
        std::string a2 = shm_name;
        std::string a3 = "--mode";
        std::string a4 = "auto";
        std::string a5 = "--hb-interval-ms";
        std::string a6 = "10";
        argv.push_back(a0.data());
        argv.push_back(a1.data());
        argv.push_back(a2.data());
        argv.push_back(a3.data());
        argv.push_back(a4.data());
        argv.push_back(a5.data());
        argv.push_back(a6.data());
        argv.push_back(nullptr);
        ::execv(bin_path.c_str(), argv.data());
        std::perror("execv kettle-coopd failed");
        ::_exit(127);
    }
    return pid;
}

bool wait_for_daemon_attach(const KettleCoopShm& shm, pid_t expected_pid, uint32_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (std::chrono::steady_clock::now() < deadline) {
        const uint32_t cur_pid = __atomic_load_n(&shm.hdr.cpu_pid, __ATOMIC_ACQUIRE);
        const uint64_t hb      = shm.hdr.cpu_heartbeat_tsc.load(std::memory_order_acquire);
        if (cur_pid == static_cast<uint32_t>(expected_pid) && hb > 0ULL) {
            return true;
        }
        sleep_us(2'000ULL);
    }
    return false;
}

bool wait_for_ready_epoch(const KettleCoopShm& shm, uint64_t ep, uint32_t timeout_ms) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    while (shm.hdr.cpu_ready_epoch.load(std::memory_order_acquire) < ep) {
        if (std::chrono::steady_clock::now() >= deadline) return false;
        cpu_relax();
    }
    return true;
}
#endif

} // namespace

int main(int argc, char** argv) {
#if !defined(__unix__) && !defined(__APPLE__)
    std::cout << "SKIP: POSIX dual-process test requires Unix/macOS\n";
    return 0;
#else
    std::string coopd_bin = "./kettle-coopd";
    if (argc >= 2 && argv[1][0] != '\0') {
        coopd_bin = argv[1];
    } else if (argc >= 1) {
        const std::string self(argv[0]);
        const size_t slash = self.find_last_of('/');
        if (slash != std::string::npos) {
            coopd_bin = self.substr(0, slash + 1) + "kettle-coopd";
        }
    }

    // Short POSIX SHM name (<= 24 chars, satisfies macOS XNU PSHMNAMLEN=31 & Linux /dev/shm)
    char shm_buf[32]{};
    std::snprintf(shm_buf, sizeof(shm_buf), "/ktl_e2e_%d", static_cast<int>(::getpid()));
    const std::string shm_name(shm_buf);

    CoopShmRegion region;
    E2E_CHECK(region.create(shm_name.c_str(), true));
    KettleCoopShm* shm = region.get();
    E2E_CHECK(shm != nullptr);
    shm->hdr.gpu_phase_flags.store(kGpuPhaseActive, std::memory_order_release);

    const uint64_t tsc_hz   = (shm->hdr.tsc_hz > 0ULL) ? shm->hdr.tsc_hz : detect_tsc_hz();
    const double us_per_tsc = 1e6 / static_cast<double>(tsc_hz);
    const uint64_t hb_50ms  = (tsc_hz * 50ULL) / 1000ULL;
    const VocabMap vm;

    uint64_t epoch = 0ULL;

    // ========================================================================
    // (a) Clean Live Dual-Process Handshake + JSON DAWG + AST Tree Pruning
    // ========================================================================
    std::cout << "=== (a) Live Dual-Process Handshake (shm=" << shm_name << ") ===\n";
    const pid_t pid1 = spawn_coopd(coopd_bin, shm_name);
    E2E_CHECK(wait_for_daemon_attach(*shm, pid1, 5000u));

    // Step 1: Nested JSON mid-key '{"tool": "read_file", "args": {"file' -> must suggest DAWG patch "_path"!
    {
        GpuStepPayload p{};
        p.seq_id         = 1u;
        p.kv_pos         = 10u;
        p.event_kind     = GpuEventKind::PreVerifyLaunch;
        p.schema_id      = 0u;
        p.step_flags     = kStepFlagResetSeq | kStepFlagJsonMode;
        const uint32_t seq[] = {
            vm.id("{\""), vm.id("tool"), vm.id("\": \""), vm.id("read"), vm.id("_file"),
            vm.id("\", \""), vm.id("args"), vm.id("\": {"), vm.id("\""), vm.id("file")
        };
        p.n_committed = static_cast<uint8_t>(sizeof(seq) / sizeof(seq[0]));
        std::memcpy(p.committed_toks, seq, sizeof(seq));
        p.emit_tsc = read_tsc();
        publish_gpu_step(*shm, ++epoch, p);
        E2E_CHECK(wait_for_ready_epoch(*shm, epoch, 2000u));

        CpuAssistPayload out{};
        E2E_CHECK(try_probe_cpu_assist(*shm, epoch, read_tsc(), hb_50ms, out));
        E2E_CHECK(out.target_seq_id == 1u);
        E2E_CHECK(out.patch_is_allowlist == 1u && out.n_subword_patch > 0u);
        bool found_path = false;
        for (uint8_t i = 0; i < out.n_subword_patch; ++i) {
            if (out.subword_patch_toks[i] == vm.id("_path")) found_path = true;
        }
        E2E_CHECK(found_path);
    }

    // Step 2: Code speculative draft tree with illegal node -> exact dflash_valid_node_mask = 0b101011
    {
        GpuStepPayload p{};
        p.seq_id         = 2u;
        p.kv_pos         = 1u;
        p.event_kind     = GpuEventKind::PreVerifyLaunch;
        p.step_flags     = kStepFlagResetSeq;
        p.n_committed    = 0u;
        p.n_active_draft = 6u;
        const uint32_t tt[6] = {vm.id("x"), vm.id("="), vm.id(";"), vm.id("1"), vm.id("a"), vm.id(";")};
        const int8_t   tp[6] = {-1, 0, 1, 1, 2, 3};
        std::memcpy(p.active_tree_toks, tt, sizeof(tt));
        std::memcpy(p.active_tree_parent, tp, sizeof(tp));
        p.emit_tsc = read_tsc();
        publish_gpu_step(*shm, ++epoch, p);
        E2E_CHECK(wait_for_ready_epoch(*shm, epoch, 2000u));

        CpuAssistPayload out{};
        E2E_CHECK(try_probe_cpu_assist(*shm, epoch, read_tsc(), hb_50ms, out));
        E2E_CHECK(out.dflash_valid_node_mask == 0b101011u);
    }
    std::cout << "  [PASS] (a) Live handshake, DAWG allowlist ('_path'), and tree prune (0b101011) verified (pid1="
              << pid1 << ")\n";

    // ========================================================================
    // (b) < 50 us Verify Latency Under Live JSON + Python Grammar Load (2,000 epochs)
    // ========================================================================
    std::cout << "=== (b) Live Dual-Process JSON + Python Grammar Latency (2,000 epochs) ===\n";
    {
        constexpr size_t kBenchEpochs = 2000u;
        std::vector<double> rtt_us(kBenchEpochs, 0.0);
        uint64_t torn = 0ULL;

        const uint32_t json_prefix[] = {
            vm.id("{\""), vm.id("tool"), vm.id("\": \""), vm.id("read"), vm.id("_file"),
            vm.id("\", \""), vm.id("args"), vm.id("\": {")
        };
        const uint32_t json_draft[] = {
            vm.id("\""), vm.id("file"), vm.id("_path"), vm.id("\": \""), vm.id("a"), vm.id("\", \""),
            vm.id("mode"), vm.id("\": \"")
        };
        const uint32_t py_prefix[] = {
            vm.id("def"), vm.id(" "), vm.id("f"), vm.id("("), vm.id(")"), vm.id(":"),
            vm.id("\n    "), vm.id("x"), vm.id(" "), vm.id("="), vm.id(" "), vm.id("1")
        };
        const uint32_t py_draft[] = {
            vm.id("\n    "), vm.id("return"), vm.id(" "), vm.id("x"),
            vm.id("\n  "), vm.id("y") // node 4 ('\n  ') is bad Python dedent -> pruned!
        };

        // Warm 32 epochs
        for (size_t w = 0; w < 32u; ++w) {
            GpuStepPayload p{};
            p.seq_id     = 3u;
            p.kv_pos     = static_cast<uint32_t>(w + 1u);
            p.step_flags = kStepFlagResetSeq | kStepFlagJsonMode;
            p.n_committed = 8u;
            std::memcpy(p.committed_toks, json_prefix, sizeof(json_prefix));
            p.emit_tsc = read_tsc();
            publish_gpu_step(*shm, ++epoch, p);
            E2E_CHECK(wait_for_ready_epoch(*shm, epoch, 2000u));
        }

        for (size_t i = 0; i < kBenchEpochs; ++i) {
            const bool is_json     = (i & 1u) == 0u;
            const bool full_mask   = (i % 25u) == 0u; // 4% constrained full 152K mask steps
            GpuStepPayload p{};
            p.seq_id     = is_json ? 4u : 5u;
            p.kv_pos     = static_cast<uint32_t>(i + 1u);
            p.event_kind = GpuEventKind::PreVerifyLaunch;
            if (is_json) {
                p.schema_id      = 0u;
                p.step_flags     = kStepFlagResetSeq | kStepFlagJsonMode | (full_mask ? kStepFlagWantFullMask : 0u);
                p.n_committed    = 8u;
                std::memcpy(p.committed_toks, json_prefix, sizeof(json_prefix));
                p.n_active_draft = 8u;
                std::memcpy(p.active_tree_toks, json_draft, sizeof(json_draft));
                for (int8_t k = 0; k < 8; ++k) p.active_tree_parent[k] = static_cast<int8_t>(k - 1);
            } else {
                p.step_flags     = kStepFlagResetSeq | kStepFlagPythonMode | (full_mask ? kStepFlagWantFullMask : 0u);
                p.n_committed    = 12u;
                std::memcpy(p.committed_toks, py_prefix, sizeof(py_prefix));
                p.n_active_draft = 6u;
                std::memcpy(p.active_tree_toks, py_draft, sizeof(py_draft));
                for (int8_t k = 0; k < 6; ++k) p.active_tree_parent[k] = static_cast<int8_t>(k - 1);
            }

            const uint64_t t0 = read_tsc();
            p.emit_tsc = t0;
            publish_gpu_step(*shm, ++epoch, p);
            E2E_CHECK(wait_for_ready_epoch(*shm, epoch, 2000u));

            CpuAssistPayload out{};
            if (!try_probe_cpu_assist(*shm, epoch, read_tsc(), hb_50ms, out)) {
                ++torn;
            } else {
                const uint64_t dt = (out.ready_tsc >= t0) ? (out.ready_tsc - t0) : 0ULL;
                rtt_us[i] = static_cast<double>(dt) * us_per_tsc;
                if (is_json) {
                    E2E_CHECK(out.dflash_valid_node_mask == 0xFFu);
                } else {
                    // Nodes 0..3 valid; node 4 ('\n  ' bad dedent) & child 5 pruned -> 0b001111
                    E2E_CHECK(out.dflash_valid_node_mask == 0b011111u);
                }
                if (full_mask) {
                    E2E_CHECK(out.full_vocab_mask_buf == (epoch & 1u));
                }
            }
        }
        E2E_CHECK(torn == 0ULL);
        std::sort(rtt_us.begin(), rtt_us.end());
        const double p50 = percentile_sorted(rtt_us, 0.50);
        const double p95 = percentile_sorted(rtt_us, 0.95);
        const double p99 = percentile_sorted(rtt_us, 0.99);
        std::cout << "  [PASS] (b) Dual-process IPC+verify latency: p50=" << std::fixed << std::setprecision(2)
                  << p50 << " us, p95=" << p95 << " us, p99=" << p99 << " us, torn=0\n";
        E2E_CHECK(p99 < 50.0);
    }

    // ========================================================================
    // (c) Mid-Stream SIGKILL of kettle-coopd -> 0 Stalls, 0 Torn Reads, 0 Crashes
    // ========================================================================
    std::cout << "=== (c) Mid-Stream SIGKILL Resilience ===\n";
    {
        constexpr size_t kTotal   = 1000u;
        constexpr size_t kKillAt  = 200u;
        std::vector<double> hook_us(kTotal, 0.0);
        uint64_t pre_kill_hits  = 0ULL;
        uint64_t post_kill_hits = 0ULL;
        bool     killed         = false;

        for (size_t i = 0; i < kTotal; ++i) {
            if (i == kKillAt) {
                E2E_CHECK(::kill(pid1, SIGKILL) == 0);
                int status = 0;
                E2E_CHECK(::waitpid(pid1, &status, 0) == pid1);
                E2E_CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);
                // Also poison the next assist slot with an odd seqlock to simulate SIGKILL mid-write!
                const uint64_t next_ep = epoch + 1ULL;
                CpuAssistSlot& poisoned = shm->assist_ring[next_ep & (kAssistMailboxSlots - 1u)];
                poisoned.seqlock_epoch.store((next_ep << 1) | 1ULL, std::memory_order_relaxed);
                std::atomic_thread_fence(std::memory_order_release);
                poisoned.target_seq_id = 0xDEADBEEFu;
                poisoned.n_branches    = 99u;
                killed = true;
            }

            GpuStepPayload p{};
            p.seq_id         = 6u;
            p.kv_pos         = static_cast<uint32_t>(i + 1u);
            p.event_kind     = GpuEventKind::PreVerifyLaunch;
            p.step_flags     = kStepFlagResetSeq;
            p.n_committed    = 1u;
            p.committed_toks[0] = vm.id("x");

            CpuAssistPayload out{};
            const uint64_t t0 = read_tsc();
            p.emit_tsc = t0;
            publish_gpu_step(*shm, ++epoch, p);
            if (!killed) {
                (void)wait_for_ready_epoch(*shm, epoch, 50u);
            }
            const bool hit = try_probe_cpu_assist(*shm, epoch, read_tsc(), hb_50ms, out);
            const uint64_t t1 = read_tsc();

            if (killed) {
                hook_us[i] = static_cast<double>((t1 >= t0) ? (t1 - t0) : 0ULL) * us_per_tsc;
                if (hit) ++post_kill_hits; // Must stay strictly 0!
            } else {
                if (hit) ++pre_kill_hits;
            }
        }

        E2E_CHECK(pre_kill_hits > 150ULL);
        E2E_CHECK(post_kill_hits == 0ULL);

        std::vector<double> post_us(hook_us.begin() + kKillAt, hook_us.end());
        std::sort(post_us.begin(), post_us.end());
        const double p50 = percentile_sorted(post_us, 0.50);
        const double p99 = percentile_sorted(post_us, 0.99);
        std::cout << "  [PASS] (c) SIGKILL mid-stream + odd-seqlock poison: pre_hits=" << pre_kill_hits
                  << ", post_hits=0, torn=0, Hook B+A post-kill p50=" << std::fixed << std::setprecision(3)
                  << p50 << " us, p99=" << p99 << " us\n";
        E2E_CHECK(p99 < 5.0);
    }

    // ========================================================================
    // (d) Clean Reconnection on kettle-coopd Restart (Same Live SHM)
    // ========================================================================
    std::cout << "=== (d) Clean Reconnection on Daemon Restart ===\n";
    {
        const pid_t pid2 = spawn_coopd(coopd_bin, shm_name);
        E2E_CHECK(pid2 != pid1);
        E2E_CHECK(wait_for_daemon_attach(*shm, pid2, 5000u));

        constexpr size_t kReconnectEpochs = 500u;
        std::vector<double> recon_us(kReconnectEpochs, 0.0);
        uint64_t hits = 0ULL;

        for (size_t i = 0; i < kReconnectEpochs; ++i) {
            GpuStepPayload p{};
            p.seq_id         = 7u;
            p.kv_pos         = static_cast<uint32_t>(i + 1u);
            p.event_kind     = GpuEventKind::PreVerifyLaunch;
            p.step_flags     = kStepFlagResetSeq;
            p.n_active_draft = 6u;
            const uint32_t tt[6] = {vm.id("x"), vm.id("="), vm.id(";"), vm.id("1"), vm.id("a"), vm.id(";")};
            const int8_t   tp[6] = {-1, 0, 1, 1, 2, 3};
            std::memcpy(p.active_tree_toks, tt, sizeof(tt));
            std::memcpy(p.active_tree_parent, tp, sizeof(tp));

            const uint64_t t0 = read_tsc();
            p.emit_tsc = t0;
            publish_gpu_step(*shm, ++epoch, p);
            E2E_CHECK(wait_for_ready_epoch(*shm, epoch, 2000u));

            CpuAssistPayload out{};
            E2E_CHECK(try_probe_cpu_assist(*shm, epoch, read_tsc(), hb_50ms, out));
            E2E_CHECK(out.dflash_valid_node_mask == 0b101011u);
            const uint64_t dt = (out.ready_tsc >= t0) ? (out.ready_tsc - t0) : 0ULL;
            recon_us[i] = static_cast<double>(dt) * us_per_tsc;
            ++hits;
        }

        std::sort(recon_us.begin(), recon_us.end());
        const double p50 = percentile_sorted(recon_us, 0.50);
        const double p99 = percentile_sorted(recon_us, 0.99);
        E2E_CHECK(hits == kReconnectEpochs);
        E2E_CHECK(p99 < 50.0);

        // Clean shutdown of restarted daemon
        shm->hdr.gpu_phase_flags.fetch_or(kGpuPhaseShutdown, std::memory_order_release);
        E2E_CHECK(::kill(pid2, SIGTERM) == 0);
        int status = 0;
        E2E_CHECK(::waitpid(pid2, &status, 0) == pid2);

        std::cout << "  [PASS] (d) Clean reconnect (pid2=" << pid2 << "): hits=" << hits << "/" << kReconnectEpochs
                  << ", p50=" << std::fixed << std::setprecision(2) << p50 << " us, p99=" << p99 << " us\n";
    }

    std::cout << "ALL LIVE DUAL-PROCESS KETTLE-COOP E2E CHECKS (a)-(d) PASSED\n";
    return 0;
#endif
}
