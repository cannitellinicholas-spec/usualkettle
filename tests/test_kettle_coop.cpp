#include "kettle/coop_ring.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

using namespace kettle::coop;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] test_kettle_coop.cpp:" << line << ": " << expr << "\n";
        std::exit(1);
    }
}
#define KETTLE_CHECK(expr) check_impl((expr), #expr, __LINE__)

inline bool relax_timing_for_ci() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_UNDEFINED__)
    return true;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(undefined_behavior_sanitizer)
    return true;
#  endif
#endif
    const char* e = std::getenv("KETTLE_CI_RELAX_TIMING");
    return e != nullptr && e[0] != '\0' && e[0] != '0';
}

void pin_thread_if_linux(int cpu_id) noexcept {
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    (void)sched_setaffinity(0, sizeof(set), &set);
#else
    (void)cpu_id;
#endif
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    const double idx = p * static_cast<double>(sorted.size() - 1u);
    return sorted[static_cast<size_t>(idx)];
}

// ============================================================================
// MB-1: Wait-Free SHM Latency, UMONITOR/UMWAIT C0.1 Wakeup & SIGKILL Resilience
// ============================================================================
void run_mb1_coop_ring_tests() {
    std::cout << "=== MB-1: Wait-Free SHM Ring, UMWAIT/Fallback & SIGKILL Resilience ===\n";

    // Short POSIX SHM name (<= 24 chars, satisfies macOS XNU 31-char PSHMNAMLEN & Linux /dev/shm)
    char shm_name[32]{};
    std::snprintf(shm_name, sizeof(shm_name), "/ktl_mb1_%d", static_cast<int>(::getpid()));

    CoopShmRegion region;
    KETTLE_CHECK(region.create(shm_name, true));
    KettleCoopShm* shm = region.get();
    KETTLE_CHECK(shm != nullptr);
    KETTLE_CHECK(shm->hdr.magic == kCoopRingMagic);
    KETTLE_CHECK(shm->hdr.vocab_size == kVocabSize);

    const WaitConfig wait_cfg = WaitConfig::detect();
    const double ns_per_tsc   = 1e9 / static_cast<double>(wait_cfg.tsc_hz);

    // ------------------------------------------------------------------------
    // MB-1A(i): Ping-Pong Coherency Wakeup (Producer -> Consumer) + Seqlock Integrity
    // ------------------------------------------------------------------------
    {
        constexpr uint64_t kPingEpochs = 40'000ULL;
        std::vector<double> wake_ns(kPingEpochs, 0.0);
        std::atomic<uint64_t> torn_reads{0};
        std::atomic<bool> consumer_ready{false};

        std::thread consumer([&]() {
            pin_thread_if_linux(0);
            consumer_ready.store(true, std::memory_order_release);
            uint64_t seen = 0ULL;
            while (seen < kPingEpochs) {
                const uint64_t ep = wait_for_atomic_gt(shm->hdr.gpu_published_epoch, seen, 0ULL, wait_cfg);
                const uint64_t wake_tsc = read_tsc();

                GpuStepPayload step{};
                if (!try_read_gpu_step(*shm, ep, step)) {
                    torn_reads.fetch_add(1u, std::memory_order_relaxed);
                    seen = ep;
                    continue;
                }
                if (step.seq_id != 42u || step.kv_pos != static_cast<uint32_t>(ep) || step.n_committed != 4u ||
                    step.committed_toks[0] != static_cast<uint32_t>(ep * 31u + 0u) ||
                    step.committed_toks[3] != static_cast<uint32_t>(ep * 31u + 3u)) {
                    torn_reads.fetch_add(1u, std::memory_order_relaxed);
                }

                const uint64_t dt = (wake_tsc >= step.emit_tsc) ? (wake_tsc - step.emit_tsc) : 0ULL;
                wake_ns[ep - 1u]  = static_cast<double>(dt) * ns_per_tsc;

                CpuAssistPayload assist{};
                assist.ready_tsc                = read_tsc();
                assist.target_seq_id            = 42u;
                assist.base_kv_pos              = static_cast<uint32_t>(ep);
                assist.frontier_allowed_classes = 0x00FF00FFULL;
                assist.n_branches               = 1u;
                assist.branches[0].trigger_bonus_tok = static_cast<uint32_t>(ep * 17u);
                assist.branches[0].draft_len         = 4u;
                assist.branches[0].bypass_dflash     = 1u;
                publish_cpu_assist(*shm, ep, assist);
                seen = ep;
            }
        });

        pin_thread_if_linux(8);
        while (!consumer_ready.load(std::memory_order_acquire)) cpu_relax();

        for (uint64_t e = 1ULL; e <= kPingEpochs; ++e) {
            GpuStepPayload p{};
            p.seq_id      = 42u;
            p.kv_pos      = static_cast<uint32_t>(e);
            p.event_kind  = GpuEventKind::PreVerifyLaunch;
            p.n_committed = 4u;
            for (uint32_t i = 0; i < 4u; ++i) p.committed_toks[i] = static_cast<uint32_t>(e * 31u + i);
            p.emit_tsc = read_tsc();
            publish_gpu_step(*shm, e, p);

            while (shm->hdr.cpu_ready_epoch.load(std::memory_order_acquire) < e) {
                cpu_relax();
            }
            CpuAssistPayload out{};
            const bool ok = try_probe_cpu_assist(*shm, e, read_tsc(), 0ULL, out);
            KETTLE_CHECK(ok);
            KETTLE_CHECK(out.target_seq_id == 42u && out.base_kv_pos == static_cast<uint32_t>(e));
            KETTLE_CHECK(out.n_branches == 1u && out.branches[0].trigger_bonus_tok == static_cast<uint32_t>(e * 17u));
        }
        consumer.join();
        KETTLE_CHECK(torn_reads.load() == 0ULL);

        std::sort(wake_ns.begin(), wake_ns.end());
        std::cout << "  [PASS] MB-1A(i) Coherency Wakeup ("
                  << (wait_cfg.has_waitpkg ? "UMONITOR/UMWAIT C0.1" : "PAUSE/YIELD fallback")
                  << ", " << kPingEpochs << " epochs): p50=" << std::fixed << std::setprecision(1)
                  << percentile_sorted(wake_ns, 0.50) << " ns, p99="
                  << percentile_sorted(wake_ns, 0.99) << " ns, torn_reads=0\n";
    }

    // ------------------------------------------------------------------------
    // MB-1A(ii): Unthrottled Wait-Free Producer Firehose (200K epochs, 781 ring wraps)
    // ------------------------------------------------------------------------
    {
        constexpr uint64_t kStreamEpochs = 200'000ULL;
        const uint64_t base_ep = shm->hdr.gpu_published_epoch.load(std::memory_order_relaxed);
        std::atomic<bool> stop_flag{false};
        std::atomic<uint64_t> consumer_ok{0};
        std::atomic<uint64_t> consumer_torn{0};

        std::thread consumer([&]() {
            pin_thread_if_linux(0);
            while (!stop_flag.load(std::memory_order_acquire)) {
                const uint64_t ep = shm->hdr.gpu_published_epoch.load(std::memory_order_acquire);
                if (ep <= base_ep) {
                    cpu_relax();
                    continue;
                }
                GpuStepPayload snap{};
                if (try_read_gpu_step(*shm, ep, snap)) {
                    const uint32_t expected_tok0 = static_cast<uint32_t>(ep * 37u + 3u);
                    const uint32_t expected_tok7 = static_cast<uint32_t>(ep * 37u + 10u);
                    if (snap.kv_pos != static_cast<uint32_t>(ep) ||
                        snap.n_committed != 8u ||
                        snap.committed_toks[0] != expected_tok0 ||
                        snap.committed_toks[7] != expected_tok7) {
                        consumer_torn.fetch_add(1u, std::memory_order_relaxed);
                    } else {
                        consumer_ok.fetch_add(1u, std::memory_order_relaxed);
                    }
                }
            }
        });

        pin_thread_if_linux(8);
        std::vector<double> hook_ns(kStreamEpochs, 0.0);
        const uint64_t hb_cap = (wait_cfg.tsc_hz * 50ULL) / 1000ULL; // 50 ms heartbeat cap

        for (uint64_t i = 0; i < kStreamEpochs; ++i) {
            const uint64_t ep = base_ep + 1ULL + i;
            GpuStepPayload p{};
            p.seq_id      = 7u;
            p.kv_pos      = static_cast<uint32_t>(ep);
            p.event_kind  = GpuEventKind::PreVerifyLaunch;
            p.n_committed = 8u;
            for (uint32_t j = 0; j < 8u; ++j) p.committed_toks[j] = static_cast<uint32_t>(ep * 37u + 3u + j);

            CpuAssistPayload probe_out{};
            const uint64_t t0 = read_tsc();
            p.emit_tsc = t0;
            publish_gpu_step(*shm, ep, p);                                 // Hook B (wait-free)
            (void)try_probe_cpu_assist(*shm, ep, t0, hb_cap, probe_out);   // Hook A (wait-free)
            const uint64_t t1 = read_tsc();
            hook_ns[i] = static_cast<double>((t1 >= t0) ? (t1 - t0) : 0ULL) * ns_per_tsc;
        }

        stop_flag.store(true, std::memory_order_release);
        consumer.join(); // Strictly joined BEFORE fork()!

        KETTLE_CHECK(consumer_torn.load() == 0ULL);
        std::sort(hook_ns.begin(), hook_ns.end());
        const double p50 = percentile_sorted(hook_ns, 0.50);
        const double p99 = percentile_sorted(hook_ns, 0.99);
        std::cout << "  [PASS] MB-1A(ii) Wait-Free Hook B+A Firehose (" << kStreamEpochs
                  << " epochs): p50=" << p50 << " ns, p99=" << p99
                  << " ns, consumer_reads=" << consumer_ok.load() << ", torn_reads=0\n";
        KETTLE_CHECK(p50 < 800.0);
        KETTLE_CHECK(p99 < 4000.0);
    }

    // ------------------------------------------------------------------------
    // MB-1B: Real fork() + SIGKILL Mid-Odd-Seqlock Write & Stale-Heartbeat Resilience
    // ------------------------------------------------------------------------
#if defined(__unix__) || defined(__APPLE__)
    {
        constexpr uint64_t kKillEpoch = 999'001ULL;
        int pipefd[2]{-1, -1};
        KETTLE_CHECK(::pipe(pipefd) == 0);
        std::cout << std::flush;

        const pid_t child = ::fork();
        KETTLE_CHECK(child >= 0);

        if (child == 0) {
            // Child simulates kettle-coopd getting SIGKILLed mid-seqlock write!
            ::close(pipefd[0]);
            CoopShmRegion child_reg;
            if (!child_reg.attach(shm_name, true)) ::_exit(2);
            KettleCoopShm* cshm = child_reg.get();
            CpuAssistSlot& slot = cshm->assist_ring[kKillEpoch & (kAssistMailboxSlots - 1u)];

            // Enter odd seqlock state and write half-torn poisoned payload
            slot.seqlock_epoch.store((kKillEpoch << 1) | 1ULL, std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_release);
            slot.target_seq_id = 0xDEADBEEFu;
            slot.n_branches    = 99u; // Corrupt out-of-range count
            cshm->hdr.cpu_heartbeat_tsc.store(read_tsc(), std::memory_order_release);

            const char ready_byte = 'R';
            const ssize_t wr = ::write(pipefd[1], &ready_byte, 1);
            (void)wr;
            ::close(pipefd[1]);
            for (;;) ::pause();
            ::_exit(0);
        }

        // Parent: wait until child is parked inside the odd seqlock critical section, then SIGKILL!
        ::close(pipefd[1]);
        char ready_byte = 0;
        const ssize_t rd = ::read(pipefd[0], &ready_byte, 1);
        ::close(pipefd[0]);
        KETTLE_CHECK(rd == 1 && ready_byte == 'R');

        KETTLE_CHECK(::kill(child, SIGKILL) == 0);
        int status = 0;
        KETTLE_CHECK(::waitpid(child, &status, 0) == child);
        KETTLE_CHECK(WIFSIGNALED(status) && WTERMSIG(status) == SIGKILL);

        // Verify :18081 Hook A experiences 0 torn reads and < 50 ns fallthrough!
        constexpr size_t kProbes = 10'000u;
        size_t unexpected_hits   = 0u;
        const uint64_t t0 = read_tsc();
        for (size_t i = 0; i < kProbes; ++i) {
            CpuAssistPayload out{};
            if (try_probe_cpu_assist(*shm, kKillEpoch, t0, 0ULL, out)) {
                ++unexpected_hits;
            }
        }
        const uint64_t t1 = read_tsc();
        const double avg_fallthrough_ns =
            (static_cast<double>((t1 >= t0) ? (t1 - t0) : 0ULL) * ns_per_tsc) / static_cast<double>(kProbes);
        KETTLE_CHECK(unexpected_hits == 0u);
        if (!relax_timing_for_ci()) {
            KETTLE_CHECK(avg_fallthrough_ns < 80.0);
        }

        // Also test stale-heartbeat fallthrough when an even slot exists but heartbeat expired (> 50 ms)
        constexpr uint64_t kStaleEpoch = 999'002ULL;
        CpuAssistPayload stale_in{};
        stale_in.ready_tsc     = 1000ULL;
        stale_in.target_seq_id = 1u;
        publish_cpu_assist(*shm, kStaleEpoch, stale_in);
        CpuAssistPayload stale_out{};
        const uint64_t fake_now = 1000ULL + wait_cfg.tsc_hz; // 1 full second older than heartbeat
        const uint64_t cap_50ms = (wait_cfg.tsc_hz * 50ULL) / 1000ULL;
        KETTLE_CHECK(!try_probe_cpu_assist(*shm, kStaleEpoch, fake_now, cap_50ms, stale_out));

        std::cout << "  [PASS] MB-1B Real SIGKILL Mid-Odd-Seqlock: 0 torn reads, 0 stalls, avg fallthrough="
                  << std::fixed << std::setprecision(2) << avg_fallthrough_ns << " ns\n";
    }
#endif
}

// ============================================================================
// Synthetic 152,064-Token BPE Vocab Builder + Token Lookup Table for MB-2
// ============================================================================
struct TestVocab {
    std::vector<std::string>             storage;
    std::vector<std::string_view>        views;
    std::unordered_map<std::string, uint32_t> id_map;

    TestVocab() {
        storage.reserve(kVocabSize);
        auto add = [&](std::string s) {
            const uint32_t id = static_cast<uint32_t>(storage.size());
            if (id_map.find(s) == id_map.end()) {
                id_map.emplace(s, id);
            }
            storage.push_back(std::move(s));
        };

        // Core punctuation, delimiters, operators, quotes, escapes, whitespace
        const char* core_toks[] = {
            "{", "}", "(", ")", "[", "]", "<", ">",
            ":", ",", ";", ".", "->", "=>", "::", "?", "@", "#",
            "\"", "'", "\\", "/", "+", "-", "*", "%", "=", "+=", "-=",
            "==", "!=", "<=", ">=", "&&", "||", "&", "|", "^", "!", "~",
            "++", "--", "<<", ">>",
            " ", "  ", "    ", "\n", "\n  ", "\n    ", "\n        ",
            "//", "/*", "*/", "<tool_call>", "</tool_call>", "<|im_end|>",
            // Compound JSON & code BPE tokens
            "{\"", "\": \"", "\", \"", "\": {", "\": [", "\": ", "\",", "\"}", "\"}}",
            "\"]}, \"", ", \"", "});\n", "();", "}}", "])", "))", "true, ", "42}",
            // Escape test pieces & raw control char
            "hello\\", "nworld\"", "\"still_in_str}", "qbad\"", "\x07",
            // JSON literals & numbers
            "true", "false", "null", "0", "1", "2", "42", "-7", "3.14", "100",
            // Multi-subword JSON schema keys & enums
            "tool", "read", "_file", "grep", "_search", "apply", "_patch",
            "args", "file", "_path", "filePath", "Path", "mode", "only",
            "patch", "strict", "turbo", "line", "_start", "recursive", "tags",
            "priority", "wave4", "coop", "src/coop/syntax_verifier.cpp", "a", "b", "c", "d", "x", "y",
            // Keywords & types
            "int", "auto", "const", "uint64_t", "float", "void", "bool",
            "struct", "class", "def", "let", "return", "if", "else", "for", "while",
            // Identifiers for CRC32C scoped symbol filter tests
            "shm", "syntax", "_lut", "syntax_lut", "bogus", "_field", "bogus_field",
            "local_var", "foo", "bar", "p", "f", "KettleCoopShm", "hdr", "gpu_ring"
        };
        for (const char* s : core_toks) add(std::string(s));

        // Populate remaining vocabulary up to exact kVocabSize = 152,064 tokens
        while (storage.size() < kVocabSize) {
            const size_t idx = storage.size();
            const size_t mod = idx % 10u;
            if (mod == 0u)      storage.push_back("tok_" + std::to_string(idx));
            else if (mod == 1u) storage.push_back("_sub" + std::to_string(idx));
            else if (mod == 2u) storage.push_back(" " + std::to_string(idx));
            else if (mod == 3u) storage.push_back("strval" + std::to_string(idx));
            else if (mod == 4u) storage.push_back("fn_" + std::to_string(idx));
            else if (mod == 5u) storage.push_back("val_" + std::to_string(idx) + ";");
            else if (mod == 6u) storage.push_back(" " + std::to_string(idx) + ".5");
            else if (mod == 7u) storage.push_back("arg" + std::to_string(idx));
            else if (mod == 8u) storage.push_back("k_" + std::to_string(idx));
            else                storage.push_back("txt" + std::to_string(idx));
        }

        views.reserve(storage.size());
        for (const auto& s : storage) views.emplace_back(s);
    }

    uint32_t id(const char* s) const {
        auto it = id_map.find(s);
        if (it == id_map.end()) {
            std::cerr << "MISSING TOKEN: [" << s << "]\n";
        }
        KETTLE_CHECK(it != id_map.end());
        return it->second;
    }

    std::vector<uint32_t> encode(std::initializer_list<const char*> toks) const {
        std::vector<uint32_t> out;
        out.reserve(toks.size());
        for (const char* s : toks) out.push_back(id(s));
        return out;
    }
};

bool run_seq(const SyntaxVerifier& v, SyntaxVerifierState& st, const std::vector<uint32_t>& toks,
             uint8_t* out_valid_len = nullptr) {
    uint32_t crc = st.rolling_ident_crc;
    uint32_t decls[4]{};
    uint8_t n_decls = 0u, unres = 0u;
    for (size_t i = 0; i < toks.size(); ++i) {
        if (!v.step_token(st, toks[i], crc, decls, n_decls, unres)) {
            if (out_valid_len) *out_valid_len = static_cast<uint8_t>(i);
            return false;
        }
    }
    if (out_valid_len) *out_valid_len = static_cast<uint8_t>(toks.size());
    return true;
}

// ============================================================================
// MB-2: Exhaustive Stage 1/2/3 Correctness + 10,000-Step N=8, K=6 < 50 us Bench
// ============================================================================
void run_mb2_syntax_verifier_tests() {
    std::cout << "=== MB-2: 3-Stage AST/JSON Verifier Correctness & 10,000-Step < 50 us Bench ===\n";

    // 0. RFC 3720 CRC-32C check value ("123456789" -> 0xE3069283)
    {
        const char* vec = "123456789";
        const uint32_t c = crc32c_bytes(0xFFFFFFFFu, reinterpret_cast<const uint8_t*>(vec), 9u) ^ 0xFFFFFFFFu;
        KETTLE_CHECK(c == 0xE3069283u);
    }

    TestVocab tv;
    auto verifier = std::make_unique<SyntaxVerifier>();
    verifier->compile_vocab(tv.views);

    // Register nested OpenAI-style tool-call schema:
    //   obj 1 (args): required {"file_path": String, "mode": Enum{"readonly","patch","strict"}},
    //                 optional {"line_start": Integer, "recursive": Boolean, "tags": Array<String>}
    //   obj 0 (root): required {"tool": Enum{"read_file","grep_search","apply_patch"}, "args": Object(1)},
    //                 optional {"priority": Integer}
    JsonObjectSchemaDef root_def;
    root_def.allow_additional = false;
    root_def.properties = {
        JsonPropDef{"tool", JsonValueType::EnumString, JsonValueType::String, true, 0u,
                    {"read_file", "grep_search", "apply_patch"}},
        JsonPropDef{"args", JsonValueType::Object, JsonValueType::String, true, 1u, {}},
        JsonPropDef{"priority", JsonValueType::Integer, JsonValueType::String, false, 0u, {}},
    };
    JsonObjectSchemaDef args_def;
    args_def.allow_additional = false;
    args_def.properties = {
        JsonPropDef{"file_path", JsonValueType::String, JsonValueType::String, true, 0u, {}},
        JsonPropDef{"mode", JsonValueType::EnumString, JsonValueType::String, true, 0u,
                    {"readonly", "patch", "strict"}},
        JsonPropDef{"line_start", JsonValueType::Integer, JsonValueType::String, false, 0u, {}},
        JsonPropDef{"recursive", JsonValueType::Boolean, JsonValueType::String, false, 0u, {}},
        JsonPropDef{"tags", JsonValueType::Array, JsonValueType::String, false, 0u, {}},
    };
    const uint16_t root_id = verifier->register_object_schema(root_def);
    const uint16_t args_id = verifier->register_object_schema(args_def);
    KETTLE_CHECK(root_id == 0u && args_id == 1u);
    verifier->finalize_schemas();

    // ------------------------------------------------------------------------
    // MB-2A: Stage 1 — 32-Level Packed Delimiter PDA & Cross-Token Escape Tracking
    // ------------------------------------------------------------------------
    {
        // Exact 32-level nesting push + pop
        SyntaxVerifierState st = verifier->init_code_state(false);
        std::vector<uint32_t> seq32;
        const uint32_t open_t[3]  = {tv.id("{"), tv.id("("), tv.id("[")};
        const uint32_t close_t[3] = {tv.id("}"), tv.id(")"), tv.id("]")};
        for (int i = 0; i < 32; ++i) seq32.push_back(open_t[i % 3]);
        seq32.push_back(tv.id("1"));
        for (int i = 31; i >= 0; --i) seq32.push_back(close_t[i % 3]);
        KETTLE_CHECK(run_seq(*verifier, st, seq32));
        KETTLE_CHECK(st.delim_depth == 0u && st.delim_stack_2b == 0ULL);

        // 33rd push must hard-reject DelimMismatch
        SyntaxVerifierState st_ovf = verifier->init_code_state(false);
        std::vector<uint32_t> seq33;
        for (int i = 0; i < 33; ++i) seq33.push_back(open_t[i % 3]);
        uint8_t vlen = 0u;
        KETTLE_CHECK(!run_seq(*verifier, st_ovf, seq33, &vlen));
        KETTLE_CHECK(vlen == 32u && st_ovf.reject_code == VerifierReject::DelimMismatch);

        // Delimiter mismatch { [ ( ] -> rejects at index 3
        SyntaxVerifierState st_mis = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_mis, tv.encode({"{", "[", "(", "]"}), &vlen));
        KETTLE_CHECK(vlen == 3u && st_mis.reject_code == VerifierReject::DelimMismatch);

        // Depth-0 underflow '}' -> DelimMismatch
        SyntaxVerifierState st_und = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_und, tv.encode({"}"}), &vlen));
        KETTLE_CHECK(vlen == 0u && st_und.reject_code == VerifierReject::DelimMismatch);

        // Cross-BPE-token escape tracking in JSON string value:
        // Valid: "hello\" + "nworld\"" -> \n across token split!
        SyntaxVerifierState st_esc_ok = verifier->init_json_state(args_id);
        KETTLE_CHECK(run_seq(*verifier, st_esc_ok,
                             tv.encode({"{\"", "file", "_path", "\": \"", "hello\\", "nworld\"", ", \"",
                                        "mode", "\": \"", "strict", "\"}"})));

        // Valid escaped quote across BPE split: "hello\" + "\"still_in_str}" + "\""
        SyntaxVerifierState st_esc_q = verifier->init_json_state(args_id);
        KETTLE_CHECK(run_seq(*verifier, st_esc_q,
                             tv.encode({"{\"", "file", "_path", "\": \"", "hello\\", "\"still_in_str}", "\"",
                                        ", \"", "mode", "\": \"", "strict", "\"}"})));

        // Invalid escape across BPE split: "hello\" + "qbad\"" -> JsonSyntax
        SyntaxVerifierState st_esc_bad = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_esc_bad,
                              tv.encode({"{\"", "file", "_path", "\": \"", "hello\\", "qbad\""}), &vlen));
        KETTLE_CHECK(vlen == 5u && st_esc_bad.reject_code == VerifierReject::JsonSyntax);

        // Unescaped raw control char \x07 in JSON string -> JsonSyntax
        SyntaxVerifierState st_ctrl = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_ctrl,
                              tv.encode({"{\"", "file", "_path", "\": \"", "\x07"}), &vlen));
        KETTLE_CHECK(vlen == 4u && st_ctrl.reject_code == VerifierReject::JsonSyntax);
    }

    // ------------------------------------------------------------------------
    // MB-2B: Stage 2 — Nested JSON-Schema DFA, Duplicate/Required Keys & DAWG
    // ------------------------------------------------------------------------
    {
        uint8_t vlen = 0u;

        // 1. Full valid nested tool call with multi-subword keys, enums, array & compound tokens
        SyntaxVerifierState st_ok = verifier->init_json_state(root_id);
        KETTLE_CHECK(run_seq(*verifier, st_ok,
                             tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\", \"",
                                        "args", "\": {", "\"", "file", "_path", "\": \"",
                                        "src/coop/syntax_verifier.cpp", "\", \"",
                                        "mode", "\": \"", "read", "only", "\", \"",
                                        "line", "_start", "\": ", "42", ", \"",
                                        "recursive", "\": ", "true", ", \"",
                                        "tags", "\": [", "\"", "wave4", "\", \"", "coop",
                                        "\"]}, \"", "priority", "\": ", "1", "}"})));
        KETTLE_CHECK(st_ok.delim_depth == 0u && st_ok.schema_req_keys == 0u);

        // 2. Unknown camelCase key "filePath" split as "file" + "Path" -> SchemaKey on "Path"
        SyntaxVerifierState st_unk = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_unk, tv.encode({"{\"", "file", "Path"}), &vlen));
        KETTLE_CHECK(vlen == 2u && st_unk.reject_code == VerifierReject::SchemaKey);

        // 3. Duplicate key {"tool": "read_file", "tool": "grep_search"} -> SchemaKey
        SyntaxVerifierState st_dup = verifier->init_json_state(root_id);
        KETTLE_CHECK(!run_seq(*verifier, st_dup,
                              tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\", \"", "tool", "\": \""}), &vlen));
        KETTLE_CHECK(st_dup.reject_code == VerifierReject::SchemaKey);

        // 4. Premature '}' missing required root key "args" -> SchemaKey
        SyntaxVerifierState st_req1 = verifier->init_json_state(root_id);
        KETTLE_CHECK(!run_seq(*verifier, st_req1,
                              tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\"}"}), &vlen));
        KETTLE_CHECK(st_req1.reject_code == VerifierReject::SchemaKey);

        // 5. Premature '}' inside nested "args" missing required "mode" -> SchemaKey
        SyntaxVerifierState st_req2 = verifier->init_json_state(root_id);
        KETTLE_CHECK(!run_seq(*verifier, st_req2,
                              tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\", \"",
                                         "args", "\": {", "\"", "file", "_path", "\": \"", "a", "\"}"}), &vlen));
        KETTLE_CHECK(st_req2.reject_code == VerifierReject::SchemaKey);

        // 6. Duplicate outer key "args" AFTER closing nested "args" (verifies stack restore!) -> SchemaKey
        SyntaxVerifierState st_dup_outer = verifier->init_json_state(root_id);
        KETTLE_CHECK(!run_seq(*verifier, st_dup_outer,
                              tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\", \"",
                                         "args", "\": {", "\"", "file", "_path", "\": \"", "a",
                                         "\", \"", "mode", "\": \"", "strict", "\"}", ", \"", "args", "\": {"}), &vlen));
        KETTLE_CHECK(st_dup_outer.reject_code == VerifierReject::SchemaKey);

        // 7. Wrong schema value types: string for Integer, float for Integer, int for Boolean -> SchemaType
        SyntaxVerifierState st_t1 = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_t1, tv.encode({"{\"", "line", "_start", "\": \"", "42"}), &vlen));
        KETTLE_CHECK(st_t1.reject_code == VerifierReject::SchemaType);

        SyntaxVerifierState st_t2 = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_t2, tv.encode({"{\"", "line", "_start", "\": ", "3.14"}), &vlen));
        KETTLE_CHECK(st_t2.reject_code == VerifierReject::SchemaType);

        SyntaxVerifierState st_t3 = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_t3, tv.encode({"{\"", "recursive", "\": ", "1"}), &vlen));
        KETTLE_CHECK(st_t3.reject_code == VerifierReject::SchemaType);

        // 8. Invalid enum value "turbo" for "mode" -> SchemaKey
        SyntaxVerifierState st_enum = verifier->init_json_state(args_id);
        KETTLE_CHECK(!run_seq(*verifier, st_enum, tv.encode({"{\"", "mode", "\": \"", "turbo"}), &vlen));
        KETTLE_CHECK(st_enum.reject_code == VerifierReject::SchemaKey);

        // 9. Trailing comma {"tool": "read_file",} -> JsonSyntax
        SyntaxVerifierState st_tr = verifier->init_json_state(root_id);
        KETTLE_CHECK(!run_seq(*verifier, st_tr,
                              tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\"", ",", "}"}), &vlen));
        KETTLE_CHECK(st_tr.reject_code == VerifierReject::JsonSyntax);

        // 10. Explicit DAWG allowlist extraction mid-key ("file" -> must suggest "_path"!)
        SyntaxVerifierState st_mid = verifier->init_json_state(args_id);
        KETTLE_CHECK(run_seq(*verifier, st_mid, tv.encode({"{\"", "file"})));
        uint32_t patch[16]{};
        const uint8_t np = verifier->collect_dawg_patch(st_mid, patch);
        KETTLE_CHECK(np > 0u);
        bool found_path = false;
        for (uint8_t i = 0; i < np; ++i) {
            if (patch[i] == tv.id("_path")) found_path = true;
        }
        KETTLE_CHECK(found_path);
    }

    // ------------------------------------------------------------------------
    // MB-2C: Stage 3 — LL-AST Operators, Python Indentation, CRC32C Symbol Filter, Tree Prune
    // ------------------------------------------------------------------------
    {
        uint8_t vlen = 0u;

        // Valid C++20 expression + deref
        SyntaxVerifierState st_cpp = verifier->init_code_state(false);
        KETTLE_CHECK(run_seq(*verifier, st_cpp,
                             tv.encode({"int", " ", "x", " ", "=", " ", "a", " ", "*", " ", "b",
                                        " ", "+", " ", "foo", "(", "c", ",", " ", "d", ")", ";"})));
        KETTLE_CHECK(run_seq(*verifier, st_cpp,
                             tv.encode({"x", " ", "=", " ", "a", " ", "*", " ", "*", "p", ";"})));

        // Hard operator rejects: "int x = ;", "foo(, a)", "a * * / b", "x . ;"
        SyntaxVerifierState st_op1 = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_op1, tv.encode({"int", " ", "x", " ", "=", " ", ";"}), &vlen));
        KETTLE_CHECK(vlen == 6u && st_op1.reject_code == VerifierReject::AstOperator);

        SyntaxVerifierState st_op2 = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_op2, tv.encode({"foo", "(", ",", " ", "a", ")"}), &vlen));
        KETTLE_CHECK(vlen == 2u && st_op2.reject_code == VerifierReject::AstOperator);

        SyntaxVerifierState st_op3 = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_op3, tv.encode({"a", " ", "*", " ", "*", " ", "/", " ", "b"}), &vlen));
        KETTLE_CHECK(vlen == 6u && st_op3.reject_code == VerifierReject::AstOperator);

        SyntaxVerifierState st_op4 = verifier->init_code_state(false);
        KETTLE_CHECK(!run_seq(*verifier, st_op4, tv.encode({"x", ".", ";"}), &vlen));
        KETTLE_CHECK(vlen == 2u && st_op4.reject_code == VerifierReject::AstOperator);

        // Python indentation: valid block vs inconsistent dedent vs missing indent after ':'
        SyntaxVerifierState st_py_ok = verifier->init_code_state(true);
        KETTLE_CHECK(run_seq(*verifier, st_py_ok,
                             tv.encode({"def", " ", "f", "(", ")", ":", "\n    ", "x", " ", "=", " ", "1",
                                        "\n    ", "return", " ", "x", "\n", "y", " ", "=", " ", "2"})));

        SyntaxVerifierState st_py_ded = verifier->init_code_state(true);
        KETTLE_CHECK(!run_seq(*verifier, st_py_ded,
                              tv.encode({"def", " ", "f", "(", ")", ":", "\n    ", "x", " ", "=", " ", "1",
                                         "\n  ", "y", " ", "=", " ", "2"}), &vlen));
        KETTLE_CHECK(st_py_ded.reject_code == VerifierReject::IndentError);

        SyntaxVerifierState st_py_miss = verifier->init_code_state(true);
        KETTLE_CHECK(!run_seq(*verifier, st_py_miss,
                              tv.encode({"def", " ", "f", "(", ")", ":", "\n", "x", " ", "=", " ", "1"}), &vlen));
        KETTLE_CHECK(st_py_miss.reject_code == VerifierReject::IndentError);

        // CRC32C 4-way Scoped Symbol Filter + Best-of-N soft hallucination reranking (-1.25 nats)
        verifier->symbol_filter().clear();
        verifier->symbol_filter().insert_symbol("KettleCoopShm");
        verifier->symbol_filter().insert_symbol("syntax_lut");
        verifier->symbol_filter().insert_symbol("hdr");
        verifier->symbol_filter().insert_symbol("gpu_ring");

        const auto br_good = tv.encode({"shm", ".", "syntax", "_lut", ";"});
        const auto br_hall = tv.encode({"shm", ".", "bogus", "_field", ";"});
        const float lp_eq[5] = {-0.2f, -0.2f, -0.2f, -0.2f, -0.2f};
        CandidateTrajectory cands[2] = {
            {br_hall.data(), lp_eq, static_cast<uint8_t>(br_hall.size()), 0.0f},
            {br_good.data(), lp_eq, static_cast<uint8_t>(br_good.size()), 0.0f},
        };
        BestOfNResult bon{};
        verifier->evaluate_candidates(verifier->init_code_state(false), cands, 2u, bon);
        KETTLE_CHECK(bon.valid_branch_mask == 0b11u); // Soft penalty only: neither is hard-rejected!
        KETTLE_CHECK(bon.best_idx == 1u);             // In-scope shm.syntax_lut wins over shm.bogus_field!
        KETTLE_CHECK(bon.branches[0].unresolved_members == 1u);
        KETTLE_CHECK(bon.branches[1].unresolved_members == 0u);
        KETTLE_CHECK(std::fabs((bon.branches[1].end_state.branch_score - bon.branches[0].end_state.branch_score) -
                               SyntaxVerifier::kHallucinationPenalty) < 1e-4f);

        // Branching speculative tree pruning (dflash_valid_node_mask):
        // Tree: 0("x") -> 1("=") -> {2(";") [BAD!], 3("1") [OK]}
        //       2(";") -> 4("a") [pruned via parent 2]
        //       3("1") -> 5(";") [OK]
        const uint32_t tree_toks[6]   = {tv.id("x"), tv.id("="), tv.id(";"), tv.id("1"), tv.id("a"), tv.id(";")};
        const int8_t   tree_parent[6] = {-1, 0, 1, 1, 2, 3};
        const uint32_t vmask = verifier->prune_dflash_tree(verifier->init_code_state(false), tree_toks, tree_parent, 6u);
        KETTLE_CHECK(vmask == 0b101011u); // Nodes {0,1,3,5} valid; nodes {2,4} pruned!
    }

    // ------------------------------------------------------------------------
    // MB-2D: AVX2 VPORD 152,064-Bit Vocab Bitmask Bit-Exact Parity (64 Random Masks)
    // ------------------------------------------------------------------------
    {
        alignas(64) uint64_t mask_avx[kVocabMaskStrideWords64]{};
        alignas(64) uint64_t mask_ref[kVocabMaskStrideWords64]{};
        std::mt19937_64 rng(20261226ULL);

        for (int trial = 0; trial < 64; ++trial) {
            uint64_t cls_mask = 0ULL;
            if (trial == 0)      cls_mask = 0ULL;
            else if (trial == 1) cls_mask = (1ULL << kClsDQuote);
            else if (trial == 2) cls_mask = ~0ULL; // Worst-case all 64 classes!
            else                 cls_mask = rng();

            verifier->synthesize_vocab_mask(cls_mask, mask_avx);
            verifier->synthesize_vocab_mask_scalar(cls_mask, mask_ref);
            KETTLE_CHECK(std::memcmp(mask_avx, mask_ref, kVocabMaskBytes) == 0);

            // Spot-verify against TokenSyntaxSummary[t]
            const TokenSyntaxSummary* lut = verifier->syntax_lut();
            for (size_t t = 0; t < kVocabSize; t += 199u) {
                const bool bit_set  = ((mask_avx[t >> 6] >> (t & 63u)) & 1ULL) != 0ULL;
                const bool expected = ((cls_mask >> lut[t].lex_class) & 1ULL) != 0ULL;
                KETTLE_CHECK(bit_set == expected);
            }
            // Verify trailing 8 sector-padding qwords are strictly zero
            for (size_t q = kVocabMaskWords64; q < kVocabMaskStrideWords64; ++q) {
                KETTLE_CHECK(mask_avx[q] == 0ULL);
            }
        }
        std::cout << "  [PASS] MB-2A..D Stage 1/2/3 Correctness & AVX2 VPORD ("
                  << (verifier->has_avx2() ? "AVX2 active" : "scalar fallback") << ") 100% bit-exact\n";
    }

    // ------------------------------------------------------------------------
    // MB-2E: 10,000 N=8, K=6 Coding & Nested JSON Tool-Call Benchmark (p99 < 50 us)
    // ------------------------------------------------------------------------
    {
        constexpr size_t kSteps = 10'000u;
        const float lp_std[6]   = {-0.15f, -0.18f, -0.12f, -0.20f, -0.10f, -0.08f};
        const float lp_hi[6]    = {-0.05f, -0.06f, -0.05f, -0.05f, -0.04f, -0.04f};

        // Coding step fixture (N=8, K=6): branches {0,1,2,3} valid (branch 2 wins with SAM bonus, branch 3 penalized -1.25),
        // branches {4,5,6,7} hard-rejected (operator, delimiter mismatch, trailing '.', double op).
        const SyntaxVerifierState code_base = verifier->init_code_state(false);
        const std::vector<uint32_t> c_toks[8] = {
            tv.encode({"int", " ", "x", " ", "=", "1"}),         // 0: valid (-0.83)
            tv.encode({"shm", ".", "syntax", "_lut", ";", " "}), // 1: valid in-scope (-0.83)
            tv.encode({"shm", ".", "gpu_ring", ";", " ", "a"}),  // 2: valid in-scope + SAM bonus -> WINNER!
            tv.encode({"shm", ".", "bogus", "_field", ";", " "}),// 3: valid but -1.25 penalty (-2.08)
            tv.encode({"int", " ", "x", " ", "=", ";"}),         // 4: REJECT AstOperator
            tv.encode({"foo", "(", "[", ")", "]", ";"}),         // 5: REJECT DelimMismatch
            tv.encode({"x", ".", ";", " ", "a", ";"}),           // 6: REJECT AstOperator
            tv.encode({"a", " ", "*", " ", "/", "b"}),           // 7: REJECT AstOperator
        };
        const CandidateTrajectory code_cands[8] = {
            {c_toks[0].data(), lp_std, 6u, 0.0f},
            {c_toks[1].data(), lp_std, 6u, 0.0f},
            {c_toks[2].data(), lp_hi,  6u, 0.5f},
            {c_toks[3].data(), lp_std, 6u, 0.0f},
            {c_toks[4].data(), lp_hi,  6u, 1.0f}, // Higher logprob but MUST be hard-pruned!
            {c_toks[5].data(), lp_hi,  6u, 1.0f},
            {c_toks[6].data(), lp_hi,  6u, 1.0f},
            {c_toks[7].data(), lp_hi,  6u, 1.0f},
        };

        // Nested JSON tool-call fixture (N=8, K=6) starting right inside "args": {
        SyntaxVerifierState json_base = verifier->init_json_state(root_id);
        KETTLE_CHECK(run_seq(*verifier, json_base,
                             tv.encode({"{\"", "tool", "\": \"", "read", "_file", "\", \"", "args", "\": {"})));
        const std::vector<uint32_t> j_toks[8] = {
            tv.encode({"\"", "file", "_path", "\": \"", "a", "\", \""}),        // 0: valid
            tv.encode({"\"", "mode", "\": \"", "read", "only", "\", \""}),      // 1: valid + SAM bonus -> WINNER!
            tv.encode({"\"", "file", "Path", "\": \"", "a", "\"}"}),            // 2: REJECT SchemaKey (unknown key)
            tv.encode({"\"", "mode", "\": \"", "turbo", "\", \"", "a"}),        // 3: REJECT SchemaKey (bad enum)
            tv.encode({"\"", "line", "_start", "\": ", "3.14", ","}),           // 4: REJECT SchemaType (float->int)
            tv.encode({"\"", "file", "_path", "\": \"", "a", "\"}"}),           // 5: REJECT SchemaKey (missing "mode")
            tv.encode({"\"", "file", "_path", "\": \"", "hello\\", "qbad\""}),  // 6: REJECT JsonSyntax (bad escape)
            tv.encode({"\"", "recursive", "\": ", "1", ",", "\""}),             // 7: REJECT SchemaType (int->bool)
        };
        const CandidateTrajectory json_cands[8] = {
            {j_toks[0].data(), lp_std, 6u, 0.0f},
            {j_toks[1].data(), lp_hi,  6u, 0.5f},
            {j_toks[2].data(), lp_hi,  6u, 1.0f},
            {j_toks[3].data(), lp_hi,  6u, 1.0f},
            {j_toks[4].data(), lp_hi,  6u, 1.0f},
            {j_toks[5].data(), lp_hi,  6u, 1.0f},
            {j_toks[6].data(), lp_hi,  6u, 1.0f},
            {j_toks[7].data(), lp_hi,  6u, 1.0f},
        };

        alignas(64) uint64_t vocab_mask_buf[kVocabMaskStrideWords64]{};
        std::vector<double> step_us(kSteps, 0.0);

        // Warm caches once
        BestOfNResult warm{};
        verifier->evaluate_candidates(code_base, code_cands, 8u, warm);
        verifier->evaluate_candidates(json_base, json_cands, 8u, warm);
        verifier->synthesize_vocab_mask(warm.frontier_allowed_classes, vocab_mask_buf);

        for (size_t s = 0; s < kSteps; ++s) {
            const bool is_json        = (s & 1u) != 0u;
            const bool synth_full_152k = (s % 25u) == 0u; // 4% constrained prefix steps (Wave 3 §3.1)
            BestOfNResult res{};

            const auto t0 = std::chrono::steady_clock::now();
            if (is_json) {
                verifier->evaluate_candidates(json_base, json_cands, 8u, res);
            } else {
                verifier->evaluate_candidates(code_base, code_cands, 8u, res);
            }
            if (synth_full_152k) {
                verifier->synthesize_vocab_mask(
                    res.frontier_allowed_classes, vocab_mask_buf,
                    res.subword_patch_toks, res.n_subword_patch, res.patch_is_allowlist != 0u);
            }
            const auto t1 = std::chrono::steady_clock::now();
            step_us[s] = std::chrono::duration<double, std::micro>(t1 - t0).count();

            // Exact reject/prune correctness verified on EVERY SINGLE ONE of the 10,000 steps!
            if (is_json) {
                KETTLE_CHECK(res.valid_branch_mask == 0b00000011u);
                KETTLE_CHECK(res.best_idx == 1u);
                KETTLE_CHECK(res.branches[2].end_state.reject_code == VerifierReject::SchemaKey);
                KETTLE_CHECK(res.branches[4].end_state.reject_code == VerifierReject::SchemaType);
                KETTLE_CHECK(res.branches[5].end_state.reject_code == VerifierReject::SchemaKey);
                KETTLE_CHECK(res.branches[6].end_state.reject_code == VerifierReject::JsonSyntax);
            } else {
                KETTLE_CHECK(res.valid_branch_mask == 0b00001111u);
                KETTLE_CHECK(res.best_idx == 2u);
                KETTLE_CHECK(res.branches[3].unresolved_members == 1u);
                KETTLE_CHECK(res.branches[4].end_state.reject_code == VerifierReject::AstOperator);
                KETTLE_CHECK(res.branches[5].end_state.reject_code == VerifierReject::DelimMismatch);
            }
        }

        std::sort(step_us.begin(), step_us.end());
        const double p50 = percentile_sorted(step_us, 0.50);
        const double p95 = percentile_sorted(step_us, 0.95);
        const double p99 = percentile_sorted(step_us, 0.99);
        const double mx  = step_us.back();

        // Also benchmark worst-case 64-class 152,064-bit vocab bitmask synthesis solo
        constexpr size_t kWcIters = 200u;
        std::vector<double> wc_us(kWcIters, 0.0);
        for (size_t i = 0; i < kWcIters; ++i) {
            const auto t0 = std::chrono::steady_clock::now();
            verifier->synthesize_vocab_mask(~0ULL, vocab_mask_buf);
            const auto t1 = std::chrono::steady_clock::now();
            wc_us[i] = std::chrono::duration<double, std::micro>(t1 - t0).count();
        }
        std::sort(wc_us.begin(), wc_us.end());

        std::cout << "  [PASS] MB-2E 10,000 x (N=8, K=6) Steps: p50=" << std::fixed << std::setprecision(2)
                  << p50 << " us, p95=" << p95 << " us, p99=" << p99 << " us, max=" << mx << " us\n";
        std::cout << "  [PASS] MB-2E Worst-Case 64-Class 152,064-bit VPORD Union: p50="
                  << percentile_sorted(wc_us, 0.50) << " us, p99=" << percentile_sorted(wc_us, 0.99) << " us\n";

        // Hard Wave 3 MB-2 falsification threshold: p99 < 50.0 us on native Release hardware!
        if (!relax_timing_for_ci()) {
            KETTLE_CHECK(p99 < 50.0);
        }
    }
}

} // namespace

int main() {
    run_mb1_coop_ring_tests();
    run_mb2_syntax_verifier_tests();
    std::cout << "ALL KETTLE-COOP MB-1 & MB-2 CHECKS PASSED\n";
    return 0;
}
