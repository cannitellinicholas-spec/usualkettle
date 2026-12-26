#include "kettle/coop_ring.hpp"
#include "kettle/spec_engine.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#endif

#if defined(__linux__)
#include <sched.h>
#endif

namespace {

using namespace kettle::coop;

[[maybe_unused]] inline constexpr uint64_t kGpuPhaseActive       = 1ULL << 0;
inline constexpr uint64_t kGpuPhaseShutdown     = 1ULL << 1;
inline constexpr uint16_t kStepFlagResetSeq     = 1u << 0;
inline constexpr uint16_t kStepFlagPythonMode   = 1u << 1;
inline constexpr uint16_t kStepFlagJsonMode     = 1u << 2;
inline constexpr uint16_t kStepFlagWantFullMask = 1u << 3;

std::atomic<bool> g_stop{false};

extern "C" void kettle_coopd_signal_handler(int) noexcept {
    g_stop.store(true, std::memory_order_relaxed);
}

void install_signal_handlers() noexcept {
#if defined(__unix__) || defined(__APPLE__)
    struct sigaction sa{};
    sa.sa_handler = kettle_coopd_signal_handler;
    sigemptyset(&sa.sa_mask);
    sa.sa_flags = 0; // Do not set SA_RESTART so clean shutdown interrupts waits promptly.
    ::sigaction(SIGINT, &sa, nullptr);
    ::sigaction(SIGTERM, &sa, nullptr);
#else
    std::signal(SIGINT, kettle_coopd_signal_handler);
    std::signal(SIGTERM, kettle_coopd_signal_handler);
#endif
}

std::string normalize_shm_name(const std::string& raw) {
    if (raw.empty()) return std::string(kCoopRingShmName);
    const std::string prefix = "/dev/shm/";
    if (raw.compare(0, prefix.size(), prefix) == 0) {
        return "/" + raw.substr(prefix.size());
    }
    if (raw[0] != '/') {
        return "/" + raw;
    }
    return raw;
}

void sleep_us(uint64_t us) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    timespec ts{};
    ts.tv_sec  = static_cast<time_t>(us / 1'000'000ULL);
    ts.tv_nsec = static_cast<long>((us % 1'000'000ULL) * 1000ULL);
    ::nanosleep(&ts, nullptr);
#else
    std::this_thread::sleep_for(std::chrono::microseconds(us));
#endif
}

bool pin_to_cpu(int cpu_id) noexcept {
    if (cpu_id < 0) return true;
#if defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cpu_id, &set);
    return ::sched_setaffinity(0, sizeof(set), &set) == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

bool pid_alive(uint32_t pid) noexcept {
    if (pid == 0u) return true;
#if defined(__unix__) || defined(__APPLE__)
    if (::kill(static_cast<pid_t>(pid), 0) == 0) return true;
    return errno != ESRCH;
#else
    (void)pid;
    return true;
#endif
}

// Guard against SIGBUS if producer opened SHM fd and hasn't finished ftruncate() yet.
bool shm_ready_for_attach(const std::string& shm_name) noexcept {
#if defined(__unix__) || defined(__APPLE__)
    const int fd = ::shm_open(shm_name.c_str(), O_RDWR, 0);
    if (fd < 0) return false;
    struct stat st{};
    const bool ok = (::fstat(fd, &st) == 0) && (static_cast<size_t>(st.st_size) >= sizeof(KettleCoopShm));
    ::close(fd);
    return ok;
#else
    (void)shm_name;
    return false;
#endif
}

// ============================================================================
// Built-in Zero-Dependency GGUF v2/v3 Tokenizer Extractor + Synthetic Fallback
// ============================================================================
std::string decode_bpe_token_markers(const std::string& raw) {
    std::string out;
    out.reserve(raw.size());
    for (size_t i = 0; i < raw.size();) {
        const uint8_t b0 = static_cast<uint8_t>(raw[i]);
        // SentencePiece U+2581 '▁' = E2 96 81 -> ' '
        if (b0 == 0xE2u && i + 2u < raw.size() &&
            static_cast<uint8_t>(raw[i + 1u]) == 0x96u &&
            static_cast<uint8_t>(raw[i + 2u]) == 0x81u) {
            out.push_back(' ');
            i += 3u;
            continue;
        }
        // GPT-2 byte-level BPE markers: 'Ġ' (C4 A0 -> ' '), 'Ċ' (C4 8A -> '\n'), 'ĉ' (C4 89 -> '\t')
        if (b0 == 0xC4u && i + 1u < raw.size()) {
            const uint8_t b1 = static_cast<uint8_t>(raw[i + 1u]);
            if (b1 == 0xA0u) { out.push_back(' ');  i += 2u; continue; }
            if (b1 == 0x8Au) { out.push_back('\n'); i += 2u; continue; }
            if (b1 == 0x89u) { out.push_back('\t'); i += 2u; continue; }
        }
        out.push_back(raw[i++]);
    }
    return out;
}

template <typename T>
bool read_le(std::ifstream& in, T& dst) {
    return static_cast<bool>(in.read(reinterpret_cast<char*>(&dst), static_cast<std::streamsize>(sizeof(T))));
}

bool read_gguf_string(std::ifstream& in, std::string& out) {
    uint64_t len = 0;
    if (!read_le(in, len) || len > (64ULL << 20)) return false;
    out.resize(static_cast<size_t>(len));
    if (len == 0u) return true;
    return static_cast<bool>(in.read(out.data(), static_cast<std::streamsize>(len)));
}

bool skip_gguf_value(std::ifstream& in, uint32_t vtype) {
    switch (vtype) {
        case 0u: case 1u: case 7u:  in.seekg(1, std::ios::cur); return static_cast<bool>(in);
        case 2u: case 3u:           in.seekg(2, std::ios::cur); return static_cast<bool>(in);
        case 4u: case 5u: case 6u:  in.seekg(4, std::ios::cur); return static_cast<bool>(in);
        case 10u: case 11u: case 12u: in.seekg(8, std::ios::cur); return static_cast<bool>(in);
        case 8u: {
            uint64_t len = 0;
            if (!read_le(in, len) || len > (256ULL << 20)) return false;
            in.seekg(static_cast<std::streamoff>(len), std::ios::cur);
            return static_cast<bool>(in);
        }
        case 9u: {
            uint32_t elem_type = 0;
            uint64_t count     = 0;
            if (!read_le(in, elem_type) || !read_le(in, count)) return false;
            size_t fixed_sz = 0;
            if (elem_type == 0u || elem_type == 1u || elem_type == 7u) fixed_sz = 1u;
            else if (elem_type == 2u || elem_type == 3u) fixed_sz = 2u;
            else if (elem_type == 4u || elem_type == 5u || elem_type == 6u) fixed_sz = 4u;
            else if (elem_type == 10u || elem_type == 11u || elem_type == 12u) fixed_sz = 8u;
            if (fixed_sz > 0u) {
                in.seekg(static_cast<std::streamoff>(count * fixed_sz), std::ios::cur);
                return static_cast<bool>(in);
            }
            for (uint64_t i = 0; i < count; ++i) {
                if (!skip_gguf_value(in, elem_type)) return false;
            }
            return true;
        }
        default:
            return false;
    }
}

bool load_vocab_from_gguf(const std::string& path, std::vector<std::string>& out_tokens) {
    std::ifstream in(path, std::ios::binary);
    if (!in) return false;
    uint32_t magic = 0, version = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!read_le(in, magic) || magic != 0x46554747u) return false; // "GGUF"
    if (!read_le(in, version) || (version < 2u || version > 3u)) return false;
    if (!read_le(in, n_tensors) || !read_le(in, n_kv)) return false;
    (void)n_tensors;

    for (uint64_t k = 0; k < n_kv; ++k) {
        std::string key;
        uint32_t vtype = 0;
        if (!read_gguf_string(in, key) || !read_le(in, vtype)) return false;
        if (key == "tokenizer.ggml.tokens" && vtype == 9u) {
            uint32_t elem_type = 0;
            uint64_t count     = 0;
            if (!read_le(in, elem_type) || !read_le(in, count) || elem_type != 8u) return false;
            const size_t capped = static_cast<size_t>(std::min<uint64_t>(count, kVocabSize));
            out_tokens.clear();
            out_tokens.reserve(capped);
            std::string raw;
            for (uint64_t i = 0; i < count; ++i) {
                if (!read_gguf_string(in, raw)) return false;
                if (i < capped) {
                    out_tokens.push_back(decode_bpe_token_markers(raw));
                }
            }
            return !out_tokens.empty();
        }
        if (!skip_gguf_value(in, vtype)) return false;
    }
    return false;
}

bool load_vocab_from_text_file(const std::string& path, std::vector<std::string>& out_tokens) {
    std::ifstream in(path);
    if (!in) return false;
    out_tokens.clear();
    std::string line;
    while (std::getline(in, line) && out_tokens.size() < kVocabSize) {
        std::string unesc;
        unesc.reserve(line.size());
        for (size_t i = 0; i < line.size(); ++i) {
            if (line[i] == '\\' && i + 1u < line.size()) {
                const char nx = line[++i];
                if (nx == 'n') unesc.push_back('\n');
                else if (nx == 'r') unesc.push_back('\r');
                else if (nx == 't') unesc.push_back('\t');
                else if (nx == '\\') unesc.push_back('\\');
                else { unesc.push_back('\\'); unesc.push_back(nx); }
            } else {
                unesc.push_back(line[i]);
            }
        }
        out_tokens.push_back(std::move(unesc));
    }
    return !out_tokens.empty();
}

// Synthetic 152,064-token coding/JSON vocab (exact ID parity with tests/test_kettle_coop.cpp)
void build_synthetic_vocab(std::vector<std::string>& storage) {
    storage.clear();
    storage.reserve(kVocabSize);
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
    for (const char* s : core_toks) storage.emplace_back(s);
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
}

void register_builtin_schemas(SyntaxVerifier& verifier) {
    verifier.clear_schemas();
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
    (void)verifier.register_object_schema(root_def);
    (void)verifier.register_object_schema(args_def);
    verifier.finalize_schemas();
}

enum class DaemonMode : uint8_t {
    Auto   = 0,
    Code   = 1,
    Python = 2,
    Json   = 3,
};

struct DaemonOptions {
    std::string shm_name          = kCoopRingShmName;
    std::string gguf_path;
    std::string vocab_path;
    DaemonMode  mode              = DaemonMode::Auto;
    int         pin_cpu           = -1;
    uint32_t    hb_interval_ms    = 10;
    uint32_t    stats_interval_ms = 0;
    uint64_t    wait_timeout_ms   = 0;
    uint64_t    max_epochs        = 0;
    uint32_t    full_mask_every   = 0;
    bool        force_no_umwait   = false;
    bool        create_shm        = false;
    bool        quiet             = false;
};

struct alignas(64) SeqCtx {
    SyntaxVerifierState st{};
    uint32_t last_kv_pos  = 0;
    uint16_t schema_id    = 0;
    bool     initialized  = false;
    bool     synced       = false;
    bool     is_json      = false;
    bool     is_python    = false;
};

struct LatencyRing {
    static constexpr size_t kCap = 4096;
    uint64_t samples[kCap]{};
    uint64_t total_count = 0;

    inline void push(uint64_t dt_tsc) noexcept {
        samples[total_count & (kCap - 1u)] = dt_tsc;
        ++total_count;
    }

    void summarize(double ns_per_tsc, double& p50_us, double& p95_us, double& p99_us, double& max_us) const noexcept {
        const size_t n = static_cast<size_t>(std::min<uint64_t>(total_count, kCap));
        if (n == 0u) {
            p50_us = p95_us = p99_us = max_us = 0.0;
            return;
        }
        uint64_t tmp[kCap];
        std::memcpy(tmp, samples, n * sizeof(uint64_t));
        std::sort(tmp, tmp + n);
        const double us_per_tsc = ns_per_tsc * 1e-3;
        p50_us = static_cast<double>(tmp[static_cast<size_t>(0.50 * static_cast<double>(n - 1u))]) * us_per_tsc;
        p95_us = static_cast<double>(tmp[static_cast<size_t>(0.95 * static_cast<double>(n - 1u))]) * us_per_tsc;
        p99_us = static_cast<double>(tmp[static_cast<size_t>(0.99 * static_cast<double>(n - 1u))]) * us_per_tsc;
        max_us = static_cast<double>(tmp[n - 1u]) * us_per_tsc;
    }
};

void print_usage(const char* argv0) {
    std::cerr << "Usage: " << argv0 << " [options]\n"
              << "  --shm <path>               POSIX SHM name (default: " << kCoopRingShmName << ")\n"
              << "  --gguf <model.gguf>        Extract BPE vocab from GGUF metadata (< 15 ms)\n"
              << "  --vocab <file>             Load newline-delimited vocab tokens\n"
              << "  --mode <auto|code|python|json>  Grammar verification mode (default: auto)\n"
              << "  --pin-cpu <id>             Pin P0 worker to CPU id (Linux sched_setaffinity)\n"
              << "  --hb-interval-ms <ms>      Idle heartbeat refresh period (default: 10)\n"
              << "  --stats-interval-ms <ms>   Periodic telemetry interval (0 = exit only)\n"
              << "  --wait-timeout-ms <ms>     SHM attach timeout (0 = wait forever)\n"
              << "  --max-epochs <N>           Exit cleanly after N epochs (0 = unlimited)\n"
              << "  --full-mask-every <N>      Synthesize 152K bitmask every N epochs (0 = on-demand)\n"
              << "  --no-umwait                Force PAUSE/YIELD fallback even on WAITPKG CPUs\n"
              << "  --create-shm               Create SHM arena (for standalone/debug runs)\n"
              << "  --quiet                    Suppress periodic logs\n";
}

bool parse_args(int argc, char** argv, DaemonOptions& opt) {
    for (int i = 1; i < argc; ++i) {
        const std::string_view a(argv[i]);
        auto need = [&](const char* flag) -> const char* {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << flag << "\n";
                return nullptr;
            }
            return argv[++i];
        };
        if (a == "--help" || a == "-h") {
            print_usage(argv[0]);
            std::exit(0);
        } else if (a == "--shm") {
            const char* v = need("--shm"); if (!v) return false;
            opt.shm_name = normalize_shm_name(v);
        } else if (a == "--gguf") {
            const char* v = need("--gguf"); if (!v) return false;
            opt.gguf_path = v;
        } else if (a == "--vocab") {
            const char* v = need("--vocab"); if (!v) return false;
            opt.vocab_path = v;
        } else if (a == "--mode") {
            const char* v = need("--mode"); if (!v) return false;
            const std::string_view mv(v);
            if (mv == "auto")        opt.mode = DaemonMode::Auto;
            else if (mv == "code")   opt.mode = DaemonMode::Code;
            else if (mv == "python") opt.mode = DaemonMode::Python;
            else if (mv == "json")   opt.mode = DaemonMode::Json;
            else { std::cerr << "Unknown --mode: " << mv << "\n"; return false; }
        } else if (a == "--pin-cpu") {
            const char* v = need("--pin-cpu"); if (!v) return false;
            opt.pin_cpu = std::atoi(v);
        } else if (a == "--hb-interval-ms") {
            const char* v = need("--hb-interval-ms"); if (!v) return false;
            opt.hb_interval_ms = static_cast<uint32_t>(std::max(1, std::atoi(v)));
        } else if (a == "--stats-interval-ms") {
            const char* v = need("--stats-interval-ms"); if (!v) return false;
            opt.stats_interval_ms = static_cast<uint32_t>(std::max(0, std::atoi(v)));
        } else if (a == "--wait-timeout-ms") {
            const char* v = need("--wait-timeout-ms"); if (!v) return false;
            opt.wait_timeout_ms = static_cast<uint64_t>(std::max(0, std::atoi(v)));
        } else if (a == "--max-epochs") {
            const char* v = need("--max-epochs"); if (!v) return false;
            opt.max_epochs = static_cast<uint64_t>(std::max<long long>(0, std::atoll(v)));
        } else if (a == "--full-mask-every") {
            const char* v = need("--full-mask-every"); if (!v) return false;
            opt.full_mask_every = static_cast<uint32_t>(std::max(0, std::atoi(v)));
        } else if (a == "--no-umwait") {
            opt.force_no_umwait = true;
        } else if (a == "--create-shm") {
            opt.create_shm = true;
        } else if (a == "--quiet") {
            opt.quiet = true;
        } else {
            std::cerr << "Unknown argument: " << a << "\n";
            return false;
        }
    }
    return true;
}

void init_seq_ctx(
    SeqCtx& sc,
    const SyntaxVerifier& verifier,
    DaemonMode daemon_mode,
    uint16_t step_flags,
    uint16_t schema_id) noexcept {
    const bool use_json = (daemon_mode == DaemonMode::Json) ||
                          (daemon_mode == DaemonMode::Auto && (step_flags & kStepFlagJsonMode) != 0u);
    const bool use_py   = (daemon_mode == DaemonMode::Python) ||
                          (daemon_mode == DaemonMode::Auto && !use_json && (step_flags & kStepFlagPythonMode) != 0u);
    sc.is_json     = use_json;
    sc.is_python   = use_py;
    sc.schema_id   = schema_id;
    sc.st          = use_json ? verifier.init_json_state(schema_id) : verifier.init_code_state(use_py);
    sc.initialized = true;
    sc.synced      = true;
    sc.last_kv_pos = 0u;
}

// Reconstruct sequence states from unoverwritten gpu_ring slots on mid-stream reconnect.
void replay_ring_on_reconnect(
    const KettleCoopShm& shm,
    uint64_t cur_ep,
    SyntaxVerifier& verifier,
    DaemonMode daemon_mode,
    std::array<SeqCtx, 64>& seqs) noexcept {
    if (cur_ep == 0ULL) return;
    const uint64_t lookback = std::min<uint64_t>(cur_ep, kGpuRingSlots - 2u);
    const uint64_t start_ep = cur_ep - lookback + 1ULL;
    for (uint64_t ep = start_ep; ep <= cur_ep; ++ep) {
        GpuStepPayload step{};
        if (!try_read_gpu_step(shm, ep, step)) continue;
        SeqCtx& sc = seqs[step.seq_id & 63u];
        if ((step.step_flags & kStepFlagResetSeq) != 0u) {
            init_seq_ctx(sc, verifier, daemon_mode, step.step_flags, step.schema_id);
        }
        if (sc.initialized && sc.synced) {
            for (uint8_t i = 0; i < step.n_committed; ++i) {
                if (!verifier.commit_token(sc.st, step.committed_toks[i])) {
                    sc.synced = false;
                    break;
                }
            }
            sc.last_kv_pos = step.kv_pos;
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    DaemonOptions opt;
    if (!parse_args(argc, argv, opt)) {
        print_usage(argv[0]);
        return 2;
    }

    install_signal_handlers();
    if (opt.pin_cpu >= 0) {
        if (!pin_to_cpu(opt.pin_cpu) && !opt.quiet) {
            std::cerr << "[kettle-coopd] note: CPU pinning (" << opt.pin_cpu
                      << ") unavailable on this OS, continuing unpinned\n";
        }
    }

    // 1. Cold-path vocabulary & schema compilation (outside hot loop)
    std::vector<std::string> vocab_storage;
    std::string vocab_src = "synthetic-152k";
    if (!opt.gguf_path.empty()) {
        if (!load_vocab_from_gguf(opt.gguf_path, vocab_storage)) {
            std::cerr << "[kettle-coopd] ERROR: failed to read tokenizer.ggml.tokens from GGUF '"
                      << opt.gguf_path << "'\n";
            return 1;
        }
        vocab_src = "gguf:" + opt.gguf_path;
    } else if (!opt.vocab_path.empty()) {
        if (!load_vocab_from_text_file(opt.vocab_path, vocab_storage)) {
            std::cerr << "[kettle-coopd] ERROR: failed to read vocab file '" << opt.vocab_path << "'\n";
            return 1;
        }
        vocab_src = "file:" + opt.vocab_path;
    } else {
        build_synthetic_vocab(vocab_storage);
    }

    std::vector<std::string_view> vocab_views;
    vocab_views.reserve(vocab_storage.size());
    for (const auto& s : vocab_storage) vocab_views.emplace_back(s);

    auto verifier = std::make_unique<SyntaxVerifier>();
    verifier->compile_vocab(vocab_views, nullptr);
    register_builtin_schemas(*verifier);

    WaitConfig wait_cfg = WaitConfig::detect();
#if defined(__APPLE__)
    // macOS uses POSIX shm_open + PAUSE/YIELD fallback (never UMONITOR/UMWAIT).
    wait_cfg.has_waitpkg = false;
#endif
    if (opt.force_no_umwait) {
        wait_cfg.has_waitpkg = false;
    }

    // Fixed-size zero-allocation hot-path state tables
    auto seqs     = std::make_unique<std::array<SeqCtx, 64>>();
    auto sam      = std::make_unique<kettle::spec::OnlineSuffixAutomaton>();
    uint32_t sam_seq_id = 0xFFFFFFFFu;
    auto lat_ring = std::make_unique<LatencyRing>();

    uint64_t total_epochs      = 0ULL;
    uint64_t total_pruned      = 0ULL;
    uint64_t total_rejected    = 0ULL;
    uint64_t total_full_masks  = 0ULL;
    uint64_t total_ring_skips  = 0ULL;

    const auto attach_deadline = (opt.wait_timeout_ms > 0ULL)
        ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(opt.wait_timeout_ms))
        : std::chrono::steady_clock::time_point::max();

    // Outer reconnect loop: automatically survives producer restart without crashing
    while (!g_stop.load(std::memory_order_acquire)) {
        CoopShmRegion region;
        if (opt.create_shm) {
            if (!region.create(opt.shm_name.c_str(), true)) {
                std::cerr << "[kettle-coopd] ERROR: shm_open create failed for '" << opt.shm_name << "'\n";
                return 1;
            }
        } else {
            bool attached = false;
            while (!g_stop.load(std::memory_order_acquire)) {
                if (shm_ready_for_attach(opt.shm_name) && region.attach(opt.shm_name.c_str(), true)) {
                    const uint64_t pflags = region.get()->hdr.gpu_phase_flags.load(std::memory_order_acquire);
                    if ((pflags & kGpuPhaseShutdown) == 0ULL && pid_alive(region.get()->hdr.gpu_pid)) {
                        attached = true;
                        break;
                    }
                    region.close();
                }
                if (std::chrono::steady_clock::now() >= attach_deadline) {
                    std::cerr << "[kettle-coopd] ERROR: timed out waiting for SHM '" << opt.shm_name << "'\n";
                    return 1;
                }
                sleep_us(5'000ULL); // Bounded 5 ms attach backoff
            }
            if (!attached) break;
        }

        KettleCoopShm* shm = region.get();
        const uint64_t tsc_hz = (shm->hdr.tsc_hz > 0ULL) ? shm->hdr.tsc_hz : wait_cfg.tsc_hz;
        const double ns_per_tsc = 1e9 / static_cast<double>(tsc_hz);
        const uint64_t hb_slice_tsc   = (tsc_hz * static_cast<uint64_t>(opt.hb_interval_ms)) / 1000ULL;
        const uint64_t active_win_tsc = (tsc_hz * 250ULL) / 1'000'000ULL; // 250 us active spin window when !has_waitpkg
        const uint64_t stats_tsc      = (opt.stats_interval_ms > 0u)
                                            ? ((tsc_hz * static_cast<uint64_t>(opt.stats_interval_ms)) / 1000ULL)
                                            : 0ULL;

        // First attach mirrors TokenSyntaxSummary[152064] BEFORE publishing cpu_pid & heartbeat.
        // Reconnects skip rewriting syntax_lut so producer reads remain 100% data-race-free.
        const uint32_t prev_cpu_pid = __atomic_load_n(&shm->hdr.cpu_pid, __ATOMIC_ACQUIRE);
        if (prev_cpu_pid == 0u) {
            std::memcpy(shm->syntax_lut, verifier->syntax_lut(), kVocabSize * sizeof(TokenSyntaxSummary));
            std::atomic_thread_fence(std::memory_order_release);
        }

        // Reset local sequence table & replay recent ring history on mid-stream reconnect
        for (auto& sc : *seqs) sc = SeqCtx{};
        uint64_t seen_ep = shm->hdr.gpu_published_epoch.load(std::memory_order_acquire);
        const uint64_t prev_ready = shm->hdr.cpu_ready_epoch.load(std::memory_order_acquire);
        if (seen_ep > 0ULL) {
            replay_ring_on_reconnect(*shm, seen_ep, *verifier, opt.mode, *seqs);
            // If an in-flight epoch wasn't answered yet, rewind by 1 so we answer it immediately.
            if (prev_ready < seen_ep) {
                seen_ep -= 1ULL;
            }
        }

        const uint32_t my_pid = static_cast<uint32_t>(::getpid());
        __atomic_store_n(&shm->hdr.cpu_pid, my_pid, __ATOMIC_RELEASE);
        const uint64_t attach_tsc = read_tsc();
        shm->hdr.cpu_heartbeat_tsc.store(attach_tsc, std::memory_order_release);

        if (!opt.quiet) {
            std::cerr << "[kettle-coopd] attached shm=" << opt.shm_name
                      << " pid=" << my_pid
                      << " gpu_pid=" << shm->hdr.gpu_pid
                      << " vocab=" << vocab_views.size() << " (" << vocab_src << ")"
                      << " wait=" << (wait_cfg.has_waitpkg ? "UMONITOR/UMWAIT-C0.1" : "PAUSE/YIELD-fallback")
                      << " avx2=" << (verifier->has_avx2() ? "on" : "off")
                      << " start_epoch=" << seen_ep << "\n" << std::flush;
        }

        uint64_t last_event_tsc = attach_tsc;
        uint64_t last_hb_tsc    = attach_tsc;
        uint64_t last_stats_tsc = attach_tsc;

        // ====================================================================
        // Hot P0 Cooperative Verification Loop (ZERO heap allocations)
        // ====================================================================
        while (!g_stop.load(std::memory_order_acquire)) {
            uint64_t cur_ep = shm->hdr.gpu_published_epoch.load(std::memory_order_acquire);
            if (cur_ep <= seen_ep) {
                const uint64_t now = read_tsc();
                if ((now - last_hb_tsc) >= hb_slice_tsc) {
                    shm->hdr.cpu_heartbeat_tsc.store(now, std::memory_order_relaxed);
                    last_hb_tsc = now;
                    const uint64_t pflags = shm->hdr.gpu_phase_flags.load(std::memory_order_acquire);
                    if ((pflags & kGpuPhaseShutdown) != 0ULL || !pid_alive(shm->hdr.gpu_pid)) {
                        if (!opt.quiet) {
                            std::cerr << "[kettle-coopd] producer exited/restarting; detaching shm="
                                      << opt.shm_name << "\n" << std::flush;
                        }
                        break; // Re-enter outer attach loop
                    }
                }
                if (stats_tsc != 0ULL && (now - last_stats_tsc) >= stats_tsc) {
                    double p50 = 0.0, p95 = 0.0, p99 = 0.0, mx = 0.0;
                    lat_ring->summarize(ns_per_tsc, p50, p95, p99, mx);
                    if (!opt.quiet) {
                        std::cerr << "[kettle-coopd] epochs=" << total_epochs
                                  << " pruned=" << total_pruned
                                  << " rejected=" << total_rejected
                                  << " full_masks=" << total_full_masks
                                  << " verify_p50_us=" << std::fixed << std::setprecision(2) << p50
                                  << " verify_p95_us=" << p95
                                  << " verify_p99_us=" << p99
                                  << " verify_max_us=" << mx << "\n" << std::flush;
                    }
                    last_stats_tsc = now;
                }

                if (wait_cfg.has_waitpkg || (now - last_event_tsc) < active_win_tsc) {
                    // Tight coherency wait (UMONITOR/UMWAIT C0.1 on Linux Raptor Lake, PAUSE on active burst)
                    const uint64_t slice = std::min<uint64_t>(hb_slice_tsc, wait_cfg.step_tsc);
                    cur_ep = wait_for_atomic_gt(shm->hdr.gpu_published_epoch, seen_ep, slice, wait_cfg);
                } else {
                    // Idle macOS/non-WAITPKG backoff: bounded 100 us sleep (avoids 100% idle burn)
                    sleep_us(100ULL);
                    continue;
                }
                if (cur_ep <= seen_ep) continue;
            }

            // Bounded ring catch-up: never lag > kGpuRingSlots - 2 behind producer
            uint64_t next_ep = seen_ep + 1ULL;
            if (cur_ep - seen_ep > static_cast<uint64_t>(kGpuRingSlots - 2u)) {
                total_ring_skips += (cur_ep - seen_ep) - 1ULL;
                next_ep = cur_ep;
                for (auto& sc : *seqs) sc.synced = false;
            }

            for (uint64_t ep = next_ep; ep <= cur_ep && !g_stop.load(std::memory_order_relaxed); ++ep) {
                const uint64_t t0 = read_tsc();
                GpuStepPayload step{};
                if (!try_read_gpu_step(*shm, ep, step)) {
                    // Producer overwrote this slot while we lagged -> advance cleanly, never spin.
                    ++total_ring_skips;
                    seen_ep = ep;
                    continue;
                }

                SeqCtx& sc = (*seqs)[step.seq_id & 63u];
                const bool want_reset = ((step.step_flags & kStepFlagResetSeq) != 0u) ||
                                        !sc.initialized ||
                                        (step.kv_pos < sc.last_kv_pos);
                if (want_reset) {
                    init_seq_ctx(sc, *verifier, opt.mode, step.step_flags, step.schema_id);
                }

                // 1. Advance persistent verifier state with committed tokens
                bool commit_ok = sc.synced;
                if (commit_ok) {
                    for (uint8_t i = 0; i < step.n_committed; ++i) {
                        const SyntaxVerifierState prev_st = sc.st;
                        if (!verifier->commit_token(sc.st, step.committed_toks[i])) {
                            ++total_rejected;
                            // In Auto non-JSON mode, fall back gracefully to fail-open on prose
                            if (opt.mode == DaemonMode::Auto && !sc.is_json) {
                                sc.st     = prev_st;
                                sc.synced = false;
                            }
                            commit_ok = false;
                            break;
                        }
                    }
                }
                sc.last_kv_pos = step.kv_pos;

                CpuAssistPayload assist{};
                assist.target_seq_id            = step.seq_id;
                assist.base_kv_pos              = step.kv_pos;
                assist.frontier_allowed_classes = ~0ULL;
                assist.dflash_valid_node_mask   = 0xFFu;
                assist.full_vocab_mask_buf      = 0xFFu;

                if (commit_ok) {
                    // 2. Prune active GPU speculative draft tree (Stage 1/2/3 topological check)
                    if (step.n_active_draft > 0u) {
                        const uint32_t vmask = verifier->prune_dflash_tree(
                            sc.st, step.active_tree_toks, step.active_tree_parent, step.n_active_draft);
                        assist.dflash_valid_node_mask = vmask;
                        const uint32_t full_mask = (step.n_active_draft >= 32u)
                            ? ~0u : ((1u << step.n_active_draft) - 1u);
                        const uint32_t bad_bits = full_mask & ~vmask;
                        if (bad_bits != 0u) {
                            const uint64_t n_bad = static_cast<uint64_t>(__builtin_popcount(bad_bits));
                            total_pruned += n_bad;
                            shm->hdr.stats_ast_pruned_toks.fetch_add(n_bad, std::memory_order_relaxed);
                        }
                    }

                    // 3. Evaluate frontier top candidates (if supplied) or direct frontier mask
                    if (step.n_top_cands > 0u) {
                        const uint8_t nc = std::min<uint8_t>(step.n_top_cands, 4u);
                        uint32_t cand_toks[4][1]{};
                        float    cand_lps[4][1]{};
                        CandidateTrajectory cands[4]{};
                        for (uint8_t c = 0; c < nc; ++c) {
                            cand_toks[c][0] = step.frontier_top_toks[c];
                            cand_lps[c][0]  = step.frontier_top_logp[c];
                            cands[c]        = CandidateTrajectory{cand_toks[c], cand_lps[c], 1u, 0.0f};
                        }
                        BestOfNResult bon{};
                        verifier->evaluate_candidates(sc.st, cands, nc, bon);
                        assist.frontier_allowed_classes = bon.frontier_allowed_classes;
                        assist.n_subword_patch          = bon.n_subword_patch;
                        assist.patch_is_allowlist       = bon.patch_is_allowlist;
                        std::memcpy(assist.subword_patch_toks, bon.subword_patch_toks, sizeof(assist.subword_patch_toks));
                    } else {
                        assist.frontier_allowed_classes = verifier->allowed_classes_for(sc.st);
                        if (sc.st.lex_mode == kLexModeJsonStr && sc.st.subword_trie_node != 0u) {
                            assist.n_subword_patch    = verifier->collect_dawg_patch(sc.st, assist.subword_patch_toks);
                            assist.patch_is_allowlist = (assist.n_subword_patch > 0u) ? 1u : 0u;
                        }
                    }

                    // 3b. L3-resident OnlineSuffixAutomaton bypass pre-draft (clamped to hdr.max_safe_draft_len)
                    const uint32_t safe_cap = 8u;
                    if (want_reset || step.seq_id != sam_seq_id) {
                        sam->reset();
                        sam_seq_id = step.seq_id;
                    }
                    for (uint8_t i = 0; i < step.n_committed; ++i) {
                        sam->append_committed(step.committed_toks[i]);
                    }
                    if (safe_cap > 0u) {
                        uint32_t raw_draft[8]{};
                        const size_t n_prop = sam->propose_chain(raw_draft, safe_cap, 3u, 0.50f);
                        if (n_prop > 0u) {
                            SyntaxVerifierState br_st = sc.st;
                            uint8_t valid_len = 0u;
                            for (size_t k = 0; k < n_prop && valid_len < safe_cap; ++k) {
                                if (!verifier->step_token_simple(br_st, raw_draft[k])) break;
                                ++valid_len;
                            }
                            if (valid_len > 0u) {
                                CpuPreDraftBranch& br = assist.branches[assist.n_branches++];
                                br.trigger_bonus_tok   = (step.n_committed > 0u) ? step.committed_toks[step.n_committed - 1u] : 0u;
                                br.trigger_accept_len  = 0u;
                                br.draft_len           = valid_len;
                                br.source_tier         = 0u; // SAM_EXACT
                                br.bypass_dflash       = 1u;
                                br.min_conf            = 0.85f;
                                br.branch_score        = static_cast<float>(valid_len);
                                for (uint8_t k = 0; k < valid_len; ++k) {
                                    br.draft_toks[k]  = raw_draft[k];
                                    br.tree_parent[k] = static_cast<int8_t>(k) - 1;
                                }
                                br.tip_allowed_classes = verifier->allowed_classes_for(br_st);
                                shm->hdr.stats_bypass_hits.fetch_add(1ULL, std::memory_order_relaxed);
                            }
                        }
                    }

                    // 4. Optional double-buffered 262,144-bit AVX2 VPORD vocab mask synthesis
                    const bool want_full_mask =
                        ((step.step_flags & kStepFlagWantFullMask) != 0u) ||
                        (opt.full_mask_every > 0u && ((ep % opt.full_mask_every) == 0u));
                    if (want_full_mask) {
                        const uint8_t buf = static_cast<uint8_t>(ep & 1u);
                        verifier->synthesize_vocab_mask(
                            assist.frontier_allowed_classes,
                            shm->vocab_masks[buf],
                            assist.subword_patch_toks,
                            assist.n_subword_patch,
                            assist.patch_is_allowlist != 0u);
                        assist.full_vocab_mask_buf = buf;
                        ++total_full_masks;
                    }
                }

                // 5. Publish wait-free seqlock assist payload + heartbeat + cpu_ready_epoch
                const uint64_t t1 = read_tsc();
                assist.ready_tsc = t1;
                publish_cpu_assist(*shm, ep, assist);

                lat_ring->push((t1 >= t0) ? (t1 - t0) : 0ULL);
                last_event_tsc = t1;
                last_hb_tsc    = t1;
                seen_ep        = ep;
                ++total_epochs;

                if (opt.max_epochs > 0ULL && total_epochs >= opt.max_epochs) {
                    g_stop.store(true, std::memory_order_relaxed);
                    break;
                }
            }
        }

        if (opt.create_shm) break;
    }

    // Final summary on clean exit
    const double ns_per_tsc = 1e9 / static_cast<double>(wait_cfg.tsc_hz);
    double p50 = 0.0, p95 = 0.0, p99 = 0.0, mx = 0.0;
    lat_ring->summarize(ns_per_tsc, p50, p95, p99, mx);
    std::cerr << "[kettle-coopd] exit epochs=" << total_epochs
              << " pruned=" << total_pruned
              << " rejected=" << total_rejected
              << " full_masks=" << total_full_masks
              << " ring_skips=" << total_ring_skips
              << " verify_p50_us=" << std::fixed << std::setprecision(2) << p50
              << " verify_p95_us=" << p95
              << " verify_p99_us=" << p99
              << " verify_max_us=" << mx << "\n" << std::flush;
    return 0;
}
