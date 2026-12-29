#pragma once

// Optional incremental syntax checks for model output. After finish(), a
// clean stream still needs semantic validation before any tool is invoked.
// JSON supports a limited object schema, integer syntax and string enums.
// Delimiter and repetition checks are heuristics. Key deduplication uses
// bounded hashes, so use a full parser downstream for authoritative checks.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace kettle::guard {

enum class GuardMode : uint8_t {
    StrictJson         = 0, // Entire stream must be a single valid RFC 8259 JSON value
    ProseWithToolCalls = 1, // Free multilingual prose + <tool_call>{...}</tool_call> JSON framing
    CodeDelimOnly      = 2, // Balanced code delimiters (string/comment-aware) + UTF-8 + repetition
    MarkdownFencedJson = 3, // Optional ```json\n ... \n``` fence around a strict RFC 8259 JSON value
};

// Actions for the consumer of a stream.
enum class GuardAction : uint8_t {
    Allow           = 0, // Prefix-valid (or disabled bypass)
    FlagSyntax      = 1, // Latched hard UTF-8 / RFC 8259 / schema / framing error
    FlagRepetition  = 2, // Latched degeneration/repetition loop trigger (configurable policy)
    HandoffSemantic = 3, // Syntactically valid complete stream; MUST run semantic check downstream
};

enum class GuardVerdict : uint8_t {
    BypassedDisabled              = 0, // Config enabled == false (off-by-default)
    InProgress                    = 1, // Stream valid so far, not finished yet
    SyntaxValidNeedsSemanticCheck = 2, // Syntactically clean; MUST hand off to semantic verifier
    AbortedUtf8                   = 3, // Invalid / overlong / surrogate / truncated UTF-8
    AbortedJsonSyntax             = 4, // RFC 8259 JSON syntax or escape violation
    AbortedSchema                 = 5, // Unknown/duplicate/missing-required key, bad type, or bad enum
    AbortedToolCallFraming        = 6, // Unclosed <tool_call> or stray data before </tool_call>
    AbortedRepetition             = 7, // Character-run or periodic n-gram degeneration loop
    AbortedDelimMismatch          = 8, // Unmatched/mismatched delimiter in CodeDelimOnly mode
    AbortedTruncatedEof           = 9, // Incomplete JSON/string/escape at stream end
};

inline const char* verdict_name(GuardVerdict v) noexcept {
    switch (v) {
        case GuardVerdict::BypassedDisabled:              return "BYPASSED_DISABLED";
        case GuardVerdict::InProgress:                    return "IN_PROGRESS";
        case GuardVerdict::SyntaxValidNeedsSemanticCheck: return "SYNTAX_VALID_NEEDS_SEMANTIC_CHECK";
        case GuardVerdict::AbortedUtf8:                   return "ABORTED_UTF8";
        case GuardVerdict::AbortedJsonSyntax:             return "ABORTED_JSON_SYNTAX";
        case GuardVerdict::AbortedSchema:                 return "ABORTED_SCHEMA";
        case GuardVerdict::AbortedToolCallFraming:        return "ABORTED_TOOL_CALL_FRAMING";
        case GuardVerdict::AbortedRepetition:             return "ABORTED_REPETITION";
        case GuardVerdict::AbortedDelimMismatch:          return "ABORTED_DELIM_MISMATCH";
        case GuardVerdict::AbortedTruncatedEof:           return "ABORTED_TRUNCATED_EOF";
    }
    return "UNKNOWN";
}

inline const char* action_name(GuardAction a) noexcept {
    switch (a) {
        case GuardAction::Allow:           return "ALLOW";
        case GuardAction::FlagSyntax:      return "FLAG_SYNTAX";
        case GuardAction::FlagRepetition:  return "FLAG_REPETITION";
        case GuardAction::HandoffSemantic: return "HANDOFF_SEMANTIC";
    }
    return "UNKNOWN";
}

inline GuardAction verdict_to_action(GuardVerdict v) noexcept {
    switch (v) {
        case GuardVerdict::BypassedDisabled:
        case GuardVerdict::InProgress:
            return GuardAction::Allow;
        case GuardVerdict::SyntaxValidNeedsSemanticCheck:
            return GuardAction::HandoffSemantic;
        case GuardVerdict::AbortedRepetition:
            return GuardAction::FlagRepetition;
        default:
            return GuardAction::FlagSyntax;
    }
}

enum class GuardJsonType : uint8_t {
    Any        = 0,
    String     = 1,
    Integer    = 2,
    Number     = 3,
    Boolean    = 4,
    Null       = 5,
    Object     = 6,
    Array      = 7,
    EnumString = 8,
};

struct GuardPropDef {
    std::string              name;
    GuardJsonType            val_type     = GuardJsonType::Any;
    GuardJsonType            elem_type    = GuardJsonType::Any;
    bool                     required     = false;
    int                      child_obj_id = -1;
    std::vector<std::string> enum_values;
};

struct GuardObjectSchema {
    bool                      allow_additional = true;
    std::vector<GuardPropDef> properties;
};

struct StreamingGuardConfig {
    bool      enabled                  = false; // Disabled until explicitly enabled
    GuardMode mode                     = GuardMode::ProseWithToolCalls;
    bool      validate_utf8            = true;
    bool      detect_repetition        = true;
    bool      repetition_is_handoff    = false; // If true, repetition yields HANDOFF_SEMANTIC instead of aborting as syntax
    bool      reject_duplicate_keys    = true;
    bool      allow_hash_comments      = true;  // Handle Python/Shell/C-preproc '#' line comments in CodeDelimOnly
    bool      abort_on_dedup_overflow  = false; // If true, abort when object exceeds 64 distinct keys; else flag status.key_dedup_overflow
    uint32_t  max_nesting_depth        = 64;
    uint32_t  max_char_run             = 16;    // Non-formatting identical UTF-8 codepoints
    uint32_t  max_fmt_char_run         = 64;    // Formatting chars (' ', '-', '=', '_', '*', '#', '|', '0'..'9')
    uint32_t  min_cycle_repeats        = 8;     // Consecutive identical period-p repeats (p in 2..64 bytes)
    uint32_t  min_cycle_bytes          = 32;    // Minimum total repeated span in bytes
    int       root_schema_id           = -1;    // -1 => schemaless open RFC 8259 JSON
};

struct GuardStatus {
    GuardVerdict verdict                = GuardVerdict::InProgress;
    GuardAction  action                 = GuardAction::Allow;
    bool         aborted                = false;
    bool         handoff_to_semantic    = false; // Check aborted too when repetition_is_handoff is enabled
    uint64_t     bytes_processed        = 0;
    uint64_t     chunks_processed       = 0;
    uint64_t     codepoints_processed   = 0;
    uint64_t     abort_byte_offset      = 0;
    uint64_t     abort_chunk_index      = 0;
    uint32_t     tool_calls_completed   = 0;
    uint32_t     max_observed_char_run  = 0;
    uint32_t     detected_cycle_period  = 0;
    uint32_t     detected_cycle_repeats = 0;
    bool         key_dedup_overflow     = false; // Set true if any single JSON object exceeded 64 distinct keys
    const char*  detail                 = "";    // Static diagnostic string
};

class StreamingGuard {
public:
    static constexpr size_t kHistCap        = 512;
    static constexpr size_t kMaxDepthCap    = 64;
    static constexpr size_t kKeyBufCap      = 256;
    static constexpr size_t kKeyHashCap     = 64; // Open-addressing power-of-2 table per nesting frame

    explicit StreamingGuard(StreamingGuardConfig cfg = {})
        : cfg_(cfg) {
        reset();
    }

    int register_schema(GuardObjectSchema schema) {
        const int id = static_cast<int>(schemas_.size());
        schemas_.push_back(std::move(schema));
        return id;
    }

    // Discarding schemas mid-stream must not resume with a weaker policy.
    void clear_schemas() {
        if (status_.verdict == GuardVerdict::InProgress && status_.chunks_processed != 0) {
            abort_with(GuardVerdict::AbortedSchema, status_.chunks_processed,
                       "schemas cleared during an active stream");
        }
        schemas_.clear();
    }

    void set_config(StreamingGuardConfig cfg) {
        cfg_ = cfg;
        reset();
    }

    const StreamingGuardConfig& config() const noexcept { return cfg_; }

    void reset() noexcept {
        status_ = GuardStatus{};
        if (!cfg_.enabled) {
            status_.verdict = GuardVerdict::BypassedDisabled;
            status_.action  = GuardAction::Allow;
        } else {
            status_.verdict = GuardVerdict::InProgress;
            status_.action  = GuardAction::Allow;
        }

        // UTF-8 decoder state
        utf8_need_       = 0;
        utf8_cp_         = 0;
        utf8_seq_len_    = 1;
        utf8_first_cont_ = false;
        utf8_cont_lo_    = 0x80u;
        utf8_cont_hi_    = 0xBFu;

        // Repetition state
        last_cp_         = 0xFFFFFFFFu;
        last_cp_bytes_   = 1;
        cur_cp_run_      = 0;
        hist_len_        = 0;
        suffix_pos_.fill(0);

        // Framing / tool-call / markdown fence state
        if (cfg_.mode == GuardMode::StrictJson) {
            frame_state_ = FrameState::InJson;
        } else if (cfg_.mode == GuardMode::MarkdownFencedJson) {
            frame_state_ = FrameState::MdFenceLead;
        } else {
            frame_state_ = FrameState::InProse;
        }
        tag_match_idx_ = 0;
        md_ticks_      = 0;
        md_saw_fence_  = false;

        // JSON state
        reset_json_parser(cfg_.root_schema_id);

        // Code delimiter state
        code_mode_       = CodeLexMode::Normal;
        code_esc_        = false;
        code_prev_slash_ = false;
        code_prev_star_  = false;
        code_depth_      = 0;
    }

    // Call reset() to start a new stream after finish().
    // Returns true if stream remains valid (or guard disabled), false once latched abort.
    bool feed_chunk(std::string_view chunk) noexcept {
        if (!cfg_.enabled) {
            status_.verdict = GuardVerdict::BypassedDisabled;
            status_.action  = GuardAction::Allow;
            return true;
        }
        if (status_.aborted) {
            return false; // Strictly latched: subsequent chunks NEVER clear error!
        }

        if (status_.verdict == GuardVerdict::SyntaxValidNeedsSemanticCheck) {
            if (chunk.empty()) return true;
            abort_with(GuardVerdict::AbortedJsonSyntax, status_.chunks_processed, "data after finish");
            return false;
        }
        if (!valid_schema_id(cfg_.root_schema_id)) {
            abort_with(GuardVerdict::AbortedSchema, status_.chunks_processed, "invalid root schema id");
            return false;
        }
        const uint64_t chunk_idx = status_.chunks_processed;
        status_.chunks_processed++;

        for (size_t i = 0; i < chunk.size(); ++i) {
            const uint8_t b = static_cast<uint8_t>(chunk[i]);
            if (!step_byte(b, chunk_idx)) {
                return false;
            }
            status_.bytes_processed++;
        }

        return true;
    }

    // Finalize stream at EOS/EOF. Validates no truncated UTF-8, unclosed JSON, or unclosed <tool_call>.
    GuardStatus finish() noexcept {
        if (!cfg_.enabled) {
            status_.verdict             = GuardVerdict::BypassedDisabled;
            status_.action              = GuardAction::Allow;
            status_.handoff_to_semantic = false;
            return status_;
        }
        if (status_.aborted || status_.verdict == GuardVerdict::SyntaxValidNeedsSemanticCheck) {
            return status_;
        }

        if (cfg_.validate_utf8 && utf8_need_ != 0u) {
            abort_with(GuardVerdict::AbortedUtf8, status_.chunks_processed, "truncated UTF-8 sequence at EOF");
            return status_;
        }

        if (!valid_schema_id(cfg_.root_schema_id)) {
            abort_with(GuardVerdict::AbortedSchema, status_.chunks_processed, "invalid root schema id");
            return status_;
        }

        if (cfg_.mode == GuardMode::StrictJson) {
            if (!finish_json_eof(status_.chunks_processed)) {
                return status_;
            }
        } else if (cfg_.mode == GuardMode::MarkdownFencedJson) {
            if (frame_state_ == FrameState::InJson) {
                if (!finish_json_eof(status_.chunks_processed)) return status_;
                if (md_saw_fence_) {
                    abort_with(GuardVerdict::AbortedTruncatedEof, status_.chunks_processed,
                               "unclosed markdown JSON fence at EOF");
                    return status_;
                }
            } else if (frame_state_ == FrameState::MdFenceLead || frame_state_ == FrameState::MdFenceLang) {
                abort_with(GuardVerdict::AbortedTruncatedEof, status_.chunks_processed,
                           "no JSON payload inside markdown fence");
                return status_;
            } else if (frame_state_ == FrameState::MdFenceTail && md_saw_fence_ && md_ticks_ != 3u) {
                abort_with(GuardVerdict::AbortedTruncatedEof, status_.chunks_processed,
                           "truncated or missing closing markdown ``` fence at EOF");
                return status_;
            }
        } else if (cfg_.mode == GuardMode::ProseWithToolCalls) {
            if (frame_state_ == FrameState::InJson || frame_state_ == FrameState::ExpectToolClose) {
                abort_with(GuardVerdict::AbortedToolCallFraming, status_.chunks_processed,
                           "unclosed <tool_call> block at EOF");
                return status_;
            }
        } else if (cfg_.mode == GuardMode::CodeDelimOnly) {
            if (code_depth_ != 0u) {
                abort_with(GuardVerdict::AbortedDelimMismatch, status_.chunks_processed,
                           "unclosed code delimiter at EOF");
                return status_;
            }
            if (code_mode_ == CodeLexMode::InDoubleStr || code_mode_ == CodeLexMode::InSingleStr ||
                code_mode_ == CodeLexMode::InBlockCmt) {
                abort_with(GuardVerdict::AbortedTruncatedEof, status_.chunks_processed,
                           "unclosed string or block comment at EOF");
                return status_;
            }
        }

        status_.verdict             = GuardVerdict::SyntaxValidNeedsSemanticCheck;
        status_.action              = GuardAction::HandoffSemantic;
        status_.handoff_to_semantic = true;
        return status_;
    }

    const GuardStatus& status() const noexcept { return status_; }

private:
    enum class FrameState : uint8_t {
        InProse         = 0,
        InJson          = 1,
        ExpectToolClose = 2,
        MdFenceLead     = 3,
        MdFenceLang     = 4,
        MdFenceTail     = 5,
    };

    enum class JsonPhase : uint8_t {
        ExpectValue         = 0,
        InString            = 1,
        InLiteral           = 2,
        InNumber            = 3,
        ExpectKeyOrEnd      = 4,
        ExpectKeyAfterComma = 5,
        ExpectColon         = 6,
        AfterObjValue       = 7,
        ExpectArrElemOrEnd  = 8,
        AfterArrElem        = 9,
        Done                = 10,
    };

    enum class StrSubState : uint8_t {
        Normal = 0,
        Escape = 1,
        Hex1   = 2,
        Hex2   = 3,
        Hex3   = 4,
        Hex4   = 5,
    };

    enum class NumSubState : uint8_t {
        AfterMinus   = 0,
        Zero         = 1,
        IntDigits    = 2,
        AfterDot     = 3,
        FracDigits   = 4,
        AfterExp     = 5,
        AfterExpSign = 6,
        ExpDigits    = 7,
    };

    enum class CodeLexMode : uint8_t {
        Normal      = 0,
        InDoubleStr = 1,
        InSingleStr = 2,
        InLineCmt   = 3,
        InBlockCmt  = 4,
    };

    struct ContainerFrame {
        bool     is_object        = true;
        int      schema_id        = -1;
        int      active_prop_idx  = -1;
        bool     allow_additional = true;
        uint64_t required_mask    = 0;
        uint64_t seen_prop_mask   = 0;
        uint64_t seen_hashes[kKeyHashCap]{};
        uint8_t  seen_hash_count  = 0;

        void clear_frame() noexcept {
            is_object        = true;
            schema_id        = -1;
            active_prop_idx  = -1;
            allow_additional = true;
            required_mask    = 0;
            seen_prop_mask   = 0;
            seen_hash_count  = 0;
            std::memset(seen_hashes, 0, sizeof(seen_hashes));
        }

        // Returns 1=inserted, 0=duplicate, -1=table saturated (>64 distinct keys in one object).
        int insert_key_hash(uint64_t h) noexcept {
            const uint64_t key = (h == 0ULL) ? 1ULL : h;
            size_t slot = static_cast<size_t>(key & (kKeyHashCap - 1u));
            for (size_t probe = 0; probe < kKeyHashCap; ++probe) {
                const uint64_t cur = seen_hashes[slot];
                if (cur == key) return 0;
                if (cur == 0ULL) {
                    seen_hashes[slot] = key;
                    ++seen_hash_count;
                    return 1;
                }
                slot = (slot + 1u) & (kKeyHashCap - 1u);
            }
            return -1;
        }
    };

    static inline uint64_t fnv1a_init() noexcept { return 14695981039346656037ULL; }
    static inline uint64_t fnv1a_step(uint64_t h, uint8_t b) noexcept {
        return (h ^ static_cast<uint64_t>(b)) * 1099511628211ULL;
    }

    static inline bool is_ws(uint8_t b) noexcept {
        return b == ' ' || b == '\t' || b == '\r' || b == '\n';
    }

    static inline bool is_hex(uint8_t b) noexcept {
        return (b >= '0' && b <= '9') || (b >= 'a' && b <= 'f') || (b >= 'A' && b <= 'F');
    }

    static inline uint8_t hex_val(uint8_t b) noexcept {
        if (b >= '0' && b <= '9') return static_cast<uint8_t>(b - '0');
        if (b >= 'a' && b <= 'f') return static_cast<uint8_t>(b - 'a' + 10u);
        return static_cast<uint8_t>(b - 'A' + 10u);
    }

    static inline bool is_fmt_cp(uint32_t cp) noexcept {
        return cp == ' ' || cp == '\t' || cp == '\n' || cp == '\r' ||
               cp == '-' || cp == '='  || cp == '_'  || cp == '*'  ||
               cp == '#' || cp == '.'  || cp == '|'  ||
               (cp >= '0' && cp <= '9');
    }

    static inline bool is_fmt_byte(uint8_t b) noexcept {
        return b == ' ' || b == '\t' || b == '\n' || b == '\r' ||
               b == '-' || b == '='  || b == '_'  || b == '*'  ||
               b == '#' || b == '.'  || b == '|'  || b == '0';
    }

    void abort_with(GuardVerdict v, uint64_t chunk_idx, const char* msg) noexcept {
        status_.verdict             = v;
        status_.aborted             = true;
        status_.abort_byte_offset   = status_.bytes_processed;
        status_.abort_chunk_index   = chunk_idx;
        status_.detail              = msg;
        if (v == GuardVerdict::AbortedRepetition && cfg_.repetition_is_handoff) {
            status_.action              = GuardAction::HandoffSemantic;
            status_.handoff_to_semantic = true;
        } else {
            status_.action              = verdict_to_action(v);
            status_.handoff_to_semantic = false;
        }
    }

    // ------------------------------------------------------------------------
    // Stage A: Strict RFC 3629 Incremental UTF-8 DFA with Lead-Dependent Byte-2 Bounds
    //   E0 -> [A0..BF] (rejects 3-byte overlongs on byte 2)
    //   ED -> [80..9F] (rejects UTF-16 surrogates U+D800..U+DFFF on byte 2)
    //   F0 -> [90..BF] (rejects 4-byte overlongs on byte 2)
    //   F4 -> [80..8F] (rejects codepoints > U+10FFFF on byte 2)
    // ------------------------------------------------------------------------
    bool step_utf8(uint8_t b, uint64_t chunk_idx, bool& emitted_cp, uint32_t& out_cp) noexcept {
        emitted_cp = false;
        if (utf8_need_ == 0u) {
            if (b <= 0x7Fu) {
                emitted_cp    = true;
                out_cp        = b;
                utf8_seq_len_ = 1u;
                return true;
            }
            if (b >= 0xC2u && b <= 0xDFu) {
                utf8_need_       = 1u;
                utf8_seq_len_    = 2u;
                utf8_cp_         = b & 0x1Fu;
                utf8_first_cont_ = true;
                utf8_cont_lo_    = 0x80u;
                utf8_cont_hi_    = 0xBFu;
                return true;
            }
            if (b >= 0xE0u && b <= 0xEFu) {
                utf8_need_       = 2u;
                utf8_seq_len_    = 3u;
                utf8_cp_         = b & 0x0Fu;
                utf8_first_cont_ = true;
                utf8_cont_lo_    = (b == 0xE0u) ? 0xA0u : 0x80u;
                utf8_cont_hi_    = (b == 0xEDu) ? 0x9Fu : 0xBFu;
                return true;
            }
            if (b >= 0xF0u && b <= 0xF4u) {
                utf8_need_       = 3u;
                utf8_seq_len_    = 4u;
                utf8_cp_         = b & 0x07u;
                utf8_first_cont_ = true;
                utf8_cont_lo_    = (b == 0xF0u) ? 0x90u : 0x80u;
                utf8_cont_hi_    = (b == 0xF4u) ? 0x8Fu : 0xBFu;
                return true;
            }
            abort_with(GuardVerdict::AbortedUtf8, chunk_idx, "invalid UTF-8 lead/lone-continuation byte");
            return false;
        }

        const uint8_t lo = utf8_first_cont_ ? utf8_cont_lo_ : 0x80u;
        const uint8_t hi = utf8_first_cont_ ? utf8_cont_hi_ : 0xBFu;
        if (b < lo || b > hi) {
            abort_with(GuardVerdict::AbortedUtf8, chunk_idx,
                       "UTF-8 continuation byte out of lead-dependent RFC 3629 range");
            return false;
        }
        utf8_first_cont_ = false;
        utf8_cp_         = (utf8_cp_ << 6) | static_cast<uint32_t>(b & 0x3Fu);
        --utf8_need_;
        if (utf8_need_ == 0u) {
            emitted_cp = true;
            out_cp     = utf8_cp_;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Stage B: Repetition / Degeneration Detector (Codepoint-Run + Suffix Cycle)
    // ------------------------------------------------------------------------
    bool step_repetition_cp(uint32_t cp, uint64_t chunk_idx) noexcept {
        if (cp == last_cp_) {
            ++cur_cp_run_;
        } else {
            last_cp_       = cp;
            last_cp_bytes_ = utf8_seq_len_;
            cur_cp_run_    = 1u;
        }
        if (cur_cp_run_ > status_.max_observed_char_run) {
            status_.max_observed_char_run = cur_cp_run_;
        }
        const uint32_t limit = is_fmt_cp(cp) ? cfg_.max_fmt_char_run : cfg_.max_char_run;
        if (cur_cp_run_ > limit) {
            abort_with(GuardVerdict::AbortedRepetition, chunk_idx, "excessive identical codepoint run");
            return false;
        }
        return true;
    }

    inline uint8_t hist_at(size_t logical_idx) const noexcept {
        return hist_[logical_idx & (kHistCap - 1u)];
    }

    bool check_cycle_suffix(uint64_t chunk_idx) noexcept {
        const size_t avail = std::min<size_t>(hist_len_, kHistCap);
        if (avail < 2u) return true;

        const size_t end     = hist_len_;
        const uint8_t b_last = hist_at(end - 1u);
        const uint8_t b_prev = hist_at(end - 2u);
        // Hash collisions add candidates only. The original byte checks
        // below still decide matches. Keep period 1 in the chain so that
        // it cannot mask a larger period. Insert even before the threshold.
        const auto bucket = static_cast<uint8_t>(b_prev * 31u + b_last);
        const size_t delta = std::min<size_t>(65u, end - suffix_pos_[bucket]);
        suffix_delta_[end & 63u] = static_cast<uint8_t>(delta);
        suffix_pos_[bucket] = end;
        if (avail < 4u || avail < cfg_.min_cycle_bytes) return true;

        const size_t max_p   = std::min<size_t>(64u, avail / std::max<size_t>(2u, cfg_.min_cycle_repeats));

        for (size_t p = delta; p <= max_p; p += suffix_delta_[(end - p) & 63u]) {
            if (p == 1u) continue;
            if (hist_at(end - 1u - p) != b_last || hist_at(end - 2u - p) != b_prev) {
                continue;
            }
            // Defer single-codepoint runs strictly to step_repetition_cp(max_char_run)
            // even when period p is a multiple of utf8_seq_len_ (e.g. 2, 4, 6 bytes of 'ò').
            size_t match = 2u;
            const size_t limit = avail - p;
            while (match < limit && hist_at(end - 1u - match) == hist_at(end - 1u - match - p)) {
                ++match;
            }
            const size_t total_span = match + p;
            const size_t cp_run_bytes = static_cast<size_t>(cur_cp_run_) * static_cast<size_t>(last_cp_bytes_);
            if (cp_run_bytes + static_cast<size_t>(utf8_seq_len_) >= total_span) {
                continue;
            }
            const size_t repeats    = total_span / p;
            if (repeats >= cfg_.min_cycle_repeats && total_span >= cfg_.min_cycle_bytes) {
                bool all_fmt = true;
                for (size_t k = 0; k < p; ++k) {
                    if (!is_fmt_byte(hist_at(end - p + k))) {
                        all_fmt = false;
                        break;
                    }
                }
                if (!all_fmt) {
                    status_.detected_cycle_period  = static_cast<uint32_t>(p);
                    status_.detected_cycle_repeats = static_cast<uint32_t>(repeats);
                    abort_with(GuardVerdict::AbortedRepetition, chunk_idx, "periodic n-gram repetition loop");
                    return false;
                }
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Stage C: Incremental JSON and schema checks
    // ------------------------------------------------------------------------
    void reset_json_parser(int root_schema_id) noexcept {
        jphase_          = JsonPhase::ExpectValue;
        jstr_sub_        = StrSubState::Normal;
        jstr_is_key_     = false;
        jstr_len_        = 0;
        jstr_hash_       = fnv1a_init();
        jstr_u16_        = 0;
        jstr_hi_surr_    = 0;
        jstr_is_enum_    = false;
        jlit_target_     = nullptr;
        jlit_len_        = 0;
        jlit_idx_        = 0;
        jnum_sub_        = NumSubState::Zero;
        jnum_want_int_   = false;
        jdepth_          = 0;
        jroot_schema_id_ = root_schema_id;
    }

    bool valid_schema_id(int id) const noexcept {
        return id == -1 || (id >= 0 && static_cast<size_t>(id) < schemas_.size());
    }

    // Resolve against this instance each time. A stored property pointer would
    // dangle after copying a partially consumed guard and destroying its source.
    const GuardPropDef* active_property() const noexcept {
        if (jdepth_ == 0u) return nullptr;
        const ContainerFrame& f = jstack_[jdepth_ - 1u];
        if (f.schema_id < 0 || !valid_schema_id(f.schema_id) || f.active_prop_idx < 0) return nullptr;
        const auto& props = schemas_[static_cast<size_t>(f.schema_id)].properties;
        const auto index = static_cast<size_t>(f.active_prop_idx);
        return index < props.size() ? &props[index] : nullptr;
    }

    GuardJsonType expected_value_type(int& child) const noexcept {
        child = -1;
        if (jdepth_ == 0u) {
            child = jroot_schema_id_;
            return child == -1 ? GuardJsonType::Any : GuardJsonType::Object;
        }
        const auto* prop = active_property();
        if (!prop) return GuardJsonType::Any;
        const auto type = jstack_[jdepth_ - 1u].is_object ? prop->val_type : prop->elem_type;
        if (type == GuardJsonType::Object) child = prop->child_obj_id;
        return type;
    }

    bool after_value_completed() noexcept {
        if (jdepth_ == 0u) {
            jphase_ = JsonPhase::Done;
        } else if (jstack_[jdepth_ - 1u].is_object) {
            jphase_ = JsonPhase::AfterObjValue;
        } else {
            jphase_ = JsonPhase::AfterArrElem;
        }
        return true;
    }

    bool start_json_value(uint8_t b, uint64_t chunk_idx) noexcept {
        int child_schema = -1;
        const GuardJsonType want = expected_value_type(child_schema);
        if (!valid_schema_id(child_schema)) {
            abort_with(GuardVerdict::AbortedSchema, chunk_idx, "invalid object schema id");
            return false;
        }
        const size_t max_d = std::min<size_t>(cfg_.max_nesting_depth, kMaxDepthCap);

        if (b == '{') {
            if (want != GuardJsonType::Any && want != GuardJsonType::Object) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected object for schema property type");
                return false;
            }
            if (jdepth_ >= max_d) {
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "JSON nesting depth exceeded");
                return false;
            }
            ContainerFrame& f = jstack_[jdepth_++];
            f.clear_frame();
            f.is_object = true;
            f.schema_id = child_schema;
            if (child_schema >= 0) {
                const auto& sc = schemas_[static_cast<size_t>(child_schema)];
                if (sc.properties.size() > 64u) {
                    abort_with(GuardVerdict::AbortedSchema, chunk_idx, "schema exceeds 64 property slots");
                    return false;
                }
                f.allow_additional = sc.allow_additional;
                for (size_t i = 0; i < sc.properties.size(); ++i) {
                    const auto& prop = sc.properties[i];
                    if (!valid_schema_id(prop.child_obj_id) || prop.name.size() > kKeyBufCap) {
                        abort_with(GuardVerdict::AbortedSchema, chunk_idx, "invalid child schema id or oversized key");
                        return false;
                    }
                    if (prop.required) f.required_mask |= (1ULL << i);
                }
            }
            jphase_ = JsonPhase::ExpectKeyOrEnd;
            return true;
        }

        if (b == '[') {
            if (want != GuardJsonType::Any && want != GuardJsonType::Array) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected array for schema property type");
                return false;
            }
            if (jdepth_ >= max_d) {
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "JSON nesting depth exceeded");
                return false;
            }
            const int parent_schema = (jdepth_ > 0u && jstack_[jdepth_ - 1u].is_object) ? jstack_[jdepth_ - 1u].schema_id : -1;
            const int parent_prop   = (jdepth_ > 0u && jstack_[jdepth_ - 1u].is_object) ? jstack_[jdepth_ - 1u].active_prop_idx : -1;
            ContainerFrame& f = jstack_[jdepth_++];
            f.clear_frame();
            f.is_object       = false;
            f.schema_id       = parent_schema;
            f.active_prop_idx = parent_prop;
            jphase_ = JsonPhase::ExpectArrElemOrEnd;
            return true;
        }

        if (b == '"') {
            if (want != GuardJsonType::Any && want != GuardJsonType::String && want != GuardJsonType::EnumString) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected string for schema property type");
                return false;
            }
            jphase_         = JsonPhase::InString;
            jstr_sub_       = StrSubState::Normal;
            jstr_is_key_    = false;
            jstr_len_       = 0;
            jstr_hash_      = fnv1a_init();
            jstr_u16_       = 0;
            jstr_hi_surr_   = 0;
            jstr_is_enum_   = (want == GuardJsonType::EnumString);
            return true;
        }

        if (b == 't' || b == 'f') {
            if (want != GuardJsonType::Any && want != GuardJsonType::Boolean) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected boolean for schema property type");
                return false;
            }
            jphase_      = JsonPhase::InLiteral;
            jlit_target_ = (b == 't') ? "true" : "false";
            jlit_len_    = (b == 't') ? 4u : 5u;
            jlit_idx_    = 1u;
            return true;
        }

        if (b == 'n') {
            if (want != GuardJsonType::Any && want != GuardJsonType::Null) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected null for schema property type");
                return false;
            }
            jphase_      = JsonPhase::InLiteral;
            jlit_target_ = "null";
            jlit_len_    = 4u;
            jlit_idx_    = 1u;
            return true;
        }

        if (b == '-' || (b >= '0' && b <= '9')) {
            if (want != GuardJsonType::Any && want != GuardJsonType::Integer && want != GuardJsonType::Number) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unexpected number for schema property type");
                return false;
            }
            jphase_        = JsonPhase::InNumber;
            jnum_want_int_ = (want == GuardJsonType::Integer);
            if (b == '-')      jnum_sub_ = NumSubState::AfterMinus;
            else if (b == '0') jnum_sub_ = NumSubState::Zero;
            else               jnum_sub_ = NumSubState::IntDigits;
            return true;
        }

        abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "invalid start of JSON value");
        return false;
    }

    inline std::string_view cur_key_sv() const noexcept {
        return std::string_view(jstr_buf_, jstr_len_);
    }

    bool check_incremental_key_or_enum_prefix(uint64_t chunk_idx) noexcept {
        const std::string_view cur = cur_key_sv();
        if (jstr_is_key_ && jdepth_ > 0u) {
            const ContainerFrame& f = jstack_[jdepth_ - 1u];
            if (f.schema_id >= 0 && !f.allow_additional) {
                const GuardObjectSchema& sc = schemas_[static_cast<size_t>(f.schema_id)];
                bool any_prefix = false;
                for (const auto& p : sc.properties) {
                    if (p.name.size() >= cur.size() && p.name.compare(0, cur.size(), cur) == 0) {
                        any_prefix = true;
                        break;
                    }
                }
                if (!any_prefix) {
                    abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unknown schema key prefix");
                    return false;
                }
            }
        } else if (!jstr_is_key_ && jstr_is_enum_) {
            bool any_prefix = false;
            const auto* prop = active_property();
            if (!prop) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "missing enum property");
                return false;
            }
            for (const auto& ev : prop->enum_values) {
                if (ev.size() >= cur.size() && ev.compare(0, cur.size(), cur) == 0) {
                    any_prefix = true;
                    break;
                }
            }
            if (!any_prefix) {
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "invalid enum value prefix");
                return false;
            }
        }
        return true;
    }

    bool append_decoded_key_or_enum_byte(uint8_t b, uint64_t chunk_idx) noexcept {
        if (jstr_is_key_ || jstr_is_enum_) {
            jstr_hash_ = fnv1a_step(jstr_hash_, b);
            if (jstr_len_ < kKeyBufCap) {
                jstr_buf_[jstr_len_++] = static_cast<char>(b);
            } else if (jstr_is_enum_ || (jdepth_ && jstack_[jdepth_ - 1u].schema_id >= 0)) {
                // A truncated prefix must never compare equal to a declared
                // property or enum. Schemaless keys still hash every byte.
                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "schema key or enum exceeds byte limit");
                return false;
            }
            if (!check_incremental_key_or_enum_prefix(chunk_idx)) return false;
        }
        return true;
    }

    bool emit_decoded_unicode_cp(uint32_t cp, uint64_t chunk_idx) noexcept {
        uint8_t buf[4];
        size_t n = 0;
        if (cp <= 0x7Fu) {
            buf[0] = static_cast<uint8_t>(cp);
            n = 1u;
        } else if (cp <= 0x7FFu) {
            buf[0] = static_cast<uint8_t>(0xC0u | (cp >> 6));
            buf[1] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
            n = 2u;
        } else if (cp <= 0xFFFFu) {
            buf[0] = static_cast<uint8_t>(0xE0u | (cp >> 12));
            buf[1] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
            buf[2] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
            n = 3u;
        } else {
            buf[0] = static_cast<uint8_t>(0xF0u | (cp >> 18));
            buf[1] = static_cast<uint8_t>(0x80u | ((cp >> 12) & 0x3Fu));
            buf[2] = static_cast<uint8_t>(0x80u | ((cp >> 6) & 0x3Fu));
            buf[3] = static_cast<uint8_t>(0x80u | (cp & 0x3Fu));
            n = 4u;
        }
        for (size_t i = 0; i < n; ++i) {
            if (!append_decoded_key_or_enum_byte(buf[i], chunk_idx)) return false;
        }
        return true;
    }

    bool step_json_string_byte(uint8_t b, uint64_t chunk_idx) noexcept {
        if (b < 0x20u) {
            abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unescaped control character in JSON string");
            return false;
        }
        switch (jstr_sub_) {
            case StrSubState::Normal:
                if (b == '\\') {
                    jstr_sub_ = StrSubState::Escape;
                    return true;
                }
                if (jstr_hi_surr_ != 0u) {
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unpaired high UTF-16 surrogate in JSON string");
                    return false;
                }
                if (b == '"') {
                    if (jstr_is_key_) {
                        ContainerFrame& f = jstack_[jdepth_ - 1u];
                        if (cfg_.reject_duplicate_keys) {
                            const int ins = f.insert_key_hash(jstr_hash_);
                            if (ins == 0) {
                                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "duplicate JSON key");
                                return false;
                            }
                            if (ins < 0) {
                                status_.key_dedup_overflow = true;
                                if (cfg_.abort_on_dedup_overflow) {
                                    abort_with(GuardVerdict::AbortedSchema, chunk_idx, "object exceeded 64-key dedup capacity");
                                    return false;
                                }
                            }
                        }
                        f.active_prop_idx = -1;
                        if (f.schema_id >= 0) {
                            const std::string_view key = cur_key_sv();
                            const GuardObjectSchema& sc = schemas_[static_cast<size_t>(f.schema_id)];
                            for (size_t i = 0; i < sc.properties.size(); ++i) {
                                if (sc.properties[i].name == key) {
                                    f.active_prop_idx = static_cast<int>(i);
                                    if (i < 64u) {
                                        f.seen_prop_mask |= (1ULL << i);
                                        f.required_mask  &= ~(1ULL << i);
                                    }
                                    break;
                                }
                            }
                            if (f.active_prop_idx < 0 && !f.allow_additional) {
                                abort_with(GuardVerdict::AbortedSchema, chunk_idx, "unknown JSON schema key");
                                return false;
                            }
                        }
                        jstr_len_ = 0;
                        jphase_   = JsonPhase::ExpectColon;
                        return true;
                    }
                    if (jstr_is_enum_) {
                        const std::string_view val = cur_key_sv();
                        bool exact = false;
                        const auto* prop = active_property();
                        if (!prop) {
                            abort_with(GuardVerdict::AbortedSchema, chunk_idx, "missing enum property");
                            return false;
                        }
                        for (const auto& ev : prop->enum_values) {
                            if (ev == val) { exact = true; break; }
                        }
                        if (!exact) {
                            abort_with(GuardVerdict::AbortedSchema, chunk_idx, "enum string did not match allowed value");
                            return false;
                        }
                        jstr_is_enum_   = false;
                    }
                    jstr_len_ = 0;
                    return after_value_completed();
                }
                return append_decoded_key_or_enum_byte(b, chunk_idx);

            case StrSubState::Escape:
                if (b == 'u') {
                    jstr_sub_ = StrSubState::Hex1;
                    jstr_u16_ = 0u;
                    return true;
                }
                if (jstr_hi_surr_ != 0u) {
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unpaired high UTF-16 surrogate before non-\\u escape");
                    return false;
                }
                if (b == '"' || b == '\\' || b == '/' || b == 'b' || b == 'f' || b == 'n' || b == 'r' || b == 't') {
                    jstr_sub_ = StrSubState::Normal;
                    uint8_t dec = b;
                    if (b == 'b') dec = '\b';
                    else if (b == 'f') dec = '\f';
                    else if (b == 'n') dec = '\n';
                    else if (b == 'r') dec = '\r';
                    else if (b == 't') dec = '\t';
                    return append_decoded_key_or_enum_byte(dec, chunk_idx);
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "invalid JSON escape sequence");
                return false;

            case StrSubState::Hex1:
            case StrSubState::Hex2:
            case StrSubState::Hex3:
            case StrSubState::Hex4:
                if (!is_hex(b)) {
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "invalid hex digit in \\uXXXX escape");
                    return false;
                }
                jstr_u16_ = static_cast<uint16_t>((jstr_u16_ << 4) | hex_val(b));
                if (jstr_sub_ == StrSubState::Hex4) {
                    jstr_sub_ = StrSubState::Normal;
                    const uint16_t u = jstr_u16_;
                    if (u >= 0xD800u && u <= 0xDBFFu) {
                        if (jstr_hi_surr_ != 0u) {
                            abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "consecutive high UTF-16 surrogates in \\uXXXX");
                            return false;
                        }
                        jstr_hi_surr_ = u;
                        return true;
                    }
                    if (u >= 0xDC00u && u <= 0xDFFFu) {
                        if (jstr_hi_surr_ == 0u) {
                            abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unpaired low UTF-16 surrogate in \\uXXXX");
                            return false;
                        }
                        const uint32_t cp = 0x10000u +
                            ((static_cast<uint32_t>(jstr_hi_surr_ - 0xD800u) << 10) |
                             static_cast<uint32_t>(u - 0xDC00u));
                        jstr_hi_surr_ = 0u;
                        return emit_decoded_unicode_cp(cp, chunk_idx);
                    }
                    if (jstr_hi_surr_ != 0u) {
                        abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unpaired high UTF-16 surrogate before BMP \\uXXXX");
                        return false;
                    }
                    return emit_decoded_unicode_cp(static_cast<uint32_t>(u), chunk_idx);
                } else {
                    jstr_sub_ = static_cast<StrSubState>(static_cast<uint8_t>(jstr_sub_) + 1u);
                }
                return true;
        }
        return false;
    }

    bool finish_number_state(uint64_t chunk_idx) noexcept {
        if (jnum_sub_ == NumSubState::AfterMinus || jnum_sub_ == NumSubState::AfterDot ||
            jnum_sub_ == NumSubState::AfterExp || jnum_sub_ == NumSubState::AfterExpSign) {
            abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "incomplete RFC 8259 JSON number");
            return false;
        }
        return after_value_completed();
    }

    bool step_json_byte(uint8_t b, uint64_t chunk_idx, bool framed_mode = false, bool* out_reprocess = nullptr) noexcept {
        if (out_reprocess) *out_reprocess = false;
        if (jphase_ == JsonPhase::InString) {
            return step_json_string_byte(b, chunk_idx);
        }

        if (jphase_ == JsonPhase::InLiteral) {
            if (b != static_cast<uint8_t>(jlit_target_[jlit_idx_])) {
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "malformed JSON literal (true/false/null)");
                return false;
            }
            ++jlit_idx_;
            if (jlit_idx_ == jlit_len_) {
                return after_value_completed();
            }
            return true;
        }

        if (jphase_ == JsonPhase::InNumber) {
            const bool is_dig = (b >= '0' && b <= '9');
            switch (jnum_sub_) {
                case NumSubState::AfterMinus:
                    if (b == '0') { jnum_sub_ = NumSubState::Zero; return true; }
                    if (b >= '1' && b <= '9') { jnum_sub_ = NumSubState::IntDigits; return true; }
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected digit after '-' in JSON number");
                    return false;
                case NumSubState::Zero:
                    if (is_dig) {
                        abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "leading zero in JSON number");
                        return false;
                    }
                    if (b == '.') {
                        if (jnum_want_int_) { abort_with(GuardVerdict::AbortedSchema, chunk_idx, "float not allowed for Integer"); return false; }
                        jnum_sub_ = NumSubState::AfterDot; return true;
                    }
                    if (b == 'e' || b == 'E') {
                        if (jnum_want_int_) { abort_with(GuardVerdict::AbortedSchema, chunk_idx, "exponent not allowed for Integer"); return false; }
                        jnum_sub_ = NumSubState::AfterExp; return true;
                    }
                    if (!finish_number_state(chunk_idx)) return false;
                    break;
                case NumSubState::IntDigits:
                    if (is_dig) return true;
                    if (b == '.') {
                        if (jnum_want_int_) { abort_with(GuardVerdict::AbortedSchema, chunk_idx, "float not allowed for Integer"); return false; }
                        jnum_sub_ = NumSubState::AfterDot; return true;
                    }
                    if (b == 'e' || b == 'E') {
                        if (jnum_want_int_) { abort_with(GuardVerdict::AbortedSchema, chunk_idx, "exponent not allowed for Integer"); return false; }
                        jnum_sub_ = NumSubState::AfterExp; return true;
                    }
                    if (!finish_number_state(chunk_idx)) return false;
                    break;
                case NumSubState::AfterDot:
                    if (is_dig) { jnum_sub_ = NumSubState::FracDigits; return true; }
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected digit after '.' in JSON number");
                    return false;
                case NumSubState::FracDigits:
                    if (is_dig) return true;
                    if (b == 'e' || b == 'E') { jnum_sub_ = NumSubState::AfterExp; return true; }
                    if (b == '.') {
                        abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "multiple decimal points in JSON number");
                        return false;
                    }
                    if (!finish_number_state(chunk_idx)) return false;
                    break;
                case NumSubState::AfterExp:
                    if (b == '+' || b == '-') { jnum_sub_ = NumSubState::AfterExpSign; return true; }
                    if (is_dig) { jnum_sub_ = NumSubState::ExpDigits; return true; }
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected sign or digit after exponent");
                    return false;
                case NumSubState::AfterExpSign:
                    if (is_dig) { jnum_sub_ = NumSubState::ExpDigits; return true; }
                    abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected digit after exponent sign");
                    return false;
                case NumSubState::ExpDigits:
                    if (is_dig) return true;
                    if (b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-') {
                        abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "malformed exponent suffix in JSON number");
                        return false;
                    }
                    if (!finish_number_state(chunk_idx)) return false;
                    break;
            }
            if (framed_mode && jphase_ == JsonPhase::Done) {
                if (out_reprocess) *out_reprocess = true;
                return true;
            }
        }

        if (is_ws(b)) return true;

        switch (jphase_) {
            case JsonPhase::ExpectValue:
                return start_json_value(b, chunk_idx);

            case JsonPhase::ExpectKeyOrEnd:
                if (b == '"') {
                    jphase_         = JsonPhase::InString;
                    jstr_sub_       = StrSubState::Normal;
                    jstr_is_key_    = true;
                    jstr_len_       = 0;
                    jstr_hash_      = fnv1a_init();
                    jstr_u16_       = 0;
                    jstr_hi_surr_   = 0;
                    jstr_is_enum_   = false;
                    return true;
                }
                if (b == '}') {
                    if (jstack_[jdepth_ - 1u].required_mask != 0ULL) {
                        abort_with(GuardVerdict::AbortedSchema, chunk_idx, "missing required schema key before '}'");
                        return false;
                    }
                    --jdepth_;
                    return after_value_completed();
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected object key or '}'");
                return false;

            case JsonPhase::ExpectKeyAfterComma:
                if (b == '"') {
                    jphase_         = JsonPhase::InString;
                    jstr_sub_       = StrSubState::Normal;
                    jstr_is_key_    = true;
                    jstr_len_       = 0;
                    jstr_hash_      = fnv1a_init();
                    jstr_u16_       = 0;
                    jstr_hi_surr_   = 0;
                    jstr_is_enum_   = false;
                    return true;
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected key after ',' (trailing comma or bare token)");
                return false;

            case JsonPhase::ExpectColon:
                if (b == ':') {
                    jphase_ = JsonPhase::ExpectValue;
                    return true;
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected ':' after JSON key");
                return false;

            case JsonPhase::AfterObjValue:
                if (b == ',') {
                    jphase_ = JsonPhase::ExpectKeyAfterComma;
                    return true;
                }
                if (b == '}') {
                    if (jstack_[jdepth_ - 1u].required_mask != 0ULL) {
                        abort_with(GuardVerdict::AbortedSchema, chunk_idx, "missing required schema key before '}'");
                        return false;
                    }
                    --jdepth_;
                    return after_value_completed();
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected ',' or '}' after object value");
                return false;

            case JsonPhase::ExpectArrElemOrEnd:
                if (b == ']') {
                    --jdepth_;
                    return after_value_completed();
                }
                return start_json_value(b, chunk_idx);

            case JsonPhase::AfterArrElem:
                if (b == ',') {
                    jphase_ = JsonPhase::ExpectValue;
                    return true;
                }
                if (b == ']') {
                    --jdepth_;
                    return after_value_completed();
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "expected ',' or ']' after array element");
                return false;

            case JsonPhase::Done:
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unexpected trailing content after JSON value");
                return false;

            default:
                return false;
        }
    }

    bool finish_json_eof(uint64_t chunk_idx) noexcept {
        if (jphase_ == JsonPhase::InNumber) {
            if (!finish_number_state(chunk_idx)) return false;
        }
        if (jphase_ != JsonPhase::Done || jdepth_ != 0u) {
            abort_with(GuardVerdict::AbortedTruncatedEof, chunk_idx, "truncated/incomplete JSON at EOF");
            return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Stage C-alt: Code Delimiter Guard
    // ------------------------------------------------------------------------
    bool step_code_byte(uint8_t b, uint64_t chunk_idx) noexcept {
        switch (code_mode_) {
            case CodeLexMode::InDoubleStr:
                if (code_esc_) { code_esc_ = false; return true; }
                if (b == '\\') { code_esc_ = true; return true; }
                if (b == '"')  { code_mode_ = CodeLexMode::Normal; return true; }
                return true;
            case CodeLexMode::InSingleStr:
                if (code_esc_) { code_esc_ = false; return true; }
                if (b == '\\') { code_esc_ = true; return true; }
                if (b == '\'') { code_mode_ = CodeLexMode::Normal; return true; }
                return true;
            case CodeLexMode::InLineCmt:
                if (b == '\n') code_mode_ = CodeLexMode::Normal;
                return true;
            case CodeLexMode::InBlockCmt:
                if (code_prev_star_ && b == '/') {
                    code_mode_      = CodeLexMode::Normal;
                    code_prev_star_ = false;
                } else {
                    code_prev_star_ = (b == '*');
                }
                return true;
            case CodeLexMode::Normal:
                if (code_prev_slash_) {
                    code_prev_slash_ = false;
                    if (b == '/') { code_mode_ = CodeLexMode::InLineCmt; return true; }
                    if (b == '*') { code_mode_ = CodeLexMode::InBlockCmt; code_prev_star_ = false; return true; }
                }
                if (b == '/') { code_prev_slash_ = true; return true; }
                if (cfg_.allow_hash_comments && b == '#') { code_mode_ = CodeLexMode::InLineCmt; return true; }
                if (b == '"') { code_mode_ = CodeLexMode::InDoubleStr; code_esc_ = false; return true; }
                if (b == '\'') { code_mode_ = CodeLexMode::InSingleStr; code_esc_ = false; return true; }
                if (b == '{' || b == '(' || b == '[') {
                    const size_t max_d = std::min<size_t>(cfg_.max_nesting_depth, kMaxDepthCap);
                    if (code_depth_ >= max_d) {
                        abort_with(GuardVerdict::AbortedDelimMismatch, chunk_idx, "code delimiter depth exceeded");
                        return false;
                    }
                    code_delims_[code_depth_++] = static_cast<char>(b);
                } else if (b == '}' || b == ')' || b == ']') {
                    const char want = (b == '}') ? '{' : ((b == ')') ? '(' : '[');
                    if (code_depth_ == 0u || code_delims_[code_depth_ - 1u] != want) {
                        abort_with(GuardVerdict::AbortedDelimMismatch, chunk_idx, "mismatched/unopened code delimiter");
                        return false;
                    }
                    --code_depth_;
                }
                return true;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Master Per-Byte Pipeline
    // ------------------------------------------------------------------------
    bool step_byte(uint8_t b, uint64_t chunk_idx) noexcept {
        bool emitted_cp = false;
        uint32_t cp     = b;
        if (cfg_.validate_utf8) {
            if (!step_utf8(b, chunk_idx, emitted_cp, cp)) return false;
        } else {
            emitted_cp = true;
        }

        if (cfg_.detect_repetition) {
            if (emitted_cp) {
                status_.codepoints_processed++;
                if (!step_repetition_cp(cp, chunk_idx)) return false;
            }
            hist_[hist_len_ & (kHistCap - 1u)] = b;
            ++hist_len_;
            // A loop can end between two polling points inside one chunk.
            if (!check_cycle_suffix(chunk_idx)) return false;
        } else if (emitted_cp) {
            status_.codepoints_processed++;
        }

        if (cfg_.mode == GuardMode::StrictJson) {
            return step_json_byte(b, chunk_idx);
        }

        if (cfg_.mode == GuardMode::CodeDelimOnly) {
            return step_code_byte(b, chunk_idx);
        }

        if (cfg_.mode == GuardMode::MarkdownFencedJson) {
            if (frame_state_ == FrameState::MdFenceLead) {
                if (md_ticks_ == 0u && is_ws(b)) return true;
                if (b == '`') {
                    ++md_ticks_;
                    if (md_ticks_ == 3u) {
                        md_saw_fence_ = true;
                        frame_state_  = FrameState::MdFenceLang;
                    }
                    return true;
                }
                if (md_ticks_ == 0u) {
                    // Unfenced JSON directly!
                    frame_state_ = FrameState::InJson;
                    return step_json_byte(b, chunk_idx);
                }
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "malformed markdown JSON fence");
                return false;
            }
            if (frame_state_ == FrameState::MdFenceLang) {
                if (b == '\n') {
                    frame_state_ = FrameState::InJson;
                }
                return true;
            }
            if (frame_state_ == FrameState::InJson) {
                bool reprocess = false;
                if (!step_json_byte(b, chunk_idx, true, &reprocess)) return false;
                if (jphase_ == JsonPhase::Done) {
                    frame_state_ = FrameState::MdFenceTail;
                    md_ticks_    = 0u;
                    if (!reprocess) return true;
                } else {
                    return true;
                }
            }
            // MdFenceTail: require exact 3 closing backticks when md_saw_fence_ is true
            if (md_saw_fence_) {
                if (md_ticks_ == 0u && is_ws(b)) return true;
                if (md_ticks_ < 3u && b == '`') {
                    ++md_ticks_;
                    return true;
                }
                if (md_ticks_ == 3u && is_ws(b)) return true;
                abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unexpected trailing content in markdown JSON fence");
                return false;
            }
            if (is_ws(b)) return true;
            abort_with(GuardVerdict::AbortedJsonSyntax, chunk_idx, "unexpected trailing content after JSON");
            return false;
        }

        // GuardMode::ProseWithToolCalls
        static constexpr char kOpenTag[]  = "<tool_call>";
        static constexpr size_t kOpenLen  = 11u;
        static constexpr char kCloseTag[] = "</tool_call>";
        static constexpr size_t kCloseLen = 12u;

        if (frame_state_ == FrameState::InProse) {
            if (b == static_cast<uint8_t>(kOpenTag[tag_match_idx_])) {
                ++tag_match_idx_;
                if (tag_match_idx_ == kOpenLen) {
                    tag_match_idx_ = 0u;
                    frame_state_   = FrameState::InJson;
                    reset_json_parser(cfg_.root_schema_id);
                }
            } else {
                tag_match_idx_ = (b == static_cast<uint8_t>('<')) ? 1u : 0u;
            }
            return true;
        }

        if (frame_state_ == FrameState::InJson) {
            bool reprocess = false;
            if (!step_json_byte(b, chunk_idx, true, &reprocess)) return false;
            if (jphase_ == JsonPhase::Done) {
                frame_state_   = FrameState::ExpectToolClose;
                tag_match_idx_ = 0u;
                if (!reprocess) return true;
            } else {
                return true;
            }
        }

        // FrameState::ExpectToolClose
        if (tag_match_idx_ == 0u && is_ws(b)) {
            return true;
        }
        if (b == static_cast<uint8_t>(kCloseTag[tag_match_idx_])) {
            ++tag_match_idx_;
            if (tag_match_idx_ == kCloseLen) {
                tag_match_idx_ = 0u;
                status_.tool_calls_completed++;
                frame_state_ = FrameState::InProse;
            }
            return true;
        }
        abort_with(GuardVerdict::AbortedToolCallFraming, chunk_idx,
                   "unexpected byte after tool-call JSON before </tool_call>");
        return false;
    }

    StreamingGuardConfig           cfg_{};
    GuardStatus                    status_{};
    std::vector<GuardObjectSchema> schemas_; // Cold registration only

    // UTF-8 state (O(1))
    uint8_t  utf8_need_       = 0;
    uint8_t  utf8_seq_len_    = 1;
    uint32_t utf8_cp_         = 0;
    bool     utf8_first_cont_ = false;
    uint8_t  utf8_cont_lo_    = 0x80u;
    uint8_t  utf8_cont_hi_    = 0xBFu;

    // Repetition state (O(1))
    uint32_t last_cp_         = 0xFFFFFFFFu;
    uint8_t  last_cp_bytes_   = 1;
    uint32_t cur_cp_run_      = 0;
    uint8_t  hist_[kHistCap]{};
    // Linked suffix occurrences, clipped to the 64-byte period window.
    // Only the bucket heads need clearing on reset. A nonzero head was
    // written in this stream, together with its own back-link.
    std::array<size_t, 256> suffix_pos_{};
    std::array<uint8_t, 64> suffix_delta_{};
    size_t   hist_len_        = 0;

    // Framing state (O(1))
    FrameState frame_state_   = FrameState::InProse;
    size_t     tag_match_idx_ = 0;
    uint8_t    md_ticks_      = 0;
    bool       md_saw_fence_  = false;

    // JSON parser state (fixed-size arrays)
    JsonPhase                               jphase_          = JsonPhase::ExpectValue;
    StrSubState                             jstr_sub_        = StrSubState::Normal;
    bool                                    jstr_is_key_     = false;
    char                                    jstr_buf_[kKeyBufCap]{};
    size_t                                  jstr_len_        = 0;
    uint64_t                                jstr_hash_       = 0;
    uint16_t                                jstr_u16_        = 0;
    uint16_t                                jstr_hi_surr_    = 0;
    bool                                    jstr_is_enum_    = false;
    const char*                             jlit_target_     = nullptr;
    size_t                                  jlit_len_        = 0;
    size_t                                  jlit_idx_        = 0;
    NumSubState                             jnum_sub_        = NumSubState::Zero;
    bool                                    jnum_want_int_   = false;
    int                                     jroot_schema_id_ = -1;
    size_t                                  jdepth_          = 0;
    std::array<ContainerFrame, kMaxDepthCap> jstack_{};

    // Code delimiter mode (O(1))
    CodeLexMode                      code_mode_       = CodeLexMode::Normal;
    bool                             code_esc_        = false;
    bool                             code_prev_slash_ = false;
    bool                             code_prev_star_  = false;
    size_t                           code_depth_      = 0;
    std::array<char, kMaxDepthCap>   code_delims_{};
};

} // namespace kettle::guard
