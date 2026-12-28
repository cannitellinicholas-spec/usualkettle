#include "kettle/coop_ring.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <map>
#include <string>
#include <unordered_map>
#include <vector>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

namespace kettle::coop {
namespace {

// ============================================================================
// Hardware & Bit-Exact Software CRC32C (Castagnoli 0x82F63B78)
// ============================================================================
constexpr std::array<uint32_t, 256> make_crc32c_table() noexcept {
    std::array<uint32_t, 256> t{};
    for (uint32_t i = 0; i < 256u; ++i) {
        uint32_t c = i;
        for (int b = 0; b < 8; ++b) {
            c = (c >> 1) ^ (0x82F63B78u & (0u - (c & 1u)));
        }
        t[i] = c;
    }
    return t;
}

inline constexpr std::array<uint32_t, 256> kCrc32cTable = make_crc32c_table();

[[maybe_unused]] inline uint32_t crc32c_sw_bytes(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    for (size_t i = 0; i < len; ++i) {
        crc = (crc >> 8) ^ kCrc32cTable[(crc ^ data[i]) & 0xFFu];
    }
    return crc;
}

#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
#if !defined(__SSE4_2__)
__attribute__((noinline, target("sse4.2")))
#endif
inline uint32_t crc32c_sse42_bytes(uint32_t crc, const uint8_t* data, size_t len) noexcept {
    uint64_t acc = static_cast<uint64_t>(crc);
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t chunk = 0;
        std::memcpy(&chunk, data + i, 8u);
        acc = static_cast<uint64_t>(
            _mm_crc32_u64(static_cast<unsigned long long>(acc), static_cast<unsigned long long>(chunk)));
    }
    uint32_t acc32 = static_cast<uint32_t>(acc);
    for (; i < len; ++i) {
        acc32 = _mm_crc32_u8(acc32, data[i]);
    }
    return acc32;
}

#if !defined(__SSE4_2__)
__attribute__((noinline, target("sse4.2")))
#endif
inline uint32_t crc32c_sse42_u64(uint32_t crc, uint64_t val) noexcept {
    return static_cast<uint32_t>(
        _mm_crc32_u64(static_cast<unsigned long long>(crc), static_cast<unsigned long long>(val)));
}
#endif

inline uint16_t fold_crc16(uint32_t h) noexcept {
    const uint16_t f = static_cast<uint16_t>((h ^ (h >> 16)) & 0xFFFFu);
    return (f == 0u) ? 1u : f;
}

// ============================================================================
// Stage 2 JSON-Schema DFA Packed State Helpers
// ============================================================================
enum JsonPhase : uint8_t {
    kJPhaseExpectObjOpen          = 0,
    kJPhaseExpectKeyOrEnd         = 1,
    kJPhaseInKeyStr               = 2,
    kJPhaseExpectColon            = 3,
    kJPhaseExpectValue            = 4,
    kJPhaseInValStr               = 5,
    kJPhaseInValNum               = 6,
    kJPhaseAfterValue             = 7,
    kJPhaseExpectKeyAfterComma    = 8,
    kJPhaseExpectArrElemOrEnd     = 9,
    kJPhaseInArrStr               = 10,
    kJPhaseInArrNum               = 11,
    kJPhaseAfterArrElem           = 12,
    kJPhaseExpectArrElemAfterComma = 13,
    kJPhaseDone                   = 14,
};

inline constexpr uint16_t pack_schema_state(uint8_t obj_id, uint8_t prop_idx, uint8_t phase) noexcept {
    return static_cast<uint16_t>(
        ((static_cast<uint16_t>(obj_id) & 0x3Fu) << 10) |
        ((static_cast<uint16_t>(prop_idx) & 0x1Fu) << 5) |
        (static_cast<uint16_t>(phase) & 0x1Fu));
}

inline constexpr uint8_t unpack_obj_id(uint16_t s) noexcept { return static_cast<uint8_t>((s >> 10) & 0x3Fu); }
inline constexpr uint8_t unpack_prop_idx(uint16_t s) noexcept { return static_cast<uint8_t>((s >> 5) & 0x1Fu); }
inline constexpr uint8_t unpack_phase(uint16_t s) noexcept { return static_cast<uint8_t>(s & 0x1Fu); }

// ============================================================================
// Stage 3 Operator-Precedence LL-AST States
// ============================================================================
enum AstState : uint16_t {
    kAstStmtStart       = 0,
    kAstAfterExpr       = 1,
    kAstExpectExpr      = 2,
    kAstAfterLParen     = 3,
    kAstAfterDot        = 4,
    kAstAfterType       = 5,
    kAstAfterDeclIdent  = 6,
    kAstAfterUnary      = 7,
    kAstAfterComma      = 8,
    kAstAfterLBracket   = 9,
    kAstAfterCtrlKw     = 10,
    kAstAfterBinaryStar = 11,
    kAstAfterTypeStar   = 12,
    kAstAfterRBrace     = 13,
};

inline constexpr uint64_t cls_bit(uint8_t c) noexcept {
    return (c < 64u) ? (1ULL << c) : 0ULL;
}

inline bool is_ident_start_ch(uint8_t c) noexcept {
    return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z') || c == '_';
}

inline bool is_ident_cont_ch(uint8_t c) noexcept {
    return is_ident_start_ch(c) || (c >= '0' && c <= '9');
}

inline bool is_ascii_ws(uint8_t c) noexcept {
    return c == ' ' || c == '\t' || c == '\r' || c == '\n';
}

inline bool is_valid_json_escape_ch(uint8_t c) noexcept {
    return c == '"' || c == '\\' || c == '/' ||
           c == 'b' || c == 'f'  || c == 'n' ||
           c == 'r' || c == 't'  || c == 'u';
}

inline bool is_kw_type(std::string_view s) noexcept {
    return s == "int" || s == "uint8_t" || s == "uint16_t" || s == "uint32_t" || s == "uint64_t" ||
           s == "int8_t" || s == "int16_t" || s == "int32_t" || s == "int64_t" || s == "size_t" ||
           s == "float" || s == "double" || s == "bool" || s == "void" || s == "char" ||
           s == "auto" || s == "const" || s == "constexpr" || s == "static" || s == "inline" ||
           s == "unsigned" || s == "signed" || s == "long" || s == "short" || s == "string";
}

inline bool is_kw_decl(std::string_view s) noexcept {
    return s == "struct" || s == "class" || s == "enum" || s == "namespace" || s == "template" ||
           s == "typename" || s == "using" || s == "typedef" || s == "def" || s == "fn" ||
           s == "let" || s == "var" || s == "function" || s == "interface" || s == "type";
}

inline bool is_kw_ctrl(std::string_view s) noexcept {
    return s == "if" || s == "else" || s == "for" || s == "while" || s == "do" ||
           s == "switch" || s == "case" || s == "default" || s == "return" ||
           s == "break" || s == "continue" || s == "try" || s == "catch" ||
           s == "throw" || s == "yield" || s == "await" || s == "elif" || s == "import";
}

// Classify raw UTF-8 token string into TokenSyntaxSummary.
TokenSyntaxSummary classify_token_str(std::string_view sv) noexcept {
    TokenSyntaxSummary out{};
    if (sv.empty()) {
        out.lex_class = kClsOther;
        return out;
    }

    if (sv == "<tool_call>") {
        out.lex_class = kClsToolCallOpen;
        out.flags     = kLexStrSafe | kLexToolOrEosTag;
        return out;
    }
    if (sv == "</tool_call>") {
        out.lex_class = kClsToolCallClose;
        out.flags     = kLexStrSafe | kLexToolOrEosTag;
        return out;
    }
    if (sv == "<|endoftext|>" || sv == "<|im_end|>" || sv == "</s>") {
        out.lex_class = kClsEos;
        out.flags     = kLexStrSafe | kLexToolOrEosTag;
        return out;
    }

    bool has_quote_or_bs = false;
    bool has_ctrl        = false;
    bool has_nl          = false;
    bool all_ws          = true;
    bool all_spaces      = true;
    bool all_ident_cont  = true;
    bool all_num_part    = true;
    size_t punct_count   = 0;

    for (char ch : sv) {
        const uint8_t b = static_cast<uint8_t>(ch);
        if (b == '"' || b == '\\') has_quote_or_bs = true;
        if (b < 0x20u) has_ctrl = true;
        if (b == '\n' || b == '\r') has_nl = true;
        if (!is_ascii_ws(b)) all_ws = false;
        if (b != ' ' && b != '\t') all_spaces = false;
        if (!is_ident_cont_ch(b)) all_ident_cont = false;
        if (!((b >= '0' && b <= '9') || b == '.' || b == 'e' || b == 'E' || b == '+' || b == '-')) {
            all_num_part = false;
        }
        if (b == '{' || b == '}' || b == '(' || b == ')' || b == '[' || b == ']' ||
            b == ':' || b == ',' || b == ';' || b == '"' || b == '\'' || b == '\\') {
            ++punct_count;
        }
    }

    if (!has_quote_or_bs && !has_ctrl) out.flags |= kLexStrSafe;
    if (has_quote_or_bs)               out.flags |= kLexQuoteOrBslash;
    if (has_nl)                        out.flags |= kLexHasNewline;
    if (all_ident_cont)                out.flags |= kLexContinuesIdent;
    if (all_num_part)                  out.flags |= kLexJsonNumberPart;

    // Pure whitespace / newlines / Python indent tokens
    if (all_ws) {
        if (all_spaces) {
            out.lex_class = kClsSpace;
        } else if (has_nl) {
            // "\n" or "\r\n" vs "\n    "
            bool has_trailing_space = (sv.back() == ' ' || sv.back() == '\t');
            out.lex_class = has_trailing_space ? kClsIndent : kClsNewline;
        } else {
            out.lex_class = kClsStrCtrlChar;
        }
        return out;
    }

    // Raw unescaped non-whitespace control char (0x00..0x1F)
    if (has_ctrl && !has_nl) {
        out.lex_class = kClsStrCtrlChar;
        return out;
    }

    // Single-character quote / backslash
    if (sv == "\"") {
        out.lex_class = kClsDQuote;
        return out;
    }
    if (sv == "'") {
        out.lex_class = kClsSQuote;
        return out;
    }
    if (sv == "\\") {
        out.lex_class = kClsBackslash;
        return out;
    }

    // Trim leading horizontal spaces to classify single-symbol / word tokens
    size_t lead_sp = 0;
    while (lead_sp < sv.size() && (sv[lead_sp] == ' ' || sv[lead_sp] == '\t')) ++lead_sp;
    const std::string_view core = sv.substr(lead_sp);

    // Check simple delimiters (even with leading space, e.g. " {")
    if (core == "{") { out.lex_class = kClsLBrace;   out.net_delim_delta =  1; out.aux_idx = 0; return out; }
    if (core == "}") { out.lex_class = kClsRBrace;   out.net_delim_delta = -1; out.aux_idx = 0; return out; }
    if (core == "(") { out.lex_class = kClsLParen;   out.net_delim_delta =  1; out.aux_idx = 1; return out; }
    if (core == ")") { out.lex_class = kClsRParen;   out.net_delim_delta = -1; out.aux_idx = 1; return out; }
    if (core == "[") { out.lex_class = kClsLBracket; out.net_delim_delta =  1; out.aux_idx = 2; return out; }
    if (core == "]") { out.lex_class = kClsRBracket; out.net_delim_delta = -1; out.aux_idx = 2; return out; }

    // Single-token punctuation & operators (no quotes/backslashes/newlines)
    if (!has_quote_or_bs && !has_nl && !has_ctrl) {
        if (core == ":")  { out.lex_class = kClsColon;       return out; }
        if (core == ",")  { out.lex_class = kClsComma;       return out; }
        if (core == ";")  { out.lex_class = kClsSemicolon;   return out; }
        if (core == ".")  { out.lex_class = kClsDot;         return out; }
        if (core == "->" || core == "=>") { out.lex_class = kClsArrow; return out; }
        if (core == "::") { out.lex_class = kClsScope;       return out; }
        if (core == "?")  { out.lex_class = kClsQuestion;    return out; }
        if (core == "@" || core == "#") { out.lex_class = kClsAtHash; return out; }
        if (core == "//") { out.lex_class = kClsLineCmtOpen; return out; }
        if (core == "/*") { out.lex_class = kClsBlkCmtOpen;  return out; }
        if (core == "*/") { out.lex_class = kClsBlkCmtClose; return out; }
        if (core == "<")  { out.lex_class = kClsLAngle;      return out; }
        if (core == ">")  { out.lex_class = kClsRAngle;      return out; }

        if (core == "=" || core == "+=" || core == "-=" || core == "*=" || core == "/=") {
            out.lex_class = kClsOpAssign; return out;
        }
        if (core == "+" || core == "-") { out.lex_class = kClsOpAddSub; return out; }
        if (core == "*")  { out.lex_class = kClsOpStar;   return out; }
        if (core == "/")  { out.lex_class = kClsOpSlash;  return out; }
        if (core == "%")  { out.lex_class = kClsOpMulDiv; return out; }
        if (core == "==" || core == "!=" || core == "<=" || core == ">=") {
            out.lex_class = kClsOpCmp; return out;
        }
        if (core == "&&" || core == "||" || core == "&" || core == "|" || core == "^") {
            out.lex_class = kClsOpLogic; return out;
        }
        if (core == "!" || core == "~") { out.lex_class = kClsOpUnary;  return out; }
        if (core == "++" || core == "--") { out.lex_class = kClsOpIncDec; return out; }
        if (core == "<<" || core == ">>") { out.lex_class = kClsOpShift; return out; }

        if (core == "true")  { out.lex_class = kClsJsonTrue;  out.flags |= kLexStartsIdent; return out; }
        if (core == "false") { out.lex_class = kClsJsonFalse; out.flags |= kLexStartsIdent; return out; }
        if (core == "null")  { out.lex_class = kClsJsonNull;  out.flags |= kLexStartsIdent; return out; }

        // Pure integer / float literals
        {
            size_t i = 0;
            if (i < core.size() && core[i] == '-') ++i;
            bool has_digit = false, has_dot_or_exp = false, bad_num = false;
            for (; i < core.size(); ++i) {
                const char c = core[i];
                if (c >= '0' && c <= '9') {
                    has_digit = true;
                } else if (c == '.' || c == 'e' || c == 'E' ||
                           ((c == '+' || c == '-') && i > 0 && (core[i - 1] == 'e' || core[i - 1] == 'E'))) {
                    has_dot_or_exp = true;
                } else {
                    bad_num = true;
                    break;
                }
            }
            if (!bad_num && has_digit) {
                out.lex_class = has_dot_or_exp ? kClsFloatLit : kClsIntLit;
                out.flags |= kLexJsonNumberPart;
                return out;
            }
        }

        // Pure identifier / keyword
        if (!core.empty() && is_ident_start_ch(static_cast<uint8_t>(core[0]))) {
            bool all_id = true;
            for (char c : core) {
                if (!is_ident_cont_ch(static_cast<uint8_t>(c))) { all_id = false; break; }
            }
            if (all_id) {
                out.flags |= kLexStartsIdent;
                if (is_kw_type(core)) {
                    out.lex_class = kClsKwType;
                } else if (is_kw_decl(core)) {
                    out.lex_class = kClsKwDecl;
                } else if (is_kw_ctrl(core)) {
                    out.lex_class = kClsKwCtrl;
                } else if (lead_sp == 0u && core[0] == '_') {
                    out.lex_class = kClsIdentCont;
                } else if (lead_sp == 0u && core.size() == 1u &&
                           is_valid_json_escape_ch(static_cast<uint8_t>(core[0]))) {
                    out.lex_class = kClsStrEscChar;
                } else {
                    out.lex_class = kClsIdentStart;
                }
                return out;
            }
        }
    }

    // Compound multi-punctuation / quote / newline tokens -> micro-DFA dispatch
    if (has_quote_or_bs || has_nl || punct_count >= 1u) {
        out.flags |= kLexCompoundMulti;
        out.net_delim_delta = -128;
        bool only_close = true;
        for (char c : sv) {
            if (c != '}' && c != ')' && c != ']' && c != ' ') { only_close = false; break; }
        }
        if (only_close && punct_count >= 2u) {
            out.lex_class = kClsCompoundClose;
        } else if (has_quote_or_bs || sv.find(':') != std::string_view::npos || sv.find(',') != std::string_view::npos) {
            out.lex_class = kClsCompoundJson;
        } else {
            out.lex_class = kClsCompoundCode;
        }
        return out;
    }

    // Safe string-interior text (paths, mixed safe chars, etc.)
    out.lex_class = kClsStrSafeText;
    return out;
}

// ============================================================================
// AVX2 VPORD Vocab Bitmask Synthesizer (4-YMM Register Tiled, up to 262,144)
// ============================================================================
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
__attribute__((noinline, target("avx2")))
void synthesize_vocab_mask_avx2_impl(
    const uint64_t* const* ptrs,
    size_t cnt,
    uint64_t* out_mask,
    size_t n_words64) noexcept {
    const size_t vec_end = n_words64 & ~size_t(15u);
    for (size_t q = 0; q < vec_end; q += 16u) {
        const uint64_t* p0 = ptrs[0] + q;
        __m256i a0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 0u));
        __m256i a1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 4u));
        __m256i a2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 8u));
        __m256i a3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p0 + 12u));
        for (size_t c = 1; c < cnt; ++c) {
            const uint64_t* pc = ptrs[c] + q;
            a0 = _mm256_or_si256(a0, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pc + 0u)));
            a1 = _mm256_or_si256(a1, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pc + 4u)));
            a2 = _mm256_or_si256(a2, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pc + 8u)));
            a3 = _mm256_or_si256(a3, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(pc + 12u)));
        }
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_mask + q + 0u), a0);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_mask + q + 4u), a1);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_mask + q + 8u), a2);
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out_mask + q + 12u), a3);
    }
    // Scalar tail for any remaining qwords up to n_words64
    for (size_t q = vec_end; q < n_words64; ++q) {
        uint64_t a = ptrs[0][q];
        for (size_t c = 1; c < cnt; ++c) a |= ptrs[c][q];
        out_mask[q] = a;
    }
    // Zero any trailing sector-padding qwords [n_words64..kVocabMaskStrideWords64)
    for (size_t q = n_words64; q < kVocabMaskStrideWords64; ++q) {
        out_mask[q] = 0ULL;
    }
}
#endif

inline void apply_vocab_patch(
    uint64_t* out_mask,
    const uint32_t* patch_toks,
    uint8_t n_patch,
    bool patch_is_allowlist) noexcept {
    if (patch_toks == nullptr || n_patch == 0u) return;
    if (patch_is_allowlist) {
        std::memset(out_mask, 0, kVocabMaskBytes);
        for (uint8_t i = 0; i < n_patch; ++i) {
            const uint32_t t = patch_toks[i];
            if (t < kVocabSize) {
                out_mask[t >> 6] |= (1ULL << (t & 63u));
            }
        }
    } else {
        for (uint8_t i = 0; i < n_patch; ++i) {
            const uint32_t t = patch_toks[i];
            if (t < kVocabSize) {
                out_mask[t >> 6] &= ~(1ULL << (t & 63u));
            }
        }
    }
}

} // namespace

// ============================================================================
// Public CRC32C Entrypoints
// ============================================================================
uint32_t crc32c_bytes(uint32_t init_crc, const uint8_t* data, size_t len) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
    return crc32c_sse42_bytes(init_crc, data, len);
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool s_sse42 = cpu_has_sse42();
    if (s_sse42) [[likely]] {
        return crc32c_sse42_bytes(init_crc, data, len);
    }
    return crc32c_sw_bytes(init_crc, data, len);
#elif defined(__ARM_FEATURE_CRC32)
    uint32_t acc = init_crc;
    size_t i = 0;
    for (; i + 8u <= len; i += 8u) {
        uint64_t chunk = 0;
        std::memcpy(&chunk, data + i, 8u);
        acc = __crc32cd(acc, chunk);
    }
    for (; i < len; ++i) {
        acc = __crc32cb(acc, data[i]);
    }
    return acc;
#else
    return crc32c_sw_bytes(init_crc, data, len);
#endif
}

uint32_t crc32c_u64(uint32_t init_crc, uint64_t val) noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && defined(__SSE4_2__)
    return crc32c_sse42_u64(init_crc, val);
#elif (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    static const bool s_sse42 = cpu_has_sse42();
    if (s_sse42) [[likely]] {
        return crc32c_sse42_u64(init_crc, val);
    }
    uint8_t buf[8];
    std::memcpy(buf, &val, 8u);
    return crc32c_sw_bytes(init_crc, buf, 8u);
#elif defined(__ARM_FEATURE_CRC32)
    return __crc32cd(init_crc, val);
#else
    uint8_t buf[8];
    std::memcpy(buf, &val, 8u);
    return crc32c_sw_bytes(init_crc, buf, 8u);
#endif
}

// ============================================================================
// 32 KiB 4-Way Set-Associative Scoped Symbol Filter
// ============================================================================
void ScopedSymbolFilter::clear() noexcept {
    std::memset(table_, 0, sizeof(table_));
}

void ScopedSymbolFilter::insert_crc32(uint32_t raw_crc, uint16_t scope_gen) noexcept {
    const uint32_t key   = (raw_crc == 0u) ? 1u : raw_crc;
    const uint16_t tag   = fold_crc16(key);
    const size_t   set   = static_cast<size_t>(key & (kNumSets - 1u));
    Slot*          ways  = table_[set];

    size_t victim = 0;
    uint16_t min_gen = ways[0].scope_gen;
    for (size_t w = 0; w < kNumWays; ++w) {
        if (ways[w].crc32 == key) {
            ways[w].scope_gen = scope_gen;
            return;
        }
        if (ways[w].crc32 == 0u) {
            ways[w] = Slot{key, tag, scope_gen};
            return;
        }
        if (ways[w].scope_gen < min_gen) {
            min_gen = ways[w].scope_gen;
            victim  = w;
        }
    }
    ways[victim] = Slot{key, tag, scope_gen};
}

void ScopedSymbolFilter::insert_symbol(std::string_view ident, uint16_t scope_gen) noexcept {
    if (ident.empty()) return;
    const uint32_t h = crc32c_bytes(0u, reinterpret_cast<const uint8_t*>(ident.data()), ident.size());
    insert_crc32(h, scope_gen);
}

bool ScopedSymbolFilter::contains_crc32(uint32_t raw_crc) const noexcept {
    const uint32_t key  = (raw_crc == 0u) ? 1u : raw_crc;
    const size_t   set  = static_cast<size_t>(key & (kNumSets - 1u));
    const Slot*    ways = table_[set];
    return (ways[0].crc32 == key) || (ways[1].crc32 == key) ||
           (ways[2].crc32 == key) || (ways[3].crc32 == key);
}

bool ScopedSymbolFilter::contains_symbol(std::string_view ident) const noexcept {
    if (ident.empty()) return false;
    const uint32_t h = crc32c_bytes(0u, reinterpret_cast<const uint8_t*>(ident.data()), ident.size());
    return contains_crc32(h);
}

void ScopedSymbolFilter::ingest_prefetch_crcs(const uint64_t crcs[16], uint16_t scope_gen) noexcept {
    for (size_t i = 0; i < 16u; ++i) {
        if (crcs[i] != 0ULL) {
            insert_crc32(static_cast<uint32_t>(crcs[i] & 0xFFFFFFFFULL), scope_gen);
        }
    }
}

// ============================================================================
// SyntaxVerifier Lifecycle & Table Construction
// ============================================================================
SyntaxVerifier::SyntaxVerifier() {
    has_avx2_  = cpu_has_avx2();
    has_sse42_ = cpu_has_sse42();

    syntax_lut_ = static_cast<TokenSyntaxSummary*>(
        ::operator new(kVocabSize * sizeof(TokenSyntaxSummary), std::align_val_t{64}));
    class_bitsets_ = static_cast<uint64_t*>(
        ::operator new(kNumLexClasses * kVocabMaskStrideWords64 * sizeof(uint64_t), std::align_val_t{64}));
    vocab_spans_ = static_cast<TokSpan*>(
        ::operator new(kVocabSize * sizeof(TokSpan), std::align_val_t{64}));

    std::fill_n(syntax_lut_, kVocabSize, TokenSyntaxSummary{});
    std::memset(class_bitsets_, 0, kNumLexClasses * kVocabMaskStrideWords64 * sizeof(uint64_t));
    std::fill_n(vocab_spans_, kVocabSize, TokSpan{});
    build_ast_tables();
}

SyntaxVerifier::~SyntaxVerifier() {
    if (syntax_lut_ != nullptr)    ::operator delete(syntax_lut_, std::align_val_t{64});
    if (class_bitsets_ != nullptr) ::operator delete(class_bitsets_, std::align_val_t{64});
    if (vocab_spans_ != nullptr)   ::operator delete(vocab_spans_, std::align_val_t{64});
}

void SyntaxVerifier::build_ast_tables() noexcept {
    const uint64_t kWsCmt =
        cls_bit(kClsSpace) | cls_bit(kClsNewline) | cls_bit(kClsIndent) |
        cls_bit(kClsLineCmtOpen) | cls_bit(kClsBlkCmtOpen) | cls_bit(kClsBlkCmtClose);

    const uint64_t kLiterals =
        cls_bit(kClsIntLit) | cls_bit(kClsFloatLit) |
        cls_bit(kClsJsonTrue) | cls_bit(kClsJsonFalse) | cls_bit(kClsJsonNull) |
        cls_bit(kClsDQuote) | cls_bit(kClsSQuote) |
        cls_bit(kClsStrSafeText) | cls_bit(kClsStrEscChar);

    const uint64_t kIdents =
        cls_bit(kClsIdentStart) | cls_bit(kClsIdentCont) | cls_bit(kClsStrEscChar);

    const uint64_t kExprStart =
        kIdents | kLiterals |
        cls_bit(kClsLParen) | cls_bit(kClsLBracket) | cls_bit(kClsLBrace) |
        cls_bit(kClsOpUnary) | cls_bit(kClsOpAddSub) | cls_bit(kClsOpStar) |
        cls_bit(kClsOpIncDec) | cls_bit(kClsOpLogic) |
        cls_bit(kClsCompoundCode) | cls_bit(kClsCompoundJson) |
        kWsCmt;

    const uint64_t kBinaryOps =
        cls_bit(kClsOpAssign) | cls_bit(kClsOpAddSub) | cls_bit(kClsOpMulDiv) |
        cls_bit(kClsOpStar) | cls_bit(kClsOpSlash) | cls_bit(kClsOpCmp) |
        cls_bit(kClsOpLogic) | cls_bit(kClsOpShift) |
        cls_bit(kClsLAngle) | cls_bit(kClsRAngle);

    const uint64_t kStmtStarters =
        kExprStart |
        cls_bit(kClsKwType) | cls_bit(kClsKwDecl) | cls_bit(kClsKwCtrl) |
        cls_bit(kClsSemicolon) | cls_bit(kClsRBrace) | cls_bit(kClsCompoundClose) |
        cls_bit(kClsAtHash) | cls_bit(kClsToolCallOpen) | cls_bit(kClsEos);

    const uint64_t kAfterExpr =
        kBinaryOps |
        cls_bit(kClsOpIncDec) | cls_bit(kClsLParen) | cls_bit(kClsLBracket) |
        cls_bit(kClsLBrace) | cls_bit(kClsDot) | cls_bit(kClsArrow) | cls_bit(kClsScope) |
        cls_bit(kClsSemicolon) | cls_bit(kClsComma) | cls_bit(kClsColon) | cls_bit(kClsQuestion) |
        cls_bit(kClsRParen) | cls_bit(kClsRBracket) | cls_bit(kClsRBrace) |
        cls_bit(kClsCompoundCode) | cls_bit(kClsCompoundClose) | cls_bit(kClsEos) |
        kWsCmt;

    const uint64_t kExpectExpr =
        kExprStart | cls_bit(kClsKwType); // Forbids ';', ',', ')', ']', '}', '/', '*', '==', '=', '.'!

    const uint64_t kAfterLParen =
        kExprStart | cls_bit(kClsRParen) | cls_bit(kClsKwType) | cls_bit(kClsKwDecl);

    const uint64_t kAfterDot =
        kIdents | cls_bit(kClsOpStar) | cls_bit(kClsKwCtrl) | cls_bit(kClsKwDecl) | kWsCmt;

    const uint64_t kAfterType =
        kIdents | cls_bit(kClsKwType) | cls_bit(kClsKwDecl) |
        cls_bit(kClsOpStar) | cls_bit(kClsOpLogic) |
        cls_bit(kClsLAngle) | cls_bit(kClsRAngle) | cls_bit(kClsScope) |
        cls_bit(kClsLParen) | cls_bit(kClsLBrace) | cls_bit(kClsLBracket) |
        cls_bit(kClsRParen) | cls_bit(kClsComma) |
        kWsCmt;

    const uint64_t kAfterDeclIdent =
        kAfterExpr | cls_bit(kClsLBrace) | cls_bit(kClsColon);

    const uint64_t kAfterUnary =
        kIdents | kLiterals |
        cls_bit(kClsLParen) | cls_bit(kClsLBracket) |
        cls_bit(kClsOpUnary) | cls_bit(kClsOpAddSub) | cls_bit(kClsOpStar) | cls_bit(kClsOpIncDec) |
        kWsCmt;

    const uint64_t kAfterComma =
        kExprStart | cls_bit(kClsKwType) | cls_bit(kClsKwDecl) | cls_bit(kClsRBrace);

    const uint64_t kAfterLBracket =
        kExprStart | cls_bit(kClsRBracket) | cls_bit(kClsKwType);

    const uint64_t kAfterCtrlKw =
        kExprStart | cls_bit(kClsSemicolon) | cls_bit(kClsColon) | cls_bit(kClsKwType) | cls_bit(kClsKwCtrl);

    const uint64_t kAfterBinaryStar =
        kIdents | kLiterals |
        cls_bit(kClsLParen) | cls_bit(kClsLBracket) |
        cls_bit(kClsOpUnary) | cls_bit(kClsOpAddSub) | cls_bit(kClsOpStar) |
        cls_bit(kClsKwType) | kWsCmt; // Strictly forbids kClsOpSlash ('a * / b')!

    const uint64_t kAfterTypeStar =
        kAfterType | cls_bit(kClsOpAssign) | cls_bit(kClsSemicolon);

    const uint64_t kAfterRBrace =
        kStmtStarters | cls_bit(kClsRParen) | cls_bit(kClsRBracket) |
        cls_bit(kClsComma) | cls_bit(kClsSemicolon) | cls_bit(kClsDot) | cls_bit(kClsArrow);

    for (size_t i = 0; i < kAstStateCount; ++i) {
        ast_allow_mask_[i] = kStmtStarters;
    }
    ast_allow_mask_[kAstStmtStart]       = kStmtStarters;
    ast_allow_mask_[kAstAfterExpr]       = kAfterExpr;
    ast_allow_mask_[kAstExpectExpr]      = kExpectExpr;
    ast_allow_mask_[kAstAfterLParen]     = kAfterLParen;
    ast_allow_mask_[kAstAfterDot]        = kAfterDot;
    ast_allow_mask_[kAstAfterType]       = kAfterType;
    ast_allow_mask_[kAstAfterDeclIdent]  = kAfterDeclIdent;
    ast_allow_mask_[kAstAfterUnary]      = kAfterUnary;
    ast_allow_mask_[kAstAfterComma]      = kAfterComma;
    ast_allow_mask_[kAstAfterLBracket]   = kAfterLBracket;
    ast_allow_mask_[kAstAfterCtrlKw]     = kAfterCtrlKw;
    ast_allow_mask_[kAstAfterBinaryStar] = kAfterBinaryStar;
    ast_allow_mask_[kAstAfterTypeStar]   = kAfterTypeStar;
    ast_allow_mask_[kAstAfterRBrace]     = kAfterRBrace;
}

void SyntaxVerifier::compile_vocab(std::span<const std::string_view> vocab_tokens, KettleCoopShm* mirror_shm) {
    std::memset(class_bitsets_, 0, kNumLexClasses * kVocabMaskStrideWords64 * sizeof(uint64_t));
    std::fill_n(vocab_spans_, kVocabSize, TokSpan{});
    vocab_bytes_.clear();
    n_compound_pool_ = 0;
    dquote_tok_id_   = 0xFFFFFFFFu;

    size_t total_bytes = 0;
    const size_t count = std::min(vocab_tokens.size(), kVocabSize);
    for (size_t i = 0; i < count; ++i) {
        total_bytes += vocab_tokens[i].size();
    }
    vocab_bytes_.reserve(total_bytes + 64u);

    std::unordered_map<std::string_view, uint8_t> compound_dedup;

    for (size_t t = 0; t < kVocabSize; ++t) {
        TokenSyntaxSummary sum{};
        if (t < count) {
            const std::string_view sv = vocab_tokens[t];
            const uint32_t off = static_cast<uint32_t>(vocab_bytes_.size());
            vocab_bytes_.insert(vocab_bytes_.end(), sv.begin(), sv.end());
            vocab_spans_[t] = TokSpan{off, static_cast<uint16_t>(std::min<size_t>(sv.size(), 65535u)), 0u};

            sum = classify_token_str(sv);
            if (sv == "\"" && dquote_tok_id_ == 0xFFFFFFFFu) {
                dquote_tok_id_ = static_cast<uint32_t>(t);
            }
            if ((sum.flags & kLexCompoundMulti) != 0u) {
                if (sv.size() <= 15u) {
                    const std::string_view stored(vocab_bytes_.data() + off, sv.size());
                    auto it = compound_dedup.find(stored);
                    if (it != compound_dedup.end()) {
                        sum.aux_idx = it->second;
                    } else if (n_compound_pool_ < 254u) {
                        const uint8_t idx = n_compound_pool_++;
                        compound_pool_[idx].len = static_cast<uint8_t>(sv.size());
                        std::memcpy(compound_pool_[idx].bytes, sv.data(), sv.size());
                        compound_dedup.emplace(stored, idx);
                        sum.aux_idx = idx;
                    } else {
                        sum.aux_idx = 255u; // Fallback to vocab_bytes_ span
                    }
                } else {
                    sum.aux_idx = 255u;
                }
            }
        } else {
            sum.lex_class = kClsOther;
            sum.flags     = kLexStrSafe;
        }

        syntax_lut_[t] = sum;
        const uint8_t cls = (sum.lex_class < kNumLexClasses) ? sum.lex_class : static_cast<uint8_t>(kClsOther);
        class_bitsets_[static_cast<size_t>(cls) * kVocabMaskStrideWords64 + (t >> 6)] |= (1ULL << (t & 63u));
    }

    if (mirror_shm != nullptr) {
        std::memcpy(mirror_shm->syntax_lut, syntax_lut_, kVocabSize * sizeof(TokenSyntaxSummary));
    }
}

std::string_view SyntaxVerifier::token_text(uint32_t tok) const noexcept {
    if (tok >= kVocabSize) return {};
    const TokSpan sp = vocab_spans_[tok];
    if (sp.len == 0u || static_cast<size_t>(sp.offset) + sp.len > vocab_bytes_.size()) return {};
    return std::string_view(vocab_bytes_.data() + sp.offset, sp.len);
}

// ============================================================================
// Stage 2 JSON-Schema & Minimized 16 KiB Subword DAWG Compilation
// ============================================================================
void SyntaxVerifier::clear_schemas() {
    pending_schemas_.clear();
    dawg_candidate_toks_.clear();
    std::fill_n(schemas_, kMaxSchemas, CompiledSchema{});
    std::fill_n(dawg_nodes_, kMaxDawgNodes, DawgNode{});
    std::fill_n(dawg_edges_, kMaxDawgEdges, DawgEdge{});
    n_schemas_    = 0;
    n_dawg_nodes_ = 1; // 0 reserved as inactive
    n_dawg_edges_ = 0;
}

uint16_t SyntaxVerifier::register_object_schema(const JsonObjectSchemaDef& def) {
    if (pending_schemas_.size() >= kMaxSchemas) return 0u;
    const uint16_t id = static_cast<uint16_t>(pending_schemas_.size());
    pending_schemas_.push_back(def);
    return id;
}

void SyntaxVerifier::finalize_schemas() {
    std::fill_n(schemas_, kMaxSchemas, CompiledSchema{});
    std::fill_n(dawg_nodes_, kMaxDawgNodes, DawgNode{});
    std::fill_n(dawg_edges_, kMaxDawgEdges, DawgEdge{});
    dawg_candidate_toks_.clear();
    n_schemas_    = static_cast<uint16_t>(std::min<size_t>(pending_schemas_.size(), kMaxSchemas));
    n_dawg_nodes_ = 1; // 0 = inactive
    n_dawg_edges_ = 0;

    // Canonical node signature for bottom-up DAWG suffix minimization.
    struct CanonKey {
        uint8_t is_terminal = 0;
        uint8_t prop_id     = 0;
        std::vector<std::pair<uint8_t, uint16_t>> edges;
        bool operator<(const CanonKey& o) const noexcept {
            if (is_terminal != o.is_terminal) return is_terminal < o.is_terminal;
            if (prop_id != o.prop_id) return prop_id < o.prop_id;
            return edges < o.edges;
        }
    };
    std::map<CanonKey, uint16_t> dedup_map;

    struct TrieNode {
        uint8_t is_terminal = 0;
        uint8_t prop_id     = 0;
        std::map<uint8_t, uint32_t> children;
    };

    auto compile_trie_to_dawg = [&](const std::vector<std::pair<std::string, uint8_t>>& entries) -> uint16_t {
        std::vector<TrieNode> trie(1);
        for (const auto& [word, pid] : entries) {
            uint32_t cur = 0;
            for (char ch : word) {
                const uint8_t b = static_cast<uint8_t>(ch);
                auto it = trie[cur].children.find(b);
                if (it == trie[cur].children.end()) {
                    const uint32_t nxt = static_cast<uint32_t>(trie.size());
                    trie.emplace_back();
                    trie[cur].children.emplace(b, nxt);
                    cur = nxt;
                } else {
                    cur = it->second;
                }
            }
            trie[cur].is_terminal = 1u;
            trie[cur].prop_id     = pid;
        }

        std::vector<uint16_t> compiled_id(trie.size(), 0u);
        // Post-order minimization: children always have larger indices than parents in construction order.
        for (size_t idx = trie.size(); idx-- > 0;) {
            CanonKey ck;
            ck.is_terminal = trie[idx].is_terminal;
            ck.prop_id     = trie[idx].prop_id;
            ck.edges.reserve(trie[idx].children.size());
            for (const auto& [ch, child_idx] : trie[idx].children) {
                ck.edges.emplace_back(ch, compiled_id[child_idx]);
            }
            auto it = dedup_map.find(ck);
            if (it != dedup_map.end()) {
                compiled_id[idx] = it->second;
            } else {
                if (n_dawg_nodes_ >= kMaxDawgNodes ||
                    static_cast<size_t>(n_dawg_edges_) + ck.edges.size() > kMaxDawgEdges) {
                    compiled_id[idx] = 0u;
                    continue;
                }
                const uint16_t nid = n_dawg_nodes_++;
                DawgNode& dn   = dawg_nodes_[nid];
                dn.edge_offset = n_dawg_edges_;
                dn.edge_count  = static_cast<uint8_t>(std::min<size_t>(ck.edges.size(), 255u));
                dn.is_terminal = ck.is_terminal;
                dn.prop_id     = ck.prop_id;
                for (uint8_t e = 0; e < dn.edge_count; ++e) {
                    dawg_edges_[n_dawg_edges_++] = DawgEdge{ck.edges[e].first, 0u, ck.edges[e].second};
                }
                dedup_map.emplace(std::move(ck), nid);
                compiled_id[idx] = nid;
            }
        }
        return compiled_id[0];
    };

    std::vector<std::string> all_dawg_words;
    for (uint16_t s = 0; s < n_schemas_; ++s) {
        const JsonObjectSchemaDef& src = pending_schemas_[s];
        CompiledSchema& dst            = schemas_[s];
        dst.allow_additional           = src.allow_additional ? 1u : 0u;
        dst.num_props                  = static_cast<uint8_t>(std::min<size_t>(src.properties.size(), kMaxPropsPerObj));
        dst.required_mask              = 0u;

        std::vector<std::pair<std::string, uint8_t>> key_entries;
        key_entries.reserve(dst.num_props);

        for (uint8_t p = 0; p < dst.num_props; ++p) {
            const JsonPropDef& pd = src.properties[p];
            if (pd.required) {
                dst.required_mask |= (1u << p);
            }
            dst.props[p].val_type  = pd.val_type;
            dst.props[p].elem_type = pd.elem_type;
            key_entries.emplace_back(pd.name, p);
            all_dawg_words.push_back(pd.name);

            if (pd.val_type == JsonValueType::Object ||
                (pd.val_type == JsonValueType::Array && pd.elem_type == JsonValueType::Object)) {
                dst.props[p].child_ref = pd.child_obj_id;
            } else if (pd.val_type == JsonValueType::EnumString ||
                       (pd.val_type == JsonValueType::Array && pd.elem_type == JsonValueType::EnumString)) {
                std::vector<std::pair<std::string, uint8_t>> enum_entries;
                enum_entries.reserve(pd.enum_values.size());
                for (size_t e = 0; e < pd.enum_values.size(); ++e) {
                    enum_entries.emplace_back(pd.enum_values[e], static_cast<uint8_t>(e & 0xFFu));
                    all_dawg_words.push_back(pd.enum_values[e]);
                }
                dst.props[p].child_ref = compile_trie_to_dawg(enum_entries);
            }
        }
        dst.key_dawg_root = compile_trie_to_dawg(key_entries);
    }

    // Cold pre-index: collect vocab token IDs that appear as substrings of any registered key/enum word
    // so collect_dawg_patch() runs in < 0.1 us without ever scanning all 152,064 tokens.
    if (!all_dawg_words.empty()) {
        for (uint32_t t = 0; t < kVocabSize; ++t) {
            const std::string_view sv = token_text(t);
            if (sv.empty() || sv.size() > 32u) continue;
            if ((syntax_lut_[t].flags & kLexStrSafe) == 0u) continue;
            for (const std::string& w : all_dawg_words) {
                if (w.find(sv) != std::string::npos) {
                    dawg_candidate_toks_.push_back(t);
                    break;
                }
            }
            if (dawg_candidate_toks_.size() >= 512u) break;
        }
    }
}

uint16_t SyntaxVerifier::step_dawg_byte(uint16_t node, uint8_t ch) const noexcept {
    if (node == 0u || node >= n_dawg_nodes_) return 0u;
    const DawgNode& dn = dawg_nodes_[node];
    const uint16_t base = dn.edge_offset;
    for (uint8_t i = 0; i < dn.edge_count; ++i) {
        const DawgEdge& e = dawg_edges_[base + i];
        if (e.ch == ch) return e.next_node;
        if (e.ch > ch) return 0u; // Edges sorted ascending by ch
    }
    return 0u;
}

uint16_t SyntaxVerifier::step_dawg_span(uint16_t node, std::string_view sv) const noexcept {
    uint16_t cur = node;
    for (char c : sv) {
        cur = step_dawg_byte(cur, static_cast<uint8_t>(c));
        if (cur == 0u) return 0u;
    }
    return cur;
}

// ============================================================================
// State Initializers
// ============================================================================
SyntaxVerifierState SyntaxVerifier::init_code_state(bool python_mode) const noexcept {
    SyntaxVerifierState st{};
    st.lex_mode     = kLexModeCode;
    st.lex_flags    = python_mode ? kLexFlagPyMode : 0u;
    st.ast_lr_state = kAstStmtStart;
    return st;
}

SyntaxVerifierState SyntaxVerifier::init_json_state(uint16_t root_obj_id) const noexcept {
    SyntaxVerifierState st{};
    st.lex_mode = kLexModeJsonObj;
    const uint8_t oid = (root_obj_id < n_schemas_) ? static_cast<uint8_t>(root_obj_id) : 0u;
    st.schema_dfa_state = pack_schema_state(oid, 0u, kJPhaseExpectObjOpen);
    st.schema_seen_keys = 0u;
    st.schema_req_keys  = (oid < n_schemas_) ? schemas_[oid].required_mask : 0u;
    st.schema_depth     = 0u;
    return st;
}

// ============================================================================
// Stage 1 + Stage 2: JSON String & Schema DFA Execution
// ============================================================================
bool SyntaxVerifier::finish_json_number(SyntaxVerifierState& st) const noexcept {
    if ((st.lex_flags & kLexFlagAfterColon) != 0u) {
        // Bare '-' without any digits
        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }
    const uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
    const uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
    const uint8_t phase = unpack_phase(st.schema_dfa_state);
    st.lex_flags &= static_cast<uint8_t>(~(kLexFlagAfterColon | kLexFlagNumHasDot));
    if (phase == kJPhaseInValNum) {
        st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterValue);
    } else if (phase == kJPhaseInArrNum) {
        st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterArrElem);
    }
    return true;
}

bool SyntaxVerifier::step_json_literal(SyntaxVerifierState& st, JsonValueType lit_type) const noexcept {
    const uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
    const uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
    const uint8_t phase = unpack_phase(st.schema_dfa_state);
    if (oid >= n_schemas_) {
        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }
    const CompiledProp& prop = schemas_[oid].props[pid];

    if (phase == kJPhaseExpectValue) {
        if (prop.val_type != lit_type) {
            st.reject_code = VerifierReject::SchemaType;
            return false;
        }
        st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterValue);
        return true;
    }
    if (phase == kJPhaseExpectArrElemOrEnd || phase == kJPhaseExpectArrElemAfterComma) {
        if (prop.elem_type != lit_type) {
            st.reject_code = VerifierReject::SchemaType;
            return false;
        }
        st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterArrElem);
        return true;
    }
    st.reject_code = VerifierReject::JsonSyntax;
    return false;
}

bool SyntaxVerifier::step_json_str_byte(SyntaxVerifierState& st, uint8_t ch) const noexcept {
    // Unescaped ASCII control chars 0x00..0x1F are strictly illegal in RFC 8259 JSON strings.
    if (ch < 0x20u) {
        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }

    if ((st.lex_flags & kLexFlagEscapePend) != 0u) {
        if (!is_valid_json_escape_ch(ch)) {
            st.reject_code = VerifierReject::JsonSyntax;
            return false;
        }
        st.lex_flags &= static_cast<uint8_t>(~kLexFlagEscapePend);
        if (st.subword_trie_node != 0u) {
            st.subword_trie_node = step_dawg_byte(st.subword_trie_node, ch);
            if (st.subword_trie_node == 0u) {
                st.reject_code = VerifierReject::SchemaKey;
                return false;
            }
        }
        return true;
    }

    if (ch == '\\') {
        st.lex_flags |= kLexFlagEscapePend;
        return true;
    }

    if (ch == '"') {
        // Closing JSON string
        const uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
        const uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
        const uint8_t phase = unpack_phase(st.schema_dfa_state);
        st.lex_mode = kLexModeJsonObj;

        if (phase == kJPhaseInKeyStr) {
            if (st.subword_trie_node == 0u || dawg_nodes_[st.subword_trie_node].is_terminal == 0u) {
                st.reject_code = VerifierReject::SchemaKey;
                return false;
            }
            const uint8_t matched_pid = dawg_nodes_[st.subword_trie_node].prop_id;
            if (matched_pid >= kMaxPropsPerObj) {
                st.reject_code = VerifierReject::SchemaKey;
                return false;
            }
            const uint32_t bit = 1u << matched_pid;
            if ((st.schema_seen_keys & bit) != 0u) {
                // Hard-prune duplicate JSON keys
                st.reject_code = VerifierReject::SchemaKey;
                return false;
            }
            st.schema_seen_keys |= bit;
            st.schema_req_keys  &= ~bit;
            st.subword_trie_node = 0u;
            st.schema_dfa_state  = pack_schema_state(oid, matched_pid, kJPhaseExpectColon);
            return true;
        }

        if (phase == kJPhaseInValStr) {
            if (st.subword_trie_node != 0u) {
                if (dawg_nodes_[st.subword_trie_node].is_terminal == 0u) {
                    st.reject_code = VerifierReject::SchemaKey;
                    return false;
                }
                st.subword_trie_node = 0u;
            }
            st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterValue);
            return true;
        }

        if (phase == kJPhaseInArrStr) {
            if (st.subword_trie_node != 0u) {
                if (dawg_nodes_[st.subword_trie_node].is_terminal == 0u) {
                    st.reject_code = VerifierReject::SchemaKey;
                    return false;
                }
                st.subword_trie_node = 0u;
            }
            st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterArrElem);
            return true;
        }

        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }

    // Normal byte inside JSON string
    if (st.subword_trie_node != 0u) {
        st.subword_trie_node = step_dawg_byte(st.subword_trie_node, ch);
        if (st.subword_trie_node == 0u) {
            st.reject_code = VerifierReject::SchemaKey;
            return false;
        }
    }
    return true;
}

bool SyntaxVerifier::enter_json_value_open(SyntaxVerifierState& st, uint8_t ch) const noexcept {
    const uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
    const uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
    const uint8_t phase = unpack_phase(st.schema_dfa_state);
    if (oid >= n_schemas_) {
        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }
    const CompiledProp& prop = schemas_[oid].props[pid];
    const bool in_arr        = (phase == kJPhaseExpectArrElemOrEnd || phase == kJPhaseExpectArrElemAfterComma);
    const JsonValueType want = in_arr ? prop.elem_type : prop.val_type;

    if (ch == '"') {
        if (want == JsonValueType::String) {
            st.lex_mode          = kLexModeJsonStr;
            st.subword_trie_node = 0u;
            st.schema_dfa_state  = pack_schema_state(oid, pid, in_arr ? kJPhaseInArrStr : kJPhaseInValStr);
            return true;
        }
        if (want == JsonValueType::EnumString) {
            st.lex_mode          = kLexModeJsonStr;
            st.subword_trie_node = prop.child_ref;
            st.schema_dfa_state  = pack_schema_state(oid, pid, in_arr ? kJPhaseInArrStr : kJPhaseInValStr);
            return true;
        }
        st.reject_code = VerifierReject::SchemaType;
        return false;
    }

    if (ch == '{') {
        if (want != JsonValueType::Object || prop.child_ref >= n_schemas_) {
            st.reject_code = VerifierReject::SchemaType;
            return false;
        }
        if (!st.push_delim(0u)) {
            st.reject_code = VerifierReject::DelimMismatch;
            return false;
        }
        if (st.schema_depth >= 3u) {
            st.reject_code = VerifierReject::DelimMismatch;
            return false;
        }
        // Save outer schema state + seen/required masks (exact 16b+16b pack for <= 16 properties).
        const uint8_t ret_phase = in_arr ? kJPhaseAfterArrElem : kJPhaseAfterValue;
        st.saved_schema_st[st.schema_depth] = pack_schema_state(oid, pid, ret_phase);
        if (schemas_[oid].num_props <= 16u) {
            st.saved_req_keys[st.schema_depth] =
                (st.schema_seen_keys & 0xFFFFu) | ((st.schema_req_keys & 0xFFFFu) << 16);
        } else {
            st.saved_req_keys[st.schema_depth] = st.schema_req_keys;
        }
        ++st.schema_depth;

        const uint8_t child_oid = static_cast<uint8_t>(prop.child_ref);
        st.schema_seen_keys     = 0u;
        st.schema_req_keys      = schemas_[child_oid].required_mask;
        st.subword_trie_node    = 0u;
        st.schema_dfa_state     = pack_schema_state(child_oid, 0u, kJPhaseExpectKeyOrEnd);
        return true;
    }

    if (ch == '[') {
        if (in_arr || want != JsonValueType::Array) {
            st.reject_code = VerifierReject::SchemaType;
            return false;
        }
        if (!st.push_delim(2u)) {
            st.reject_code = VerifierReject::DelimMismatch;
            return false;
        }
        st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseExpectArrElemOrEnd);
        return true;
    }

    if (ch == '-' || (ch >= '0' && ch <= '9')) {
        if (want != JsonValueType::Integer && want != JsonValueType::Number) {
            st.reject_code = VerifierReject::SchemaType;
            return false;
        }
        st.lex_flags &= static_cast<uint8_t>(~(kLexFlagAfterColon | kLexFlagNumHasDot));
        if (ch == '-') st.lex_flags |= kLexFlagAfterColon; // Need at least 1 digit
        st.schema_dfa_state = pack_schema_state(oid, pid, in_arr ? kJPhaseInArrNum : kJPhaseInValNum);
        return true;
    }

    st.reject_code = VerifierReject::JsonSyntax;
    return false;
}

bool SyntaxVerifier::step_json_obj_byte(SyntaxVerifierState& st, uint8_t ch) const noexcept {
    uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
    uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
    uint8_t phase = unpack_phase(st.schema_dfa_state);

    // Continue or terminate active JSON number literal
    if (phase == kJPhaseInValNum || phase == kJPhaseInArrNum) {
        if (ch >= '0' && ch <= '9') {
            st.lex_flags &= static_cast<uint8_t>(~kLexFlagAfterColon);
            return true;
        }
        if (ch == '.' || ch == 'e' || ch == 'E' || ch == '+' || ch == '-') {
            if (ch == '.' && (st.lex_flags & (kLexFlagAfterColon | kLexFlagNumHasDot)) != 0u) {
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            if (ch == '-' && (st.lex_flags & kLexFlagAfterColon) != 0u) {
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            const CompiledProp& prop = schemas_[oid].props[pid];
            const JsonValueType want = (phase == kJPhaseInArrNum) ? prop.elem_type : prop.val_type;
            if (want == JsonValueType::Integer) {
                st.reject_code = VerifierReject::SchemaType;
                return false;
            }
            if (ch == '.') {
                st.lex_flags |= kLexFlagNumHasDot;
                st.lex_flags |= kLexFlagAfterColon;
            } else if (ch == '-') {
                st.lex_flags |= kLexFlagAfterColon;
            }
            return true;
        }
        if (!finish_json_number(st)) return false;
        phase = unpack_phase(st.schema_dfa_state);
    }

    if (is_ascii_ws(ch)) return true;

    switch (phase) {
        case kJPhaseExpectObjOpen:
            if (ch != '{') {
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            if (!st.push_delim(0u)) {
                st.reject_code = VerifierReject::DelimMismatch;
                return false;
            }
            st.schema_dfa_state = pack_schema_state(oid, 0u, kJPhaseExpectKeyOrEnd);
            return true;

        case kJPhaseExpectKeyOrEnd:
            if (ch == '"') {
                st.lex_mode          = kLexModeJsonStr;
                st.subword_trie_node = (oid < n_schemas_) ? schemas_[oid].key_dawg_root : 0u;
                st.schema_dfa_state  = pack_schema_state(oid, 0u, kJPhaseInKeyStr);
                return true;
            }
            if (ch == '}') {
                if (st.schema_req_keys != 0u) {
                    st.reject_code = VerifierReject::SchemaKey;
                    return false;
                }
                if (!st.pop_delim(0u)) {
                    st.reject_code = VerifierReject::DelimMismatch;
                    return false;
                }
                if (st.schema_depth > 0u) {
                    --st.schema_depth;
                    st.schema_dfa_state = st.saved_schema_st[st.schema_depth];
                    const uint8_t outer_oid = unpack_obj_id(st.schema_dfa_state);
                    if (outer_oid < n_schemas_ && schemas_[outer_oid].num_props <= 16u) {
                        const uint32_t packed = st.saved_req_keys[st.schema_depth];
                        st.schema_seen_keys   = packed & 0xFFFFu;
                        st.schema_req_keys    = (packed >> 16) & 0xFFFFu;
                    } else {
                        st.schema_req_keys  = st.saved_req_keys[st.schema_depth];
                        st.schema_seen_keys = (outer_oid < n_schemas_)
                            ? (schemas_[outer_oid].required_mask & ~st.schema_req_keys)
                            : 0u;
                    }
                } else {
                    st.schema_dfa_state = pack_schema_state(oid, 0u, kJPhaseDone);
                }
                return true;
            }
            st.reject_code = VerifierReject::JsonSyntax;
            return false;

        case kJPhaseExpectKeyAfterComma:
            if (ch != '"') {
                // Rejects trailing commas like {"a": 1,}
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            st.lex_mode          = kLexModeJsonStr;
            st.subword_trie_node = (oid < n_schemas_) ? schemas_[oid].key_dawg_root : 0u;
            st.schema_dfa_state  = pack_schema_state(oid, 0u, kJPhaseInKeyStr);
            return true;

        case kJPhaseExpectColon:
            if (ch != ':') {
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseExpectValue);
            return true;

        case kJPhaseExpectValue:
            return enter_json_value_open(st, ch);

        case kJPhaseAfterValue:
            if (ch == ',') {
                st.schema_dfa_state = pack_schema_state(oid, 0u, kJPhaseExpectKeyAfterComma);
                return true;
            }
            if (ch == '}') {
                if (st.schema_req_keys != 0u) {
                    st.reject_code = VerifierReject::SchemaKey;
                    return false;
                }
                if (!st.pop_delim(0u)) {
                    st.reject_code = VerifierReject::DelimMismatch;
                    return false;
                }
                if (st.schema_depth > 0u) {
                    --st.schema_depth;
                    st.schema_dfa_state = st.saved_schema_st[st.schema_depth];
                    const uint8_t outer_oid = unpack_obj_id(st.schema_dfa_state);
                    if (outer_oid < n_schemas_ && schemas_[outer_oid].num_props <= 16u) {
                        const uint32_t packed = st.saved_req_keys[st.schema_depth];
                        st.schema_seen_keys   = packed & 0xFFFFu;
                        st.schema_req_keys    = (packed >> 16) & 0xFFFFu;
                    } else {
                        st.schema_req_keys  = st.saved_req_keys[st.schema_depth];
                        st.schema_seen_keys = (outer_oid < n_schemas_)
                            ? (schemas_[outer_oid].required_mask & ~st.schema_req_keys)
                            : 0u;
                    }
                } else {
                    st.schema_dfa_state = pack_schema_state(oid, 0u, kJPhaseDone);
                }
                return true;
            }
            if (ch == ']' || ch == ')') {
                st.reject_code = VerifierReject::DelimMismatch;
                return false;
            }
            st.reject_code = VerifierReject::JsonSyntax;
            return false;

        case kJPhaseExpectArrElemOrEnd:
            if (ch == ']') {
                if (!st.pop_delim(2u)) {
                    st.reject_code = VerifierReject::DelimMismatch;
                    return false;
                }
                st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterValue);
                return true;
            }
            return enter_json_value_open(st, ch);

        case kJPhaseExpectArrElemAfterComma:
            if (ch == ']') {
                st.reject_code = VerifierReject::JsonSyntax;
                return false;
            }
            return enter_json_value_open(st, ch);

        case kJPhaseAfterArrElem:
            if (ch == ',') {
                st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseExpectArrElemAfterComma);
                return true;
            }
            if (ch == ']') {
                if (!st.pop_delim(2u)) {
                    st.reject_code = VerifierReject::DelimMismatch;
                    return false;
                }
                st.schema_dfa_state = pack_schema_state(oid, pid, kJPhaseAfterValue);
                return true;
            }
            if (ch == '}' || ch == ')') {
                st.reject_code = VerifierReject::DelimMismatch;
                return false;
            }
            st.reject_code = VerifierReject::JsonSyntax;
            return false;

        case kJPhaseDone:
            if (ch == '}' || ch == ']' || ch == ')') {
                st.reject_code = VerifierReject::DelimMismatch;
                return false;
            }
            st.reject_code = VerifierReject::JsonSyntax;
            return false;

        default:
            st.reject_code = VerifierReject::JsonSyntax;
            return false;
    }
}

bool SyntaxVerifier::step_json_compound_text(SyntaxVerifierState& st, std::string_view sv) const noexcept {
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        if (st.lex_mode == kLexModeJsonStr) {
            if (!step_json_str_byte(st, static_cast<uint8_t>(sv[i]))) return false;
            ++i;
            continue;
        }
        const uint8_t ch = static_cast<uint8_t>(sv[i]);
        if (is_ascii_ws(ch)) {
            const uint8_t phase = unpack_phase(st.schema_dfa_state);
            if (phase == kJPhaseInValNum || phase == kJPhaseInArrNum) {
                if (!finish_json_number(st)) return false;
            }
            ++i;
            continue;
        }
        // Handle true/false/null embedded inside compound tokens (e.g. "true, " or "null}")
        if (ch == 't' && i + 4u <= n && sv.substr(i, 4u) == "true" &&
            (i + 4u == n || !is_ident_cont_ch(static_cast<uint8_t>(sv[i + 4u])))) {
            if (!step_json_literal(st, JsonValueType::Boolean)) return false;
            i += 4u;
            continue;
        }
        if (ch == 'f' && i + 5u <= n && sv.substr(i, 5u) == "false" &&
            (i + 5u == n || !is_ident_cont_ch(static_cast<uint8_t>(sv[i + 5u])))) {
            if (!step_json_literal(st, JsonValueType::Boolean)) return false;
            i += 5u;
            continue;
        }
        if (ch == 'n' && i + 4u <= n && sv.substr(i, 4u) == "null" &&
            (i + 4u == n || !is_ident_cont_ch(static_cast<uint8_t>(sv[i + 4u])))) {
            if (!step_json_literal(st, JsonValueType::Null)) return false;
            i += 4u;
            continue;
        }
        if (!step_json_obj_byte(st, ch)) return false;
        ++i;
    }
    return true;
}

bool SyntaxVerifier::step_json_token(
    SyntaxVerifierState& st,
    uint32_t tok,
    const TokenSyntaxSummary& sum) const noexcept {
    // Closing </tool_call> exits JSON mode iff root JSON object is completely closed.
    if (sum.lex_class == kClsToolCallClose) {
        if (st.lex_mode == kLexModeJsonObj && unpack_phase(st.schema_dfa_state) == kJPhaseDone && st.delim_depth == 0u) {
            st.lex_mode     = kLexModeCode;
            st.ast_lr_state = kAstStmtStart;
            return true;
        }
        st.reject_code = (st.schema_req_keys != 0u) ? VerifierReject::SchemaKey : VerifierReject::DelimMismatch;
        return false;
    }

    // Fast path #1: 1-cycle safe JSON string interior (~90% of string tokens!)
    if (st.lex_mode == kLexModeJsonStr) {
        if ((st.lex_flags & kLexFlagEscapePend) == 0u && (sum.flags & kLexStrSafe) != 0u) {
            if (st.subword_trie_node == 0u) [[likely]] {
                return true; // 1 bit-test, zero character scanning!
            }
            const std::string_view sv = token_text(tok);
            st.subword_trie_node = step_dawg_span(st.subword_trie_node, sv);
            if (st.subword_trie_node == 0u) {
                st.reject_code = VerifierReject::SchemaKey;
                return false;
            }
            return true;
        }
        if (sum.lex_class == kClsDQuote) {
            return step_json_str_byte(st, '"');
        }
        if (sum.lex_class == kClsBackslash) {
            return step_json_str_byte(st, '\\');
        }
        return step_json_compound_text(st, token_text(tok));
    }

    // Fast path #2: Simple non-compound structural/literal tokens in kLexModeJsonObj
    if ((sum.flags & kLexCompoundMulti) == 0u) {
        switch (sum.lex_class) {
            case kClsSpace:
            case kClsNewline:
            case kClsIndent: {
                const uint8_t ph = unpack_phase(st.schema_dfa_state);
                if (ph == kJPhaseInValNum || ph == kJPhaseInArrNum) {
                    return finish_json_number(st);
                }
                return true;
            }
            case kClsLBrace:   return step_json_obj_byte(st, '{');
            case kClsRBrace:   return step_json_obj_byte(st, '}');
            case kClsLBracket: return step_json_obj_byte(st, '[');
            case kClsRBracket: return step_json_obj_byte(st, ']');
            case kClsColon:    return step_json_obj_byte(st, ':');
            case kClsComma:    return step_json_obj_byte(st, ',');
            case kClsDQuote:   return step_json_obj_byte(st, '"');
            case kClsJsonTrue:
            case kClsJsonFalse:
                return step_json_literal(st, JsonValueType::Boolean);
            case kClsJsonNull:
                return step_json_literal(st, JsonValueType::Null);
            case kClsIntLit: {
                const uint8_t ph = unpack_phase(st.schema_dfa_state);
                if (ph == kJPhaseInValNum || ph == kJPhaseInArrNum) {
                    const std::string_view sv = token_text(tok);
                    size_t lead = 0;
                    while (lead < sv.size() && (sv[lead] == ' ' || sv[lead] == '\t')) ++lead;
                    if (lead < sv.size() && sv[lead] == '-') {
                        st.reject_code = VerifierReject::JsonSyntax;
                        return false;
                    }
                    st.lex_flags &= static_cast<uint8_t>(~kLexFlagAfterColon);
                    return true;
                }
                const uint8_t oid = unpack_obj_id(st.schema_dfa_state);
                const uint8_t pid = unpack_prop_idx(st.schema_dfa_state);
                const bool in_arr = (ph == kJPhaseExpectArrElemOrEnd || ph == kJPhaseExpectArrElemAfterComma);
                if (ph != kJPhaseExpectValue && !in_arr) {
                    st.reject_code = VerifierReject::JsonSyntax;
                    return false;
                }
                const CompiledProp& prop = schemas_[oid].props[pid];
                const JsonValueType want = in_arr ? prop.elem_type : prop.val_type;
                if (want != JsonValueType::Integer && want != JsonValueType::Number) {
                    st.reject_code = VerifierReject::SchemaType;
                    return false;
                }
                st.lex_flags &= static_cast<uint8_t>(~(kLexFlagAfterColon | kLexFlagNumHasDot));
                st.schema_dfa_state = pack_schema_state(oid, pid, in_arr ? kJPhaseInArrNum : kJPhaseInValNum);
                return true;
            }
            case kClsFloatLit: {
                const uint8_t ph = unpack_phase(st.schema_dfa_state);
                const uint8_t oid = unpack_obj_id(st.schema_dfa_state);
                const uint8_t pid = unpack_prop_idx(st.schema_dfa_state);
                const bool in_arr = (ph == kJPhaseExpectArrElemOrEnd || ph == kJPhaseExpectArrElemAfterComma || ph == kJPhaseInArrNum);
                if (ph != kJPhaseExpectValue && ph != kJPhaseInValNum && !in_arr) {
                    st.reject_code = VerifierReject::JsonSyntax;
                    return false;
                }
                const CompiledProp& prop = schemas_[oid].props[pid];
                const JsonValueType want = in_arr ? prop.elem_type : prop.val_type;
                if (want != JsonValueType::Number) {
                    st.reject_code = VerifierReject::SchemaType;
                    return false;
                }
                st.lex_flags &= static_cast<uint8_t>(~kLexFlagAfterColon);
                st.lex_flags |= kLexFlagNumHasDot;
                st.schema_dfa_state = pack_schema_state(oid, pid, in_arr ? kJPhaseInArrNum : kJPhaseInValNum);
                return true;
            }
            case kClsEos:
                if (unpack_phase(st.schema_dfa_state) == kJPhaseDone && st.delim_depth == 0u) return true;
                st.reject_code = (st.schema_req_keys != 0u) ? VerifierReject::SchemaKey : VerifierReject::DelimMismatch;
                return false;
            default:
                break;
        }
    }

    // Compound multi-punctuation JSON token (use inline L1d compound_pool_ when available)
    if ((sum.flags & kLexCompoundMulti) != 0u && sum.aux_idx < n_compound_pool_) {
        const CompoundPattern& pat = compound_pool_[sum.aux_idx];
        return step_json_compound_text(
            st, std::string_view(reinterpret_cast<const char*>(pat.bytes), pat.len));
    }
    return step_json_compound_text(st, token_text(tok));
}

// ============================================================================
// Stage 3: Operator-Precedence LL-AST + Python Indentation + CRC32C Symbol Filter
// ============================================================================
void SyntaxVerifier::flush_active_ident(
    SyntaxVerifierState& st,
    uint32_t& active_ident_crc,
    uint32_t local_decls[4],
    uint8_t& n_local_decls,
    uint8_t& unresolved_members) const noexcept {
    if ((st.lex_flags & kLexFlagInIdent) == 0u) return;

    const uint32_t key = (active_ident_crc == 0u) ? 1u : active_ident_crc;
    if ((st.lex_flags & kLexFlagDeclPending) != 0u) {
        if (n_local_decls < 4u) {
            local_decls[n_local_decls++] = key;
        }
        st.lex_flags &= static_cast<uint8_t>(~kLexFlagDeclPending);
    } else if ((st.lex_flags & kLexFlagMemberAccess) != 0u) {
        bool found = symbol_filter_.contains_crc32(key);
        if (!found) {
            for (uint8_t i = 0; i < n_local_decls; ++i) {
                if (local_decls[i] == key) { found = true; break; }
            }
        }
        if (!found) {
            st.branch_score -= kHallucinationPenalty; // Soft Best-of-N hallucination penalty (-1.25 nats)
            if (unresolved_members < 255u) ++unresolved_members;
        }
        st.lex_flags &= static_cast<uint8_t>(~kLexFlagMemberAccess);
    }

    st.lex_flags &= static_cast<uint8_t>(~kLexFlagInIdent);
    active_ident_crc     = 0u;
    st.rolling_ident_crc = 0u;
}

bool SyntaxVerifier::validate_py_indent_on_token(SyntaxVerifierState& st) const noexcept {
    if ((st.lex_flags & (kLexFlagPyMode | kLexFlagAtLineStart)) != (kLexFlagPyMode | kLexFlagAtLineStart)) {
        return true;
    }
    st.lex_flags &= static_cast<uint8_t>(~kLexFlagAtLineStart);
    if (st.delim_depth > 0u) {
        // Indentation inside (...), [...], {...} is free-form in Python
        return true;
    }

    const uint8_t cur_top = st.py_indent_stack[st.py_indent_depth];
    const uint8_t cols    = st.cur_indent_cols;

    if ((st.lex_flags & kLexFlagAfterColon) != 0u) {
        st.lex_flags &= static_cast<uint8_t>(~kLexFlagAfterColon);
        if (cols <= cur_top || st.py_indent_depth >= 7u) {
            st.reject_code = VerifierReject::IndentError;
            return false;
        }
        st.py_indent_stack[++st.py_indent_depth] = cols;
        st.ast_lr_state = kAstStmtStart;
        return true;
    }

    if (cols > cur_top) {
        st.reject_code = VerifierReject::IndentError;
        return false;
    }
    if (cols < cur_top) {
        while (st.py_indent_depth > 0u && st.py_indent_stack[st.py_indent_depth] > cols) {
            --st.py_indent_depth;
        }
        if (st.py_indent_stack[st.py_indent_depth] != cols) {
            st.reject_code = VerifierReject::IndentError;
            return false;
        }
    }
    st.ast_lr_state = kAstStmtStart;
    return true;
}

bool SyntaxVerifier::step_code_simple_class(
    SyntaxVerifierState& st,
    uint8_t cls,
    std::string_view sv,
    const TokenSyntaxSummary& sum,
    uint32_t& active_ident_crc,
    uint32_t local_decls[4],
    uint8_t& n_local_decls,
    uint8_t& unresolved_members) const noexcept {
    // 1. Whitespace & Python line/indent tracking
    if (cls == kClsSpace) {
        flush_active_ident(st, active_ident_crc, local_decls, n_local_decls, unresolved_members);
        if ((st.lex_flags & (kLexFlagPyMode | kLexFlagAtLineStart)) == (kLexFlagPyMode | kLexFlagAtLineStart)) {
            uint32_t add = 0;
            for (char c : sv) add += (c == '\t') ? 4u : 1u;
            st.cur_indent_cols = static_cast<uint8_t>(std::min<uint32_t>(255u, st.cur_indent_cols + add));
        }
        return true;
    }
    if (cls == kClsNewline || cls == kClsIndent) {
        flush_active_ident(st, active_ident_crc, local_decls, n_local_decls, unresolved_members);
        if ((st.lex_flags & kLexFlagPyMode) != 0u) {
            st.lex_flags |= kLexFlagAtLineStart;
            uint32_t cols = 0;
            for (size_t i = sv.size(); i-- > 0;) {
                if (sv[i] == '\n' || sv[i] == '\r') break;
                cols += (sv[i] == '\t') ? 4u : 1u;
            }
            st.cur_indent_cols = static_cast<uint8_t>(std::min<uint32_t>(255u, cols));
        }
        return true;
    }

    // 2. Multi-subword identifier continuation BEFORE ast_allow_mask check
    if ((st.lex_flags & kLexFlagInIdent) != 0u && (sum.flags & kLexContinuesIdent) != 0u && !sv.empty()) {
        active_ident_crc     = crc32c_bytes(active_ident_crc, reinterpret_cast<const uint8_t*>(sv.data()), sv.size());
        st.rolling_ident_crc = fold_crc16(active_ident_crc);
        return true;
    }

    // Non-continuation token closes any open identifier
    flush_active_ident(st, active_ident_crc, local_decls, n_local_decls, unresolved_members);

    // 3. Validate Python indentation on first non-ws token of a line
    if (!validate_py_indent_on_token(st)) return false;

    // 4. Mode switches: <tool_call>, comments, code strings
    if (cls == kClsToolCallOpen) {
        if (n_schemas_ > 0u) {
            st.lex_mode         = kLexModeJsonObj;
            st.schema_dfa_state = pack_schema_state(0u, 0u, kJPhaseExpectObjOpen);
            st.schema_seen_keys = 0u;
            st.schema_req_keys  = schemas_[0].required_mask;
            st.schema_depth     = 0u;
            st.subword_trie_node = 0u;
        }
        return true;
    }
    if (cls == kClsLineCmtOpen) {
        st.lex_mode = kLexModeLineCmt;
        return true;
    }
    if (cls == kClsBlkCmtOpen) {
        st.lex_mode = kLexModeBlkCmt;
        return true;
    }

    // 5. Stage 1 Delimiter PDA check FIRST for closing delimiters so mismatches report DelimMismatch
    if (cls == kClsRBrace || cls == kClsRParen || cls == kClsRBracket) {
        const uint8_t kind = (cls == kClsRBrace) ? 0u : ((cls == kClsRParen) ? 1u : 2u);
        if (!st.pop_delim(kind)) {
            st.reject_code = VerifierReject::DelimMismatch;
            return false;
        }
        if (((ast_allow_mask_[st.ast_lr_state] >> cls) & 1ULL) == 0ULL) {
            st.reject_code = VerifierReject::AstOperator;
            return false;
        }
        st.ast_lr_state = (cls == kClsRBrace) ? kAstAfterRBrace : kAstAfterExpr;
        return true;
    }

    // 6. Stage 3 Operator-Precedence LL-AST single bit-test (4 KiB L1d table!)
    if (((ast_allow_mask_[st.ast_lr_state] >> cls) & 1ULL) == 0ULL) {
        st.reject_code = VerifierReject::AstOperator;
        return false;
    }

    // 7. Apply Stage 1 push + Stage 3 state transitions
    switch (cls) {
        case kClsLBrace:
            if (!st.push_delim(0u)) { st.reject_code = VerifierReject::DelimMismatch; return false; }
            st.ast_lr_state = kAstStmtStart;
            return true;

        case kClsLParen:
            if (!st.push_delim(1u)) { st.reject_code = VerifierReject::DelimMismatch; return false; }
            st.ast_lr_state = kAstAfterLParen;
            return true;

        case kClsLBracket:
            if (!st.push_delim(2u)) { st.reject_code = VerifierReject::DelimMismatch; return false; }
            st.ast_lr_state = kAstAfterLBracket;
            return true;

        case kClsDQuote:
            st.lex_mode = kLexModeCodeStr;
            st.lex_flags &= static_cast<uint8_t>(~kLexFlagEscapePend);
            return true;

        case kClsSQuote:
            st.lex_mode = kLexModeCodeChar;
            st.lex_flags &= static_cast<uint8_t>(~kLexFlagEscapePend);
            return true;

        case kClsDot:
        case kClsArrow:
            st.lex_flags |= kLexFlagMemberAccess;
            st.ast_lr_state = kAstAfterDot;
            return true;

        case kClsScope:
            st.ast_lr_state = kAstAfterDot;
            return true;

        case kClsKwType:
        case kClsKwDecl:
            st.lex_flags |= kLexFlagDeclPending;
            st.ast_lr_state = kAstAfterType;
            return true;

        case kClsKwCtrl:
            st.ast_lr_state = kAstAfterCtrlKw;
            return true;

        case kClsIdentStart:
        case kClsIdentCont:
        case kClsStrEscChar: {
            size_t lead = 0;
            while (lead < sv.size() && (sv[lead] == ' ' || sv[lead] == '\t')) ++lead;
            const std::string_view core = sv.substr(lead);
            active_ident_crc = crc32c_bytes(0u, reinterpret_cast<const uint8_t*>(core.data()), core.size());
            st.rolling_ident_crc = fold_crc16(active_ident_crc);
            st.lex_flags |= kLexFlagInIdent;
            if (st.ast_lr_state == kAstAfterType || st.ast_lr_state == kAstAfterTypeStar) {
                st.ast_lr_state = kAstAfterDeclIdent;
            } else {
                st.ast_lr_state = kAstAfterExpr;
            }
            return true;
        }

        case kClsIntLit:
        case kClsFloatLit:
        case kClsJsonTrue:
        case kClsJsonFalse:
        case kClsJsonNull:
        case kClsStrSafeText:
            st.ast_lr_state = kAstAfterExpr;
            return true;

        case kClsOpStar:
            if (st.ast_lr_state == kAstAfterType || st.ast_lr_state == kAstAfterTypeStar) {
                st.ast_lr_state = kAstAfterTypeStar;
            } else if (st.ast_lr_state == kAstAfterExpr || st.ast_lr_state == kAstAfterDeclIdent) {
                st.ast_lr_state = kAstAfterBinaryStar;
            } else {
                st.ast_lr_state = kAstAfterUnary;
            }
            return true;

        case kClsOpAssign:
        case kClsOpMulDiv:
        case kClsOpSlash:
        case kClsOpCmp:
        case kClsOpShift:
        case kClsQuestion:
            st.ast_lr_state = kAstExpectExpr;
            return true;

        case kClsOpAddSub:
            st.ast_lr_state = (st.ast_lr_state == kAstAfterExpr || st.ast_lr_state == kAstAfterDeclIdent)
                                  ? kAstExpectExpr
                                  : kAstAfterUnary;
            return true;

        case kClsOpLogic:
            if (st.ast_lr_state == kAstAfterType || st.ast_lr_state == kAstAfterTypeStar) {
                st.ast_lr_state = kAstAfterTypeStar;
            } else if (st.ast_lr_state == kAstAfterExpr || st.ast_lr_state == kAstAfterDeclIdent) {
                st.ast_lr_state = kAstExpectExpr;
            } else {
                st.ast_lr_state = kAstAfterUnary;
            }
            return true;

        case kClsOpUnary:
            st.ast_lr_state = kAstAfterUnary;
            return true;

        case kClsOpIncDec:
            if (st.ast_lr_state != kAstAfterExpr) {
                st.ast_lr_state = kAstAfterUnary;
            }
            return true;

        case kClsComma:
            st.ast_lr_state = kAstAfterComma;
            return true;

        case kClsSemicolon:
            st.lex_flags &= static_cast<uint8_t>(~(kLexFlagDeclPending | kLexFlagMemberAccess));
            st.ast_lr_state = kAstStmtStart;
            return true;

        case kClsColon:
            if ((st.lex_flags & kLexFlagPyMode) != 0u && st.delim_depth == 0u) {
                st.lex_flags |= kLexFlagAfterColon;
                st.ast_lr_state = kAstStmtStart;
            } else {
                st.ast_lr_state = kAstExpectExpr;
            }
            return true;

        case kClsLAngle:
        case kClsRAngle:
            st.ast_lr_state = (st.ast_lr_state == kAstAfterType) ? kAstAfterType : kAstExpectExpr;
            return true;

        case kClsEos:
            if (st.delim_depth != 0u) {
                st.reject_code = VerifierReject::DelimMismatch;
                return false;
            }
            return true;

        default:
            return true;
    }
}

bool SyntaxVerifier::step_code_compound_text(
    SyntaxVerifierState& st,
    std::string_view sv,
    uint32_t& active_ident_crc,
    uint32_t local_decls[4],
    uint8_t& n_local_decls,
    uint8_t& unresolved_members) const noexcept {
    size_t i = 0;
    const size_t n = sv.size();
    while (i < n) {
        const uint8_t ch = static_cast<uint8_t>(sv[i]);

        if (st.lex_mode == kLexModeCodeStr || st.lex_mode == kLexModeCodeChar) {
            const uint8_t quote = (st.lex_mode == kLexModeCodeStr) ? '"' : '\'';
            if ((st.lex_flags & kLexFlagEscapePend) != 0u) {
                st.lex_flags &= static_cast<uint8_t>(~kLexFlagEscapePend);
            } else if (ch == '\\') {
                st.lex_flags |= kLexFlagEscapePend;
            } else if (ch == quote) {
                st.lex_mode     = kLexModeCode;
                st.ast_lr_state = kAstAfterExpr;
            }
            ++i;
            continue;
        }
        if (st.lex_mode == kLexModeLineCmt) {
            if (ch == '\n') {
                st.lex_mode = kLexModeCode;
                if ((st.lex_flags & kLexFlagPyMode) != 0u) {
                    st.lex_flags |= kLexFlagAtLineStart;
                    st.cur_indent_cols = 0u;
                }
            }
            ++i;
            continue;
        }
        if (st.lex_mode == kLexModeBlkCmt) {
            if (ch == '*' && i + 1u < n && sv[i + 1u] == '/') {
                st.lex_mode = kLexModeCode;
                i += 2u;
                continue;
            }
            ++i;
            continue;
        }

        // Code mode micro-lexer
        if (ch == ' ' || ch == '\t') {
            const size_t start = i;
            while (i < n && (sv[i] == ' ' || sv[i] == '\t')) ++i;
            TokenSyntaxSummary ws{};
            ws.lex_class = kClsSpace;
            if (!step_code_simple_class(
                    st, kClsSpace, sv.substr(start, i - start), ws,
                    active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
                return false;
            }
            continue;
        }
        if (ch == '\n' || ch == '\r') {
            const size_t start = i++;
            while (i < n && (sv[i] == ' ' || sv[i] == '\t')) ++i;
            TokenSyntaxSummary nl{};
            nl.lex_class = (i > start + 1u) ? kClsIndent : kClsNewline;
            if (!step_code_simple_class(
                    st, nl.lex_class, sv.substr(start, i - start), nl,
                    active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
                return false;
            }
            continue;
        }
        if (ch == '/' && i + 1u < n && sv[i + 1u] == '/') {
            flush_active_ident(st, active_ident_crc, local_decls, n_local_decls, unresolved_members);
            st.lex_mode = kLexModeLineCmt;
            i += 2u;
            continue;
        }
        if (ch == '/' && i + 1u < n && sv[i + 1u] == '*') {
            flush_active_ident(st, active_ident_crc, local_decls, n_local_decls, unresolved_members);
            st.lex_mode = kLexModeBlkCmt;
            i += 2u;
            continue;
        }
        if (is_ident_start_ch(ch)) {
            const size_t start = i++;
            while (i < n && is_ident_cont_ch(static_cast<uint8_t>(sv[i]))) ++i;
            const std::string_view word = sv.substr(start, i - start);
            TokenSyntaxSummary wsum = classify_token_str(word);
            if (!step_code_simple_class(
                    st, wsum.lex_class, word, wsum,
                    active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
                return false;
            }
            continue;
        }
        if (ch >= '0' && ch <= '9') {
            const size_t start = i++;
            while (i < n && ((sv[i] >= '0' && sv[i] <= '9') || sv[i] == '.')) ++i;
            TokenSyntaxSummary nsum{};
            nsum.lex_class = kClsIntLit;
            if (!step_code_simple_class(
                    st, kClsIntLit, sv.substr(start, i - start), nsum,
                    active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
                return false;
            }
            continue;
        }

        // Two-char operators
        if (i + 1u < n) {
            const std::string_view two = sv.substr(i, 2u);
            uint8_t two_cls = 0xFFu;
            if (two == "->" || two == "=>") two_cls = kClsArrow;
            else if (two == "::")           two_cls = kClsScope;
            else if (two == "==" || two == "!=" || two == "<=" || two == ">=") two_cls = kClsOpCmp;
            else if (two == "&&" || two == "||") two_cls = kClsOpLogic;
            else if (two == "++" || two == "--") two_cls = kClsOpIncDec;
            else if (two == "<<" || two == ">>") two_cls = kClsOpShift;
            else if (two == "+=" || two == "-=" || two == "*=" || two == "/=") two_cls = kClsOpAssign;
            if (two_cls != 0xFFu) {
                TokenSyntaxSummary osum{};
                osum.lex_class = two_cls;
                if (!step_code_simple_class(
                        st, two_cls, two, osum,
                        active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
                    return false;
                }
                i += 2u;
                continue;
            }
        }

        // Single punctuation byte
        uint8_t ccls = kClsOther;
        switch (ch) {
            case '{': ccls = kClsLBrace;    break;
            case '}': ccls = kClsRBrace;    break;
            case '(': ccls = kClsLParen;    break;
            case ')': ccls = kClsRParen;    break;
            case '[': ccls = kClsLBracket;  break;
            case ']': ccls = kClsRBracket;  break;
            case ';': ccls = kClsSemicolon; break;
            case ',': ccls = kClsComma;     break;
            case ':': ccls = kClsColon;     break;
            case '.': ccls = kClsDot;       break;
            case '"': ccls = kClsDQuote;    break;
            case '\'': ccls = kClsSQuote;   break;
            case '=': ccls = kClsOpAssign;  break;
            case '+':
            case '-': ccls = kClsOpAddSub;  break;
            case '*': ccls = kClsOpStar;    break;
            case '/': ccls = kClsOpSlash;   break;
            case '%': ccls = kClsOpMulDiv;  break;
            case '!':
            case '~': ccls = kClsOpUnary;   break;
            case '&':
            case '|':
            case '^': ccls = kClsOpLogic;   break;
            case '?': ccls = kClsQuestion;  break;
            case '<': ccls = kClsLAngle;    break;
            case '>': ccls = kClsRAngle;    break;
            default:  ccls = kClsOther;     break;
        }
        TokenSyntaxSummary psum{};
        psum.lex_class = ccls;
        if (!step_code_simple_class(
                st, ccls, sv.substr(i, 1u), psum,
                active_ident_crc, local_decls, n_local_decls, unresolved_members)) {
            return false;
        }
        ++i;
    }
    return true;
}

bool SyntaxVerifier::step_code_token(
    SyntaxVerifierState& st,
    uint32_t tok,
    const TokenSyntaxSummary& sum,
    uint32_t& active_ident_crc,
    uint32_t local_decls[4],
    uint8_t& n_local_decls,
    uint8_t& unresolved_members) const noexcept {
    // Fast paths inside code strings & comments
    if (st.lex_mode == kLexModeCodeStr) {
        if ((st.lex_flags & kLexFlagEscapePend) == 0u && (sum.flags & kLexStrSafe) != 0u) {
            return true; // 1-cycle string interior!
        }
        return step_code_compound_text(
            st, token_text(tok), active_ident_crc, local_decls, n_local_decls, unresolved_members);
    }
    if (st.lex_mode == kLexModeCodeChar) {
        return step_code_compound_text(
            st, token_text(tok), active_ident_crc, local_decls, n_local_decls, unresolved_members);
    }
    if (st.lex_mode == kLexModeLineCmt) {
        if ((sum.flags & kLexHasNewline) == 0u) return true;
        return step_code_compound_text(
            st, token_text(tok), active_ident_crc, local_decls, n_local_decls, unresolved_members);
    }
    if (st.lex_mode == kLexModeBlkCmt) {
        if (sum.lex_class == kClsBlkCmtClose) {
            st.lex_mode = kLexModeCode;
            return true;
        }
        const std::string_view sv = token_text(tok);
        if (sv.find("*/") == std::string_view::npos) return true;
        return step_code_compound_text(
            st, sv, active_ident_crc, local_decls, n_local_decls, unresolved_members);
    }

    // Compound multi-punctuation code token
    if ((sum.flags & kLexCompoundMulti) != 0u) {
        if (sum.aux_idx < n_compound_pool_) {
            const CompoundPattern& pat = compound_pool_[sum.aux_idx];
            return step_code_compound_text(
                st, std::string_view(reinterpret_cast<const char*>(pat.bytes), pat.len),
                active_ident_crc, local_decls, n_local_decls, unresolved_members);
        }
        return step_code_compound_text(
            st, token_text(tok), active_ident_crc, local_decls, n_local_decls, unresolved_members);
    }

    return step_code_simple_class(
        st, sum.lex_class, token_text(tok), sum,
        active_ident_crc, local_decls, n_local_decls, unresolved_members);
}

// ============================================================================
// Public Hot-Path Stepping, Best-of-N Evaluation & Tree Pruning
// ============================================================================
bool SyntaxVerifier::step_token(
    SyntaxVerifierState& st,
    uint32_t tok,
    uint32_t& active_ident_crc,
    uint32_t local_decls[4],
    uint8_t& n_local_decls,
    uint8_t& unresolved_members) const noexcept {
    if (tok >= kVocabSize) [[unlikely]] {
        st.reject_code = VerifierReject::JsonSyntax;
        return false;
    }
    const TokenSyntaxSummary& sum = syntax_lut_[tok];
    if (st.lex_mode == kLexModeJsonObj || st.lex_mode == kLexModeJsonStr) {
        return step_json_token(st, tok, sum);
    }
    return step_code_token(st, tok, sum, active_ident_crc, local_decls, n_local_decls, unresolved_members);
}

bool SyntaxVerifier::step_token_simple(SyntaxVerifierState& st, uint32_t tok) const noexcept {
    uint32_t crc = st.rolling_ident_crc;
    uint32_t local_decls[4]{};
    uint8_t  n_local = 0u;
    uint8_t  unres   = 0u;
    return step_token(st, tok, crc, local_decls, n_local, unres);
}

bool SyntaxVerifier::commit_token(SyntaxVerifierState& st, uint32_t tok) noexcept {
    uint32_t local_decls[4]{};
    uint8_t  n_local = 0u;
    uint8_t  unres   = 0u;
    const bool ok = step_token(st, tok, commit_ident_crc_, local_decls, n_local, unres);
    if (ok) {
        for (uint8_t i = 0; i < n_local; ++i) {
            symbol_filter_.insert_crc32(local_decls[i], static_cast<uint16_t>(st.delim_depth + 1u));
        }
    }
    return ok;
}

void SyntaxVerifier::evaluate_candidates(
    const SyntaxVerifierState& base_state,
    const CandidateTrajectory* cands,
    size_t n_cands,
    BestOfNResult& out) const noexcept {
    const size_t n = std::min<size_t>(n_cands, 8u);
    out.best_idx                 = 0u;
    out.valid_branch_mask        = 0u;
    out.n_subword_patch          = 0u;
    out.patch_is_allowlist       = 0u;
    out.frontier_allowed_classes = ~0ULL;

    float   best_valid_score   = -std::numeric_limits<float>::infinity();
    uint8_t best_valid_idx     = 0xFFu;
    uint8_t longest_prefix     = 0u;
    float   longest_pref_score = -std::numeric_limits<float>::infinity();
    uint8_t fallback_idx       = 0u;

    for (size_t b = 0; b < n; ++b) {
        SyntaxVerifierState st = base_state; // 64 B copy (2 YMM regs, ~1.1 ns)
        st.valid_prefix_len    = 0u;
        st.reject_code         = VerifierReject::Ok;
        st.branch_score        = cands[b].sam_bonus;

        uint32_t active_crc    = st.rolling_ident_crc;
        uint32_t local_decls[4]{};
        uint8_t  n_local_decls = 0u;
        uint8_t  unres         = 0u;
        bool     fully_valid   = true;

        const uint8_t len = cands[b].len;
        for (uint8_t k = 0; k < len; ++k) {
            if (!step_token(st, cands[b].toks[k], active_crc, local_decls, n_local_decls, unres)) {
                st.valid_prefix_len = k;
                st.branch_score     = -1e9f;
                fully_valid         = false;
                break;
            }
            st.valid_prefix_len = static_cast<uint8_t>(k + 1u);
            if (cands[b].logps != nullptr) {
                st.branch_score += cands[b].logps[k];
            }
        }

        // Check unresolved member access if branch terminates at end of an identifier
        if (fully_valid && (st.lex_flags & kLexFlagInIdent) != 0u && (st.lex_flags & kLexFlagMemberAccess) != 0u) {
            flush_active_ident(st, active_crc, local_decls, n_local_decls, unres);
        }

        out.branches[b].end_state          = st;
        out.branches[b].fully_valid        = fully_valid;
        out.branches[b].valid_prefix_len   = st.valid_prefix_len;
        out.branches[b].unresolved_members = unres;

        if (fully_valid) {
            out.valid_branch_mask |= static_cast<uint8_t>(1u << b);
            if (st.branch_score > best_valid_score) {
                best_valid_score = st.branch_score;
                best_valid_idx   = static_cast<uint8_t>(b);
            }
        } else if (st.valid_prefix_len > longest_prefix ||
                   (st.valid_prefix_len == longest_prefix && st.branch_score > longest_pref_score)) {
            longest_prefix     = st.valid_prefix_len;
            longest_pref_score = st.branch_score;
            fallback_idx       = static_cast<uint8_t>(b);
        }
    }

    out.best_idx = (best_valid_idx != 0xFFu) ? best_valid_idx : fallback_idx;
    if (n > 0u) {
        const SyntaxVerifierState& win_st = out.branches[out.best_idx].end_state;
        out.frontier_allowed_classes      = allowed_classes_for(win_st);
        if (win_st.lex_mode == kLexModeJsonStr && win_st.subword_trie_node != 0u) {
            out.n_subword_patch    = collect_dawg_patch(win_st, out.subword_patch_toks);
            out.patch_is_allowlist = (out.n_subword_patch > 0u) ? 1u : 0u;
        }
    }
}

uint32_t SyntaxVerifier::prune_dflash_tree(
    const SyntaxVerifierState& base_state,
    const uint32_t* tree_toks,
    const int8_t* tree_parent,
    size_t n_nodes) const noexcept {
    const size_t n = std::min<size_t>(n_nodes, 32u);
    SyntaxVerifierState states[32];
    uint32_t            crcs[32]{};
    uint32_t            valid_mask = 0u;

    for (size_t u = 0; u < n; ++u) {
        const int8_t par = tree_parent[u];
        if (par >= 0) {
            const uint32_t pu = static_cast<uint32_t>(par);
            if (pu >= u || ((valid_mask & (1u << pu)) == 0u)) {
                continue; // Parent invalid -> entire subtree pruned
            }
            states[u] = states[pu];
            crcs[u]   = crcs[pu];
        } else {
            states[u] = base_state;
            crcs[u]   = base_state.rolling_ident_crc;
        }
        uint32_t local_decls[4]{};
        uint8_t  n_local = 0u;
        uint8_t  unres   = 0u;
        if (step_token(states[u], tree_toks[u], crcs[u], local_decls, n_local, unres)) {
            valid_mask |= (1u << u);
        }
    }
    return valid_mask;
}

// ============================================================================
// Frontier 64-Class Mask, Subword DAWG Patch & AVX2 VPORD 152K Bitset Synthesis
// ============================================================================
uint64_t SyntaxVerifier::allowed_classes_for(const SyntaxVerifierState& st) const noexcept {
    const uint64_t kWs = cls_bit(kClsSpace) | cls_bit(kClsNewline) | cls_bit(kClsIndent);

    if (st.lex_mode == kLexModeJsonStr) {
        if ((st.lex_flags & kLexFlagEscapePend) != 0u) {
            return cls_bit(kClsStrEscChar) | cls_bit(kClsIdentStart) | cls_bit(kClsDQuote) |
                   cls_bit(kClsBackslash) | cls_bit(kClsOpSlash) | cls_bit(kClsCompoundJson);
        }
        return (~0ULL) & ~(cls_bit(kClsStrCtrlChar) | cls_bit(kClsNewline) | cls_bit(kClsIndent) |
                           cls_bit(kClsEos) | cls_bit(kClsToolCallOpen) | cls_bit(kClsToolCallClose));
    }

    if (st.lex_mode == kLexModeJsonObj) {
        const uint8_t oid   = unpack_obj_id(st.schema_dfa_state);
        const uint8_t pid   = unpack_prop_idx(st.schema_dfa_state);
        const uint8_t phase = unpack_phase(st.schema_dfa_state);

        auto value_mask_for = [&](JsonValueType vt) -> uint64_t {
            switch (vt) {
                case JsonValueType::String:
                case JsonValueType::EnumString:
                    return cls_bit(kClsDQuote) | cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Integer:
                    return cls_bit(kClsIntLit) | cls_bit(kClsOpAddSub) | cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Number:
                    return cls_bit(kClsIntLit) | cls_bit(kClsFloatLit) | cls_bit(kClsOpAddSub) |
                           cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Boolean:
                    return cls_bit(kClsJsonTrue) | cls_bit(kClsJsonFalse) | cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Null:
                    return cls_bit(kClsJsonNull) | cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Object:
                    return cls_bit(kClsLBrace) | cls_bit(kClsCompoundJson) | kWs;
                case JsonValueType::Array:
                    return cls_bit(kClsLBracket) | cls_bit(kClsCompoundJson) | kWs;
            }
            return kWs;
        };

        switch (phase) {
            case kJPhaseExpectObjOpen:
                return cls_bit(kClsLBrace) | cls_bit(kClsCompoundJson) | kWs;
            case kJPhaseExpectKeyOrEnd:
                return cls_bit(kClsDQuote) | cls_bit(kClsCompoundJson) | kWs |
                       ((st.schema_req_keys == 0u) ? (cls_bit(kClsRBrace) | cls_bit(kClsCompoundClose)) : 0ULL);
            case kJPhaseExpectKeyAfterComma:
                return cls_bit(kClsDQuote) | cls_bit(kClsCompoundJson) | kWs;
            case kJPhaseExpectColon:
                return cls_bit(kClsColon) | cls_bit(kClsCompoundJson) | kWs;
            case kJPhaseExpectValue:
                return (oid < n_schemas_) ? value_mask_for(schemas_[oid].props[pid].val_type) : kWs;
            case kJPhaseInValNum:
                return cls_bit(kClsIntLit) | cls_bit(kClsFloatLit) | cls_bit(kClsComma) |
                       cls_bit(kClsCompoundJson) | kWs |
                       ((st.schema_req_keys == 0u) ? (cls_bit(kClsRBrace) | cls_bit(kClsCompoundClose)) : 0ULL);
            case kJPhaseAfterValue:
                return cls_bit(kClsComma) | cls_bit(kClsCompoundJson) | kWs |
                       ((st.schema_req_keys == 0u) ? (cls_bit(kClsRBrace) | cls_bit(kClsCompoundClose)) : 0ULL);
            case kJPhaseExpectArrElemOrEnd:
                return cls_bit(kClsRBracket) | cls_bit(kClsCompoundClose) |
                       ((oid < n_schemas_) ? value_mask_for(schemas_[oid].props[pid].elem_type) : kWs);
            case kJPhaseExpectArrElemAfterComma:
                return (oid < n_schemas_) ? value_mask_for(schemas_[oid].props[pid].elem_type) : kWs;
            case kJPhaseInArrNum:
                return cls_bit(kClsIntLit) | cls_bit(kClsFloatLit) | cls_bit(kClsComma) |
                       cls_bit(kClsRBracket) | cls_bit(kClsCompoundJson) | cls_bit(kClsCompoundClose) | kWs;
            case kJPhaseAfterArrElem:
                return cls_bit(kClsComma) | cls_bit(kClsRBracket) | cls_bit(kClsCompoundJson) |
                       cls_bit(kClsCompoundClose) | kWs;
            case kJPhaseDone:
                return cls_bit(kClsToolCallClose) | cls_bit(kClsEos) | kWs;
            default:
                return kWs;
        }
    }

    if (st.lex_mode == kLexModeCode) {
        uint64_t mask = ast_allow_mask_[st.ast_lr_state & (kAstStateCount - 1u)];
        // Tighten closing delimiter class bits directly from 32-level packed stack!
        if (st.delim_depth == 0u) {
            mask &= ~(cls_bit(kClsRBrace) | cls_bit(kClsRParen) | cls_bit(kClsRBracket));
        } else {
            const uint8_t top = st.top_delim();
            if (top != 0u) mask &= ~cls_bit(kClsRBrace);
            if (top != 1u) mask &= ~cls_bit(kClsRParen);
            if (top != 2u) mask &= ~cls_bit(kClsRBracket);
        }
        return mask;
    }

    return ~0ULL;
}

uint8_t SyntaxVerifier::collect_dawg_patch(const SyntaxVerifierState& st, uint32_t out_toks[16]) const noexcept {
    if (st.lex_mode != kLexModeJsonStr || st.subword_trie_node == 0u || st.subword_trie_node >= n_dawg_nodes_) {
        return 0u;
    }
    uint8_t cnt = 0u;
    if (dawg_nodes_[st.subword_trie_node].is_terminal != 0u && dquote_tok_id_ != 0xFFFFFFFFu) {
        out_toks[cnt++] = dquote_tok_id_;
    }
    for (uint32_t t : dawg_candidate_toks_) {
        if (cnt >= 16u) break;
        const std::string_view sv = token_text(t);
        if (!sv.empty() && step_dawg_span(st.subword_trie_node, sv) != 0u) {
            out_toks[cnt++] = t;
        }
    }
    return cnt;
}

void SyntaxVerifier::synthesize_vocab_mask_scalar(
    uint64_t allowed_classes,
    uint64_t* out_mask,
    const uint32_t* patch_toks,
    uint8_t n_patch,
    bool patch_is_allowlist) const noexcept {
    const uint64_t* ptrs[kNumLexClasses];
    size_t cnt = 0;
    uint64_t rem = allowed_classes;
    while (rem != 0ULL) {
        const unsigned cls = static_cast<unsigned>(std::countr_zero(rem));
        ptrs[cnt++] = class_bitsets_ + static_cast<size_t>(cls) * kVocabMaskStrideWords64;
        rem &= (rem - 1ULL);
    }

    if (cnt == 0u) {
        std::memset(out_mask, 0, kVocabMaskBytes);
    } else if (cnt == 1u) {
        std::memcpy(out_mask, ptrs[0], kVocabMaskWords64 * sizeof(uint64_t));
        for (size_t q = kVocabMaskWords64; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
    } else {
        const size_t active_words = std::min(kVocabMaskWords64, (kVocabSize + 63u) / 64u);
        const size_t vec_end = active_words & ~size_t(3u);
        for (size_t q = 0; q < vec_end; q += 4u) {
            uint64_t a0 = ptrs[0][q + 0u];
            uint64_t a1 = ptrs[0][q + 1u];
            uint64_t a2 = ptrs[0][q + 2u];
            uint64_t a3 = ptrs[0][q + 3u];
            for (size_t c = 1; c < cnt; ++c) {
                a0 |= ptrs[c][q + 0u];
                a1 |= ptrs[c][q + 1u];
                a2 |= ptrs[c][q + 2u];
                a3 |= ptrs[c][q + 3u];
            }
            out_mask[q + 0u] = a0;
            out_mask[q + 1u] = a1;
            out_mask[q + 2u] = a2;
            out_mask[q + 3u] = a3;
        }
        for (size_t q = vec_end; q < active_words; ++q) {
            uint64_t a = ptrs[0][q];
            for (size_t c = 1; c < cnt; ++c) a |= ptrs[c][q];
            out_mask[q] = a;
        }
        for (size_t q = active_words; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
    }

    apply_vocab_patch(out_mask, patch_toks, n_patch, patch_is_allowlist);
}

void SyntaxVerifier::synthesize_vocab_mask(
    uint64_t allowed_classes,
    uint64_t* out_mask,
    const uint32_t* patch_toks,
    uint8_t n_patch,
    bool patch_is_allowlist) const noexcept {
    // Disjoint 64-class vocab partition identity: when popcount(allowed) > 32,
    // union <= 31 banned classes and invert (caps reads at <= 31 classes; ~0ULL -> 0 reads).
    const bool use_complement = (std::popcount(allowed_classes) > 32);
    const uint64_t target_mask = use_complement ? (~allowed_classes) : allowed_classes;
    const size_t active_words = std::min(kVocabMaskWords64, (kVocabSize + 63u) / 64u);

    const uint64_t* ptrs[kNumLexClasses];
    size_t cnt = 0;
    uint64_t rem = target_mask;
    while (rem != 0ULL) {
        const unsigned cls = static_cast<unsigned>(std::countr_zero(rem));
        ptrs[cnt++] = class_bitsets_ + static_cast<size_t>(cls) * kVocabMaskStrideWords64;
        rem &= (rem - 1ULL);
    }

    if (cnt == 0u) {
        if (use_complement) {
            std::memset(out_mask, 0xFF, active_words * sizeof(uint64_t));
            for (size_t q = active_words; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
        } else {
            std::memset(out_mask, 0, kVocabMaskBytes);
        }
    } else if (cnt == 1u) {
        if (use_complement) {
            for (size_t q = 0; q < active_words; ++q) out_mask[q] = ~ptrs[0][q];
            for (size_t q = active_words; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
        } else {
            std::memcpy(out_mask, ptrs[0], active_words * sizeof(uint64_t));
            for (size_t q = active_words; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
        }
    } else {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
        if (has_avx2_) [[likely]] {
            synthesize_vocab_mask_avx2_impl(ptrs, cnt, out_mask, active_words);
        } else
#endif
        {
            const size_t vec_end = active_words & ~size_t(3u);
            for (size_t q = 0; q < vec_end; q += 4u) {
                uint64_t a0 = ptrs[0][q + 0u], a1 = ptrs[0][q + 1u], a2 = ptrs[0][q + 2u], a3 = ptrs[0][q + 3u];
                for (size_t c = 1; c < cnt; ++c) {
                    a0 |= ptrs[c][q + 0u]; a1 |= ptrs[c][q + 1u]; a2 |= ptrs[c][q + 2u]; a3 |= ptrs[c][q + 3u];
                }
                out_mask[q + 0u] = a0; out_mask[q + 1u] = a1; out_mask[q + 2u] = a2; out_mask[q + 3u] = a3;
            }
            for (size_t q = vec_end; q < active_words; ++q) {
                uint64_t a = ptrs[0][q];
                for (size_t c = 1; c < cnt; ++c) a |= ptrs[c][q];
                out_mask[q] = a;
            }
            for (size_t q = active_words; q < kVocabMaskStrideWords64; ++q) out_mask[q] = 0ULL;
        }
        if (use_complement) {
            for (size_t q = 0; q < active_words; ++q) out_mask[q] = ~out_mask[q];
        }
    }

    if constexpr ((kVocabSize & 63u) != 0u) {
        if (use_complement && active_words > 0u) {
            out_mask[active_words - 1u] &= ((1ULL << (kVocabSize & 63u)) - 1ULL);
        }
    }
    apply_vocab_patch(out_mask, patch_toks, n_patch, patch_is_allowlist);
}

} // namespace kettle::coop
