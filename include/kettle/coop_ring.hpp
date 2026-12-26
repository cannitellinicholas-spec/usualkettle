#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <ctime>
#include <fstream>
#include <memory>
#include <new>
#include <span>
#include <string>
#include <string_view>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#if defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#endif
#endif

#if defined(__unix__) || defined(__APPLE__)
#include <cerrno>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace kettle::coop {

inline constexpr uint64_t    kCoopRingMagic           = 0x4B544C434F4F5031ULL; // "KTLCOOP1"
inline constexpr uint32_t    kCoopRingAbiVersion      = 1u;
inline constexpr const char* kCoopRingShmName         = "/kettle_coop_ring";
inline constexpr size_t      kVocabSize               = 152064;
inline constexpr size_t      kVocabMaskWords64        = (kVocabSize + 63) / 64;                      // 2,376 qwords (19,008 B = 594 YMM)
inline constexpr size_t      kVocabMaskBytes          = ((kVocabMaskWords64 * 8) + 127) & ~size_t(127); // 19,072 B (149 x 128 B sectors)
inline constexpr size_t      kVocabMaskStrideWords64  = kVocabMaskBytes / 8;                         // 2,384 qwords (8 trailing pad qwords)
inline constexpr size_t      kGpuRingSlots            = 256; // Power of 2
inline constexpr size_t      kAssistMailboxSlots      = 8;   // Power of 2
inline constexpr size_t      kEClusterWorkSlots       = 16;  // Power of 2
inline constexpr size_t      kPrefetchResultSlots     = 8;   // Power of 2
inline constexpr size_t      kNumLexClasses           = 64;

static_assert(kVocabMaskWords64 == 2376, "152,064 / 64 must be 2,376 qwords");
static_assert(kVocabMaskBytes == 19072, "Each double-buffered vocab mask must be 128B sector-aligned (19,072 B)");
static_assert(sizeof(std::atomic<uint64_t>) == 8, "std::atomic<uint64_t> must be 8 bytes");
static_assert(sizeof(std::atomic<uint32_t>) == 4, "std::atomic<uint32_t> must be 4 bytes");
static_assert(std::atomic<uint64_t>::is_always_lock_free, "64-bit atomics must be lock-free");
static_assert(std::atomic<uint32_t>::is_always_lock_free, "32-bit atomics must be lock-free");

// ============================================================================
// 1. Precomputed Per-Token BPE Syntax Summary (4 B x 152,064 = 594.0 KiB)
//    Pinned in P0 L2 and mirrored read-only in /dev/shm/kettle_coop_ring.
// ============================================================================
enum TokenLexFlags : uint8_t {
    kLexStrSafe         = 1u << 0, // No '"', '\\', or 0x00..0x1F -> 1-cycle string interior!
    kLexQuoteOrBslash   = 1u << 1, // Requires escape/quote transition check
    kLexCompoundMulti   = 1u << 2, // Multi-punc BPE token (e.g. "\": ", "});\n") -> step CompoundTokDfa
    kLexStartsIdent     = 1u << 3,
    kLexContinuesIdent  = 1u << 4,
    kLexHasNewline      = 1u << 5,
    kLexJsonNumberPart  = 1u << 6,
    kLexToolOrEosTag    = 1u << 7,
};

// 64 syntactic equivalence classes (bit indices into uint64_t allowed_classes)
enum LexClass : uint8_t {
    kClsLBrace        = 0,  // '{'
    kClsRBrace        = 1,  // '}'
    kClsLParen        = 2,  // '('
    kClsRParen        = 3,  // ')'
    kClsLBracket      = 4,  // '['
    kClsRBracket      = 5,  // ']'
    kClsLAngle        = 6,  // '<'
    kClsRAngle        = 7,  // '>'

    kClsColon         = 8,  // ':'
    kClsComma         = 9,  // ','
    kClsSemicolon     = 10, // ';'
    kClsDot           = 11, // '.'
    kClsArrow         = 12, // '->' / '=>'
    kClsScope         = 13, // '::'
    kClsQuestion      = 14, // '?'
    kClsAtHash        = 15, // '@' / '#'

    kClsDQuote        = 16, // '"'
    kClsSQuote        = 17, // '\''
    kClsBackslash     = 18, // '\\'
    kClsStrSafeText   = 19, // Safe string interior (no '"', '\\', ctrl < 0x20)
    kClsStrEscChar    = 20, // Valid JSON escape follower ('b','f','n','r','t','u')
    kClsStrEscInvalid = 21, // Invalid JSON escape follower
    kClsStrCtrlChar   = 22, // Raw ASCII control char 0x00..0x1F (illegal unescaped in JSON string)
    kClsStrClosePunct = 23, // Compound string close + punct

    kClsJsonTrue      = 24, // 'true'
    kClsJsonFalse     = 25, // 'false'
    kClsJsonNull      = 26, // 'null'
    kClsIntLit        = 27, // Integer literal
    kClsFloatLit      = 28, // Float/exponent literal
    kClsIdentStart    = 29, // Identifier start/whole identifier
    kClsIdentCont     = 30, // Identifier continuation subword (no leading space)
    kClsKwType        = 31, // Type keyword ('int', 'auto', 'const', 'float', 'uint64_t', ...)
    kClsKwDecl        = 32, // Decl keyword ('struct', 'class', 'enum', 'def', 'let', 'var', 'fn')
    kClsKwCtrl        = 33, // Control keyword ('if', 'else', 'for', 'while', 'return', 'switch')

    kClsOpAssign      = 34, // '=', '+=', '-=', '*=', '/='
    kClsOpAddSub      = 35, // '+', '-' (binary or unary)
    kClsOpMulDiv      = 36, // '%' (binary only)
    kClsOpStar        = 37, // '*' (binary mul or unary ptr/deref)
    kClsOpCmp         = 38, // '==', '!=', '<=', '>='
    kClsOpLogic       = 39, // '&&', '||', '&', '|', '^'
    kClsOpUnary       = 40, // '!', '~'
    kClsOpIncDec      = 41, // '++', '--'
    kClsOpShift       = 42, // '<<', '>>'
    kClsOpSlash       = 43, // '/' (binary div only)

    kClsSpace         = 44, // Spaces / tabs
    kClsNewline       = 45, // '\n' / '\r\n'
    kClsIndent        = 46, // Newline + leading spaces
    kClsLineCmtOpen   = 47, // '//'
    kClsBlkCmtOpen    = 48, // '/*'
    kClsBlkCmtClose   = 49, // '*/'
    kClsToolCallOpen  = 50, // '<tool_call>'
    kClsToolCallClose = 51, // '</tool_call>'

    kClsCompoundJson  = 52, // Compound JSON punct/quote token (e.g. '{"', '": "', '", "', '"}')
    kClsCompoundCode  = 53, // Compound code token (e.g. '();', '});\n', '{\n')
    kClsCompoundClose = 54, // Compound close delimiters (e.g. '}}', '])', '))')
    kClsEos           = 55, // EOS token
    kClsOther         = 56, // Fallback general token
};

struct TokenSyntaxSummary {
    uint8_t lex_class       = kClsOther; // [0..63] syntactic equivalence class bit index
    uint8_t flags           = 0;         // TokenLexFlags bitmask
    int8_t  net_delim_delta = 0;         // Simple +/-1 delimiter delta; -128 => dispatch CompoundTokDfa
    uint8_t aux_idx         = 0;         // Delimiter kind (0='{', 1='(', 2='[', 3='<') or CompoundTokDfa entry
};
static_assert(sizeof(TokenSyntaxSummary) == 4, "TokenSyntaxSummary must be 4 bytes");

// ============================================================================
// 2. Single-Cache-Line Copy-on-Branch Verifier State (64 B = 2 YMM registers)
// ============================================================================
inline constexpr uint8_t kLexModeCode     = 0;
inline constexpr uint8_t kLexModeJsonObj  = 1;
inline constexpr uint8_t kLexModeJsonStr  = 2;
inline constexpr uint8_t kLexModeCodeStr  = 3;
inline constexpr uint8_t kLexModeLineCmt  = 4;
inline constexpr uint8_t kLexModeBlkCmt   = 5;
inline constexpr uint8_t kLexModeCodeChar = 6;

inline constexpr uint8_t kLexFlagEscapePend   = 1u << 0; // Previous token ended with odd '\' inside string
inline constexpr uint8_t kLexFlagAtLineStart  = 1u << 1; // At start of line (Python indentation)
inline constexpr uint8_t kLexFlagInIdent      = 1u << 2; // Accumulating multi-subword identifier
inline constexpr uint8_t kLexFlagMemberAccess = 1u << 3; // Preceded by '.' or '->'
inline constexpr uint8_t kLexFlagDeclPending  = 1u << 4; // Preceded by type/decl keyword
inline constexpr uint8_t kLexFlagPyMode       = 1u << 5; // Python indentation validation enabled
inline constexpr uint8_t kLexFlagAfterColon   = 1u << 6; // Python ':' expecting indent / JSON num needs digit
inline constexpr uint8_t kLexFlagNumHasDot    = 1u << 7; // Active JSON number already saw '.' or 'e'

enum class VerifierReject : uint8_t {
    Ok            = 0,
    DelimMismatch = 1,
    JsonSyntax    = 2,
    SchemaKey     = 3, // Unknown or duplicate key, invalid enum, or missing required key at '}'
    SchemaType    = 4,
    AstOperator   = 5,
    IndentError   = 6,
};

struct alignas(64) SyntaxVerifierState {
    uint64_t       delim_stack_2b     = 0;                 // [0..7]   32 nested 2-bit delimiters: {=0, (=1, [=2, <=3
    uint32_t       schema_seen_keys   = 0;                 // [8..11]  Forbids duplicate keys in active JSON object
    uint32_t       schema_req_keys    = 0;                 // [12..15] Remaining required keys (must hit 0 before '}')
    uint16_t       schema_dfa_state   = 0;                 // [16..17] Active JSON-Schema DFA state
    uint16_t       subword_trie_node  = 0;                 // [18..19] Active multi-BPE-token key/enum DAWG state
    uint16_t       ast_lr_state       = 0;                 // [20..21] Table-driven operator-precedence AST state [0..511]
    uint16_t       rolling_ident_crc  = 0;                 // [22..23] Folded CRC32C of current identifier
    uint8_t        lex_mode           = kLexModeCode;      // [24]     0=Code, 1=JsonObj, 2=JsonStr, 3=CodeStr, 4=LineCmt, 5=BlkCmt
    uint8_t        lex_flags          = 0;                 // [25]     kLexFlag* bitmask
    uint8_t        delim_depth        = 0;                 // [26]     [0..32]
    uint8_t        schema_depth       = 0;                 // [27]     [0..3] nested JSON schema stack pointer
    uint8_t        py_indent_depth    = 0;                 // [28]     [0..7]
    uint8_t        cur_indent_cols    = 0;                 // [29]
    uint8_t        valid_prefix_len   = 0;                 // [30]     Number of valid tokens before first syntax error
    VerifierReject reject_code        = VerifierReject::Ok;// [31]
    uint8_t        py_indent_stack[8] = {};                // [32..39]
    uint16_t       saved_schema_st[4] = {};                // [40..47]
    uint32_t       saved_req_keys[3]  = {};                // [48..59]
    float          branch_score       = 0.0f;              // [60..63] Cumulative logprob + SAM bonus - symbol penalty

    inline bool push_delim(uint8_t kind_2b) noexcept {
        if (delim_depth >= 32u) [[unlikely]] return false;
        delim_stack_2b = (delim_stack_2b << 2) | (static_cast<uint64_t>(kind_2b) & 3ULL);
        ++delim_depth;
        return true;
    }

    inline bool pop_delim(uint8_t expected_kind_2b) noexcept {
        if (delim_depth == 0u || ((delim_stack_2b & 3ULL) != static_cast<uint64_t>(expected_kind_2b & 3u))) {
            return false;
        }
        delim_stack_2b >>= 2;
        --delim_depth;
        return true;
    }

    inline uint8_t top_delim() const noexcept {
        return static_cast<uint8_t>(delim_stack_2b & 3ULL);
    }
};
static_assert(sizeof(SyntaxVerifierState) == 64, "SyntaxVerifierState must fit in 1 cache line");
static_assert(alignof(SyntaxVerifierState) == 64, "SyntaxVerifierState must be 64B aligned");
static_assert(std::is_trivially_copyable_v<SyntaxVerifierState>, "SyntaxVerifierState must be trivially copyable");

// ============================================================================
// 3. Sector-Isolated (128 B) Wait-Free SHM Header (640 B = 5 x 128 B sectors)
//    Defeats Raptor Cove L2 spatial-prefetcher (128 B pair) false sharing.
// ============================================================================
struct alignas(128) KettleCoopHeader {
    // Sector 0 [0..127]: Immutable after initialization
    uint64_t magic         = kCoopRingMagic;
    uint32_t abi_version   = kCoopRingAbiVersion;
    uint32_t vocab_size    = static_cast<uint32_t>(kVocabSize);
    uint64_t tsc_hz        = 0;
    uint32_t gpu_pid       = 0;
    uint32_t cpu_pid       = 0;
    uint32_t ring_capacity = static_cast<uint32_t>(kGpuRingSlots);
    uint32_t mailbox_slots = static_cast<uint32_t>(kAssistMailboxSlots);
    uint8_t  pad_s0[88]{};

    // Sector 1 [128..255]: Written ONLY by :18081; UMONITORed by P0 (CPU 0)
    alignas(128) std::atomic<uint64_t> gpu_published_epoch{0};
    std::atomic<uint64_t>              gpu_phase_flags{0};
    std::atomic<uint64_t>              gpu_launch_tsc{0};
    std::atomic<uint32_t>              expected_cuda_us{9100};
    uint32_t                           reserved_s1 = 0;
    uint8_t                            pad_s1[96]{};

    // Sector 2 [256..383]: Written ONLY by P0; probed wait-free by :18081
    alignas(128) std::atomic<uint64_t> cpu_ready_epoch{0};
    std::atomic<uint64_t>              cpu_shadow_epoch{0};
    std::atomic<uint64_t>              cpu_heartbeat_tsc{0};
    std::atomic<uint64_t>              stats_bypass_hits{0};
    std::atomic<uint64_t>              stats_ast_pruned_toks{0};
    uint8_t                            pad_s2[88]{};

    // Sector 3 [384..511]: Written ONLY by P0 to wake 12E ONLY on AST/RAG/Tool boundaries
    alignas(128) std::atomic<uint64_t> ecluster_doorbell_seq{0};
    std::atomic<uint32_t>              ecluster_active_mask{0};
    uint32_t                           reserved_s3 = 0;
    uint8_t                            pad_s3[112]{};

    // Sector 4 [512..639]: Written ONLY by 12E Lead (CPU 16) on prefetch/pre-tokenize completion
    alignas(128) std::atomic<uint64_t> ecluster_done_seq{0};
    std::atomic<uint64_t>              stats_ecluster_jobs{0};
    uint8_t                            pad_s4[112]{};
};
static_assert(sizeof(KettleCoopHeader) == 640, "KettleCoopHeader must be 5 x 128B sectors");
static_assert(alignof(KettleCoopHeader) == 128, "KettleCoopHeader must be 128B aligned");

// ============================================================================
// 4. :18081 -> {7P, 12E} Overwriting SPMC Broadcast Slot (256 B)
//    Seqlock discipline: odd (e<<1)|1 = writing, even (e<<1) = published.
// ============================================================================
enum class GpuEventKind : uint8_t {
    PreVerifyLaunch = 0, // Emitted right as 30B CUDA verify pass launches (~9.1 ms window starts)
    PostSyncBonus   = 1, // Emitted on dflash2 fallback with exact realized (k_acc, t_bonus)
    PrefillChunk    = 2, // Prompt / tool-response tokens to advance SAM & symbol filter
};

struct alignas(128) GpuStepSlot {
    std::atomic<uint64_t> seqlock_epoch{0}; // [0..7]
    uint64_t     emit_tsc        = 0;       // [8..15]
    uint32_t     seq_id          = 0;       // [16..19]
    uint32_t     kv_pos          = 0;       // [20..23]
    GpuEventKind event_kind      = GpuEventKind::PreVerifyLaunch; // [24]
    uint8_t      n_committed     = 0;       // [25] 0..16 newly accepted tokens
    uint8_t      n_active_draft  = 0;       // [26] 0..8 tokens currently on GPU verify tree
    uint8_t      n_top_cands     = 0;       // [27] 0..4 terminal top candidates
    uint16_t     schema_id       = 0;       // [28..29] 0 = unconstrained prose/code
    uint16_t     step_flags      = 0;       // [30..31]
    uint32_t     committed_toks[16]{};      // [32..95]
    uint32_t     active_tree_toks[8]{};     // [96..127]
    int8_t       active_tree_parent[8]{};   // [128..135]
    uint32_t     frontier_top_toks[4]{};    // [136..151]
    float        frontier_top_logp[4]{};    // [152..167]
    uint32_t     split_top_toks[4]{};       // [168..183]
    float        split_top_logp[4]{};       // [184..199]
    uint8_t      split_node_idx  = 0;       // [200]
    uint8_t      pad_tail[55]{};            // [201..255]
};
static_assert(sizeof(GpuStepSlot) == 256, "GpuStepSlot must be 256 bytes");
static_assert(alignof(GpuStepSlot) == 128, "GpuStepSlot must be 128B aligned");

// ============================================================================
// 5. 7P -> :18081 Wait-Free SPSC Return Mailbox Slot (512 B)
// ============================================================================
struct CpuPreDraftBranch {
    uint32_t trigger_bonus_tok   = 0;     // [0..3]   Matches sampled t_bonus
    uint8_t  trigger_accept_len  = 0;     // [4]      Matches realized k_acc in [0..8]
    uint8_t  draft_len           = 0;     // [5]      [0..8] syntax-verified continuation tokens
    uint8_t  source_tier         = 0;     // [6]      0=SAM_EXACT, 1=TIER1_GDN, 2=AST_GRAFT
    uint8_t  bypass_dflash       = 0;     // [7]      1 => skip dflash2 CUDA launch (0.00ms draft!)
    float    min_conf            = 0.0f;  // [8..11]
    float    branch_score        = 0.0f;  // [12..15]
    uint32_t draft_toks[8]{};             // [16..47]
    int8_t   tree_parent[8]{};            // [48..55]
    uint64_t tip_allowed_classes = ~0ULL; // [56..63]
};
static_assert(sizeof(CpuPreDraftBranch) == 64, "CpuPreDraftBranch must be 64 bytes");

struct alignas(128) CpuAssistSlot {
    std::atomic<uint64_t> seqlock_epoch{0};       // [0..7]
    uint64_t ready_tsc                = 0;        // [8..15]
    uint32_t target_seq_id            = 0;        // [16..19]
    uint32_t base_kv_pos              = 0;        // [20..23]
    uint64_t frontier_allowed_classes = ~0ULL;    // [24..31] 64-class grammar/AST mask
    uint8_t  n_branches               = 0;        // [32] 0..6
    uint8_t  n_subword_patch          = 0;        // [33] 0..16 explicit DAWG allow/ban token IDs
    uint8_t  patch_is_allowlist       = 0;        // [34]
    uint8_t  full_vocab_mask_buf      = 0xFFu;    // [35] 0 or 1 => index into vocab_masks[2]; 0xFF = none
    uint32_t dflash_valid_node_mask   = 0xFFu;    // [36..39] Prunes illegal dflash2 tree nodes in shadow mode
    uint32_t subword_patch_toks[16]{};            // [40..103]
    uint8_t  pad_hdr[24]{};                       // [104..127]
    CpuPreDraftBranch branches[6]{};              // [128..511] 6 x 64 B = 384 B
};
static_assert(sizeof(CpuAssistSlot) == 512, "CpuAssistSlot must be 512 bytes");
static_assert(alignof(CpuAssistSlot) == 128, "CpuAssistSlot must be 128B aligned");

// ============================================================================
// 6. 7P -> 12E -> Agent/:18081 Event-Gated AST/RAG & Tool Sandbox Channel
// ============================================================================
enum class EClusterJobKind : uint8_t {
    AstSymbolLookup       = 0,
    CodebaseRagBiEncode   = 1, // 10.05 MiB INT8 bi-encoder across 3 x 4 MiB E-cluster L2
    ToolSandboxPrefetch   = 2, // Validate schema + posix_fadvise(WILLNEED) before </tool_call>
    ToolResultPreTokenize = 3, // Pre-tokenize tool output to BPE IDs before GPU prefill
};

struct alignas(128) EClusterWorkSlot {
    std::atomic<uint64_t> seqlock_seq{0}; // [0..7]
    uint32_t        seq_id      = 0;      // [8..11]
    uint16_t        schema_id   = 0;      // [12..13]
    EClusterJobKind job_kind    = EClusterJobKind::AstSymbolLookup; // [14]
    uint8_t         n_toks      = 0;      // [15] 0..24
    uint32_t        query_toks[24]{};     // [16..111] 96 B
    char            utf8_arg[144]{};      // [112..255] Partial path / grep / AST query
};
static_assert(sizeof(EClusterWorkSlot) == 256, "EClusterWorkSlot must be 256 bytes");
static_assert(alignof(EClusterWorkSlot) == 128, "EClusterWorkSlot must be 128B aligned");

struct alignas(128) PrefetchResultSlot {
    std::atomic<uint64_t> seqlock_seq{0}; // [0..7]
    uint32_t seq_id             = 0;      // [8..11]
    uint16_t n_pretokenized     = 0;      // [12..13] 0..960 pre-tokenized BPE IDs
    uint8_t  sandbox_status     = 0;      // [14] bit0=schema_ok, bit1=path_ok, bit2=pagecache_warm
    uint8_t  n_rag_hits         = 0;      // [15] 0..8
    uint32_t rag_chunk_ids[8]{};          // [16..47]
    float    rag_scores[8]{};             // [48..79]
    uint64_t newly_in_scope_crc[16]{};    // [80..207] Feeds P0's L1d symbol Cuckoo filter
    uint8_t  pad_res[48]{};               // [208..255]
    uint32_t pretokenized_bpe[960]{};     // [256..4095] 3,840 B ready for immediate :18081 prefill
};
static_assert(sizeof(PrefetchResultSlot) == 4096, "PrefetchResultSlot must be 4096 bytes");
static_assert(alignof(PrefetchResultSlot) == 128, "PrefetchResultSlot must be 128B aligned");

// ============================================================================
// 7. Complete /dev/shm/kettle_coop_ring Arena (754,688 B = 737.0 KiB < 2 MiB HP)
// ============================================================================
struct alignas(128) KettleCoopShm {
    KettleCoopHeader     hdr;                                                //     640 B [0..639]
    GpuStepSlot          gpu_ring[kGpuRingSlots];                            //  65,536 B [640..66175]
    CpuAssistSlot        assist_ring[kAssistMailboxSlots];                   //   4,096 B [66176..70271]
    alignas(128) uint64_t vocab_masks[2][kVocabMaskStrideWords64]{};         //  38,144 B [70272..108415]
    EClusterWorkSlot     ecluster_work[kEClusterWorkSlots];                  //   4,096 B [108416..112511]
    PrefetchResultSlot   prefetch_results[kPrefetchResultSlots];             //  32,768 B [112512..145279]
    alignas(128) TokenSyntaxSummary syntax_lut[kVocabSize]{};                // 608,256 B [145280..753535]
    uint8_t              tail_pad[1152]{};                                   //   1,152 B [753536..754687]
};
static_assert(sizeof(KettleCoopShm) == 754688, "KettleCoopShm must be exactly 754,688 B (737 KiB)");
static_assert(alignof(KettleCoopShm) == 128, "KettleCoopShm must be 128B aligned");

// ============================================================================
// 8. Portable Clock, CPU Feature Detection, UMONITOR/UMWAIT C0.1 & Pause Fallback
// ============================================================================
inline uint64_t read_tsc() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    return static_cast<uint64_t>(__rdtsc());
#elif defined(__aarch64__) || defined(__arm64__)
    uint64_t val = 0;
    __asm__ volatile("mrs %0, cntvct_el0" : "=r"(val));
    return val;
#else
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch()).count());
#endif
}

inline uint64_t detect_tsc_hz() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) >= 0x15u) {
        __get_cpuid(0x15u, &eax, &ebx, &ecx, &edx);
        if (eax != 0u && ebx != 0u) {
            const uint64_t crystal = (ecx != 0u) ? static_cast<uint64_t>(ecx) : 24'000'000ULL;
            return (crystal * static_cast<uint64_t>(ebx)) / static_cast<uint64_t>(eax);
        }
    }
    timespec t0{}, t1{};
    clock_gettime(CLOCK_MONOTONIC, &t0);
    const uint64_t c0 = read_tsc();
    timespec req{0, 2'000'000};
    nanosleep(&req, nullptr);
    const uint64_t c1 = read_tsc();
    clock_gettime(CLOCK_MONOTONIC, &t1);
    const uint64_t ns = static_cast<uint64_t>(t1.tv_sec - t0.tv_sec) * 1'000'000'000ULL +
                        static_cast<uint64_t>(t1.tv_nsec - t0.tv_nsec);
    return (ns > 0u) ? ((c1 - c0) * 1'000'000'000ULL) / ns : 3'000'000'000ULL;
#elif defined(__aarch64__) || defined(__arm64__)
    uint64_t freq = 0;
    __asm__ volatile("mrs %0, cntfrq_el0" : "=r"(freq));
    return (freq > 0u) ? freq : 1'000'000'000ULL;
#else
    return 1'000'000'000ULL;
#endif
}

inline void cpu_relax() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
    _mm_pause();
#elif defined(__aarch64__) || defined(__arm64__)
    __asm__ volatile("yield" ::: "memory");
#else
    std::this_thread::yield();
#endif
}

inline bool cpu_has_waitpkg() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7u) return false;
    __get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx);
    return (ecx & (1u << 5)) != 0u;
#else
    return false;
#endif
}

inline bool cpu_has_sse42() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 1u) return false;
    __get_cpuid(1u, &eax, &ebx, &ecx, &edx);
    return (ecx & (1u << 20)) != 0u;
#else
    return false;
#endif
}

inline bool cpu_has_avx2() noexcept {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__))
    unsigned eax = 0, ebx = 0, ecx = 0, edx = 0;
    if (__get_cpuid_max(0, nullptr) < 7u) return false;
    __get_cpuid(1u, &eax, &ebx, &ecx, &edx);
    const bool osxsave = (ecx & (1u << 27)) != 0u;
    const bool avx     = (ecx & (1u << 28)) != 0u;
    if (!osxsave || !avx) return false;
    uint32_t xcr0_lo = 0, xcr0_hi = 0;
    __asm__ volatile("xgetbv" : "=a"(xcr0_lo), "=d"(xcr0_hi) : "c"(0u));
    (void)xcr0_hi;
    if ((xcr0_lo & 0x6u) != 0x6u) return false; // XMM + YMM state enabled by OS
    __get_cpuid_count(7u, 0u, &eax, &ebx, &ecx, &edx);
    return (ebx & (1u << 5)) != 0u;
#else
    return false;
#endif
}

inline uint64_t detect_umwait_step_tsc() noexcept {
#if defined(__linux__)
    uint64_t kernel_max = 100'000ULL;
    std::ifstream in("/sys/devices/system/cpu/umwait_control/max_time");
    if (in) in >> kernel_max;
    return std::clamp<uint64_t>((kernel_max * 4ULL) / 5ULL, 10'000ULL, 80'000ULL);
#else
    return 80'000ULL;
#endif
}

struct WaitConfig {
    bool     has_waitpkg = false;
    uint64_t step_tsc    = 80'000ULL;
    uint64_t tsc_hz      = 3'000'000'000ULL;

    static WaitConfig detect() noexcept {
        WaitConfig cfg;
        cfg.tsc_hz      = detect_tsc_hz();
        cfg.step_tsc    = detect_umwait_step_tsc();
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    defined(KETTLE_HAS_WAITPKG_INTRINSIC) && KETTLE_HAS_WAITPKG_INTRINSIC
        cfg.has_waitpkg = cpu_has_waitpkg();
#else
        cfg.has_waitpkg = false;
#endif
        return cfg;
    }
};

namespace detail {
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    defined(KETTLE_HAS_WAITPKG_INTRINSIC) && KETTLE_HAS_WAITPKG_INTRINSIC
__attribute__((noinline, target("waitpkg")))
inline uint64_t umwait_c01_until_gt(
    const std::atomic<uint64_t>& word,
    uint64_t seen,
    uint64_t deadline_tsc,
    uint64_t step_tsc) noexcept {
    while (true) {
        uint64_t cur = word.load(std::memory_order_acquire);
        if (cur > seen) return cur;
        uint64_t now = static_cast<uint64_t>(__rdtsc());
        if (now >= deadline_tsc) return cur;

        _umonitor(const_cast<void*>(static_cast<const volatile void*>(&word)));
        cur = word.load(std::memory_order_acquire);
        if (cur > seen) return cur;

        now = static_cast<uint64_t>(__rdtsc());
        if (now >= deadline_tsc) return cur;
        const uint64_t step_end = now + step_tsc;
        const uint64_t target   = (step_end < deadline_tsc) ? step_end : deadline_tsc;
        (void)_umwait(1u, static_cast<unsigned long long>(target)); // C0.1 fast coherency wake (~18-25 ns)
    }
}
#endif
} // namespace detail

// Zero-syscall coherency wakeup: UMONITOR/UMWAIT C0.1 on Raptor Lake+, _mm_pause/yield fallback elsewhere.
// max_wait_tsc == 0 waits indefinitely until word > seen.
inline uint64_t wait_for_atomic_gt(
    const std::atomic<uint64_t>& word,
    uint64_t seen,
    uint64_t max_wait_tsc,
    const WaitConfig& cfg) noexcept {
    uint64_t cur = word.load(std::memory_order_acquire);
    if (cur > seen) [[likely]] return cur;

    const uint64_t deadline = (max_wait_tsc == 0ULL) ? ~0ULL : (read_tsc() + max_wait_tsc);
#if (defined(__x86_64__) || defined(_M_X64)) && (defined(__GNUC__) || defined(__clang__)) && \
    defined(KETTLE_HAS_WAITPKG_INTRINSIC) && KETTLE_HAS_WAITPKG_INTRINSIC
    if (cfg.has_waitpkg) {
        return detail::umwait_c01_until_gt(word, seen, deadline, cfg.step_tsc);
    }
#else
    (void)cfg;
#endif
    while (true) {
        cur = word.load(std::memory_order_acquire);
        if (cur > seen) return cur;
        if (max_wait_tsc != 0ULL && read_tsc() >= deadline) return cur;
        cpu_relax();
    }
}

// ============================================================================
// 9. Wait-Free Seqlock Payloads, Publish/Probe Operations & POSIX SHM Mapping
// ============================================================================
struct GpuStepPayload {
    uint64_t     emit_tsc        = 0;
    uint32_t     seq_id          = 0;
    uint32_t     kv_pos          = 0;
    GpuEventKind event_kind      = GpuEventKind::PreVerifyLaunch;
    uint8_t      n_committed     = 0;
    uint8_t      n_active_draft  = 0;
    uint8_t      n_top_cands     = 0;
    uint16_t     schema_id       = 0;
    uint16_t     step_flags      = 0;
    uint32_t     committed_toks[16]{};
    uint32_t     active_tree_toks[8]{};
    int8_t       active_tree_parent[8]{};
    uint32_t     frontier_top_toks[4]{};
    float        frontier_top_logp[4]{};
    uint32_t     split_top_toks[4]{};
    float        split_top_logp[4]{};
    uint8_t      split_node_idx  = 0;
};

struct CpuAssistPayload {
    uint64_t          ready_tsc                = 0;
    uint32_t          target_seq_id            = 0;
    uint32_t          base_kv_pos              = 0;
    uint64_t          frontier_allowed_classes = ~0ULL;
    uint8_t           n_branches               = 0;
    uint8_t           n_subword_patch          = 0;
    uint8_t           patch_is_allowlist       = 0;
    uint8_t           full_vocab_mask_buf      = 0xFFu;
    uint32_t          dflash_valid_node_mask   = 0xFFu;
    uint32_t          subword_patch_toks[16]{};
    CpuPreDraftBranch branches[6]{};
};

// :18081 Hook B — Strictly O(1) wait-free seqlock publish (never reads consumer tails).
inline void publish_gpu_step(KettleCoopShm& shm, uint64_t epoch, const GpuStepPayload& p) noexcept {
    GpuStepSlot& slot = shm.gpu_ring[epoch & (kGpuRingSlots - 1u)];
    slot.seqlock_epoch.store((epoch << 1) | 1ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    slot.emit_tsc       = p.emit_tsc;
    slot.seq_id         = p.seq_id;
    slot.kv_pos         = p.kv_pos;
    slot.event_kind     = p.event_kind;
    slot.n_committed    = p.n_committed;
    slot.n_active_draft = p.n_active_draft;
    slot.n_top_cands    = p.n_top_cands;
    slot.schema_id      = p.schema_id;
    slot.step_flags     = p.step_flags;
    std::memcpy(slot.committed_toks, p.committed_toks, sizeof(slot.committed_toks));
    std::memcpy(slot.active_tree_toks, p.active_tree_toks, sizeof(slot.active_tree_toks));
    std::memcpy(slot.active_tree_parent, p.active_tree_parent, sizeof(slot.active_tree_parent));
    std::memcpy(slot.frontier_top_toks, p.frontier_top_toks, sizeof(slot.frontier_top_toks));
    std::memcpy(slot.frontier_top_logp, p.frontier_top_logp, sizeof(slot.frontier_top_logp));
    std::memcpy(slot.split_top_toks, p.split_top_toks, sizeof(slot.split_top_toks));
    std::memcpy(slot.split_top_logp, p.split_top_logp, sizeof(slot.split_top_logp));
    slot.split_node_idx = p.split_node_idx;

    slot.seqlock_epoch.store(epoch << 1, std::memory_order_release);
    shm.hdr.gpu_launch_tsc.store(p.emit_tsc, std::memory_order_relaxed);
    shm.hdr.gpu_published_epoch.store(epoch, std::memory_order_release);
}

// P0 Consumer — Torn-read-free seqlock snapshot of GpuStepSlot[epoch & 255].
inline bool try_read_gpu_step(const KettleCoopShm& shm, uint64_t epoch, GpuStepPayload& out) noexcept {
    const GpuStepSlot& slot = shm.gpu_ring[epoch & (kGpuRingSlots - 1u)];
    const uint64_t s1 = slot.seqlock_epoch.load(std::memory_order_acquire);
    if ((s1 & 1ULL) != 0ULL || (s1 >> 1) != epoch) [[unlikely]] {
        return false;
    }

    out.emit_tsc       = slot.emit_tsc;
    out.seq_id         = slot.seq_id;
    out.kv_pos         = slot.kv_pos;
    out.event_kind     = slot.event_kind;
    out.n_committed    = slot.n_committed;
    out.n_active_draft = slot.n_active_draft;
    out.n_top_cands    = slot.n_top_cands;
    out.schema_id      = slot.schema_id;
    out.step_flags     = slot.step_flags;
    std::memcpy(out.committed_toks, slot.committed_toks, sizeof(out.committed_toks));
    std::memcpy(out.active_tree_toks, slot.active_tree_toks, sizeof(out.active_tree_toks));
    std::memcpy(out.active_tree_parent, slot.active_tree_parent, sizeof(out.active_tree_parent));
    std::memcpy(out.frontier_top_toks, slot.frontier_top_toks, sizeof(out.frontier_top_toks));
    std::memcpy(out.frontier_top_logp, slot.frontier_top_logp, sizeof(out.frontier_top_logp));
    std::memcpy(out.split_top_toks, slot.split_top_toks, sizeof(out.split_top_toks));
    std::memcpy(out.split_top_logp, slot.split_top_logp, sizeof(out.split_top_logp));
    out.split_node_idx = slot.split_node_idx;

    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t s2 = slot.seqlock_epoch.load(std::memory_order_relaxed);
    return (s1 == s2) && (out.n_committed <= 16u) && (out.n_active_draft <= 8u) && (out.n_top_cands <= 4u);
}

// P0 Consumer — Wait-free seqlock publish to CpuAssistSlot[epoch & 7].
inline void publish_cpu_assist(KettleCoopShm& shm, uint64_t epoch, const CpuAssistPayload& p) noexcept {
    CpuAssistSlot& slot = shm.assist_ring[epoch & (kAssistMailboxSlots - 1u)];
    slot.seqlock_epoch.store((epoch << 1) | 1ULL, std::memory_order_relaxed);
    std::atomic_thread_fence(std::memory_order_release);

    slot.ready_tsc                = p.ready_tsc;
    slot.target_seq_id            = p.target_seq_id;
    slot.base_kv_pos              = p.base_kv_pos;
    slot.frontier_allowed_classes = p.frontier_allowed_classes;
    slot.n_branches               = std::min<uint8_t>(p.n_branches, 6u);
    slot.n_subword_patch          = std::min<uint8_t>(p.n_subword_patch, 16u);
    slot.patch_is_allowlist       = p.patch_is_allowlist;
    slot.full_vocab_mask_buf      = p.full_vocab_mask_buf;
    slot.dflash_valid_node_mask   = p.dflash_valid_node_mask;
    std::memcpy(slot.subword_patch_toks, p.subword_patch_toks, sizeof(slot.subword_patch_toks));
    for (uint8_t i = 0; i < slot.n_branches; ++i) {
        slot.branches[i] = p.branches[i];
    }

    slot.seqlock_epoch.store(epoch << 1, std::memory_order_release);
    shm.hdr.cpu_heartbeat_tsc.store(p.ready_tsc, std::memory_order_relaxed);
    shm.hdr.cpu_ready_epoch.store(epoch, std::memory_order_release);
}

// :18081 Hook A — Strictly O(1) wait-free probe. Falls through in 1 branch on SIGKILL/odd/stale epoch.
inline bool try_probe_cpu_assist(
    const KettleCoopShm& shm,
    uint64_t epoch,
    uint64_t now_tsc,
    uint64_t max_heartbeat_age_tsc,
    CpuAssistPayload& out) noexcept {
    if (max_heartbeat_age_tsc != 0ULL) {
        const uint64_t hb = shm.hdr.cpu_heartbeat_tsc.load(std::memory_order_relaxed);
        if (hb == 0ULL || (now_tsc > hb && (now_tsc - hb) > max_heartbeat_age_tsc)) [[unlikely]] {
            return false;
        }
    }

    const CpuAssistSlot& slot = shm.assist_ring[epoch & (kAssistMailboxSlots - 1u)];
    const uint64_t s1 = slot.seqlock_epoch.load(std::memory_order_acquire);
    if ((s1 & 1ULL) != 0ULL || (s1 >> 1) != epoch) [[unlikely]] {
        return false;
    }

    out.ready_tsc                = slot.ready_tsc;
    out.target_seq_id            = slot.target_seq_id;
    out.base_kv_pos              = slot.base_kv_pos;
    out.frontier_allowed_classes = slot.frontier_allowed_classes;
    out.n_branches               = slot.n_branches;
    out.n_subword_patch          = slot.n_subword_patch;
    out.patch_is_allowlist       = slot.patch_is_allowlist;
    out.full_vocab_mask_buf      = slot.full_vocab_mask_buf;
    out.dflash_valid_node_mask   = slot.dflash_valid_node_mask;
    std::memcpy(out.subword_patch_toks, slot.subword_patch_toks, sizeof(out.subword_patch_toks));
    const uint8_t nb = std::min<uint8_t>(out.n_branches, 6u);
    for (uint8_t i = 0; i < nb; ++i) {
        out.branches[i] = slot.branches[i];
    }

    std::atomic_thread_fence(std::memory_order_acquire);
    const uint64_t s2 = slot.seqlock_epoch.load(std::memory_order_relaxed);
    return (s1 == s2) && (out.n_branches <= 6u) && (out.n_subword_patch <= 16u);
}

// Cross-platform POSIX SHM RAII mapper (macOS XNU + Linux /dev/shm).
class CoopShmRegion {
public:
    CoopShmRegion() = default;
    ~CoopShmRegion() { close(); }

    CoopShmRegion(const CoopShmRegion&) = delete;
    CoopShmRegion& operator=(const CoopShmRegion&) = delete;

    CoopShmRegion(CoopShmRegion&& other) noexcept
        : shm_(std::exchange(other.shm_, nullptr)),
          name_(std::move(other.name_)),
          unlink_on_close_(std::exchange(other.unlink_on_close_, false)) {}

    CoopShmRegion& operator=(CoopShmRegion&& other) noexcept {
        if (this != &other) {
            close();
            shm_             = std::exchange(other.shm_, nullptr);
            name_            = std::move(other.name_);
            unlink_on_close_ = std::exchange(other.unlink_on_close_, false);
        }
        return *this;
    }

    bool create(const char* shm_name = kCoopRingShmName, bool unlink_on_close = true) noexcept {
#if defined(__unix__) || defined(__APPLE__)
        close();
        // Unlink any stale segment first so macOS ftruncate() never returns EINVAL.
        ::shm_unlink(shm_name);
        int fd = ::shm_open(shm_name, O_CREAT | O_EXCL | O_RDWR, 0600);
        if (fd < 0) {
            fd = ::shm_open(shm_name, O_CREAT | O_RDWR, 0600);
        }
        if (fd < 0) return false;
        if (::ftruncate(fd, static_cast<off_t>(sizeof(KettleCoopShm))) != 0) {
            ::close(fd);
            ::shm_unlink(shm_name);
            return false;
        }
        void* p = ::mmap(nullptr, sizeof(KettleCoopShm), PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) {
            ::shm_unlink(shm_name);
            return false;
        }
        shm_             = new (p) KettleCoopShm{};
        shm_->hdr.magic  = kCoopRingMagic;
        shm_->hdr.tsc_hz = detect_tsc_hz();
        shm_->hdr.gpu_pid = static_cast<uint32_t>(::getpid());
        name_            = shm_name;
        unlink_on_close_ = unlink_on_close;
        return true;
#else
        (void)shm_name;
        (void)unlink_on_close;
        return false;
#endif
    }

    bool attach(const char* shm_name = kCoopRingShmName, bool writable = true) noexcept {
#if defined(__unix__) || defined(__APPLE__)
        close();
        const int fd = ::shm_open(shm_name, writable ? O_RDWR : O_RDONLY, 0);
        if (fd < 0) return false;
        const int prot = writable ? (PROT_READ | PROT_WRITE) : PROT_READ;
        void* p = ::mmap(nullptr, sizeof(KettleCoopShm), prot, MAP_SHARED, fd, 0);
        ::close(fd);
        if (p == MAP_FAILED) return false;
        auto* candidate = static_cast<KettleCoopShm*>(p);
        if (candidate->hdr.magic != kCoopRingMagic || candidate->hdr.abi_version != kCoopRingAbiVersion) {
            ::munmap(p, sizeof(KettleCoopShm));
            return false;
        }
        shm_             = candidate;
        name_            = shm_name;
        unlink_on_close_ = false;
        return true;
#else
        (void)shm_name;
        (void)writable;
        return false;
#endif
    }

    void close() noexcept {
#if defined(__unix__) || defined(__APPLE__)
        if (shm_ != nullptr) {
            ::munmap(shm_, sizeof(KettleCoopShm));
            shm_ = nullptr;
        }
        if (unlink_on_close_ && !name_.empty()) {
            ::shm_unlink(name_.c_str());
        }
        unlink_on_close_ = false;
        name_.clear();
#endif
    }

    KettleCoopShm*       get() noexcept { return shm_; }
    const KettleCoopShm* get() const noexcept { return shm_; }
    bool                 valid() const noexcept { return shm_ != nullptr; }

private:
    KettleCoopShm* shm_             = nullptr;
    std::string    name_;
    bool           unlink_on_close_ = false;
};

// ============================================================================
// 10. < 50 us 3-Stage AST/JSON Syntax Verifier API (src/coop/syntax_verifier.cpp)
// ============================================================================
uint32_t crc32c_bytes(uint32_t init_crc, const uint8_t* data, size_t len) noexcept;
uint32_t crc32c_u64(uint32_t init_crc, uint64_t val) noexcept;

enum class JsonValueType : uint8_t {
    String     = 0,
    Integer    = 1,
    Number     = 2,
    Boolean    = 3,
    Null       = 4,
    Object     = 5,
    Array      = 6,
    EnumString = 7,
};

struct JsonPropDef {
    std::string              name;
    JsonValueType            val_type     = JsonValueType::String;
    JsonValueType            elem_type    = JsonValueType::String; // Element type when val_type == Array
    bool                     required     = false;
    uint16_t                 child_obj_id = 0;                     // Child object ID when Object or Array<Object>
    std::vector<std::string> enum_values;                          // Allowed strings when EnumString or Array<EnumString>
};

struct JsonObjectSchemaDef {
    bool                     allow_additional = false;
    std::vector<JsonPropDef> properties;
};

// 32 KiB L1d 4-way set-associative CRC32C scoped symbol filter (zero heap allocs).
class alignas(64) ScopedSymbolFilter {
public:
    static constexpr size_t kNumSets = 1024;
    static constexpr size_t kNumWays = 4;

    struct Slot {
        uint32_t crc32     = 0;
        uint16_t tag16     = 0;
        uint16_t scope_gen = 0;
    };
    static_assert(sizeof(Slot) == 8, "ScopedSymbolFilter::Slot must be 8 bytes");

    ScopedSymbolFilter() noexcept { clear(); }

    void clear() noexcept;
    void insert_crc32(uint32_t raw_crc, uint16_t scope_gen = 1u) noexcept;
    void insert_symbol(std::string_view ident, uint16_t scope_gen = 1u) noexcept;
    bool contains_crc32(uint32_t raw_crc) const noexcept;
    bool contains_symbol(std::string_view ident) const noexcept;
    void ingest_prefetch_crcs(const uint64_t crcs[16], uint16_t scope_gen = 1u) noexcept;

private:
    Slot table_[kNumSets][kNumWays]{};
};
static_assert(sizeof(ScopedSymbolFilter) == 32768, "ScopedSymbolFilter must be exactly 32 KiB");

struct CandidateTrajectory {
    const uint32_t* toks      = nullptr;
    const float*    logps     = nullptr;
    uint8_t         len       = 0;
    float           sam_bonus = 0.0f;
};

struct CandidateResult {
    SyntaxVerifierState end_state{};
    bool                fully_valid        = false;
    uint8_t             valid_prefix_len   = 0;
    uint8_t             unresolved_members = 0;
};

struct BestOfNResult {
    uint8_t         best_idx                 = 0;
    uint8_t         valid_branch_mask        = 0;
    uint8_t         n_subword_patch          = 0;
    uint8_t         patch_is_allowlist       = 0;
    uint64_t        frontier_allowed_classes = ~0ULL;
    uint32_t        subword_patch_toks[16]{};
    CandidateResult branches[8]{};
};

class SyntaxVerifier {
public:
    static constexpr size_t   kMaxSchemas      = 64;
    static constexpr size_t   kMaxPropsPerObj  = 32;
    static constexpr size_t   kMaxDawgNodes    = 1024; // 8 KiB
    static constexpr size_t   kMaxDawgEdges    = 2048; // 8 KiB -> 16 KiB total L1d DAWG
    static constexpr size_t   kAstStateCount   = 512;  // 4 KiB L1d allow-mask table
    static constexpr float    kHallucinationPenalty = 1.25f;

    SyntaxVerifier();
    ~SyntaxVerifier();

    SyntaxVerifier(const SyntaxVerifier&) = delete;
    SyntaxVerifier& operator=(const SyntaxVerifier&) = delete;

    // Compile BPE vocabulary into TokenSyntaxSummary[152064] + 64 x 152,064-bit ClassVocabBitsets.
    void compile_vocab(std::span<const std::string_view> vocab_tokens, KettleCoopShm* mirror_shm = nullptr);

    // Schema registration (cold path, before inference).
    void     clear_schemas();
    uint16_t register_object_schema(const JsonObjectSchemaDef& def);
    void     finalize_schemas();

    // State initializers.
    SyntaxVerifierState init_code_state(bool python_mode = false) const noexcept;
    SyntaxVerifierState init_json_state(uint16_t root_obj_id) const noexcept;

    // Hot-path single-token verification (zero heap allocations).
    bool step_token(
        SyntaxVerifierState& st,
        uint32_t tok,
        uint32_t& active_ident_crc,
        uint32_t local_decls[4],
        uint8_t& n_local_decls,
        uint8_t& unresolved_members) const noexcept;

    bool step_token_simple(SyntaxVerifierState& st, uint32_t tok) const noexcept;

    // Commit an accepted token and insert any declared identifiers into the persistent symbol filter.
    bool commit_token(SyntaxVerifierState& st, uint32_t tok) noexcept;

    // Best-of-N (up to N=8, K<=8) batch evaluator with 64B copy-on-branch state & soft symbol reranking.
    void evaluate_candidates(
        const SyntaxVerifierState& base_state,
        const CandidateTrajectory* cands,
        size_t n_cands,
        BestOfNResult& out) const noexcept;

    // Topological branching speculative tree pruner (parent[u] < u) -> CpuAssistSlot::dflash_valid_node_mask.
    uint32_t prune_dflash_tree(
        const SyntaxVerifierState& base_state,
        const uint32_t* tree_toks,
        const int8_t* tree_parent,
        size_t n_nodes) const noexcept;

    // Syntactic frontier masks & explicit DAWG continuation allowlist.
    uint64_t allowed_classes_for(const SyntaxVerifierState& st) const noexcept;
    uint8_t  collect_dawg_patch(const SyntaxVerifierState& st, uint32_t out_toks[16]) const noexcept;

    // 152,064-bit vocab bitmask synthesizer (4-YMM register-tiled AVX2 VPORD + portable scalar fallback).
    void synthesize_vocab_mask(
        uint64_t allowed_classes,
        uint64_t* out_mask,
        const uint32_t* patch_toks = nullptr,
        uint8_t n_patch = 0,
        bool patch_is_allowlist = false) const noexcept;

    void synthesize_vocab_mask_scalar(
        uint64_t allowed_classes,
        uint64_t* out_mask,
        const uint32_t* patch_toks = nullptr,
        uint8_t n_patch = 0,
        bool patch_is_allowlist = false) const noexcept;

    ScopedSymbolFilter&       symbol_filter() noexcept { return symbol_filter_; }
    const ScopedSymbolFilter& symbol_filter() const noexcept { return symbol_filter_; }
    const TokenSyntaxSummary* syntax_lut() const noexcept { return syntax_lut_; }
    bool                      has_avx2() const noexcept { return has_avx2_; }
    bool                      has_sse42() const noexcept { return has_sse42_; }

private:
    struct DawgNode {
        uint16_t edge_offset = 0;
        uint8_t  edge_count  = 0;
        uint8_t  is_terminal = 0;
        uint8_t  prop_id     = 0;
        uint8_t  pad[3]{};
    };
    static_assert(sizeof(DawgNode) == 8, "DawgNode must be 8 bytes");

    struct DawgEdge {
        uint8_t  ch        = 0;
        uint8_t  flags     = 0;
        uint16_t next_node = 0;
    };
    static_assert(sizeof(DawgEdge) == 4, "DawgEdge must be 4 bytes");

    struct CompiledProp {
        JsonValueType val_type  = JsonValueType::String;
        JsonValueType elem_type = JsonValueType::String;
        uint16_t      child_ref = 0; // child obj_id or enum DAWG root
    };

    struct CompiledSchema {
        uint32_t     required_mask    = 0;
        uint8_t      num_props        = 0;
        uint8_t      allow_additional = 0;
        uint16_t     key_dawg_root    = 0;
        CompiledProp props[kMaxPropsPerObj]{};
    };

    struct TokSpan {
        uint32_t offset = 0;
        uint16_t len    = 0;
        uint16_t pad    = 0;
    };

    struct CompoundPattern {
        uint8_t len      = 0;
        uint8_t bytes[15]{};
    };

    std::string_view token_text(uint32_t tok) const noexcept;
    void             build_ast_tables() noexcept;
    uint16_t         step_dawg_byte(uint16_t node, uint8_t ch) const noexcept;
    uint16_t         step_dawg_span(uint16_t node, std::string_view sv) const noexcept;

    bool step_json_token(SyntaxVerifierState& st, uint32_t tok, const TokenSyntaxSummary& sum) const noexcept;
    bool step_json_str_byte(SyntaxVerifierState& st, uint8_t ch) const noexcept;
    bool step_json_obj_byte(SyntaxVerifierState& st, uint8_t ch) const noexcept;
    bool step_json_literal(SyntaxVerifierState& st, JsonValueType lit_type) const noexcept;
    bool finish_json_number(SyntaxVerifierState& st) const noexcept;
    bool enter_json_value_open(SyntaxVerifierState& st, uint8_t ch) const noexcept;
    bool step_json_compound_text(SyntaxVerifierState& st, std::string_view sv) const noexcept;

    bool step_code_token(
        SyntaxVerifierState& st,
        uint32_t tok,
        const TokenSyntaxSummary& sum,
        uint32_t& active_ident_crc,
        uint32_t local_decls[4],
        uint8_t& n_local_decls,
        uint8_t& unresolved_members) const noexcept;

    bool step_code_simple_class(
        SyntaxVerifierState& st,
        uint8_t cls,
        std::string_view sv,
        const TokenSyntaxSummary& sum,
        uint32_t& active_ident_crc,
        uint32_t local_decls[4],
        uint8_t& n_local_decls,
        uint8_t& unresolved_members) const noexcept;

    bool step_code_compound_text(
        SyntaxVerifierState& st,
        std::string_view sv,
        uint32_t& active_ident_crc,
        uint32_t local_decls[4],
        uint8_t& n_local_decls,
        uint8_t& unresolved_members) const noexcept;

    void flush_active_ident(
        SyntaxVerifierState& st,
        uint32_t& active_ident_crc,
        uint32_t local_decls[4],
        uint8_t& n_local_decls,
        uint8_t& unresolved_members) const noexcept;

    bool validate_py_indent_on_token(SyntaxVerifierState& st) const noexcept;

    // 64B-aligned L2/L3 resident hot tables (heap-allocated once in ctor)
    TokenSyntaxSummary* syntax_lut_    = nullptr; // 152,064 x 4 B = 608,256 B
    uint64_t*           class_bitsets_ = nullptr; // 64 x 2,384 x 8 B = 1,220,608 B
    TokSpan*            vocab_spans_   = nullptr; // 152,064 x 8 B = 1,216,512 B

    // L1d-resident hot tables
    alignas(64) uint64_t        ast_allow_mask_[kAstStateCount]{};    // 4 KiB
    alignas(64) DawgNode        dawg_nodes_[kMaxDawgNodes]{};         // 8 KiB
    alignas(64) DawgEdge        dawg_edges_[kMaxDawgEdges]{};         // 8 KiB
    alignas(64) CompoundPattern compound_pool_[255]{};                // 4 KiB
    alignas(64) ScopedSymbolFilter symbol_filter_{};                  // 32 KiB
    CompiledSchema              schemas_[kMaxSchemas]{};

    uint16_t n_schemas_         = 0;
    uint16_t n_dawg_nodes_      = 1; // 0 reserved as inactive
    uint16_t n_dawg_edges_      = 0;
    uint8_t  n_compound_pool_   = 0;
    uint32_t dquote_tok_id_     = 0xFFFFFFFFu;
    uint32_t commit_ident_crc_  = 0;
    bool     has_avx2_          = false;
    bool     has_sse42_         = false;

    // Cold metadata (never mutated during hot verification)
    std::vector<char>                vocab_bytes_;
    std::vector<JsonObjectSchemaDef> pending_schemas_;
    std::vector<uint32_t>            dawg_candidate_toks_;
};

} // namespace kettle::coop
