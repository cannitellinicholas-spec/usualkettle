from pathlib import Path
from difflib import unified_diff
import sys
source=(Path(sys.argv[1])/"common"/"common.h").read_text()
a=source.index("        if (needs_rs_seq) {",source.index("uint32_t need_n_rs_seq()"))
b=source.index("\n    }",a)
candidate=source[:a]+'''        uint32_t slots = needs_rs_seq ? static_cast<uint32_t>(std::max(0, draft.n_max)) : 0u;

        // Short UK-096 and UK-109 chains use recurrent replay up to the widest
        // active proposal. Keep prior standalone SAM sizing and use the server's
        // checkpoint fallback for longer drafts to bound incremental memory.
        constexpr uint32_t replay_limit = 8;
        for (auto type : types) {
            if (type == COMMON_SPECULATIVE_TYPE_KETTLE_SAM) {
                const auto width = static_cast<uint32_t>(std::max<int32_t>(1, kettle_sam.n_max));
                if (!needs_rs_seq || width <= replay_limit) {
                    slots = std::max(slots, width);
                }
            } else if (type == COMMON_SPECULATIVE_TYPE_NGRAM_SIMPLE && ngram_simple.size_m <= replay_limit) {
                slots = std::max<uint32_t>(slots, ngram_simple.size_m);
            }
        }
        return slots;'''+source[b:]
diff=''.join(unified_diff(source.splitlines(True),candidate.splitlines(True),"a/common/common.h","b/common/common.h"))
if len(sys.argv)>2:
    expected=(Path(__file__).parent/"bounded-rollback.patch").read_text()
    if expected!=diff:raise ValueError("source drift")
    Path(sys.argv[2]).write_text(candidate)
else:print(diff,end='')
