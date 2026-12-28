#include "kettle/streaming_guard.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <string_view>

namespace {
using namespace kettle::guard;
using Verdict = GuardVerdict;
constexpr auto handoff = Verdict::SyntaxValidNeedsSemanticCheck;

#define CHECK(expr) do { if (!(expr)) { \
    std::fprintf(stderr, "streaming guard check failed at line %d: %s\n", __LINE__, #expr); \
    std::exit(1); \
} } while (0)

// Exercise each possible two-chunk boundary, including empty chunks, and
// one-byte feeds. A legal prefix is never permission to consume a tool call.
void check_stream(StreamingGuard& guard, std::string_view input, Verdict expected,
                  unsigned completed = 0) {
    for (size_t cut = 0; cut <= input.size() + 1; ++cut) {
        guard.reset();
        auto feed = [&](std::string_view chunk) {
            if (guard.feed_chunk(chunk)) {
                CHECK(guard.status().verdict == Verdict::InProgress);
                CHECK(guard.status().action == GuardAction::Allow);
                CHECK(!guard.status().handoff_to_semantic);
            } else {
                CHECK(guard.status().aborted);
            }
        };
        if (cut <= input.size()) {
            feed(input.substr(0, cut));
            feed(input.substr(cut));
        } else {
            for (size_t i = 0; i < input.size(); ++i) feed(input.substr(i, 1));
        }
        const auto result = guard.finish();
        if (result.verdict != expected) {
            std::fprintf(stderr, "cut %zu of %zu, wanted %s, got %s (%s)\n",
                         cut, input.size(), verdict_name(expected), verdict_name(result.verdict), result.detail);
            std::exit(1);
        }
        CHECK(result.tool_calls_completed == completed);
        if (expected == handoff) {
            CHECK(!result.aborted && result.bytes_processed == input.size());
            CHECK(result.action == GuardAction::HandoffSemantic && result.handoff_to_semantic);
        } else {
            const auto action = expected == Verdict::AbortedRepetition ? GuardAction::FlagRepetition
                                                                       : GuardAction::FlagSyntax;
            CHECK(result.aborted && result.action == action && !result.handoff_to_semantic);
            // Further bytes and EOF must not clear or relocate a prior error.
            CHECK(!guard.feed_chunk("{}"));
            const auto latched = guard.finish();
            CHECK(latched.verdict == expected && latched.action == action && latched.aborted);
            CHECK(latched.abort_byte_offset == result.abort_byte_offset);
            CHECK(latched.abort_chunk_index == result.abort_chunk_index);
            CHECK(latched.chunks_processed == result.chunks_processed);
        }
    }
}

void test_defaults_and_utf8() {
    StreamingGuard guard;
    CHECK(!guard.config().enabled);
    CHECK(guard.feed_chunk("\xff<tool_call>{"));
    auto result = guard.finish();
    CHECK(result.verdict == Verdict::BypassedDisabled && result.action == GuardAction::Allow);
    CHECK(!result.aborted && !result.handoff_to_semantic && result.bytes_processed == 0);

    guard.set_config({.enabled = true});
    check_stream(guard, "\xc2\x80\xe0\xa0\x80\xed\x9f\xbf\xf0\x90\x80\x80\xf4\x8f\xbf\xbf", handoff);
    CHECK(guard.status().codepoints_processed == 5);
    for (std::string_view bytes : {"\xe0\x9f", "\xed\xa0", "\xf0\x8f", "\xf4\x90"}) {
        guard.reset();
        CHECK(guard.feed_chunk(bytes.substr(0, 1)));
        CHECK(!guard.feed_chunk(bytes.substr(1)));
        CHECK(guard.status().abort_byte_offset == 1 && guard.status().abort_chunk_index == 1);
        check_stream(guard, bytes, Verdict::AbortedUtf8);
    }
    for (auto bytes : {"\x80", "\xc0\x80", "\xf5", "\xf0\x9f\x92"})
        check_stream(guard, bytes, Verdict::AbortedUtf8);
}

void test_json_and_schema() {
    StreamingGuard guard({.enabled = true, .mode = GuardMode::StrictJson});
    check_stream(guard, R"({"a":[true,false,null,0,-12.25e+3,{"s":"\\\"\uD83D\uDE03"}]})", handoff);
    for (auto bad : {"[1,]", "01", "1e+", "true false", R"({"x":})", R"("\uD800x")", R"("\uDC00")"})
        check_stream(guard, bad, Verdict::AbortedJsonSyntax);
    for (auto incomplete : {"", "tru", "[", R"({"a":"\u00)"})
        check_stream(guard, incomplete, Verdict::AbortedTruncatedEof);

    // Duplicate identity is over decoded keys, scoped to the current object.
    check_stream(guard, R"({"a":1,"\u0061":2})", Verdict::AbortedSchema);
    check_stream(guard, R"({"😃":1,"\ud83d\ude03":2})", Verdict::AbortedSchema);
    check_stream(guard, R"({"a":{"\u0061":2}})", handoff);
    std::string many = "{";
    for (int i = 0; i < 65; ++i) many += (i ? ",\"" : "\"") + std::to_string(i) + "\":0";
    many += "}";
    guard.reset();
    CHECK(guard.feed_chunk(many));
    CHECK(guard.finish().key_dedup_overflow);
    auto cfg = guard.config();
    cfg.abort_on_dedup_overflow = true;
    guard.set_config(cfg);
    CHECK(!guard.feed_chunk(many));
    CHECK(guard.finish().verdict == Verdict::AbortedSchema);

    using Type = GuardJsonType;
    cfg.root_schema_id = guard.register_schema({false, {
        {"path", Type::String, Type::Any, true, -1, {}},
        {"mode", Type::EnumString, Type::Any, false, -1, {"read", "list"}}
    }});
    guard.set_config(cfg);
    check_stream(guard, R"({"\u0070ath":"example","mode":"r\u0065ad"})", handoff);
    for (auto bad : {"{}", R"({"path":1})", R"({"other":"x"})", R"({"path":"x","mode":"ready"})"})
        check_stream(guard, bad, Verdict::AbortedSchema);
}

void test_schema_limits_and_lifetime() {
    using Type = GuardJsonType;
    StreamingGuardConfig cfg{.enabled = true, .mode = GuardMode::StrictJson, .detect_repetition = false};
    StreamingGuard guard;
    for (int invalid : {-2, 0, 1000}) {
        cfg.root_schema_id = invalid;
        guard.set_config(cfg);
        check_stream(guard, "{}", Verdict::AbortedSchema);
    }
    // Forward references are usable only after both schemas are registered.
    cfg.root_schema_id = guard.register_schema({false, {{"args", Type::Object, Type::Any, true, 1, {}}}});
    guard.set_config(cfg);
    check_stream(guard, R"({"args":{"mode":"read"}})", Verdict::AbortedSchema);
    CHECK(guard.register_schema({false, {{"mode", Type::EnumString, Type::Any, true, -1, {"read"}}}}) == 1);
    check_stream(guard, R"({"args":{"mode":"read"}})", handoff);
    check_stream(guard, R"({"args":{"mode":"write"}})", Verdict::AbortedSchema);
    guard.reset();
    CHECK(guard.feed_chunk(R"({"args":{"mode":"re)"));
    auto copy = guard;
    guard.clear_schemas();
    CHECK(!guard.feed_chunk(R"(ad"}})"));
    CHECK(guard.finish().verdict == Verdict::AbortedSchema);
    CHECK(copy.feed_chunk(R"(ad"}})"));
    CHECK(copy.finish().verdict == handoff);
    CHECK(!copy.feed_chunk("{}"));
    CHECK(copy.finish().aborted && !copy.status().handoff_to_semantic);

    GuardObjectSchema schema;
    for (int i = 0; i < 64; ++i)
        schema.properties.push_back({std::to_string(i), Type::String, Type::Any, i == 63, -1, {}});
    cfg.root_schema_id = guard.register_schema(schema);
    guard.set_config(cfg);
    check_stream(guard, "{}", Verdict::AbortedSchema);
    check_stream(guard, R"({"63":"ok"})", handoff);
    schema.properties.push_back({"extra", Type::String, Type::Any, true, -1, {}});
    cfg.root_schema_id = guard.register_schema(schema);
    guard.set_config(cfg);
    check_stream(guard, R"({"63":"ok"})", Verdict::AbortedSchema);

    const std::string limit(StreamingGuard::kKeyBufCap, 'a');
    cfg.root_schema_id = guard.register_schema({false, {{limit, Type::EnumString, Type::Any, true, -1, {limit}}}});
    guard.set_config(cfg);
    auto object = [](const std::string& key, const std::string& value) {
        return "{\"" + key + "\":\"" + value + "\"}";
    };
    CHECK(guard.feed_chunk(object(limit, limit)));
    CHECK(guard.finish().verdict == handoff);
    for (const auto& bad : {object(limit + "x", limit), object(limit, limit + "x")}) {
        guard.reset();
        CHECK(!guard.feed_chunk(bad));
        CHECK(guard.finish().verdict == Verdict::AbortedSchema);
    }
    cfg.root_schema_id = -1;
    guard.set_config(cfg);
    CHECK(guard.feed_chunk(object(limit + "x", limit + "x")));
    CHECK(guard.finish().verdict == handoff);
}

void test_framing() {
    StreamingGuard guard({.enabled = true, .mode = GuardMode::MarkdownFencedJson});
    check_stream(guard, "```json\n42```", handoff);
    check_stream(guard, "```json\n{}\n```", handoff);
    for (auto suffix : {"", "`", "``"})
        check_stream(guard, std::string("```json\n{}\n") + suffix, Verdict::AbortedTruncatedEof);

    guard.set_config({.enabled = true, .mode = GuardMode::CodeDelimOnly});
    check_stream(guard, "# don't match ] in comments\ndef f():\n    return (2 + 3)\n", handoff);
    check_stream(guard, "f([)]", Verdict::AbortedDelimMismatch);

    guard.set_config({.enabled = true});
    // Deliberately incorrect arithmetic is well formed. Only a downstream
    // semantic check can reject the claim, even after the closing tag.
    check_stream(guard, R"(Text <tool_call>{"sum":[2,3],"result":6}</tool_call> done)", handoff, 1);
    check_stream(guard, R"(<tool_call>{"s":"</tool_call>"}</tool_call><tool_call>42</tool_call>)", handoff, 2);
    check_stream(guard, "<tool_call>{}</tool_cal", Verdict::AbortedToolCallFraming);
    check_stream(guard, "<tool_call>{}x</tool_call>", Verdict::AbortedToolCallFraming);
    check_stream(guard, "<tool_call>[1,]</tool_call>", Verdict::AbortedJsonSyntax);
}

void test_repetition() {
    StreamingGuard guard({.enabled = true});
    std::string run;
    for (int i = 0; i < 16; ++i) run += "ò";
    check_stream(guard, run, handoff);
    check_stream(guard, run + "ò", Verdict::AbortedRepetition);
    CHECK(guard.status().max_observed_char_run == 17);
    std::string loop;
    for (int i = 0; i < 8; ++i) loop += "loop";
    check_stream(guard, loop, Verdict::AbortedRepetition);
    CHECK(guard.status().detected_cycle_period == 4 && guard.status().detected_cycle_repeats == 8);
    // The entire loop sits between two non-repeating bytes. Splitting
    // immediately before the suffix must give the same result as one feed.
    check_stream(guard, "!" + loop + "?", Verdict::AbortedRepetition);
    guard.set_config({.enabled = true, .detect_repetition = false});
    check_stream(guard, loop, handoff);
}
} // namespace

int main() {
    test_defaults_and_utf8();
    test_json_and_schema();
    test_schema_limits_and_lifetime();
    test_framing();
    test_repetition();
    std::puts("streaming guard checks passed");
}
