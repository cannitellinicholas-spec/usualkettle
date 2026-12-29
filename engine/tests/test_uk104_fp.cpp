// UK-104: real C++ save/restore of a slot payload plus fingerprint sidecar.
// Does not start llama-server and does not load a model.

#include "slot-fingerprint.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <string>
#include <unistd.h>

static int g_fails = 0;

static void expect(bool cond, const char * msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

static kettle_slot_fingerprint live_fp() {
    kettle_slot_fingerprint fp;
    fp.model = "kat-a";
    fp.n_ctx = 32768;
    fp.n_tokens = 12;
    fp.cache_k = "q4_0";
    fp.cache_v = "q4_0";
    return fp;
}

static bool write_text(const std::string & path, const std::string & text) {
    std::ofstream out(path, std::ios::binary | std::ios::trunc);
    if (!out) {
        return false;
    }
    out << text;
    return static_cast<bool>(out);
}

static std::string slurp(const std::string & path) {
    std::ifstream in(path, std::ios::binary);
    return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

int main() {
    char scratch[] = "uk104-fp-test-XXXXXX";
    if (mkdtemp(scratch) == nullptr) {
        return 1;
    }
    const std::string dir = scratch;
    const std::string slot = dir + "/slot.bin";
    const std::string payload = "slot-payload-uk104";
    const kettle_slot_fingerprint live = live_fp();
    std::string err;
    std::string restored;

    // matching fingerprint succeeds
    expect(kettle_slot_save_with_fp(slot, payload, live, &err), "save with matching fingerprint");
    expect(kettle_slot_restore_with_fp(slot, live, &restored, &err), "restore matching fingerprint");
    expect(restored == payload, "restored payload matches saved payload");

    // missing .fp fails
    expect(std::remove((slot + ".fp").c_str()) == 0, "remove fingerprint");
    restored = "unchanged";
    err.clear();
    expect(!kettle_slot_restore_with_fp(slot, live, &restored, &err), "missing .fp must fail");
    expect(err.find("missing") != std::string::npos, "missing .fp error names missing");
    expect(restored == "unchanged", "missing .fp must not restore payload");

    // truncated .fp fails
    expect(kettle_slot_fp_write(slot, live, &err), "rewrite fingerprint before truncate");
    {
        const std::string full = slurp(slot + ".fp");
        expect(full.size() > 8, "fingerprint has content to truncate");
        expect(write_text(slot + ".fp", full.substr(0, full.size() / 2)), "truncate fingerprint");
    }
    restored = "unchanged";
    err.clear();
    expect(!kettle_slot_restore_with_fp(slot, live, &restored, &err), "truncated .fp must fail");
    expect(restored == "unchanged", "truncated .fp must not restore payload");

    // partial .fp (header + model only) fails
    expect(write_text(slot + ".fp", "kettle-slot-fp-v1\nmodel=kat-a\n"), "write partial fingerprint");
    restored = "unchanged";
    err.clear();
    expect(!kettle_slot_restore_with_fp(slot, live, &restored, &err), "partial .fp must fail");
    expect(err.find("partial") != std::string::npos, "partial .fp error names partial");
    expect(restored == "unchanged", "partial .fp must not restore payload");

    // mismatched fingerprint fails
    kettle_slot_fingerprint other = live;
    other.model = "kat-b";
    expect(kettle_slot_fp_write(slot, other, &err), "write mismatched fingerprint");
    restored = "unchanged";
    err.clear();
    expect(!kettle_slot_restore_with_fp(slot, live, &restored, &err), "mismatched .fp must fail");
    expect(err.find("mismatch") != std::string::npos, "mismatch error names mismatch");
    expect(restored == "unchanged", "mismatched .fp must not restore payload");

    std::remove(slot.c_str());
    std::remove((slot + ".fp").c_str());
    rmdir(dir.c_str());

    if (g_fails) {
        std::fprintf(stderr, "UK-104 C++ save/restore failed (%d)\n", g_fails);
        return 1;
    }
    std::puts("UK-104 C++ save/restore passed");
    return 0;
}
