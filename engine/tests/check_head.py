"""Exercise KQ3S packing and the shortlist lifetime in the patched source."""

from pathlib import Path
import os
import subprocess
import sys
from tempfile import TemporaryDirectory

tree = Path(sys.argv[1])
tests = Path(__file__).resolve().parents[2] / "tests"
sys.path.insert(0, str(tests))
from test_kettle_head_patch import canonical_source, head_loop, HEAD

source = (tree / HEAD).read_text()
def one(marker):
    if source.count(marker) != 1:
        raise RuntimeError(f"Missing or ambiguous marker {marker}")
    return source.index(marker)


clamp = one("if (cfg.clamp) {")
extra = one("for (int i = ith; i < ex_n; i += nth)")
reset = one("sc->evaluated[static_cast<size_t>(sc->shortlist[static_cast<size_t>(i)])] = 0;")
barrier = source.index("kettle_ts_barrier(params);", clamp)
if not clamp < barrier < extra < reset:
    raise RuntimeError("The exact shortlist must stay marked until all workers finish the clamp")
with TemporaryDirectory() as folder:
    work = Path(folder)
    fixed = head_loop(source)
    (work / "canonical.inc").write_text(canonical_source())
    (work / "before.inc").write_text(fixed.replace("gp * 16 + k4 * 4 + c", "gp * 16 + c * 4 + k4"))
    (work / "after.inc").write_text(fixed)
    cxx = os.getenv("CXX", "c++")
    subprocess.run([cxx, "-std=c++17", "-I", work, tests / "kq3s_head_fixture.cpp",
                    "-o", work / "pack"], check=True)
    subprocess.run([work / "pack", "engine"], check=True)

    # Exercise the actual clamp, keeping both a shortlist winner and an
    # independent sentinel in each row partition.
    impl = source[clamp:barrier]
    code = """
#include <vector>
#include <cstdint>
#include <cstddef>
struct Scratch { float thresh; std::vector<uint8_t> evaluated; };
int main() {
    Scratch storage{7.f, {0, 1, 0, 1}};
    auto* sc = &storage;
    struct { bool clamp; } cfg{true};
    float out[]={9.f,8.f,8.f,7.f};
    int r_start=0,r_end=2,t_start=2,t_end=4;
""" + impl + """
    return !(out[0]==6 && out[1]==8 && out[2]==6 && out[3]==7);
}
"""
    (work / "clamp.cpp").write_text(code)
    subprocess.run([cxx, "-std=c++17", work/"clamp.cpp", "-o", work/"clamp"], check=True)
    subprocess.run([work / "clamp"], check=True)
print("UK-162/165 order and exact shortlist clamp passed")
