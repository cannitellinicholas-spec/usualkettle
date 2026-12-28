"""Check byte parity of both published KQ3S head variants without a llama.cpp checkout."""

import os
from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest


TESTS = Path(__file__).resolve().parent
PATCHES = TESTS.parent / "patches"
HYBRID = PATCHES / "usualkettle-ggml-intel-hybrid.patch"
FIX = PATCHES / "kq3s-head-index.patch"
HEAD = "ggml/src/ggml-cpu/kettle-twostage-head.cpp"


def extract(text, start, stop):
    """Fail on missing or ambiguous start markers rather than testing a different loop."""
    if text.count(start) != 1:
        raise ValueError(f"Expected exactly one {start!r}")
    pos = text.index(start)
    return text[pos:text.index(stop, pos)]


def canonical_source():
    # The hybrid patch contains the entire canonical repacker as added lines.
    additions = "\n".join(line[1:] for line in HYBRID.read_text().splitlines()
                          if line.startswith("+") and not line.startswith("+++"))
    return "\n".join([
        extract(additions, "#define QK_KQ3S_64 64", "\n\n"),
        extract(additions, "struct block_kq3s_64x4 {", "\n\n"),
        extract(additions, "static int repack_kq3s_64_to_r4k4(", "\n}\n") + "\n}\n",
    ])


def head_loop(source):
    return extract(source, "auto * dst_grp = static_cast<block_kq3s_64x4 *>",
                   "} else if (use_x8) {")


class Kq3sHeadPatchTest(unittest.TestCase):
    def check_variant(self, variant, work):
        def git(*args):
            return subprocess.check_output(["git", *args], cwd=work, text=True).strip()

        # Apply the public patch stack to this file only, preserving real hunk offsets.
        git("apply", "--include=" + HEAD, HYBRID)
        git("apply", "--include=" + HEAD, PATCHES / f"usualkettle-{variant}.patch")
        head = work / HEAD
        before = head.read_text()
        self.assertEqual(before.count("gp * 16 + c * 4 + k4"), 1)
        git("apply", "--check", FIX)
        git("apply", FIX)
        after = head.read_text()
        self.assertEqual(after, before.replace("gp * 16 + c * 4 + k4", "gp * 16 + k4 * 4 + c"))
        git("apply", "--reverse", FIX)
        self.assertEqual(head.read_bytes(), before.encode())

        (work / "canonical.inc").write_text(canonical_source())
        (work / "before.inc").write_text(head_loop(before))
        (work / "after.inc").write_text(head_loop(after))
        cxx = shlex.split(os.getenv("CXX", "c++"))
        subprocess.run([*cxx, "-std=c++17", "-I", work, TESTS / "kq3s_head_fixture.cpp",
                        "-o", work / "fixture"], cwd=work, check=True)
        subprocess.run([work / "fixture", variant], cwd=work, check=True)

    def test_published_variants(self):
        for variant in ("dossier-improvements", "neutrino2-upgrades"):
            with self.subTest(variant=variant), tempfile.TemporaryDirectory() as temp:
                self.check_variant(variant, Path(temp))


if __name__ == "__main__":
    unittest.main()
