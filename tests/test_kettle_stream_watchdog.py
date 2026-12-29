"""Regression cases for chunk transport and per-channel state in the Python watchdog."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import semantic_watchdog as sw


def watch(**kw):
    return sw.StreamWatchdog(sw.TaskSpec(task_id="stream-test", **kw))


class StreamTests(unittest.TestCase):
    suffix = " End of paragraph. " + " ".join(str(i) for i in range(140))

    def test_large_single_chunk(self):
        for bad, code in [
            ("é" * 5, "REPEATED_NON_ASCII_CHAR"),
            ("\ufffd", "CONTROL_OR_REPLACEMENT_CHAR"),
            ("?" * 15, "REPEATED_PUNCT_RUN"),
            ("cycle!" * 7, "REPEATED_NGRAM_LOOP"),
        ]:
            with self.subTest(code=code):
                out = watch().feed("Begin " + bad + self.suffix)
                self.assertTrue(out.abort)
                self.assertEqual(out.issue.code, code)

    def test_cross_chunk(self):
        for text in ("à" * 3, "o\u0300" * 3, "z" * 6, "word " * 6):
            for cut in range(1, len(text)):
                with self.subTest(text=text, cut=cut):
                    w = watch()
                    w.feed(self.suffix + text[:cut])
                    out = w.feed(text[cut:] + self.suffix)
                    self.assertTrue(out.abort)

    def test_custom_threshold(self):
        w = watch(min_non_ascii_repeat=300, min_ngram_repeats=400)
        self.assertFalse(w.feed("ñ" * 299).abort)
        self.assertTrue(w.feed("ñ" + self.suffix).abort)

    def test_preserves_accents_hex_and_counts(self):
        w = watch()
        text = "The mask is 0xFFFFFFFF and the café is in Bogotá. " + self.suffix
        for ch in text:
            self.assertFalse(w.feed(ch).abort)
        self.assertEqual(w.feed("").chars_seen, len(text))

    def test_independent_inputs_and_sticky_failure(self):
        w = watch()
        self.assertFalse(w.feed("ññ").abort)
        self.assertFalse(w.feed("ñ", "reasoning_content").abort)
        self.assertTrue(w.feed("ñ").abort)
        self.assertTrue(w.feed("done", "reasoning_content").abort)
        self.assertEqual(w.feed("ignored").chars_seen, 3)
        self.assertEqual(w.feed("", "reasoning_content").chars_seen, 1)

    def test_valid_text_large_and_split(self):
        clean = "Ångström, água, Piñata. 0xFFFFFFFF " + self.suffix
        for i in range(0, len(clean), 13):
            w = watch()
            self.assertFalse(w.feed(clean[:i]).abort)
            self.assertFalse(w.feed(clean[i:]).abort)


if __name__ == "__main__":
    unittest.main()
