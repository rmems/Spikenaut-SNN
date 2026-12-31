"""Regression checks for the standalone CPU recall fixture."""

import csv
import io
import unittest
from collections import Counter
from contextlib import redirect_stdout
from pathlib import Path

from tools import sequence_recall as recall

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "sequence_recall"


class RecallTests(unittest.TestCase):
    def test_entry_points(self):
        for name, args in (("fixture", ["--fixture"]), ("results", [])):
            expected = (DATA / f"{name}.csv").read_text()
            with redirect_stdout(io.StringIO()) as output:
                recall.main(args)
            self.assertEqual(output.getvalue(), expected)

    def test_split_and_pairs(self):
        self.assertTrue(set(recall.SPLITS["train"]).isdisjoint(recall.SPLITS["test"]))
        for seed in recall.NOISE:
            for gaps in recall.SPLITS.values():
                rows = list(recall.episodes(seed, gaps))
                self.assertEqual(len(rows), 28 * len(gaps))
                for a, b in zip(rows[::2], rows[1::2], strict=True):
                    self.assert_pair(a, b)

    def assert_pair(self, a, b):
        self.assertEqual((a.target, b.target), (0, 1))
        self.assertEqual(Counter(a.events), Counter(b.events))
        self.assertTrue(a.events.startswith("A" + "." * a.gap + "B"))
        self.assertTrue(b.events.startswith("B" + "." * a.gap + "A"))
        suffix = a.events[a.gap + 2 :]
        self.assertIn(suffix[0], "AB")
        self.assertEqual(suffix, b.events[b.gap + 2 :])
        self.assertTrue(suffix.endswith("." * a.delay + "Q"))
        self.assertEqual(list(recall.variants(a, "shuffle")), [a.events, b.events])
        self.assertEqual(list(recall.variants(b, "shuffle")), [b.events, a.events])

    def test_interference_replaces_one_silent_tick(self):
        for seed in recall.NOISE:
            for gaps in recall.SPLITS.values():
                rows = list(recall.episodes(seed, gaps))
                clean = [e for e in rows if e.condition == "silent"]
                noisy = [e for e in rows if e.condition == "distractor"]
                self.assertEqual(len(clean), 12 * len(gaps))
                for a, b in zip(clean, noisy, strict=True):
                    slot = a.gap + 3
                    self.assertIn(b.events[slot], "xy")
                    self.assertEqual(
                        a.events, b.events[:slot] + "." + b.events[slot + 1 :]
                    )
                    self.assertEqual(a.events[slot:], "." * (1 + a.delay) + "Q")

    def test_last_cue_is_uninformative(self):
        for seed in recall.NOISE:
            weights = recall.fit(
                "last_cue", recall.episodes(seed, recall.SPLITS["train"])
            )
            test = list(recall.episodes(seed, recall.SPLITS["test"]))
            for a, b in zip(test[::2], test[1::2], strict=True):
                final = a.events[a.gap + 2]
                expected = [int(final == "A"), int(final == "B"), 0, 0]
                self.assertEqual(recall.observe("last_cue", a.events)[0], expected)
                self.assertEqual(recall.observe("last_cue", b.events)[0], expected)
            self.assertEqual(recall.score("last_cue", weights, test, "intact")[0], 0.5)

    def test_empty_inputs(self):
        with self.assertRaisesRegex(ValueError, "terminal query"):
            recall.observe("last_input", "")
        with self.assertRaisesRegex(ValueError, "no episodes"):
            recall.score("chance", [0] * 4, [], "intact")

    def test_feedback_and_reset(self):
        stream = "AB........Q"
        intact = recall.lif(stream, True, False)
        self.assertEqual(intact, ([0, 1, 0, 0], 11, 44))
        self.assertEqual(recall.lif(stream, False, False), ([0] * 4, 2, 44))
        self.assertEqual(recall.lif(stream, True, True), ([0] * 4, 10, 44))
        self.assertEqual(recall.lif("BAyQ", True, False)[0], [1, 0, 0, 0])
        self.assertEqual(recall.lif("BAxQ", True, False)[0], [0] * 4)
        self.assertEqual(recall.lif(stream, True, False), intact)

    def test_controls_and_confusion(self):
        with (DATA / "results.csv").open() as file:
            rows = list(csv.DictReader(file))
        self.assertEqual(len(rows), 252)
        for row in rows:
            tn, fp, fn, tp = (int(row[key]) for key in ("tn", "fp", "fn", "tp"))
            n = 16 if row["control"] == "shuffle" else 8
            self.assertEqual((tn + fp, fn + tp), (n, n))
            accuracy = float(row["accuracy"])
            self.assertEqual(accuracy, (tn + tp) / (2 * n))
            self.assertEqual(accuracy, self.expected_accuracy(row), row)

    @staticmethod
    def expected_accuracy(row):
        if row["control"] != "intact":
            return 0.5
        if row["arm"] == "history_linear":
            return 1.0
        if row["arm"].endswith("_lif") and row["condition"] == "immediate":
            return 0.75
        return 0.5
