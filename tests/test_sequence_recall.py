"""Regression checks for the standalone CPU recall fixture."""

import csv
import io
import unittest
from collections import Counter
from contextlib import redirect_stdout
from itertools import product
from pathlib import Path

from tools import sequence_recall as recall

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "sequence_recall"


class RecallTests(unittest.TestCase):
    def test_cli_arguments(self):
        for name, args in (("fixture", ["--fixture"]), ("results", [])):
            expected = (DATA / f"{name}.csv").read_text()
            with redirect_stdout(io.StringIO()) as output:
                recall.main(args)
            self.assertEqual(output.getvalue(), expected)

    def test_split_and_pairs(self):
        self.assertTrue(set(recall.SPLITS["train"]).isdisjoint(recall.SPLITS["test"]))
        for seed, gaps, marker in product(
            recall.FIRST_DISTRACTOR, recall.SPLITS.values(), recall.MARKERS
        ):
            rows = list(recall.episodes(seed, gaps, marker))
            finals = "AB" if marker == "overwrite" else "N"
            self.assertEqual(len(rows), 20 * len(gaps) * len(finals))
            for a, b in zip(rows[::2], rows[1::2], strict=True):
                self.assert_pair(a, b, finals)

    def assert_pair(self, a, b, finals):
        self.assertEqual((a.target, b.target), (0, 1))
        self.assertEqual(Counter(a.events), Counter(b.events))
        self.assertTrue(a.events.startswith("A" + "." * a.gap + "B"))
        self.assertTrue(b.events.startswith("B" + "." * a.gap + "A"))
        suffix = a.events[a.gap + 2 :]
        self.assertIn(suffix[0], finals)
        self.assertEqual(suffix, b.events[b.gap + 2 :])
        self.assertTrue(suffix.endswith("." * a.delay + "Q"))
        self.assertEqual(list(recall.variants(a, "shuffle")), [a.events, b.events])
        self.assertEqual(list(recall.variants(b, "shuffle")), [b.events, a.events])

    def test_factorial_slots(self):
        for seed, gaps, marker in product(
            recall.FIRST_DISTRACTOR, recall.SPLITS.values(), recall.MARKERS
        ):
            observed = Counter(e.events for e in recall.episodes(seed, gaps, marker))
            expected = Counter()
            finals = "AB" if marker == "overwrite" else "N"
            for gap, order, final in product(gaps, ("AB", "BA"), finals):
                prefix = order[0] + "." * gap + order[1] + final
                expected[prefix + "Q"] += 1
                for slot, delay in product(".xy", (0, 2, 8)):
                    expected[prefix + slot + "." * delay + "Q"] += 1
            self.assertEqual(observed, expected)

    def test_latch_overwrite_precedes_delay(self):
        for gap in (0, 1, 2, 3, 5, 7):
            ab, ba = "A" + "." * gap + "B", "B" + "." * gap + "A"
            self.assertEqual(self.latches(ab, ba), ([0, 1], [1, 0]))
            for marker, state in (("A", [1, 0]), ("B", [0, 1])):
                self.assertEqual(self.latches(ab + marker, ba + marker), (state, state))
                for slot in ".xy":
                    a, b = (
                        recall.lif(prefix + marker + slot + "Q", True, False)[0]
                        for prefix in (ab, ba)
                    )
                    self.assertEqual(a, b)

    @staticmethod
    def latches(a, b):
        return tuple(recall.lif(stream, True, False)[0][:2] for stream in (a, b))

    def test_neutral_retention_and_ablation(self):
        for gap, delay in product((0, 1, 2, 3, 5, 7), (0, 2, 8)):
            ab, ba = "A" + "." * gap + "BN", "B" + "." * gap + "AN"
            self.assertEqual(self.latches(ab, ba), ([0, 1], [1, 0]))
            tail = "." * (delay + 1) + "Q"
            self.assertEqual(self.latches(ab + tail, ba + tail), ([0, 1], [1, 0]))
            for prefix in (ab, ba):
                self.assertEqual(recall.lif(prefix + tail, False, False)[0], [0] * 4)
                self.assertEqual(recall.lif(prefix + tail, True, True)[0], [0] * 4)
            self.assertEqual(self.latches(ab + "x", ba + "x"), ([0, 1], [0, 0]))
            self.assertEqual(self.latches(ab + "y", ba + "y"), ([0, 0], [1, 0]))

    def test_last_cue_is_uninformative(self):
        for seed in recall.FIRST_DISTRACTOR:
            weights = recall.fit(
                "last_cue", recall.episodes(seed, recall.SPLITS["train"], "overwrite")
            )
            test = list(recall.episodes(seed, recall.SPLITS["test"], "overwrite"))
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
        self.assertEqual(len(rows), 720)
        for row in rows:
            tn, fp, fn, tp = (int(row[key]) for key in ("tn", "fp", "fn", "tp"))
            n = 8 if row["marker"] == "overwrite" else 4
            if row["control"] == "shuffle":
                n *= 2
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
        if row["marker"] == "neutral":
            return RecallTests.neutral_accuracy(row)
        if row["arm"].endswith("_lif") and row["condition"] == "immediate":
            return 0.75
        return 0.5

    @staticmethod
    def neutral_accuracy(row):
        if row["arm"] == "last_cue":
            return 1.0
        if row["arm"] == "recurrent_lif" and row["condition"] != "x":
            return 1.0
        return 0.5
