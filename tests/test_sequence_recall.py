"""Regression checks for the standalone CPU recall fixture."""

import csv
import subprocess
import sys
import unittest
from collections import Counter
from pathlib import Path

from tools import sequence_recall as recall

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "docs" / "sequence_recall"


class RecallTests(unittest.TestCase):
    def test_entry_points(self):
        for name, args in (("fixture", ["--fixture"]), ("results", [])):
            expected = (DATA / f"{name}.csv").read_text()
            for entry in (
                ["-m", "tools.sequence_recall"],
                ["tools/sequence_recall.py"],
            ):
                actual = subprocess.check_output(
                    [sys.executable, *entry, *args], cwd=ROOT, text=True
                )
                self.assertEqual(actual, expected)

    def test_split_and_pairs(self):
        self.assertTrue(set(recall.SPLITS["train"]).isdisjoint(recall.SPLITS["test"]))
        for seed in recall.SEEDS:
            for gaps in recall.SPLITS.values():
                rows = list(recall.episodes(seed, gaps))
                self.assertEqual(len(rows), 12 * len(gaps))
                for a, b in zip(rows[::2], rows[1::2], strict=True):
                    self.assertEqual((a.target, b.target), (0, 1))
                    self.assertEqual(Counter(a.events), Counter(b.events))
                    self.assertEqual(
                        a.events.translate(str.maketrans("AB", "BA")), b.events
                    )
                    self.assertTrue(a.events.startswith("A" + "." * a.gap + "B"))
                    self.assertTrue(a.events.endswith("." * a.delay + "Q"))
                    self.assertEqual(sum(c in "xy" for c in a.events), a.distractors)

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
        self.assertEqual(len(rows), 180)
        for row in rows:
            tn, fp, fn, tp = (int(row[key]) for key in ("tn", "fp", "fn", "tp"))
            n = 8 if row["control"] == "shuffle" else 4
            self.assertEqual((tn + fp, fn + tp), (n, n))
            accuracy = float(row["accuracy"])
            self.assertEqual(accuracy, (tn + tp) / (2 * n))
            if row["control"] != "intact" or row["arm"] in ("chance", "last_input"):
                self.assertEqual(accuracy, 0.5)
            elif (
                row["arm"] == "history_linear"
                or row["distractors"] == "0"
                and row["arm"] == "recurrent_lif"
            ):
                self.assertEqual(accuracy, 1.0)
            elif row["arm"] == "feedforward_lif" and int(row["delay"]):
                self.assertEqual(accuracy, 0.5)
