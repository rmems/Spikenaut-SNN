# SPDX-License-Identifier: MIT OR Apache-2.0
"""Offline regression tests for the opt-in replay and width comparison."""

import contextlib
import errno
import hashlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from tools import width_model as wm, width_study as study, width_replay
from tools.hamming_lif import LifBank, keep_lif_step
from tools.replay_frozen import main


class PopulationTests(unittest.TestCase):
    def test_readout_keeps_small_terms_after_cancellation(self):
        head = [[0.25, 1e100, 1e16, 1.0, -1e16, -1e100]]
        self.assertEqual(wm.predict(head, [True] * 5), [1.25])

    def test_generation_and_width(self):
        a = wm.generate(64, 11)
        self.assertEqual(a, wm.generate(64, 11))
        self.assertEqual(len(set(a.weights)), 64)
        self.assertNotEqual(a, wm.generate(64, 12))
        self.assertEqual(wm.generate(16, 11).weights, a.weights[:12] + a.weights[48:52])
        for width, seed in [(63, 11), (16.0, 1), (64, -1), (64, True), (64, 2**32)]:
            with self.assertRaises(ValueError):
                wm.generate(width, seed)

    def test_matches_original_stepper_at_16(self):
        pop = wm.generate(16, 23)
        legacy = LifBank("reference", [list(row)+[0.0]*11 for row in pop.weights],
                         [wm.KEEP]*16, [1.0]*16, wm.BIAS)
        state = [0.0]*16
        for tick in study.synthetic([4]):
            self.assertEqual(pop.step(state, tick.stim), keep_lif_step(legacy, tick.stim, 4))
            self.assertEqual(state, legacy.v)

    def test_temporal_integration_and_reset_at_highest_index(self):
        pop = wm.Population(11, ((0.,)*5,)*63 + ((0.6,0.,0.,0.,0.),))
        state = [0.0]*64
        stim = [1.0]+[0.0]*15
        self.assertFalse(any(pop.step(state, stim)))
        self.assertTrue(pop.step(state, stim)[63])
        self.assertEqual(state[63], 0.0)
        a, b = study.synthetic([4]), study.synthetic([170])
        bank = wm.generate(64, 11)
        self.assertEqual(list(bank.spikes(a+b)), list(bank.spikes(a))+list(bank.spikes(b)))

    def test_reject_malformed_input_before_update(self):
        pop = wm.generate(64, 11)
        state = [0.0]*64
        for stim in ([0]*15, [0]*15+[1], [float("nan")]+[0]*15, [-1]+[0]*15):
            with self.assertRaises(ValueError):
                pop.step(state, stim)
            self.assertEqual(state, [0.0]*64)
        with self.assertRaises(ValueError):
            pop.step([0.0]*16, [0.0]*16)

    def test_competition_preserves_loser_voltage(self):
        bank = wm.generate(64, 11)
        state = [2.0]*64
        fired = bank.step(state, [0.0]*16)
        self.assertEqual([i for i,x in enumerate(fired) if x], list(range(8))+list(range(48,56)))
        self.assertGreater(state[8], 1.0)
        self.assertEqual(state[0], 0.0)

    def test_ridge_stationarity_on_all_hidden_columns(self):
        samples = study.synthetic(range(4))
        rows = list(wm.generate(64, 11).spikes(samples))
        model = study.checkpoint(wm.generate(64, 11), samples, rows)
        for head, offset in [("same_tick", 0), ("next_tick", 1)]:
            indices = study.pairs(samples) if offset else range(len(samples))
            targets = [study.readout_target(samples[i+offset].stim) for i in indices]
            predictions = [wm.predict(model[head], rows[i]) for i in indices]
            self.assert_stationary(model[head], rows, indices, targets, predictions)

    def assert_stationary(self, head, rows, indices, targets, predictions):
        for c, coeff in enumerate(head):
            residual = [y[c]-t[c] for y, t in zip(predictions, targets, strict=True)]
            self.assertAlmostEqual(sum(residual), 0)
            for j, weight in enumerate(coeff[1:]):
                gradient = sum(err for i, err in zip(indices, residual, strict=True)
                               if rows[i][j])
                self.assertAlmostEqual(gradient + len(indices)*wm.RIDGE*weight, 0)

    def test_invalid_study_inputs(self):
        for masks in ([], [[]], [[True], []]):
            with self.subTest(masks=masks), self.assertRaises(ValueError):
                study.activity(masks)
        with self.assertRaisesRegex(ValueError, "at least one session"):
            study.score([], [])
        samples = study.synthetic([0, 1])[:17]
        with self.assertRaisesRegex(ValueError, "gpu-000001.*two ticks"):
            study.score(samples, [[0.0] * 3] * len(samples))
        with self.assertRaisesRegex(ValueError, "prediction count"):
            study.score(samples, [])

    def test_history_and_prediction_boundary(self):
        samples = study.synthetic([0, 170])
        self.assertEqual(study.pairs(samples), list(range(15))+list(range(16,31)))
        history = list(study.history(samples))
        self.assertEqual(history[16], samples[16].stim[:5]+[0.0]*75)
        self.assertEqual(history[17][5:10], samples[16].stim[:5])
        # A constant probe must predict the mean of only the next-tick targets.
        head = study.fit_next(samples, [[] for _ in samples])
        self.assertEqual(len(head), 3)
        for c, row in enumerate(head):
            expected = sum(study.readout_target(s.stim)[c] for s in samples[1:16]+samples[17:])
            self.assertAlmostEqual(row[0], expected/30)


class WidthReplayTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def cli(self, name, *args, expected=0):
        out = self.root / name
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            code = main([*args, "--out-dir", str(out)])
        self.assertEqual(code, expected)
        return out

    def test_default_replay_is_unchanged(self):
        out = self.cli("baseline")
        trace = (out/"trace.jsonl").read_bytes()
        self.assertEqual(hashlib.sha256(trace).hexdigest(),
                         "9f7b7144165350514a3351e607178e33b44542437cf4171a8b2bbc678a028bb4")

    def test_model_requires_regular_file_and_integer_metadata(self):
        with patch.object(Path, "read_bytes", side_effect=AssertionError("unexpected read")):
            with self.assertRaisesRegex(ValueError, "regular file"):
                width_replay.build(None, None, self.root)
        self.cli("directory", "research", "--model", str(self.root), expected=2)
        model = self.root / "bad.json"
        for doc in ({"seed": 11}, {"width": 64}, {}):
            model.write_bytes(study.canonical(doc))
            with self.assertRaisesRegex(ValueError, "both width and seed"):
                width_replay.build(None, None, model)
        for width, seed in ((True, 11), (64, False), (64, None), (64.0, 11), (64, "11")):
            model.write_bytes(study.canonical({"width": width, "seed": seed}))
            self.cli("bad", "research", "--model", str(model), expected=2)
        self.assertFalse((self.root / "bad").exists())

    def test_resolved_destination_used_for_writes(self):
        dataset = self.root / "dataset"
        path = dataset / "missing" / ".." / ".." / "outside"
        with (patch.object(width_replay, "shipped_manifest_path",
                           return_value=dataset / "bank" / "manifest.json"),
              patch.object(width_replay, "replay_files", return_value={"trace.jsonl": b"ok"}),
              patch.object(width_replay, "publish", wraps=width_replay.publish) as publish):
            self.cli(dataset / "reject", "research", "--width", "64", expected=2)
            self.cli(path, "research", "--width", "64")
            publish.assert_called_once_with((self.root / "outside").resolve(), {"trace.jsonl": b"ok"})
        self.assertFalse(dataset.exists())
        self.assertEqual((self.root / "outside" / "trace.jsonl").read_bytes(), b"ok")

    def test_partial_write_is_retryable(self):
        files = {"model.json": b"one", "trace.jsonl": b"two", "manifest.json": b"three"}
        original = Path.open
        for name in files:
            def fail(path, *args, **kwargs):
                if path.name == name:
                    raise OSError("simulated disk full")
                return original(path, *args, **kwargs)

            with self.subTest(name=name), patch.object(width_replay, "replay_files", return_value=files):
                root = self.root / name
                dest = root / "new"
                with patch.object(Path, "open", fail):
                    self.cli(dest, "research", "--width", "64", expected=2)
                self.assertEqual(list(root.iterdir()), [])
                self.cli(dest, "research", "--width", "64")
                self.assertEqual({f.name: f.read_bytes() for f in dest.iterdir()}, files)

    def test_short_write_never_publishes(self):
        dest = self.root / "short"
        with patch.object(Path, "open") as mock_open:
            mock_open.return_value.__enter__.return_value.write.return_value = 1
            with self.assertRaisesRegex(OSError, "incomplete write"):
                width_replay.publish(dest, {"trace.jsonl": b"abc"})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_destination_created_during_replay_is_preserved(self):
        out = self.root / "concurrent"

        def concurrent_writer(args):
            out.mkdir()
            return {"trace.jsonl": b"results"}

        with patch.object(width_replay, "replay_files", concurrent_writer):
            self.cli(out, "research", "--width", "64", expected=2)
        self.assertEqual(list(out.iterdir()), [])

    def test_empty_destination_arrives_at_rename(self):
        out = self.root / "late"
        before = None

        def intercept(rename):
            def race(*args, **kwargs):
                nonlocal before
                if hasattr(race, "argtypes"):
                    # Forward the ABI declared by the production ctypes binding.
                    rename.argtypes, rename.restype = race.argtypes, race.restype
                if before is None:
                    out.mkdir()
                    before = out.stat()
                return rename(*args, **kwargs)
            return race

        with contextlib.ExitStack() as stack:
            # Hook the actual rename boundary, after any Python preflight.
            # Also race an accidental fallback to a clobbering POSIX rename.
            stack.enter_context(patch.object(os, "rename", intercept(os.rename)))
            if os.name == "posix":
                import ctypes
                libc = ctypes.CDLL(None, use_errno=True)
                name = "renamex_np" if sys.platform == "darwin" else "renameat2"
                stack.enter_context(patch.object(ctypes, "CDLL", return_value=libc))
                stack.enter_context(patch.object(libc, name, intercept(getattr(libc, name))))
            with self.assertRaises(FileExistsError):
                width_replay.publish(out, {"trace.jsonl": b"ready"})
        self.assertIsNotNone(before)
        self.assertTrue(os.path.samestat(before, out.stat()))
        self.assertEqual(list(out.iterdir()), [])
        self.assertEqual(list(self.root.iterdir()), [out])

    def test_publish_preserves_file_and_nonempty_directory(self):
        folder = self.root / "existing"
        folder.mkdir()
        marker = folder / "trace.jsonl"
        marker.write_bytes(b"original")
        for dest in (folder, marker):
            with self.subTest(dest=dest), self.assertRaises(FileExistsError):
                width_replay.publish(dest, {"trace.jsonl": b"replacement"})
        self.assertEqual(marker.read_bytes(), b"original")
        self.assertEqual(list(folder.iterdir()), [marker])
        self.assertEqual(list(self.root.iterdir()), [folder])

    @unittest.skipUnless(os.name == "posix", "POSIX symlink collision")
    def test_publish_preserves_dangling_link(self):
        link = self.root / "link"
        link.symlink_to(self.root / "missing")
        with self.assertRaises(FileExistsError):
            width_replay.publish(link, {"trace.jsonl": b"new"})
        self.assertTrue(link.is_symlink())
        self.assertEqual(list(self.root.iterdir()), [link])

    def test_missing_exclusive_rename_fails_closed(self):
        with (patch.object(width_replay.sys, "platform", "linux"),
              patch("ctypes.CDLL", return_value=object()),
              self.assertRaises(OSError) as failure):
            width_replay.publish(self.root / "out", {"trace.jsonl": b"new"})
        self.assertEqual(failure.exception.errno, errno.ENOTSUP)
        self.assertEqual(list(self.root.iterdir()), [])

    def test_filesystem_rejecting_exclusive_rename_fails_closed(self):
        with (patch.object(width_replay.sys, "platform", "linux"),
              patch.object(width_replay, "_exclusive_rename_call", return_value=errno.EINVAL),
              self.assertRaisesRegex(OSError, "exclusive directory rename unavailable")):
            width_replay.publish(self.root / "out", {"trace.jsonl": b"new"})
        self.assertEqual(list(self.root.iterdir()), [])

    def test_sweep_rename_failure_and_existing_directory(self):
        with patch.object(study, "sweep", return_value={"test": True}):
            with patch.object(width_replay, "_rename_new", side_effect=OSError("rename failed")):
                self.cli("study", "research", "--sweep", expected=2)
            self.assertEqual(list(self.root.iterdir()), [])
            out = self.cli("study", "research", "--sweep")
            self.assertTrue((out / "comparison.json").is_file())
            empty = self.root / "empty"
            empty.mkdir()
            self.cli(empty, "research", "--sweep", expected=2)
            self.assertEqual(list(empty.iterdir()), [])

    def test_reload_and_tamper(self):
        out = self.cli("first", "research", "--width", "64")
        model = out/"model.json"
        self.assertEqual(hashlib.sha256(model.read_bytes()).hexdigest(),
                         "2cf313391082b53972599c3fd70b21f86ff4f4e5375d882ba9ddd5be551a0680")
        self.assertEqual(hashlib.sha256((out/"trace.jsonl").read_bytes()).hexdigest(),
                         "d940b9e39de809c9b647b4a9fad6d3c69cfad47af4529b6d840b607fe54b3367")
        copy = self.cli("second", "research", "--model", str(model))
        for name in ("manifest.json", "model.json", "trace.jsonl"):
            self.assertEqual((out/name).read_bytes(), (copy/name).read_bytes())
        trace = [json.loads(line) for line in (out/"trace.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(trace), 10)
        self.assertEqual(trace[3]["missing"], ["sm_clock_mhz"])
        self.assertTrue(all(len(r["scores"]) == len(r["next_scores"]) == 3 for r in trace))
        self.assertTrue(any(i >= 48 for r in trace for i in r["spikes"]))
        doc = json.loads(model.read_bytes())
        self.assertEqual(len(doc["weights"]), 64)
        doc["weights"][63][4] += 0.01
        model.write_bytes(study.canonical(doc))
        bad = self.cli("tamper", "research", "--model", str(model), expected=2)
        self.assertFalse(bad.exists())

    def test_reject_interleaved_or_nonfinite_telemetry(self):
        path = self.root/"bad.jsonl"
        for sensor, ids in [(0, [1,2,1]), (float("nan"), [1])]:
            path.write_text("".join(json.dumps({"episode_id":f"gpu-{i:06d}",
                                                "power_w":sensor})+"\n" for i in ids))
            out = self.cli("bad", "research", "--width", "64", "--jsonl", str(path), expected=2)
            self.assertFalse(out.exists())

    def test_invalid_parameters_and_output_isolation(self):
        for args in (["--width", "65"], ["--sweep", "--seed", "8"],
                     ["--sweep", "--jsonl", "test.jsonl"]):
            with self.assertRaises(SystemExit) as error:
                self.cli("invalid", "research", *args)
            self.assertEqual(error.exception.code, 2)
        self.assertFalse(self.cli("bad-seed", "research", "--width", "64",
                                  "--seed", "-1", expected=2).exists())
        marker = self.root / "keep.txt"
        marker.write_text("unchanged")
        self.cli(".", "research", "--width", "64", expected=2)
        self.assertEqual(marker.read_text(), "unchanged")

    def test_sweep(self):
        out = self.cli("study", "research", "--sweep")
        report = json.loads((out/"comparison.json").read_bytes())
        # All 20 checkpoints, session errors and controls from the original
        # CPython 3.15 study. Only Git provenance varies between checkouts.
        report.pop("source")
        self.assertEqual(hashlib.sha256(study.canonical(report)).hexdigest(),
                         "8fc26d7cd9c1b5879461dc060a254d2f96e578d281bd593d49792abaafbdf4dd")
        self.assertTrue(set(report["train_sessions"]).isdisjoint(report["test_sessions"]))
        self.assertEqual(len(report["train_sessions"]), 24)
        self.assertEqual(len(report["test_sessions"]), 8)
        self.assertEqual(set(report["widths"]), {"16","32","48","64"})
        self.assertEqual(len(report["controls"]), 6)
        # Numeric regression pins, independent of which arm wins.
        self.assertAlmostEqual(report["controls"]["persistence"]["mae"], 0.06291968, places=7)
        self.assertAlmostEqual(report["widths"]["64"]["mean_mae"], 0.11614279, places=7)
        generated = self.cli("check", "research", "--width", "64", "--seed", "11")
        digest = hashlib.sha256((generated/"model.json").read_bytes()).hexdigest()
        self.assertEqual(report["widths"]["64"]["runs"][0]["checkpoint_sha256"],
                         "sha256:" + digest)
        for width, stats in report["widths"].items():
            self.assertIsNone(stats["hardware"])
            self.assertEqual([r["seed"] for r in stats["runs"]], list(study.SEEDS))
            for r in stats["runs"]:
                self.assertEqual(sorted(r["sessions"]), report["test_sessions"])
                self.assertGreater(r["active_units"], 0)
                self.assertLessEqual(r["active_units"], int(width))
                self.assertGreaterEqual(r["silent_fraction"], 0.75)
                self.assertLess(r["silent_fraction"], 1)
