# SPDX-License-Identifier: MIT OR Apache-2.0
"""Positive, negative, and unsupported controls for the common trace case."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
from pathlib import Path
import tempfile
import unittest

from tools import compare_traces as traces


class TraceComparisonTests(unittest.TestCase):
    def setUp(self):
        self.golden = traces.reference("supervisor")

    def compare(self):
        return traces.compare("supervisor", self.golden)

    def test_pinned_clock_and_inputs(self):
        tick = 3
        for row in self.golden["steps"]:
            events = [i for i, word in enumerate(row["lanes_q88"]) if word != "0000"]
            self.assertEqual(row["active_lanes"], events)
            tick += max(1, len(events))
            self.assertEqual(row["consumed_tick"], tick)
            tick += 6
        self.assertEqual(self.golden["steps"][5]["active_lanes"], [])
        self.assertEqual(self.golden["steps"][6]["consumed_tick"], 48)
        self.assertEqual(self.golden["steps"][7]["lanes_q88"][2], "7FFF")
        self.assertEqual(self.golden["steps"][8]["lanes_q88"][2], "FF00")
        self.assertEqual(self.compare()["aligned_samples"], 16)
        self.assertEqual(self.compare()["status"], "match")

    def test_rtl_shape_and_first_different_signed_potential(self):
        steps = [
            {"step": row["step"], "consumed_tick": row["consumed_tick"],
             "spike_word": row["spike_word"], "potentials": row["potentials_raw"]}
            for row in self.golden["steps"]
        ]
        self.golden["steps"] = steps
        self.assertEqual(self.compare()["status"], "match")
        steps[0]["potentials"][6] += 1
        steps[1]["spike_word"] ^= 1
        self.assertEqual(self.compare()["first_divergence"], {
            "step": 0, "tick": 4, "field": "potentials", "neuron": 6,
            "expected": -256, "observed": -255,
        })

    def test_alignment_precedes_state(self):
        row = self.golden["steps"][6]
        row.update(consumed_tick=46, spike_word=1, potentials_raw=[])
        report = self.compare()
        self.assertEqual(report["status"], "unaligned")
        self.assertEqual((report["step"], report["expected"], report["observed"]), (6, 48, 46))
        self.assertEqual(report["aligned_samples"], 6)
        self.assertIsNone(report["first_divergence"])
        row["consumed_tick"] = None
        report = self.compare()
        self.assertEqual(report["status"], "unobserved")
        self.assertEqual(report["unobserved"], [{"step": 6, "field": "sample"}])
        self.assertEqual(report["aligned_samples"], 15)

    def test_portfolio_alignment_precedes_state(self):
        for profile in ("v7", "v8"):
            with self.subTest(profile=profile):
                trace = traces.reference(profile)
                states = [op["expected"] for op in trace["operations"] if op["op"] == "step"]
                states[6].update(completed_step="5", potential_bits=[], spikes=[-1])
                report = traces.compare(profile, trace)
                self.assertEqual(report["status"], "unaligned")
                self.assertEqual((report["expected"], report["observed"]), (7, 5))
                self.assertEqual(report["aligned_samples"], 6)
                del states[6]["completed_step"]
                report = traces.compare(profile, trace)
                self.assertEqual(report["status"], "unobserved")
                self.assertEqual(report["unobserved"], [{"step": 6, "field": "sample"}])
                self.assertEqual(report["aligned_samples"], 17)

    def test_host_tick_never_substitutes_for_fabric_tick(self):
        row = self.golden["steps"][5]
        row["tick"] = row.pop("consumed_tick")
        row["spike_word"] ^= 1
        report = self.compare()
        self.assertEqual(report["status"], "unobserved")
        self.assertEqual(report["aligned_samples"], 15)
        self.assertIsNone(report["first_divergence"])

    def test_missing_and_quiet_are_distinct(self):
        steps = self.golden["steps"]
        del steps[5]["spike_word"]
        del steps[6]["potentials_raw"]
        del steps[7]
        report = self.compare()
        self.assertEqual(report["status"], "unobserved")
        self.assertEqual(report["unobserved"], [
            {"step": 5, "field": "spike_word"}, {"step": 6, "field": "potentials"},
            {"step": 7, "field": "sample"},
        ])

    def test_invalid_values_and_duplicate_steps(self):
        for key, value in (("step", 0), ("step", True), ("spike_word", 65536),
                           ("potentials_raw", [32768] * 16), ("potentials_raw", [0])):
            with self.subTest(key=key, value=value):
                trace = traces.reference("supervisor")
                trace["steps"][1][key] = value
                with self.assertRaises(ValueError):
                    traces.compare("supervisor", trace)

    def test_incompatible_contract_or_stimulus(self):
        self.golden["steps"][0]["lanes_raw"] = [0] * 16
        self.assertEqual(self.compare()["status"], "unsupported")
        del self.golden["steps"][0]["lanes_raw"]
        self.golden["ticks_per_frame"] = 1
        self.assertEqual(self.compare()["status"], "unsupported")

    def test_late_clock_drift_preserves_earlier_aligned_mismatch(self):
        self.golden["steps"][1]["spike_word"] ^= 1
        self.golden["steps"][6].update(consumed_tick=46, potentials_raw=[])
        report = self.compare()
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["first_divergence"]["tick"], 11)
        self.assertEqual((report["expected"], report["observed"]), (48, 46))
        self.assertEqual(report["aligned_samples"], 6)

    def assert_late_invalid_sample(self, profile, trace, tick, step, reason):
        stream = io.BytesIO(json.dumps(trace).encode())
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(traces.main(["--reference", profile], stream=stream), 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["first_divergence"]["tick"], tick)
        self.assertEqual(report["first_divergence"]["field"], "spike_word")
        self.assertEqual(report["aligned_samples"], step)
        self.assertEqual(report["invalid_sample"], {"step": step, "reason": reason})
        self.assertEqual(report["unobserved"], [])

    def test_malformed_supervisor_sample_preserves_earlier_mismatch(self):
        rows = self.golden["steps"]
        rows[-1]["potentials_raw"] = []
        with self.assertRaisesRegex(ValueError, "expected 16 signed"):
            self.compare()
        rows[0]["spike_word"] ^= 1
        self.assert_late_invalid_sample("supervisor", self.golden, 4, 15,
                                        "expected 16 signed Q8.8 words")
        rows[-1]["lanes_q88"] = []
        self.assertEqual(self.compare()["status"], "unsupported")

    def test_malformed_portfolio_sample_preserves_earlier_mismatch(self):
        for profile, width in (("v7", 48), ("v8", 64)):
            with self.subTest(profile=profile):
                trace = traces.reference(profile)
                operations = trace["operations"]
                final = operations[-1]["expected"]
                final["potential_bits"] = []
                reason = f"expected {width} finite binary32 bit patterns"
                with self.assertRaisesRegex(ValueError, reason):
                    traces.compare(profile, trace)
                operations[1]["expected"]["spikes"].pop()
                self.assert_late_invalid_sample(profile, trace, 1, 17, reason)
                final["last_sequence"] = "wrong"
                self.assertEqual(traces.compare(profile, trace)["status"], "unsupported")
                operations[-1]["expected"] = []
                self.assert_late_invalid_sample(profile, trace, 1, 17,
                                                "expected a portfolio step state")

    def test_v8_high_bit_does_not_get_truncated_to_supervisor_width(self):
        trace = traces.reference("v8")
        trace["operations"][1]["expected"]["spikes"].append(63)
        first = traces.compare("v8", trace)["first_divergence"]
        self.assertEqual(int(first["expected"], 16) ^ int(first["observed"], 16), 1 << 63)
        self.assertEqual(traces.compare("v7", trace)["status"], "unsupported")

    def test_absent_portfolio_state_preserves_step_and_earlier_mismatch(self):
        trace = traces.reference("v7")
        # Omit completed step 2, leaving 16 subsequent samples to align.
        del trace["operations"][3]["expected"]
        partial = traces.compare("v7", trace)
        self.assertEqual(partial["status"], "unobserved")
        self.assertEqual(partial["unobserved"], [{"step": 1, "field": "sample"}])
        self.assertEqual(partial["aligned_samples"], 17)
        later = trace["operations"][5]["expected"]
        later["spikes"].pop()
        self.assertEqual(traces.compare("v7", trace)["first_divergence"]["tick"], 3)
        state = trace["operations"][1]["expected"]
        state["spikes"].pop()
        report = traces.compare("v7", trace)
        self.assertEqual(report["status"], "mismatch")
        self.assertEqual(report["first_divergence"]["tick"], 1)
        state["last_sequence"] = "42"
        self.assertEqual(traces.compare("v7", trace)["status"], "unsupported")

    def test_browser_input_zero_survives_json_round_trip(self):
        for profile in ("v7", "v8"):
            trace = traces.reference(profile)
            samples = trace["operations"][0]["samples"]
            samples[2] = 0
            self.assertEqual(traces.compare(profile, trace)["status"], "match")
            samples[2] = False
            self.assertEqual(traces.compare(profile, trace)["status"], "unsupported")

    def test_cli_preserves_bare_negative_zero_in_pointer_samples(self):
        for profile in ("v7", "v8"):
            packet = traces.reference(profile)
            packet["operations"][0]["samples"][2] = "pressure"
            template = json.dumps(packet).encode()
            for token, code, status in ((b"0", 0, "match"), (b"-0", 2, "unsupported")):
                with self.subTest(profile=profile, token=token):
                    stream = io.BytesIO(template.replace(b'"pressure"', token, 1))
                    output = io.StringIO()
                    with redirect_stdout(output):
                        result = traces.main(["--reference", profile], stream=stream)
                    self.assertEqual(result, code)
                    self.assertEqual(json.loads(output.getvalue())["status"], status)

    def test_cli_distinguishes_integer_and_float_zero_spike_indices(self):
        for profile, step in (("v7", 2), ("v8", 4)):
            trace = traces.reference(profile)
            states = [op["expected"] for op in trace["operations"] if op["op"] == "step"]
            spikes = states[step - 1]["spikes"]
            self.assertEqual(spikes[0], 0)
            spikes[0] = "index"
            template = json.dumps(trace).encode()
            for token in (b"0", b"-0", b"-0.0"):
                with self.subTest(profile=profile, token=token):
                    stream = io.BytesIO(template.replace(b'"index"', token, 1))
                    output, errors = io.StringIO(), io.StringIO()
                    with redirect_stdout(output), redirect_stderr(errors):
                        result = traces.main(["--reference", profile], stream=stream)
                    if token == b"-0.0":
                        self.assertEqual(result, 2)
                        self.assertIn("invalid portfolio spike indices", errors.getvalue())
                    else:
                        self.assertEqual(result, 0, errors.getvalue())
                        self.assertEqual(json.loads(output.getvalue())["status"], "match")

    def test_null_sequence_leaves_final_sample_unobserved(self):
        for profile in ("v7", "v8"):
            for status in ("timeout", "ok"):
                with self.subTest(profile=profile, status=status):
                    trace = traces.reference(profile)
                    final = trace["operations"][-1]["expected"]
                    final.update(status=status, last_sequence=None)
                    self.assertEqual(traces.compare(profile, trace)["status"], "unobserved")
                    trace["operations"][1]["expected"]["spikes"].pop()
                    report = traces.compare(profile, trace)
                    self.assertEqual(report["status"], "mismatch")
                    self.assertEqual(report["first_divergence"]["tick"], 1)
                    self.assertEqual(report["unobserved"], [{"step": 17, "field": "sample"}])
                    final["last_sequence"] = "wrong"
                    self.assertEqual(traces.compare(profile, trace)["status"], "unsupported")

    def test_browser_packet_compares_binary32_words_and_exact_sequence(self):
        for profile in ("v7", "v8"):
            with self.subTest(profile=profile):
                trace = traces.reference(profile)
                packet = trace["operations"][2]
                self.assertEqual(packet["samples"][0], 0.5199999809265137)
                packet["samples"][0] = 0.52  # Also 0x3f051eb8 in Float32Array.
                self.assertEqual(traces.compare(profile, trace)["status"], "match")
                packet["samples"][0] = 0.5200000405311584  # 0x3f051eb9.
                self.assertEqual(traces.compare(profile, trace)["status"], "unsupported")
                packet["samples"][0] = 0.52
                packet["sequence"] = "22"
                self.assertEqual(traces.compare(profile, trace)["status"], "unsupported")

    def test_browser_packet_rejects_invalid_or_different_words(self):
        trace = traces.reference("v7")
        packet = trace["operations"][0]
        for invalid in ([0.5, 0.5], [0.5, 0.5, "0"], [0.5, 0.5, 1e100],
                        [0.5, 0.5, 10**400], [0.5, 0.5, -0.0]):
            with self.subTest(samples=invalid):
                packet["samples"] = invalid
                self.assertEqual(traces.compare("v7", trace)["status"], "unsupported")

    def test_failed_step_keeps_its_slot_and_cannot_hide_an_earlier_difference(self):
        trace = traces.reference("v8")
        final = trace["operations"][-1]
        final["expected"] = {"status": "timeout"}
        report = traces.compare("v8", trace)
        self.assertEqual(report["status"], "unobserved")
        self.assertEqual(report["aligned_samples"], 17)
        trace["operations"][1]["expected"]["spikes"].pop()
        report = traces.compare("v8", trace)
        self.assertEqual(report["first_divergence"]["tick"], 1)
        final["expected"]["last_sequence"] = "wrong"
        self.assertEqual(traces.compare("v8", trace)["status"], "unsupported")

    def test_portfolio_goldens_keep_their_own_width_and_clock(self):
        for name, width in (("v7", 48), ("v8", 64)):
            trace = traces.reference(name)
            self.assertEqual(traces.compare("supervisor", trace)["status"], "unsupported")
            report = traces.compare(name, trace)
            self.assertEqual(report["status"], "match")
            self.assertEqual(report["aligned_samples"], 18)
            state = trace["operations"][1]["expected"]
            self.assertEqual(len(state["potential_bits"]), width)
            bits = int(state["potential_bits"][-1], 16)
            state["potential_bits"][-1] = f"{bits ^ 1:08x}"
            first = traces.compare(name, trace)["first_divergence"]
            self.assertEqual((first["tick"], first["neuron"]), (1, width - 1))
            trace["operations"][0]["samples"][0] = 0.0
            self.assertEqual(traces.compare(name, trace)["status"], "unsupported")

    def test_cli_reports_bitmap_and_refuses_duplicate_json_keys(self):
        self.golden["steps"][1]["spike_word"] ^= 0x8000
        trace = io.BytesIO(json.dumps(self.golden).encode())
        output = io.StringIO()
        with redirect_stdout(output):
            self.assertEqual(traces.main([], stream=trace), 1)
        report = json.loads(output.getvalue())
        self.assertEqual(report["board_observations"], [])
        self.assertEqual(report["first_divergence"], {
            "step": 1, "tick": 11, "field": "spike_word",
            "expected": "0xa", "observed": "0x800a",
        })
        bad = io.BytesIO(b'{"steps": [], "steps": []}')
        with redirect_stderr(io.StringIO()):
            self.assertEqual(traces.main([], stream=bad), 2)

    def test_fixture_digest_rejects_drift(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "expected_trace.json"
            path.write_bytes(b"{}")
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                traces.pinned(path)
            unpinned = Path(temp) / "unknown.json"
            with self.assertRaisesRegex(ValueError, "no digest pin"):
                traces.pinned(unpinned)
