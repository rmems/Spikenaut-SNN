# SPDX-License-Identifier: MIT OR Apache-2.0
"""Compare software observations with one digest-pinned neural trace."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
import re
import struct
import sys

from .model_bank_errors import BankParseError
from .model_bank_json import _parse_json
from .verify_exp025_provenance import BANK

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "neural_traces"
REFERENCES = {
    "supervisor": "expected_trace.json",
    "v7": "contract7-seed9-trace.json",
    "v8": "contract8-seed9-trace.json",
}
PINS = {
    "expected_trace.json": "88f708bea74c2b0268e9a61f97fec0876e2e5efa5f89b6d9a6d9db36f8886c1c",
    "inputs.mem": "fdee4aa22021ec3b24fa539c7695e142c35ebcb710c770fa762fdf23269283ea",
    "contract7-seed9-trace.json": "f42088cec5a68d5deeab91bd7e48ab797ddfbd20a8fc6aaec5a56e9c35b9e06d",
    "contract8-seed9-trace.json": "b73c7626253b9175d1a4cc9764998bf591c8bdfa801bac9bf2963c7f7b43abf5",
    # supervisor_parity_v1 manifest, bank.content_digests_sha256
    "parameters_weights.mem": "825969873444d215d09920e69592700a2cc8594d92e7b14c4059eef8919fe4f3",
    "parameters.mem": "2aff910820757f7015f7097dae0aa00f631fc49d2a5df912b35ba92e309f7a70",
    "parameters_decay.mem": "bbb575d31ebd5e0386037c3421d17212b3645522f4e64d02272bb5d6abc0610d",
}


def same_json(left, right):
    # Python equality alone would accept JSON true in place of the integer 1.
    return json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def pinned(path):
    if path.name not in PINS:
        raise ValueError(f"no digest pin for {path.name}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != PINS[path.name]:
        raise ValueError(f"SHA-256 mismatch for {path.name}")
    return data.decode("utf-8")


class _NegativeZero(int):
    """JSON -0 indexes neuron zero, but packs as a signed Float32Array sample."""

    def __float__(self):
        return -0.0


def portfolio_integer(literal):
    return _NegativeZero() if literal == "-0" else int(literal)


def decode_trace(text, source, profile):
    parse_int = int if profile == "supervisor" else portfolio_integer
    return _parse_json(text, source=source, parse_int=parse_int)


def reference(profile):
    path = FIXTURES / REFERENCES[profile]
    trace = decode_trace(pinned(path), path, profile)
    if profile == "supervisor":
        for name in ("parameters_weights.mem", "parameters.mem", "parameters_decay.mem"):
            pinned(BANK / name)
        words = pinned(FIXTURES / "inputs.mem").splitlines()
        inputs = [word for word in words if not word.startswith("//")]
        if inputs != [word for row in trace["steps"] for word in row["lanes_q88"]]:
            raise ValueError("stimulus words disagree with the golden trace")
    return trace


def integer(value, low, high):
    return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high


def valid_potentials(values, width, valid_word):
    return isinstance(values, list) and len(values) == width and all(map(valid_word, values))


def binary32(word):
    return (
        isinstance(word, str)
        and re.fullmatch("[0-9a-f]{8}", word)
        and int(word, 16) & 0x7F800000 != 0x7F800000
    )


def same_stimuli(golden, steps):
    # The RTL testbench identifies its inputs by fixture name. The standalone
    # Rust producer additionally echoes all 16 words, including sign and zero.
    for row in steps:
        words = golden["steps"][row["step"]]["lanes_q88"]
        if "lanes_q88" in row and row["lanes_q88"] != words:
            return False
        if "lanes_raw" in row:
            signed = [int.from_bytes(bytes.fromhex(w), "big", signed=True) for w in words]
            if not same_json(signed, row["lanes_raw"]):
                return False
    return True


def optional_integer(row, field, low, high):
    value = row.get(field)
    if value is not None and not integer(value, low, high):
        raise ValueError(f"invalid {field}")
    return value


def supervisor_tick(row):
    return optional_integer(row, "consumed_tick", 1, 2**63 - 1)


def supervisor_state(row):
    spikes = optional_integer(row, "spike_word", 0, 65535)
    if "potentials_raw" in row and "potentials" in row:
        raise ValueError("ambiguous potential arrays")
    potentials = row.get("potentials_raw", row.get("potentials"))
    if potentials is not None and not valid_potentials(
        potentials, 16, lambda v: integer(v, -32768, 32767)
    ):
        raise ValueError("expected 16 signed Q8.8 words")
    return spikes, potentials


def supervisor_rows(trace):
    steps = trace.get("steps")
    if not isinstance(steps, list):
        raise ValueError("expected a steps array")
    previous = -1
    for row in steps:
        if not isinstance(row, dict) or not integer(row.get("step"), previous + 1, 15):
            raise ValueError("expected increasing unique steps in 0..15")
        previous = row["step"]
        yield previous, row


def spike_bitmap(indices, width):
    if indices is None:
        return None
    if not isinstance(indices, list) or not all(integer(i, 0, width - 1) for i in indices):
        raise ValueError("invalid portfolio spike indices")
    if len(set(indices)) != len(indices):
        raise ValueError("duplicate portfolio spike index")
    return sum(1 << i for i in indices)


def completed_step(tick):
    if tick is None:
        return None
    if not isinstance(tick, str) or not re.fullmatch(r"[1-9]\d*", tick, re.ASCII):
        raise ValueError("invalid completed_step")
    return int(tick)


def portfolio_rows(trace):
    steps = (op.get("expected") for op in trace["operations"] if op["op"] == "step")
    return dict(enumerate(steps))


def portfolio_tick(state):
    if state is None:
        return None
    if not isinstance(state, dict):
        raise ValueError("expected a portfolio step state")
    if state.get("status") != "ok" or state.get("last_sequence") is None:
        return None
    return completed_step(state.get("completed_step"))


def portfolio_state(state, width):
    bits = state.get("potential_bits")
    if bits is not None and not valid_potentials(bits, width, binary32):
        raise ValueError(f"expected {width} finite binary32 bit patterns")
    spikes = spike_bitmap(state.get("spikes"), width)
    return spikes, bits


def valid_pointer_samples(samples):
    return (
        isinstance(samples, list)
        and len(samples) == 3
        and all(isinstance(value, (int, float)) and not isinstance(value, bool)
                for value in samples)
    )


def same_pointer_packet(left, right):
    """Match the three Float32Array words consumed by the portfolio adapter."""
    if left.keys() != right.keys() or left["sequence"] != right["sequence"]:
        return False
    samples = right["samples"]
    if not valid_pointer_samples(samples):
        return False
    try:
        return struct.pack(">3f", *left["samples"]) == struct.pack(">3f", *samples)
    except (OverflowError, struct.error):
        return False


def same_operation(left, right):
    if not isinstance(right, dict) or left["op"] != right.get("op"):
        return False
    if left["op"] == "input":
        return same_pointer_packet(left, right)
    state = right.get("expected")
    # Check any reported sequence up front. Decode the response at its own step.
    if not isinstance(state, dict):
        return True
    sequence = state.get("last_sequence")
    return sequence is None or sequence == left["expected"]["last_sequence"]


def same_operations(expected, observed):
    """The input sequence, including steps without new packets, defines the run."""
    if not isinstance(observed, list) or len(expected) != len(observed):
        return False
    return all(same_operation(left, right) for left, right in zip(expected, observed, strict=True))


def first_difference(step, tick, expected, observed):
    word, potentials = expected
    actual_word, values = observed
    if actual_word is not None and word != actual_word:
        return {"step": step, "tick": tick, "field": "spike_word",
                "expected": hex(word), "observed": hex(actual_word)}
    if values is not None:
        for index, (left, right) in enumerate(zip(potentials, values, strict=True)):
            if left != right:
                return {"step": step, "tick": tick, "field": "potentials", "neuron": index,
                        "expected": left, "observed": right}
    return None


def unobserved_fields(step, word, potentials):
    if word is None:
        yield {"step": step, "field": "spike_word"}
    if potentials is None:
        yield {"step": step, "field": "potentials"}


def comparison_report(aligned, first, missing, status="match"):
    if first is not None:
        status = "mismatch"
    elif missing and status == "match":
        status = "unobserved"
    return {
        "status": status,
        "aligned_samples": aligned,
        "first_divergence": first,
        "unobserved": missing,
    }


def compare_rows(expected, observed, read_tick, read_state):
    missing = []
    first = None
    aligned = 0
    for step, row in expected.items():
        tick = read_tick(row)
        sample = observed.get(step, {})
        try:
            actual_tick = read_tick(sample)
            if actual_tick is None:
                missing.append({"step": step, "field": "sample"})
                continue
            if actual_tick != tick:
                report = comparison_report(aligned, first, missing, "unaligned")
                return dict(report, step=step, expected=tick, observed=actual_tick)
            state = read_state(sample)
        except ValueError as exc:
            if first is None:
                raise
            report = comparison_report(aligned, first, missing)
            report["invalid_sample"] = {"step": step, "reason": str(exc)}
            return report
        aligned += 1
        missing.extend(unobserved_fields(step, *state))
        if first is None:
            first = first_difference(step, tick, read_state(row), state)
    return comparison_report(aligned, first, missing)


def compare_supervisor(golden, candidate):
    if candidate.get("fixture") != golden["fixture"] or not same_json(
        candidate.get("ticks_per_frame"), golden["ticks_per_frame"]
    ):
        return {"status": "unsupported", "reason": "different model or sampling profile"}
    observed = dict(supervisor_rows(candidate))
    if not same_stimuli(golden, candidate["steps"]):
        return {"status": "unsupported", "reason": "different stimulus words"}
    return compare_rows(dict(supervisor_rows(golden)), observed, supervisor_tick, supervisor_state)


def compare(profile, candidate):
    golden = reference(profile)
    if not isinstance(candidate, dict):
        raise ValueError("expected a trace object")
    if profile == "supervisor":
        return compare_supervisor(golden, candidate)
    if (
        not same_json(candidate.get("config"), golden["config"])
        or candidate.get("seed") != golden["seed"]
        or not same_operations(golden["operations"], candidate.get("operations"))
    ):
        return {"status": "unsupported", "reason": "different adapter, seed or input sequence"}
    width = 48 if profile == "v7" else 64
    return compare_rows(
        portfolio_rows(golden), portfolio_rows(candidate),
        portfolio_tick, partial(portfolio_state, width=width),
    )


def main(argv=None, *, stream=None):
    parser = argparse.ArgumentParser(description="Read one JSON trace from standard input.")
    parser.add_argument("--reference", choices=REFERENCES, default="supervisor")
    args = parser.parse_args(argv)
    try:
        data = (sys.stdin.buffer if stream is None else stream).read()
        trace = decode_trace(data.decode("utf-8"), Path("<stdin>"), args.reference)
        report = compare(args.reference, trace)
    except (ValueError, OSError, BankParseError) as exc:
        print(f"invalid trace: {exc}", file=sys.stderr)
        return 2
    report.update(
        reference=args.reference,
        reference_sha256=PINS[REFERENCES[args.reference]],
        observed_sha256=hashlib.sha256(data).hexdigest(),
        clock="fabric_consumed_tick" if args.reference == "supervisor" else "adapter_completed_step",
        evidence="offline_fixture_comparison",
        unsupported_fields=["output_class", "aux_word"],
        board_observations=[],
    )
    print(json.dumps(report, sort_keys=True))
    return {"match": 0, "mismatch": 1}.get(report["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
