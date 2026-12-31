# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in CPU width replay. Diagnostics only, no actions or device interfaces."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

if __package__:
    from . import width_model as wm, width_study as study
    from .decision_core import DecisionError
    from .model_bank import BankError, load_model_bank
    from .q88_core import ParseError
    from .replay_core import REPO_ROOT, fixture_jsonl, git_revision, shipped_manifest_path, trace_jsonl
    from .replay_inputs import load_replay_inputs, select_entry, sha256_bytes
else:
    import width_model as wm
    import width_study as study
    from decision_core import DecisionError
    from model_bank import BankError, load_model_bank
    from q88_core import ParseError
    from replay_core import REPO_ROOT, fixture_jsonl, git_revision, shipped_manifest_path, trace_jsonl
    from replay_inputs import load_replay_inputs, select_entry, sha256_bytes


def build(width, seed, path):
    """Accept only exact reproductions of a generated v1 research model."""
    if path is not None:
        payload = path.read_bytes()
        doc = json.loads(payload)
        if not isinstance(doc, dict):
            raise ValueError("expected a generated model object")
        width, seed = doc.get("width"), doc.get("seed")
    bank = wm.generate(width, seed)
    train = study.synthetic(range(24))
    model = study.checkpoint(bank, train, list(bank.spikes(train)))
    if path is not None and payload != study.canonical(model):
        raise ValueError("model does not reproduce from its width and seed")
    return bank, model


def replay_files(args):
    _, _, samples, hashes = load_replay_inputs(
        shipped_manifest_path(), "merged_v2", args.jsonl or fixture_jsonl(), "all", None,
    )
    if not samples:
        raise ValueError("no replay observations")
    bank, model = build(args.width, args.seed, args.model)
    rows = []
    for step, (sample, spikes) in enumerate(zip(samples, bank.spikes(samples), strict=True)):
        rows.append({
            "step": step, "session": sample.episode_id, "source_line": sample.source_line,
            "missing": list(sample.missing), "stim": sample.stim,
            "spikes": [i for i, fired in enumerate(spikes) if fired],
            "scores": wm.predict(model["same_tick"], spikes),
            "next_scores": wm.predict(model["next_tick"], spikes),
        })
    trace = trace_jsonl(rows)
    checkpoint = study.canonical(model)
    manifest = {
        "schema": "spikenaut.width.replay.v1", "observation_only": True,
        "source": git_revision(REPO_ROOT),
        "width": bank.width, "seed": bank.seed, "ticks": len(rows),
        "outputs": model["outputs"], "missing_policy": "encode-zero",
        "model_sha256": sha256_bytes(checkpoint), "input_sha256": hashes["jsonl"],
        "trace_sha256": sha256_bytes(trace),
    }
    return {"model.json": checkpoint, "trace.jsonl": trace,
            "manifest.json": study.canonical(manifest)}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--width", type=int, choices=wm.WIDTHS)
    mode.add_argument("--model", type=Path, help="verify and replay a generated model.json")
    mode.add_argument("--sweep", action="store_true", help="fixed synthetic comparison")
    parser.add_argument("--seed", type=int, help="unsigned 32-bit seed for --width (default 11)")
    parser.add_argument("--jsonl", type=Path, help="v3 episode JSONL for replay only")
    parser.add_argument("--out-dir", type=Path, required=True, help="new directory")
    args = parser.parse_args(argv)
    if args.width is None and args.seed is not None:
        parser.error("--seed requires --width")
    if args.sweep and args.jsonl is not None:
        parser.error("the sweep uses only its fixed synthetic split")
    if args.seed is None:
        args.seed = study.SEEDS[0]
    try:
        dataset = shipped_manifest_path().resolve().parents[1]
        if args.out_dir.resolve().is_relative_to(dataset):
            raise ValueError("research outputs must stay outside dataset/")
        if args.sweep:
            entry = select_entry(load_model_bank(shipped_manifest_path()), "merged_v2")
            comparison = study.sweep(entry)
            comparison["source"] = git_revision(REPO_ROOT)
            files = {"comparison.json": study.canonical(comparison)}
        else:
            files = replay_files(args)
        args.out_dir.mkdir(parents=True, exist_ok=False)
        for name, payload in files.items():
            with (args.out_dir / name).open("xb") as output:
                output.write(payload)
    except (ValueError, OSError, RecursionError, ParseError, BankError, DecisionError) as exc:
        print(f"width_replay: {exc}", file=sys.stderr)
        return 2
    print(f"Observation only: wrote {', '.join(files)} to {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
