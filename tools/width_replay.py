# SPDX-License-Identifier: MIT OR Apache-2.0
"""Opt-in CPU width replay. Diagnostics only, no actions or device interfaces."""

from __future__ import annotations

import argparse
import errno
import json
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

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
        if not path.is_file():
            raise ValueError("--model must be a regular file")
        payload = path.read_bytes()
        doc = json.loads(payload)
        if not isinstance(doc, dict):
            raise ValueError("expected a generated model object")
        if "width" not in doc or "seed" not in doc:
            raise ValueError("--model requires both width and seed")
        width, seed = doc["width"], doc["seed"]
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


def output_directory(path):
    """Use the checked destination for every filesystem mutation."""
    if path.is_symlink():
        raise ValueError("expected a new output directory, not a symbolic link")
    out = path.resolve()
    if out.is_relative_to(shipped_manifest_path().resolve().parents[1]):
        raise ValueError("research outputs must stay outside dataset/")
    if out.exists():
        raise FileExistsError(f"output already exists: {out}")
    return out


def _exclusive_rename_call(source, target):
    """Bind the platform ABI. Never fall back to ordinary POSIX rename."""
    try:
        import ctypes
        libc = ctypes.CDLL(None, use_errno=True)
        path = ctypes.c_char_p
        if sys.platform == "linux":
            rename = libc.renameat2
            rename.argtypes = [ctypes.c_int, path, ctypes.c_int, path, ctypes.c_uint]
            # Linux fcntl.h: AT_FDCWD = -100, RENAME_NOREPLACE = 1.
            args = (-100, source, -100, target, 1)
        elif sys.platform == "darwin":
            rename = libc.renamex_np
            rename.argtypes = [path, path, ctypes.c_uint]
            # Darwin stdio.h: RENAME_EXCL = 0x4.
            args = (source, target, 0x4)
        else:
            return errno.ENOTSUP
    except (ImportError, AttributeError):
        return errno.ENOTSUP

    rename.restype = ctypes.c_int
    if rename(*args) != 0:
        return ctypes.get_errno() or errno.EIO
    return 0


def _rename_new(bundle, out):
    """Atomically publish a directory without replacing even an empty directory."""
    if sys.platform == "win32":
        # Windows rename (unlike replace) already rejects an existing target.
        bundle.rename(out)
        return

    # A separate existence check cannot close the POSIX rename race.
    source, target = os.fsencode(bundle), os.fsencode(out)
    if b"\0" in source or b"\0" in target:
        raise ValueError("embedded null byte in rename path")
    error = _exclusive_rename_call(source, target)
    if error in (errno.EINVAL, errno.ENOSYS, errno.ENOTSUP):
        raise OSError(error, "exclusive directory rename unavailable here", out)
    if error:
        raise OSError(error, os.strerror(error), out)


def publish(out, files):
    """Stage on the same filesystem so only a complete bundle becomes visible."""
    out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out.parent, prefix=".width-") as temp:
        bundle = Path(temp) / "bundle"
        bundle.mkdir()
        for name, payload in files.items():
            with (bundle / name).open("xb") as output:
                if output.write(payload) != len(payload):
                    raise OSError(f"incomplete write: {name}")
        _rename_new(bundle, out)


def parse_args(argv):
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
    return args


def main(argv=None):
    args = parse_args(argv)
    try:
        out = output_directory(args.out_dir)
        if args.sweep:
            entry = select_entry(load_model_bank(shipped_manifest_path()), "merged_v2")
            comparison = study.sweep(entry)
            comparison["source"] = git_revision(REPO_ROOT)
            files = {"comparison.json": study.canonical(comparison)}
        else:
            files = replay_files(args)
        publish(out, files)
    except (ValueError, OSError, RecursionError, ParseError, BankError, DecisionError) as exc:
        print(f"width_replay: {exc}", file=sys.stderr)
        return 2
    print(f"Observation only: wrote {', '.join(files)} to {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
