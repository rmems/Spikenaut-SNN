# SPDX-License-Identifier: MIT OR Apache-2.0
"""Fixed CPU width experiment for #115. The replay inputs never enter the fit."""

from __future__ import annotations

import json
import random
import statistics

if __package__:
    from . import width_model as wm
    from .decision_core import SHIPPED_VOCABULARY
    from .hamming_const import FROZEN_MINMAX, LIVE_COLUMNS
    from .hamming_encode import select_samples
    from .recurrence_core import readout_target, session_spans
    from .replay_core import ReplayConfig, replay
    from .replay_inputs import sha256_bytes
else:
    import width_model as wm
    from decision_core import SHIPPED_VOCABULARY
    from hamming_const import FROZEN_MINMAX, LIVE_COLUMNS
    from hamming_encode import select_samples
    from recurrence_core import readout_target, session_spans
    from replay_core import ReplayConfig, replay
    from replay_inputs import sha256_bytes

SEEDS = (11, 23, 37, 53, 71)
TICKS = 16


def canonical(obj):
    return (json.dumps(obj, sort_keys=True, allow_nan=False, indent=2) + "\n").encode()


def synthetic(episodes):
    """Hand-specified changing loads. No clock, device access or measured data."""
    records = []
    for episode in episodes:
        # Fixed simulation stream for paired comparisons. No secrets involved.
        rng = random.Random(115000 + episode)  # nosec B311
        heat = rng.uniform(0.2, 0.8)
        for tick in range(TICKS):
            if tick % 4 == 0:
                load = rng.uniform(0.1, 0.9)
            power = load + rng.uniform(-0.08, 0.08)
            heat = 0.8 * heat + 0.2 * power
            levels = (load, power, heat, 0.2 + 0.7 * power, 0.3 + 0.5 * load)
            row = {"episode_id": f"gpu-{episode:06d}"}
            for name, level in zip(LIVE_COLUMNS, levels, strict=True):
                lo, hi = FROZEN_MINMAX[name]
                row[name] = lo + level * (hi - lo)
            records.append(row)
    return select_samples(records, "all")


def pairs(samples):
    """Index the current features and the next target without crossing a reset."""
    return [i for s in session_spans(samples) for i in range(s.start, s.stop - 1)]


def fit_next(samples, features):
    indices = pairs(samples)
    return wm.fit_head([features[i] for i in indices],
                       [readout_target(samples[i+1].stim) for i in indices])


def checkpoint(bank, train, features):
    """Both heads are synthetic fits. No shipped parameters are copied."""
    return {
        "schema": "spikenaut.width.cpu.v1", "width": bank.width, "seed": bank.seed,
        "columns": LIVE_COLUMNS, "outputs": SHIPPED_VOCABULARY,
        "weights": bank.weights, "keep": wm.KEEP, "threshold": wm.THRESHOLD,
        "bias_last_quarter": wm.BIAS, "k": bank.width // 4,
        "fit": "synthetic-v1 ridge, intercept first", "ridge_relative": wm.RIDGE,
        "train_sha256": stream_digest(train),
        "same_tick": wm.fit_head(features, [readout_target(s.stim) for s in train]),
        "next_tick": fit_next(train, features),
    }


def stream_digest(samples):
    return sha256_bytes(canonical([(s.episode_id, s.stim) for s in samples]))


def activity(masks):
    if not masks or not masks[0]:
        raise ValueError("activity requires nonempty spike masks")
    return {
        "active_units": sum(map(any, zip(*masks, strict=True))),
        "distinct_masks": len(set(map(tuple, masks))),
        "silent_fraction": 1 - sum(map(sum, masks)) / (len(masks) * len(masks[0])),
    }


def score(test, outputs):
    """Equal weight per episode, mean absolute error over all three heads."""
    if not test:
        raise ValueError("score requires at least one session")
    if len(test) != len(outputs):
        raise ValueError("prediction count mismatch")
    sessions = {}
    for s in session_spans(test):
        if s.stop - s.start < 2:
            raise ValueError(f"session {s.session} requires at least two ticks to score")
        errors = []
        for i in range(s.start, s.stop - 1):
            target = readout_target(test[i+1].stim)
            errors.extend(abs(x-y) for x, y in zip(outputs[i], target, strict=True))
        sessions[s.session] = statistics.mean(errors)
    return {"mae": statistics.mean(sessions.values()), "sessions": sessions}


def history(samples):
    """Zero-padded newest-first history through the current observation."""
    for s in session_spans(samples):
        past = [0.0] * (TICKS * wm.N_LIVE)
        for row in samples[s.start:s.stop]:
            past = row.stim[:wm.N_LIVE] + past[:-wm.N_LIVE]
            yield past


def frozen(entry, samples):
    result = replay(entry, samples, ReplayConfig("all", 4, 0.05, "encode-zero"))
    masks = [[i in row["spikes"] for i in range(16)] for row in result.trace_rows]
    return masks, [row["scores"] for row in result.trace_rows]


def controls(entry, train, test):
    def probe(x, z):
        head = fit_next(train, x)
        return score(test, [wm.predict(head, row) for row in z])

    frozen_train, _ = frozen(entry, train)
    frozen_test, scores = frozen(entry, test)
    return {
        "constant": probe([[] for _ in train], [[] for _ in test]),
        "persistence": score(test, [readout_target(s.stim) for s in test]),
        "linear": probe([s.stim[:wm.N_LIVE] for s in train],
                        [s.stim[:wm.N_LIVE] for s in test]),
        "history": probe(list(history(train)), list(history(test))),
        "shipped16": {**score(test, scores), **activity(frozen_test),
                      "checkpoint_sha256": entry.checkpoint_digest},
        "shipped16_probe": probe(frozen_train, frozen_test),
    }


def width_results(width, train, test):
    runs = []
    for seed in SEEDS:
        bank = wm.generate(width, seed)
        model = checkpoint(bank, train, list(bank.spikes(train)))
        masks = list(bank.spikes(test))
        predictions = [wm.predict(model["next_tick"], row) for row in masks]
        runs.append({"seed": seed, "checkpoint_sha256": sha256_bytes(canonical(model)),
                     **activity(masks), **score(test, predictions)})
    errors = [r["mae"] for r in runs]
    return {
        "mean_mae": statistics.mean(errors), "sample_sd": statistics.stdev(errors),
        "hidden_weights": wm.N_LIVE * width, "state_scalars": width,
        "coefficients_per_head": 3 * (width + 1), "hardware": None, "runs": runs,
    }


def sweep(entry):
    train = synthetic(range(24))
    test = synthetic(range(170, 178))
    if {s.episode_id for s in train} & {s.episode_id for s in test}:
        raise ValueError("fit and held-out sessions overlap")
    results = {str(w): width_results(w, train, test) for w in wm.WIDTHS}
    return {
        "schema": "spikenaut.width.study.v1", "evidence": "synthetic CPU only",
        "train_sessions": [s.session for s in session_spans(train)],
        "test_sessions": [s.session for s in session_spans(test)],
        "train_sha256": stream_digest(train), "test_sha256": stream_digest(test),
        "controls": controls(entry, train, test), "widths": results,
    }
