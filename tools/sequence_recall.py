"""Offline paired order recall. Run python -m tools.sequence_recall [--fixture]."""

import argparse
import csv
import sys
from dataclasses import dataclass
from itertools import product

# The frozen draw sets presentation order only. Always include its complement.
FIRST_DISTRACTOR = {
    11: {0: "y", 1: "y", 2: "y", 3: "x", 5: "x", 7: "y"},
    29: {0: "x", 1: "y", 2: "y", 3: "x", 5: "y", 7: "y"},
}
SPLITS = {"train": (0, 2), "test": (1, 3, 5, 7)}
DELAYS = (0, 2, 8)
ARMS = (
    "chance",
    "last_input",
    "last_cue",
    "history_linear",
    "feedforward_lif",
    "recurrent_lif",
)


# Immediate queries are a separate reference, outside the interference comparison.
MARKERS = {"overwrite": "AB", "neutral": "N"}
CONDITIONS = (("immediate", 0), *product(("silent", "x", "y"), DELAYS))


@dataclass(frozen=True)
class Episode:
    gap: int
    delay: int
    condition: str
    events: str
    target: int


def episodes(seed, gaps, marker):
    """Cross both distractors with every pair, retaining the split by spacing."""
    for gap, final in product(gaps, MARKERS[marker]):
        first = FIRST_DISTRACTOR[seed][gap]
        other = "y" if first == "x" else "x"
        slots = (("immediate", 0), *product(("silent", first, other), DELAYS))
        for condition, delay in slots:
            slot = {"immediate": "", "silent": "."}.get(condition, condition)
            suffix = final + slot + "." * delay + "Q"
            for target, (a, b) in enumerate(("AB", "BA")):
                yield Episode(gap, delay, condition, a + "." * gap + b + suffix, target)


def lif(events, recurrent, reset):
    # Two suprathreshold latch cells and two subthreshold fading traces.
    voltage = [0.0] * 4
    spikes = [0] * 4
    total = 0
    for event in events:
        if reset and event == "Q":
            voltage = [0.0] * 4
            spikes = [0] * 4
        drive = [
            int(event == "A") - int(event in "Bx"),
            int(event == "B") - int(event in "Ay"),
            0.75 * (event == "A") + 0.75 * (event == "Q"),
            0.75 * (event == "B") + 0.75 * (event == "Q"),
        ]
        for i, current in enumerate(drive):
            feedback = spikes[i] if recurrent and i < 2 else 0
            v = max(0.0, 0.5 * voltage[i] + current + feedback)
            spikes[i] = int(v >= 1.0)
            voltage[i] = 0.0 if spikes[i] else v
        total += sum(spikes)
    return spikes, total, 4 * len(events)


def cue_features(arm, events):
    cues = "".join(e for e in events if e in "AB")
    if arm == "last_cue":
        return [int(cues[-1:] == c) for c in "AB"] + [0, 0]
    return [int(cues[i : i + 1] == c) for i in (0, 1) for c in "AB"]


def observe(arm, events, reset=False):
    """Only the event stream crosses the feature boundary."""
    if not events.endswith("Q"):
        raise ValueError("expected a terminal query")
    if arm in ("feedforward_lif", "recurrent_lif"):
        return lif(events, arm == "recurrent_lif", reset)
    if arm in ("history_linear", "last_cue"):
        return cue_features(arm, "" if reset else events), 0, 0
    if arm == "last_input":
        return [int(events[-1] == c) for c in "AB.Q"], 0, 0
    if arm == "chance":
        return [0] * 4, 0, 0
    raise ValueError(arm)


def fit(arm, train):
    # Balanced class-sum difference. Positive scale is irrelevant at threshold zero.
    weights = [0] * 4
    for episode in train:
        features, _, _ = observe(arm, episode.events)
        for i, value in enumerate(features):
            weights[i] += (2 * episode.target - 1) * value
    return weights


def variants(episode, control):
    """Break order/target association, keeping the original label and final cue."""
    yield episode.events
    if control == "shuffle":
        end = episode.gap + 2
        yield episode.events[:end][::-1] + episode.events[end:]


def score(arm, weights, test, control):
    confusion = [0] * 4
    spikes = opportunities = 0
    for episode in test:
        for stream in variants(episode, control):
            features, fired, slots = observe(arm, stream, control == "reset")
            prediction = int(
                sum(w * x for w, x in zip(weights, features, strict=True)) > 0
            )
            confusion[2 * episode.target + prediction] += 1
            spikes += fired
            opportunities += slots
    total = sum(confusion)
    if not total:
        raise ValueError("no episodes scored")
    accuracy = (confusion[0] + confusion[3]) / total
    return (
        accuracy,
        *confusion,
        round(spikes / opportunities, 6) if opportunities else "",
    )


def report(writer):
    writer.writerow(
        (
            "seed",
            "marker",
            "delay",
            "condition",
            "arm",
            "control",
            "accuracy",
            "tn",
            "fp",
            "fn",
            "tp",
            "spikes_per_cell_tick",
        )
    )
    for seed, marker in product(FIRST_DISTRACTOR, MARKERS):
        train = list(episodes(seed, SPLITS["train"], marker))
        test = list(episodes(seed, SPLITS["test"], marker))
        for arm in ARMS:
            weights = fit(arm, train)
            for condition, delay in CONDITIONS:
                group = [
                    e for e in test if (e.delay, e.condition) == (delay, condition)
                ]
                for control in ("intact", "shuffle", "reset"):
                    writer.writerow(
                        (
                            seed,
                            marker,
                            delay,
                            condition,
                            arm,
                            control,
                            *score(arm, weights, group, control),
                        )
                    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", action="store_true", help="print episodes instead of scores"
    )
    args = parser.parse_args(argv)
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.fixture:
        writer.writerow(
            ("seed", "marker", "split", "gap", "delay", "condition", "events", "target")
        )
        for seed, marker in product(FIRST_DISTRACTOR, MARKERS):
            for split, gaps in SPLITS.items():
                for e in episodes(seed, gaps, marker):
                    writer.writerow(
                        (
                            seed,
                            marker,
                            split,
                            e.gap,
                            e.delay,
                            e.condition,
                            e.events,
                            e.target,
                        )
                    )
    else:
        report(writer)


if __name__ == "__main__":
    main()
