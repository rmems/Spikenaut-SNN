"""Offline paired order recall. Run python -m tools.sequence_recall [--fixture]."""

import argparse
import csv
import random
import sys
from dataclasses import dataclass
from itertools import product

SEEDS = (11, 29)
SPLITS = {"train": (0, 2), "test": (1, 3, 5, 7)}
DELAYS = (0, 2, 8)
ARMS = ("chance", "last_input", "history_linear", "feedforward_lif", "recurrent_lif")


@dataclass(frozen=True)
class Episode:
    gap: int
    delay: int
    distractors: int
    events: str
    target: int


def episodes(seed, gaps):
    """Each spacing family stays in one split. Pair members share all nuisance events."""
    rng = random.Random(seed)
    noise = {gap: rng.choice("xy") for gap in sorted(set().union(*SPLITS.values()))}
    for gap, delay, count in product(gaps, DELAYS, (0, 1)):
        interference = noise[gap] * count
        suffix = interference + "." * delay + "Q"
        for target, (first, second) in enumerate(("AB", "BA")):
            yield Episode(
                gap, delay, count, first + "." * gap + second + suffix, target
            )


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


def observe(arm, events, reset=False):
    """Only the event stream crosses the feature boundary."""
    if arm.endswith("_lif"):
        return lif(events, arm == "recurrent_lif", reset)
    if arm == "history_linear":
        cues = "" if reset else "".join(e for e in events if e in "AB")
        features = [
            int(cues[position : position + 1] == c) for position in (0, 1) for c in "AB"
        ]
    elif arm == "last_input":
        features = [int(events[-1] == c) for c in "AB.Q"]
    elif arm == "chance":
        features = [0] * 4
    else:
        raise ValueError(arm)
    return features, 0, 0


def fit(arm, train):
    # Balanced class-sum difference. Positive scale is irrelevant at threshold zero.
    weights = [0] * 4
    for episode in train:
        features, _, _ = observe(arm, episode.events)
        for i, value in enumerate(features):
            weights[i] += (2 * episode.target - 1) * value
    return weights


def score(arm, weights, test, control):
    confusion = [0] * 4
    spikes = opportunities = 0
    for episode in test:
        events = episode.events
        # Enumerate both permutations per original target, including identity.
        variants = [events]
        if control == "shuffle":
            variants.append(events.translate(str.maketrans("AB", "BA")))
        for stream in variants:
            features, fired, slots = observe(arm, stream, control == "reset")
            prediction = int(
                sum(w * x for w, x in zip(weights, features, strict=True)) > 0
            )
            confusion[2 * episode.target + prediction] += 1
            spikes += fired
            opportunities += slots
    accuracy = (confusion[0] + confusion[3]) / sum(confusion)
    return (
        accuracy,
        *confusion,
        round(spikes / opportunities, 6) if opportunities else "",
    )


def report(writer):
    writer.writerow(
        (
            "seed",
            "delay",
            "distractors",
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
    for seed in SEEDS:
        train = list(episodes(seed, SPLITS["train"]))
        test = list(episodes(seed, SPLITS["test"]))
        for arm in ARMS:
            weights = fit(arm, train)
            for delay, count in product(DELAYS, (0, 1)):
                group = [e for e in test if (e.delay, e.distractors) == (delay, count)]
                for control in ("intact", "shuffle", "reset"):
                    writer.writerow(
                        (
                            seed,
                            delay,
                            count,
                            arm,
                            control,
                            *score(arm, weights, group, control),
                        )
                    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fixture", action="store_true", help="print episodes instead of scores"
    )
    args = parser.parse_args()
    writer = csv.writer(sys.stdout, lineterminator="\n")
    if args.fixture:
        writer.writerow(
            ("seed", "split", "gap", "delay", "distractors", "events", "target")
        )
        for seed in SEEDS:
            for split, gaps in SPLITS.items():
                for e in episodes(seed, gaps):
                    writer.writerow(
                        (seed, split, e.gap, e.delay, e.distractors, e.events, e.target)
                    )
    else:
        report(writer)


if __name__ == "__main__":
    main()
