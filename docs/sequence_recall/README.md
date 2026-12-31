# Sequence order and delayed recall · experiment 08

Observation only, synthetic CPU simulation for [#114](https://github.com/rmems/Spikenaut-SNN/issues/114).
Does one tick of spike feedback preserve order after the passive trace decays?
The diagnostic requires better clean delayed accuracy than feed-forward LIF
and chance performance after history removal. An explicit history readout
checks whether recurrence offers anything beyond access to earlier inputs.

From the repository root with CPython 3.15.0 and the standard library, run

```sh
python -m tools.sequence_recall --fixture
python -m tools.sequence_recall
python -m unittest tests.test_sequence_recall
```

The first two commands print [episodes](fixture.csv) and [held-out scores](results.csv).
The tests replay both CLI forms against these files. No checkpoint or download is needed.

## Paired task

Each row starts from zero. Read one symbol per tick. Encode A then B (target 0)
or B then A (target 1), with a silent gap between cues. Present zero or one
distractor (x or y), wait 0, 2 or 8 silent ticks (dots), then score only at the
common query Q. The seed, gap, delay and distractor count identify a pair.
Members have equal event counts and identical suffixes. Seeds 11 and 29
choose one distractor per gap, reused across delays. Clean rows repeat across
seeds. Each seed has 24 training episodes (gap 0 or 2) and 48 test episodes
(gap 1, 3, 5 or 7). Only events enter the encoders.

All arms fit four linear weights once per seed by subtracting negative from
positive training feature sums. Predict 1 for a strictly positive dot product.
The balanced chance reference uses zero features (always predicts 0).
Last-input sees Q alone. History uses two positional A/B one-hot vectors.
The LIF arms expose four query spike bits and differ only in feedback.

- Each cell retains half its voltage, adds input and feedback, floors at zero,
  fires at or above 1 and resets to zero. The first two cells get +1 for their
  own cue and −1 for the opposite cue. x inhibits A by 1 and y inhibits B by 1.
  Only the recurrent arm adds each such cell's own previous spike with weight 1.
- Two fading cells each receive 0.75 for their own cue and 0.75 for Q.
  They can signal the most recent cue at an immediate query.
- Freeze weights for controls. Shuffle enumerates both cue permutations per
  original target (16 scores per condition, including identity). Reset clears
  history, voltage and prior spikes immediately before Q (8 scores, as intact).
  Activity counts all spikes divided by four times total episode ticks,
  including pre-reset ticks. Nonspiking entries are blank.

## Held-out accuracy

| Arm | Clean delay 0 | Clean delay 2 or 8 | One distractor, each delay |
| --- | ---: | ---: | ---: |
| Chance and last-input | 50% | 50% | 50% |
| History linear | 100% | 100% | 100% |
| Feed-forward LIF | 100% | 50% | 50% |
| Recurrent LIF | 100% | 100% | 75% (11), 87.5% (29) |

Every shuffled and reset condition scored 50%. At eight clean ticks the
recurrent arm fired 0.25 spikes per cell per tick versus 0.033333 feed-forward.
Interference can silence the active latch. Ties then favor AB, causing two
false negatives for seed 11 and one for seed 29 per delay. See the CSV for
TN, FP, FN and TP with BA positive.

This two-order task can be solved by retaining just the second cue.
The hand-built latch sustains firing and never beats explicit history.
These few paired examples establish neither general sequence learning nor
telemetry prediction. The feedback is software-only. No changes to exp-026,
the shipped bank or RTL. Integration with #113 and RTL/board checks remain
pending. No physical parity claim.
