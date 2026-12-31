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
The tests replay both argument sets against these files. No checkpoint or download is needed.

## Paired task

Each row starts from zero. Read one symbol per tick. Encode A then B (target 0)
or B then A (target 1), with a silent gap between them. Append a shared final
cue, crossing both A and B with both orders. For example, ABA and BAA share A,
while ABB and BAB share B. The final cue drives the same cells as the earlier
cues. Pair members have identical event counts, timing and suffixes. Only
events enter the encoders. Score at the common query Q.

| Condition | Example pair at delay 0 | Timing after final cue |
| --- | --- | --- |
| Immediate | ABAQ / BAAQ | Query on next tick |
| Silent | ABA.Q / BAA.Q | One silent slot, then delay and query |
| Distractor | ABAxQ / BAAxQ | x or y replaces that slot, then delay and query |

Compare interference only within the last two rows at equal additional
silent delays of 0, 2 or 8 ticks. The immediate reference has no slot.
Seed, gap, shared final cue, condition and delay identify a pair.
The original distractor draws for seeds 11 and 29 are frozen by gap in
`NOISE` and reused across delays and final cues. Clean rows repeat across
seeds. Each seed has 56 training episodes (gap 0 or 2) and 112 test episodes
(gap 1, 3, 5 or 7).

All arms fit four linear weights once per seed by subtracting negative from
positive training feature sums. Predict 1 for a strictly positive dot product.
The balanced chance reference uses zero features (always predicts 0).
Last-input sees Q alone. Last-cue retains only the final A/B identity,
ignoring silence, distractors and Q. History encodes the first two cues
as positional A/B one-hot vectors.
The LIF arms expose four query spike bits and differ only in feedback.

- Each cell retains half its voltage, adds input and feedback, floors at zero,
  fires at or above 1 and resets to zero. The first two cells get +1 for their
  own cue and −1 for the opposite cue. x inhibits A by 1 and y inhibits B by 1.
  Only the recurrent arm adds each such cell's own previous spike with weight 1.
- Two fading cells each receive 0.75 for their own cue and 0.75 for Q.
  They can signal the most recent cue at an immediate query.
- Freeze weights for controls. Shuffle enumerates both orders of the
  first two cues for each original target (32 scores per condition, including
  identity). Keeping labels fixed breaks the order association. Relabeling
  the swap would reproduce intact pairs. Reset clears
  history, voltage and prior spikes immediately before Q (16 scores, as intact).
  Activity counts all spikes divided by four times total episode ticks,
  including pre-reset ticks. Nonspiking entries are blank.

## Held-out accuracy

| Arm | Immediate | Silent slot, each delay | Distractor slot, each delay |
| --- | ---: | ---: | ---: |
| Chance, last-input and last-cue | 50% | 50% | 50% |
| History linear | 100% | 100% | 100% |
| Feed-forward LIF | 75% | 50% | 50% |
| Recurrent LIF | 75% | 50% | 50% |

Both seeds gave these accuracies. Every shuffled and reset condition scored
50%. The recurrence diagnostic failed. The shared final cue overwrites the
latch. Both LIF arms missed four of eight BA cases on immediate queries and
all eight after either slot, with no false positives. At eight additional
silent ticks, recurrent activity was 0.257353 spikes per cell per tick in
the silent condition versus 0.051471 feed-forward. A distractor reduced
recurrent activity to 0.183824 without changing accuracy. See the CSV for
TN, FP, FN and TP with BA positive.

This supersedes the original AB/BA result, where the last cue revealed
the target and distraction added an extra tick. Explicit history can still
solve this small task by retaining the first cue alone. These results
establish neither general sequence learning nor telemetry prediction.
Feedback is software-only. No changes to exp-026, the shipped bank or RTL.
Integration with #113 and RTL/board checks remain pending. No physical
parity claim.
