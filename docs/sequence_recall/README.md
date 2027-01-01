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
CI runs both commands in fresh processes and compares their output byte for
byte with the CSVs. Unit tests also exercise the argument parser in process.
No checkpoint or download is needed.

## Paired task

Each row starts from zero. Read one symbol per tick. Encode A then B (target 0)
or B then A (target 1), with a silent gap between them. Append one shared
marker. Pair members have identical event counts, timing and suffixes.
Only events enter the encoders. Score at the common query Q.

- **Overwrite** is the primary task. Cross both final cues with both orders.
  ABA and BAA share A, while ABB and BAB share B. The final cue drives the
  same cells as the earlier cues.
- **Neutral** is a retention control. ABN and BAN share a zero-drive tick N.
  This removes the overwrite but leaves the last driven A/B cue informative.
  Retaining that cue alone suffices, so success here cannot establish order
  learning.

| Condition | Example at delay 0 | Timing after marker |
| --- | --- | --- |
| Immediate | ABAQ / BAAQ | Query on next tick |
| Silent | ABA.Q / BAA.Q | One silent slot, then delay and query |
| x | ABAxQ / BAAxQ | Inhibit A instead of the silent slot |
| y | ABAyQ / BAAyQ | Inhibit B instead of the silent slot |

Compare silent, x and y at equal additional silent delays of 0, 2 or 8 ticks.
Immediate has no slot. Cross all three slots with every gap, marker and order
in both splits. The frozen draws for seeds 11 and 29 select which distractor
appears first at each gap. Each also gets its complement. Seeds therefore
repeat the same factorial grid in different orders and are not independent
replicates. Each seed has 120 training episodes (gap 0 or 2) and 240 test
episodes (gap 1, 3, 5 or 7).

All arms fit four linear weights per seed and marker regime by subtracting negative from
positive training feature sums. Predict 1 for a strictly positive dot product.
The balanced chance reference uses zero features (always predicts 0).
Last-input sees Q alone. Last-cue retains only the final A/B identity,
ignoring N, silence, distractors and Q. History encodes the first two cues
as positional A/B one-hot vectors.
The LIF arms expose four query spike bits and differ only in feedback.

- Each cell retains half its voltage, adds input and feedback, floors at zero,
  fires at or above 1 and resets to zero. The first two cells get +1 for their
  own cue and −1 for the opposite cue. x inhibits A by 1 and y inhibits B by 1.
  Only the recurrent arm adds each such cell's own previous spike with weight 1.
- Two fading cells each receive 0.75 for their own cue and 0.75 for Q.
  They can signal the most recent cue at an immediate query.
- Freeze weights for controls. Shuffle enumerates both orders of the
  first two cues for each original target, including identity. Keeping labels fixed breaks the order association. Relabeling
  the swap would reproduce intact pairs. Reset clears
  history, voltage and prior spikes immediately before Q. Each intact or reset
  row scores 16 overwrite or 8 neutral examples. Shuffle doubles those counts.
  Activity counts all spikes divided by four times total episode ticks,
  including pre-reset ticks. Nonspiking entries are blank.

## Held-out accuracy

| Marker | Arm | Immediate | Silent | x | y |
| --- | --- | ---: | ---: | ---: | ---: |
| Overwrite | Last A/B cue | 50% | 50% | 50% | 50% |
| Overwrite | Both LIF arms | 75% | 50% | 50% | 50% |
| Neutral | Last A/B cue | 100% | 100% | 100% | 100% |
| Neutral | Feed-forward LIF | 50% | 50% | 50% | 50% |
| Neutral | Recurrent LIF | 100% | 100% | 50% | 100% |

Each slot column holds at all three delays and both seeds. History scored
100% throughout intact trials. Chance, last-input and every shuffled or reset
condition scored 50%. The CSV gives TN, FP, FN and TP with BA positive.

**Where the signal disappears.** At the second cue, the recurrent latch bits
are 01 for AB and 10 for BA. A shared A drives both to 10 and a shared B
drives both to 01 before the delay begins. The fading cells still distinguish
some immediate queries. After one silent or inhibitory slot they cannot
fire at Q, so all four query bits match within each pair. The failure on
this task cannot be attributed to decay during the delay.

With N, the latch bits remain distinct through the silent slot and eight
additional ticks. Removing feedback or resetting before Q eliminates that
advantage. Inhibition x erases the BA latch and y erases the AB latch.
Both erased states score zero and the tie rule predicts AB, so only x costs
accuracy. The 100% under y includes four correct ties per held-out row.
At eight additional silent ticks the neutral recurrent arm fired 0.25 spikes
per cell per tick with a silent slot and 0.176471 with either distractor.

These synthetic observations establish neither general sequence learning nor
telemetry prediction. Feedback is software-only. The shipped bank, exp-026
and hardware are unchanged. Integration with #113, TINIP compatibility,
RTL verification and physical FPGA parity remain pending.
