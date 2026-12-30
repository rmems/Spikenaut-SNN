# Comparing neural state at a shared sampling boundary

[Experiment 03 · #113](https://github.com/rmems/Spikenaut-SNN/issues/113) asks
whether two implementations with identical discrete dynamics give the same
spike bitmap and membrane words at every **sampled response**. A one-bit or
one-LSB difference falsifies agreement. A different clock or model makes the
comparison inapplicable. This offline experiment observes state only.

## Reproduce from the repository root

Use the pinned Rust toolchain and Python 3.11+ with the standard library.
The standalone Rust program embeds the input and bank images at compile time.
Recompile after changing either. These commands use a POSIX shell.

```sh
mkdir -p target
rustc --edition 2024 -D warnings --test tools/supervisor_trace.rs -o target/trace_tests
target/trace_tests
rustc --edition 2024 -D warnings tools/supervisor_trace.rs -o target/supervisor_trace
target/supervisor_trace > target/observed.json
python3 -m tools.compare_traces < target/observed.json
python3 -m unittest tests.test_compare_traces -v
```

The positive control compares the independent Rust replay against 16
supervisor snapshots. Expect `match`, 16 aligned samples, 256 exact membrane
words and 16 exact spike words. A test flips bit 15 of the second spike word
at tick 11. Another changes neuron 6 from −256 to −255 at tick 4 before a later
bitmap error. The report selects the earlier difference. The boundary test
also checks both saturation limits, leak through zero, threshold equality and
a discarded refractory input.

## Common discrete case

The vendored [supervisor_parity_v1 inputs and expected trace](https://github.com/rmems/silicon-hdl/tree/030935a1639fef470ea90580804f43303edbd0df/testdata/supervisor_parity)
come from the [pinned supervisor contract](https://github.com/rmems/silicon-hdl/blob/030935a1639fef470ea90580804f43303edbd0df/docs/supervisor-parity.md)
under the [HDL repository's MIT license](../../tools/fixtures/neural_traces/LICENSE-MIT-silicon-hdl).
[The comparator](../../tools/compare_traces.py) checks SHA-256 over the
original bytes of each selected fixture, plus the three exp-025 LIF images
in `dataset/merged_v2` against the upstream bank pins. The readout sits
outside the comparison. The Rust implementation uses no RNG.

- Each frame has 16 big-endian signed Q8.8 lanes in ascending order.
  `inputs.mem` is step-major. The words are already quantized, so the
  comparator performs no float conversion or rounding. The upstream fixture
  codec clamps binary32 values to ±127.99 and truncates toward zero at ×256.
- After reset, all membranes and spikes are zero. Every nonzero word selects
  one event through identity AER, lowest index first. Sign and magnitude of
  the stimulus disappear. Signed weight `16 * neuron + lane` supplies
  excitation or inhibition. There is no extra routing delay, recurrent or
  lateral inhibition, K-WTA, adaptation or STDP.
- On each 1 kHz tick, move each membrane toward zero by its leak word
  (`00DA`, 218 raw), stopping at zero. This is a subtractive leak. Add the
  selected weight with a guard bit, saturate to [−32768, 32767], then fire
  at or above the per-neuron threshold (`019A`, `0199` or `0073`). Bit n
  represents neuron n. Sample the crossing potential before reset. On the
  next tick, clear the membrane and spike and drop that neuron's input.
- Consume the first lane at fabric tick 4. A frame with K active lanes
  occupies K consecutive ticks. A quiet frame consumes one leak-only tick.
  The next first lane is seven ticks after the preceding final lane, with
  six intervening leak-only updates. Step 6 drains lanes 0, 2, 4 on ticks
  46–48. Only tick 48 is returned. Step 12 drains two lanes through tick 91.
  The final response is at tick 112. Quiet steps 5 and 13, single-lane
  steps and the `7FFF`/`FF00` pair exercise the input boundaries.

## Capabilities and evidence

| Source | Clock and observable state | Qualification |
| --- | --- | --- |
| Standalone Rust CPU replay | Signed discrete LIF with 16 final-tick bitmaps and 16×16 membrane words | Executable matched case. The shipped analog keep-LIF replay uses different dynamics and inputs. |
| HDL repository expected trace | Generated software expectation at the same final ticks | Independent fixture for the Rust run. |
| RTL simulation | Pinned `tb_SocParity` emits signed raw `potentials`, `spike_word` and `consumed_tick` per step | The CLI accepts that JSON shape. A new simulator run is pending. |
| Portfolio Rust/WASM V7 | 18 completed steps, 48 binary32 potentials and a 48-bit bitmap per step | Seed-9 golden with 288 synapses. Independent comparison within V7 only. |
| Portfolio Rust/WASM V8 | 18 completed steps, 64 binary32 potentials and a 64-bit bitmap per step | Seed-9 golden with 512 synapses. Independent comparison within V8 only. |
| Physical board / [bridge #166](https://github.com/rmems/silicon-bridge/pull/166) | Host `tick` is exchange cadence. Full replies contain only the final consumed fabric state. Class is LED-only. | `board_observations: []`. Physical capture, reset anchor and verified consumption times remain pending under [silicon-hdl #76](https://github.com/rmems/silicon-hdl/issues/76). |

The [portfolio goldens](https://github.com/rmems/raulcardenasmontoya.me/tree/df6de4155722b833ee779b3d32a799e0e7238e22/crates/neuromorphic-adapter/tests/fixtures)
are separate, unmodified upstream fixtures under the
[included MIT license](../../tools/fixtures/neural_traces/LICENSE-MIT).
The [adapter](https://github.com/rmems/raulcardenasmontoya.me/blob/df6de4155722b833ee779b3d32a799e0e7238e22/crates/neuromorphic-adapter/README.md)
turns pointer x, y and pressure into 16 kinetic feature channels. Channel c
feeds each mesh source n where n modulo 16 equals c. V7 has 6 outgoing
synapses per source and V8 has 8. Both have delays of 1–4 steps, one quarter
inhibitory sources, per-neuron thresholds, global lateral inhibition and two
refractory steps. Tonic drive, evoked gain and dither are (2.1, 0.04, 0.6)
for V7 and (1.8, 0.03, 0.6) for V8. Truncating these traces to 16 neurons
would discard both input fan-out and shaping effects. The tests exercise
fixture decoding and comparisons. Fresh browser and WASM execution remain
unobserved.

## Reading a candidate

Supply one JSON object on standard input. For the default profile use
`fixture="supervisor_parity_v1"`, `ticks_per_frame=7` and ordered `steps`.
Each step has a zero-based `step`, a final `consumed_tick`, unsigned
`spike_word` and 16 signed integers in `potentials` (or `potentials_raw`).
The Rust producer also echoes `lanes_raw`. The testbench omits the stimulus
echo, so its fixture identity and setup are caller declarations. A bridge
JSONL log alone cannot establish fabric alignment.

Use `--reference v7` or `--reference v8` for adapter JSON in the upstream
operation format. Preserve config, seed, input operations and last sequence.
Compare each x, y and pressure sample by its binary32 bits at the
[Float32Array boundary](https://github.com/rmems/raulcardenasmontoya.me/blob/df6de4155722b833ee779b3d32a799e0e7238e22/scripts/replay-trace-fixture.mjs).
For example, `0.52` and `0.5199999809265137` both produce `3f051eb8`.
The adjacent word `3f051eb9` changes the input and makes the run incompatible.
In pointer samples, JSON `-0` and `-0.0` both encode as `80000000`, distinct
from `00000000`. In spike lists, integer `-0` selects neuron zero. Floating
point indices such as `-0.0` are invalid.
Place observed per-step state in the fixture's `expected` slot. Keep a step
operation even on timeout. A step is unobserved if its response is missing,
its status differs from `ok`, or its sequence is absent or null. A conflicting
sequence makes the input history incompatible. The adapter
clock is the decimal `completed_step`, beginning at 1. Each zero-based spike
index sets its bitmap bit. Compare finite binary32 `potential_bits` as eight
lowercase hex digits, preserving signed zero. The scoring scope covers
spikes and potentials only. Cross-profile comparisons return `unsupported`.

Exit 0 requires complete exact agreement. Exit 1 reports an aligned state
mismatch, with the first differing sample, field and values. Bitmap comparison
precedes potential comparison, which uses ascending neuron order. Exit 2
covers incompatible profiles and invalid input. Missing observations leave
their original slots empty and scoring continues. An incomplete trace returns
2 only when all observed states agree. The comparator checks the input
schedule and profile before scoring, then reads each sample's clock before
its state. A missing tick leaves the sample unobserved. A wrong tick stops
scoring and reports both ticks. Only aligned samples undergo spike and
potential validation. Clock drift and malformed responses return 2 unless
an earlier aligned difference already established exit 1. In that case the
report keeps `first_divergence` alongside the clock diagnosis or the malformed
response's zero-based step and reason in `invalid_sample`.
The two SHA-256 values identify the reference and supplied bytes.
A file compared with itself exercises the parser only.
