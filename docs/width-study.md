# Hidden width on CPU (RM-2950)

## Protocol fixed before scoring

Observation only. The [#115](https://github.com/rmems/Spikenaut-SNN/issues/115)
question here is whether more hidden units predict the **next** logical tick
of the normalized comfort, temperature and power triplet. Lower mean absolute
error (MAE) is better. Weight all three outputs and all sessions equally.
Report every width and seed with mean and sample SD across seeds. No tuning,
validation search, winner selection, website profiles or hardware estimates.

- Generate 16 ticks per synthetic session with independent deterministic streams
  seeded by 115000 + episode number. Use episodes 0–23 for fitting and 170–177
  for held-out scoring. Use a bounded changing load, lagged thermal response
  and sensor jitter. Convert five sensors back through the frozen raw ranges
  and use the repository's v3 encoder and target. No external recordings.
  Every arm sees exactly the same five values on the 16-lane interface.
- Generate 16, 32, 48 and 64 keep-LIF units with seeds 11, 23, 37, 53, 71.
  Each active input fans out to every unit. Independent signed uniform
  weights in [-0.6, 0.8), nested by population within a seed. Binary32
  accumulation, keep 0.85, threshold 1, last quarter gets bias 0.05.
  Mixed K-WTA quota K = width/4 with at most K/2 from the biased population.
  Reset winners to zero and reset all membranes at each session boundary.
  No lateral edges or plasticity. Width changes total parameters and spike
  budget together. Count 5H hidden weights, H states, and 3(H+1) coefficients
  per linear head. No board resource, timing or power inference.
- Use the same unconstrained ridge fit (binary64, penalty 0.01 times fit
  rows, unpenalized intercept, no clipping) on emitted spike indicators
  for each generated width. Fit the next-tick probe only on within-session
  transitions. The separate same-tick head preserves replay target semantics.
- Compare fit mean, persistence, linear current inputs, full causal linear
  history (newest first, zero-filled before session start), the actual
  frozen exp-025 output carried forward and its spikes with a matched fitted
  probe. Score without feedback of held-out targets. Report unique emitted
  masks, active unit count and fraction of silent neuron-ticks including the
  final tick. Keep simulation results distinct from physical evidence.

## Reproduce the experiment

Use CPython 3.15 and the standard library from the repository root.
The research readouts sum products with `math.fsum` and add the intercept
last. This avoids the change to floating-point `sum` in CPython 3.12.
The width tests pin the original seed-11 model and trace bytes and the
complete sweep after excluding checkout-specific Git provenance.
The existing replay command requires the explicit `research` subcommand
for this path. Use new output directories outside `dataset/`.
Replay and sweep stage complete bundles beside their destination. Publication
requires Windows rename, Linux `renameat2(RENAME_NOREPLACE)` or macOS
`renamex_np(RENAME_EXCL)`. On Unix the Python standard library's `ctypes`
module and native filesystem support are required. If exclusive rename is
unavailable or a competing writer claims the name, the command fails and
cleans up its staging area. It never retries with ordinary POSIX rename.
Under WSL, use a Linux filesystem for output (for example, a new directory
under `$HOME`) if a mounted Windows drive rejects the exclusive operation.

```bash
python -m tools.replay_frozen research --width 64 --seed 11 --out-dir replay_out/width64
python tools/replay_frozen.py research --model replay_out/width64/model.json --out-dir replay_out/repeat64
python -m tools.replay_frozen research --sweep --out-dir replay_out/width-study
python -m unittest tests.test_width_replay tests.test_replay_frozen -v
```

The first two commands use the committed ten-tick synthetic replay fixture
by default. Add `--jsonl PATH` to either to replay grouped v3 telemetry in file
order. The same frozen minmax map, missing-value markers and zero encoding
apply as in the 16-unit replay. The replay input never fits parameters.
The sweep refuses external input. It regenerates the synthetic streams
specified above. Every four ticks the load changes, power tracks load with
jitter, and temperature retains 80% of its previous value plus 20% current
power. Clocks are linear proxies. A tick is a sample index without a
physical duration. Synthetic IDs use the v3 naming convention only.

### What is executable

- Each unit has its own five generated weights. The remaining eleven inputs
  must be zero. With a fixed seed, both subpopulations grow by appending new
  rows from independent streams. No shipped weight is reused. The membrane
  update is `v = keep * v + W @ input + bias`, with the bias included in
  current before adding the retained voltage. Threshold comparison is
  inclusive. The shared mixed K-WTA rule ranks by voltage, then index.
  Losing units retain voltage, including above-threshold charge. This is
  temporal state without recurrent edges. The two populations set bias
  and competition quotas only. There is no outgoing Dale constraint.
- `model.json` records the generated hidden matrix and two fitted affine
  heads on the spike mask. Each row starts with its intercept. The
  `--model` check regenerates from width and seed and requires byte identity
  before replay. It deliberately rejects edited or differently formatted
  checkpoints. This research format has no FPGA or Rust loader.
- `trace.jsonl` records actual firing IDs, stimulus, missing channels,
  session, source line and both three-component outputs. `scores` estimates
  current comfort, temperature and power. `next_scores` forecasts those
  values one tick ahead. Comfort is 1 minus half the sum of normalized
  temperature and power. Raw estimates may leave the unit interval.
  No decision or action is emitted. `manifest.json` identifies input,
  model, trace and source revision.
- `comparison.json` records session scores, activity and checkpoint hashes
  for all 20 models. The same-tick fit uses 384 rows. The next-tick fit uses
  360 transitions with 120 held out, excluding each final tick as a source.
  The history baseline sees the same causal prefix as the LIF network.
  The sweep shares the observations across all seeds. Seed SD describes
  initialization variation only.

## Synthetic CPU results

Protocol commit `e45253b`. CPython 3.15.0 on Windows. Each row averages five
initializations. Activity statistics use 128 held-out ticks.

| Hidden units | MAE ± sample SD | Active units | Distinct masks | Silent neuron-ticks | Weights + coefficients for both heads |
|---:|---:|---:|---:|---:|---:|
| 16 | 0.13309 ± 0.00620 | 9.6 | 55.2 | 80.37% | 80 + 102 |
| 32 | 0.12134 ± 0.00530 | 19.8 | 112.8 | 79.58% | 160 + 198 |
| 48 | 0.11745 ± 0.00584 | 30.2 | 122.2 | 79.57% | 240 + 294 |
| 64 | 0.11614 ± 0.00356 | 39.8 | 124.8 | 79.54% | 320 + 390 |

Persistence scored **0.06292**, the full-history linear model 0.06397,
current-input linear 0.06932 and the fit mean 0.16759. The frozen
`merged_v2` bank scored 0.34038 when its existing same-tick estimates
were carried forward and 0.15501 with the separately fitted next-tick
probe. Its precision, head and training history differ. The generated
16-unit arm is the matched capacity control.

The generated 64-unit arm reduced mean error relative to generated 16
on this fixture, but it lost to generated 48 on two seeds and persistence
beat every width. Four-tick load plateaus favor persistence. More units
also increase fan-out, winner count and fitted coefficients. These results
do not isolate width as the cause or establish real-session accuracy.

Seed 11 at width 64 produced model SHA-256
`2cf313391082b53972599c3fd70b21f86ff4f4e5375d882ba9ddd5be551a0680`.
Each comparison row carries its own model digest. Synthesis utilization,
timing, measured board behavior and hardware cost remain unavailable
(`hardware: null`). Future [trace work](https://github.com/rmems/Spikenaut-SNN/issues/113)
and [hardware integration](https://github.com/rmems/silicon-hdl/issues/122)
must identify the exact matching artifact before joining measurements.
The shipped 16-neuron bank, its hashes and the device interface are unchanged.
