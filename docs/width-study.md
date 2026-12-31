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
