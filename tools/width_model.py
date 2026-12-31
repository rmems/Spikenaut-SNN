# SPDX-License-Identifier: MIT OR Apache-2.0
"""Generated, CPU-only Spikenaut hidden populations and diagnostic heads."""

from __future__ import annotations

import math
import random
from dataclasses import dataclass

if __package__:
    from .hamming_const import LIVE_COLUMNS, N_INPUTS, f32
    from .hamming_lif import apply_kwta
    from .recurrence_linalg import solve_dense
else:
    from hamming_const import LIVE_COLUMNS, N_INPUTS, f32
    from hamming_lif import apply_kwta
    from recurrence_linalg import solve_dense

WIDTHS = (16, 32, 48, 64)
KEEP = f32(0.85)
BIAS = f32(0.05)
THRESHOLD = 1.0
RIDGE = 0.01
N_LIVE = len(LIVE_COLUMNS)


@dataclass(frozen=True)
class Population:
    seed: int
    weights: tuple[tuple[float, ...], ...]

    def __post_init__(self):
        if self.width not in WIDTHS or any(
            len(row) != N_LIVE or not all(map(math.isfinite, row))
            for row in self.weights
        ):
            raise ValueError("invalid width or hidden weights")

    @property
    def width(self):
        return len(self.weights)

    def _validate_inputs(self, voltage, stim):
        if len(voltage) != self.width or not all(map(math.isfinite, voltage)):
            raise ValueError("invalid membrane vector")
        if (len(stim) != N_INPUTS or any(stim[N_LIVE:])
                or not all(0 <= x <= 1 for x in stim[:N_LIVE])):
            raise ValueError("expected five normalized sensors and eleven zeros")

    def step(self, voltage, stim):
        """Advance caller-owned state. Unused axons cannot become extra inputs."""
        self._validate_inputs(voltage, stim)
        k = self.width // 4
        n_exc = self.width - k
        for i, row in enumerate(self.weights):
            current = 0.0
            for j, weight in enumerate(row):
                current = f32(current + f32(weight * stim[j]))
            if i >= n_exc:
                current = f32(current + BIAS)
            voltage[i] = f32(f32(KEEP * voltage[i]) + current)
        fired = apply_kwta(
            [v >= THRESHOLD for v in voltage], voltage, k,
            n_exc=n_exc, i_wta_max=k // 2, e_wta_min=k // 2,
        )
        for i, spike in enumerate(fired):
            if spike:
                voltage[i] = 0.0
        return fired

    def spikes(self, samples):
        voltage = [0.0] * self.width
        previous = None
        for sample in samples:
            if previous != sample.episode_id:
                voltage = [0.0] * self.width
                previous = sample.episode_id
            yield self.step(voltage, sample.stim)


def _integer(value):
    # JSON booleans are not valid integer parameters even though bool subclasses int.
    return isinstance(value, int) and not isinstance(value, bool)


def generate(width, seed):
    """Independent streams so increasing either subpopulation preserves its prefix."""
    if not _integer(width) or width not in WIDTHS:
        raise ValueError(f"width must be one of {WIDTHS}")
    if not _integer(seed) or not 0 <= seed < 2**32:
        raise ValueError("expected unsigned 32-bit seed")
    weights = []
    for stream, count in enumerate((3 * width // 4, width // 4)):
        # Seeded for reproducible simulation only.
        rng = random.Random(2 * seed + stream)  # nosec B311
        for _ in range(count):
            weights.append(tuple(f32(1.4 * rng.random() - 0.6) for _ in range(N_LIVE)))
    return Population(seed, tuple(weights))


def _zeros(rows, columns):
    return [[0.0] * columns for _ in range(rows)]


def _active_features(x, y, size):
    if len(x) + 1 != size or len(y) != 3 or not all(map(math.isfinite, (*x, *y))):
        raise ValueError("invalid fit row")
    return [(0, 1.0)] + [(j, v) for j, v in enumerate(x, 1) if v]


def _accumulate(gram, rhs, active, y):
    for i, a in active:
        for j, b in active:
            gram[i][j] += a * b
        for c, t in enumerate(y):
            rhs[c][i] += a * t


def fit_head(features, targets):
    """Fit three affine ridge outputs, bias first. Reuse the exp-026 dense solver."""
    if not features or len(features) != len(targets):
        raise ValueError("expected aligned nonempty fit inputs")
    size = len(features[0]) + 1
    gram = _zeros(size, size)
    rhs = _zeros(3, size)
    for x, y in zip(features, targets, strict=True):
        _accumulate(gram, rhs, _active_features(x, y, size), y)
    for i in range(1, size):
        gram[i][i] += RIDGE * len(features)
    return [solve_dense(gram, column) for column in rhs]


def predict(head, x):
    # Float sum changed in CPython 3.12. Keep the intercept outside the dot
    # product to preserve the original v1 trace and held-out scores.
    return [row[0] + math.fsum(a*b for a, b in zip(row[1:], x, strict=True)) for row in head]
