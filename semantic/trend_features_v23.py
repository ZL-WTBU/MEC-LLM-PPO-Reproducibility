"""Causal short-window workload trend features from the unchanged 99D input.

Only x[73], x[75], x[76] (bounded current queue CPU workloads),
and x[79:99] (five past summaries) are consumed. The recent *past* windows
are supplied before action selection; future observations/rewards are never used.
Reference mirrors physics_qc_v22 and is NOT a measured oracle.
"""
import numpy as np
from semantic.prompting import VALID_TRENDS

REFERENCE_MIN_CYCLES = 1e7
RELATIVE_THRESHOLD = .10


def _unbound(z):
    z = float(z)
    if not 0 <= z < 1:
        if 1 <= z <= 1 + 1e-7:
            z = 1 - 1e-7
        else:
            raise ValueError('bounded workload feature out of domain')
    return z / (1 - z)  # value in 1e9 cycles


def physical_trend_from_99(x):
    x = np.asarray(x, dtype=np.float64)
    if x.shape != (99,) or not np.isfinite(x).all():
        raise ValueError('expected finite 99D student input')
    total = sum(_unbound(x[j]) for j in (73, 75, 76))
    history = x[79:].reshape(5, 4)
    available = history[history[:, 3] > .5]
    if len(available) < 3:
        return 'unknown', None
    oldest = _unbound(available[0, 1])
    if oldest < REFERENCE_MIN_CYCLES / 1e9:
        return 'unknown', None
    delta = (total - oldest) / oldest
    if delta >= RELATIVE_THRESHOLD:
        return 'increasing', delta
    if delta <= -RELATIVE_THRESHOLD:
        return 'decreasing', delta
    return 'stable', delta


def trend_aux_99(x):
    """Fixed six-element evidence, internally joined to trend-head only."""
    ref, delta = physical_trend_from_99(x)
    onehot = np.zeros(len(VALID_TRENDS), dtype=np.float32)
    onehot[VALID_TRENDS.index(ref)] = 1.
    return np.concatenate([
        np.array([np.clip(delta, -2, 2) / 2 if delta is not None else 0.,
                  float(delta is not None)], dtype=np.float32),
        onehot,
    ])


def trend_aux_batch(x):
    return np.stack([trend_aux_99(row) for row in np.asarray(x)], axis=0)
