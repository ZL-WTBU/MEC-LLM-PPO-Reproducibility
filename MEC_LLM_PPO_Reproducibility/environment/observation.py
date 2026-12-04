"""Deterministic 7N+2 bounded MEC observation, compatible with old 72D layout."""
import numpy as np


def to_observation(state, cfg):
    n = int(cfg.NUM_USERS)
    positions = np.asarray(state['positions'], float).reshape(n, 2)
    pos = np.concatenate([
        np.clip(positions[:, 0] / cfg.AREA_WIDTH, 0, 1),
        np.clip(positions[:, 1] / cfg.AREA_HEIGHT, 0, 1),
    ])

    def relative(x):
        x = np.maximum(np.asarray(x, float), 0.)
        # A scale-relative descriptor; no arbitrary raw physical-unit floor.
        mean_x = float(np.mean(x))
        ratio = x / mean_x if mean_x > 0 else np.zeros_like(x)
        return np.clip(ratio / (1. + ratio), 0., 1.)

    def queue_transform(x, scale):
        val = np.log1p(np.maximum(np.asarray(x, float), 0.) / scale)
        return val / (1. + val)

    gain = relative(state['channel_gain'])
    rate = relative(state['rate'])
    local = queue_transform(state['local_queue'], 1e8)
    tx = queue_transform(state['transmission_queue'], 1e6) # BYTES, not cycles
    edge = queue_transform(state['edge_compute_queue'], 1e8)
    max_arrival = max(cfg.ARRIVAL_LOW, cfg.ARRIVAL_NORMAL, cfg.ARRIVAL_HIGH, 1e-12)
    extra = np.array([
        np.clip(float(state['arrival_rate']) / max_arrival, 0., 1.),
        np.clip(float(state['time']) / cfg.NUM_STEPS, 0., 1.),
    ])
    result = np.concatenate([pos, gain, rate, local, tx, edge, extra]).astype(np.float32)
    if result.shape != (7*n+2,) or not np.isfinite(result).all():
        raise RuntimeError('observation is invalid')
    return result
