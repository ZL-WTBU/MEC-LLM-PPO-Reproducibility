"""Shared, causal numeric input for offline teacher distillation and online PPO.

Same 99-dimensional input at both phases: 72 bounded observation features;
7 physical summaries; and five *past* state summaries (4 values each).
The encoder has NO access to future arrivals, actions or hidden outcomes.
"""
from collections import deque
import math
import numpy as np

FEATURE_VERSION = 'mec-semantic-features-v2.2-1'
HISTORY_LEN = 5
BASE_DIMS = 72
SUMMARY_DIMS = 7
HISTORY_DIMS = HISTORY_LEN * 4
FEATURE_DIMS = BASE_DIMS + SUMMARY_DIMS + HISTORY_DIMS


def bounded_ratio(x, scale):
    x = float(x)
    if not math.isfinite(x) or x < 0 or scale <= 0:
        raise ValueError('invalid physical value or scale')
    y = x / float(scale)
    return y / (1 + y)


def physical_summary_features(row):
    queue = row['raw_queue_means']
    values = [
        np.clip(float(row['arrival_probability']) / 0.5, 0, 1),
        bounded_ratio(queue['local_cycles'], 1e9),
        bounded_ratio(queue['uplink_bytes'], 1e7),
        bounded_ratio(queue['uplink_workload_cycles'], 1e9),
        bounded_ratio(queue['edge_cycles'], 1e9),
        bounded_ratio(row['mean_channel_gain'], 1e-7),
        bounded_ratio(row['mean_rate_bytes_per_s'], 1e6),
    ]
    return np.asarray(values, dtype=np.float32)


def history_features(history):
    h = list(history)[-HISTORY_LEN:]
    result = []
    for item in [None] * (HISTORY_LEN-len(h)) + h:
        if item is None:
            result.extend([0., 0., 0., 0.])
        else:
            result.extend([
                float(np.clip(float(item['arrival_probability'])/0.5, 0, 1)),
                bounded_ratio(item['mean_pending_cycles'], 1e9),
                bounded_ratio(item['mean_rate_bytes_per_s'], 1e6),
                1.,
            ])
    return np.asarray(result, dtype=np.float32)


def model_input(row):
    observation = np.asarray(row['observation_72d'], dtype=np.float32)
    if observation.shape != (BASE_DIMS,):
        raise ValueError('expected 72D observation')
    output = np.concatenate((observation,
                              physical_summary_features(row),
                              history_features(row.get('recent_state_history', []))))
    if output.shape != (FEATURE_DIMS,) or not np.isfinite(output).all():
        raise ValueError('model input must be finite, exactly 99D')
    if np.any(output < 0) or np.any(output > 1):
        raise ValueError('model input out of [0,1] range')
    return output


def sample_from_raw(raw, cfg, history=None):
    """Construct exactly the same student input using the *current observable* MEC state."""
    from environment.observation import to_observation
    return {
        'observation_72d': to_observation(raw, cfg).astype(float).tolist(),
        'arrival_probability': float(raw['arrival_rate']),
        'raw_queue_means': {
            'local_cycles':float(np.mean(raw['local_queue'])),
            'uplink_bytes':float(np.mean(raw['transmission_queue'])),
            'uplink_workload_cycles':float(np.mean(raw['transmission_queue_cycles'])),
            'edge_cycles':float(np.mean(raw['edge_compute_queue'])),
        },
        'mean_channel_gain':float(np.mean(raw['channel_gain'])),
        'mean_rate_bytes_per_s':float(np.mean(raw['rate'])),
        'recent_state_history': list(history or []),
    }


def history_entry(raw):
    return {
        'step':int(raw['time']),
        'arrival_probability':float(raw['arrival_rate']),
        'mean_pending_cycles':float(np.mean(raw['total_queue'])),
        'mean_rate_bytes_per_s':float(np.mean(raw['rate'])),
    }
