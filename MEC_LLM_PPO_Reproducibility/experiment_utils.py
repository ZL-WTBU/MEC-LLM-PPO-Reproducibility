"""Independent evaluation helpers for V2.1.

All time quantities use seconds. Completion-conditioned latency is NOT
interpreted alone as a policy ranking, because unfinished jobs are censored.
"""
from __future__ import annotations
import csv
import json
from pathlib import Path
import numpy as np


def finite_float(value, name):
    result = float(value)
    if not np.isfinite(result):
        raise ValueError(f"non-finite {name}: {value!r}")
    return result


def write_json(path, data):
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', encoding='utf-8') as f:
        json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
        f.write('\n')


def write_rows_csv(path, records):
    if not records:
        raise ValueError('no rows to write')
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    columns = list(records[0])
    with target.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=columns)
        writer.writeheader()
        writer.writerows(records)


def summarize_episode(step_infos, step_rewards, horizon_steps):
    """Aggregate one episode without confusing zero-completion slots with zero latency."""
    if len(step_infos) != horizon_steps or len(step_rewards) != horizon_steps:
        raise ValueError('expected one info and reward per slot')
    completed = sum(int(x['completed_task_count']) for x in step_infos)
    generated = sum(int(np.sum(x['task_arrival'])) for x in step_infos)
    unfinished = int(step_infos[-1]['unfinished_task_count'])
    if generated != completed + unfinished:
        raise AssertionError(f'job accounting mismatch: {generated}!={completed}+{unfinished}')
    delays = np.concatenate([np.asarray(x['completed_task_delays_s'], dtype=float)
                             for x in step_infos])
    if len(delays) != completed:
        raise AssertionError('completion delay list does not match completion count')
    if any(not np.isfinite(float(v)) for v in step_rewards):
        raise AssertionError('non-finite reward')
    n_users = len(step_infos[0]['offload_ratio'])
    result = {
        'steps': horizon_steps,
        'generated_tasks': generated,
        'completed_tasks': completed,
        'unfinished_tasks': unfinished,
        'completion_fraction': completed / generated if generated else None,
        'mean_completed_delay_s': finite_float(np.mean(delays), 'delay') if completed else None,
        'p95_completed_delay_s': finite_float(np.percentile(delays, 95), 'p95 delay') if completed else None,
        'mean_energy_J_per_user_slot': finite_float(
            np.mean([x['average_energy'] for x in step_infos]), 'energy'),
        'mean_pending_queue_Gcycles_per_user': finite_float(
            np.mean([x['queue_length'] for x in step_infos]) / 1e9, 'queue'),
        'mean_edge_cpu_busy_fraction': finite_float(
            np.mean([x['edge_cpu_busy_fraction'] for x in step_infos]), 'cpu busy'),
        'mean_edge_cpu_reserved_fraction': finite_float(
            np.mean([x['edge_cpu_reserved_fraction'] for x in step_infos]), 'cpu reserved'),
        'mean_bandwidth_busy_fraction': finite_float(
            np.mean([x['bandwidth_busy_fraction'] for x in step_infos]), 'bandwidth busy'),
        'mean_bandwidth_reserved_fraction': finite_float(
            np.mean([x['bandwidth_reserved_fraction'] for x in step_infos]), 'bandwidth reserved'),
        'mean_offload_ratio': finite_float(np.mean([np.mean(x['offload_ratio']) for x in step_infos]),
                                            'offload'),
        'total_reward': finite_float(np.sum(step_rewards), 'reward'),
        'reward_terms_mean': {name: finite_float(np.mean([x['reward_terms'][name]
                                                         for x in step_infos]), name)
                              for name in step_infos[0]['reward_terms']},
        'users': n_users,
        'metric_note': ('Conditional completed-task delays exclude unfinished jobs; '
                        'report jointly with completion fraction and queue backlog.'),
    }
    return result


def confidence_summary(records, metric):
    """Mean and sample SD across independent episodes, NOT a significance test."""
    values = [r[metric] for r in records if r[metric] is not None]
    if not values:
        return {'n': 0, 'mean': None, 'sd': None}
    a = np.asarray(values, float)
    return {'n': len(a), 'mean': float(a.mean()),
            'sd': float(a.std(ddof=1)) if len(a) > 1 else None}
