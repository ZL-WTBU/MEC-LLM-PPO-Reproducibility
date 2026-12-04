"""Local V2 MEC state sampling for later real LLM annotation. No LLM service calls.

Group splitting by full independent trajectory prevents adjacent-step train/test leakage.
"""
import argparse
import json
from pathlib import Path
from collections import deque
import numpy as np
import config
from environment.mec_env import MECEnvironment
from environment.observation import to_observation
from semantic.prompting import make_teacher_query


def sample_states(seeds, stride=10, steps=500):
    if stride < 1 or steps < 1:
        raise ValueError('stride and steps must be positive')
    results = []
    for ix, seed in enumerate(seeds):
        env = MECEnvironment(config)
        env.reset(seed=int(seed))
        rng = np.random.default_rng(int(seed) + 700001)
        steps_i = min(steps, env.max_steps)
        history = deque(maxlen=5)
        for t in range(steps_i):
            raw = env._get_state(env.get_arrival_rate())
            if t % stride == 0:
                obs = to_observation(raw, config)
                if not np.isfinite(obs).all():
                    raise RuntimeError('invalid normalized sample')
                results.append({
                    'sample_id':f'run{seed}_step{t:04d}',
                    'trajectory_seed':int(seed),
                    'dataset_split':'train' if ix % 5 < 3 else ('validation' if ix % 5 == 3 else 'test'),
                    'time_slot':t,
                    'time_slot_duration_s':config.TIME_SLOT,
                    'arrival_probability':raw['arrival_rate'],
                    'observation_72d':obs.astype(float).tolist(),
                    'raw_queue_means':{
                        'local_cycles':float(np.mean(raw['local_queue'])),
                        'uplink_bytes':float(np.mean(raw['transmission_queue'])),
                        'uplink_workload_cycles':float(np.mean(raw['transmission_queue_cycles'])),
                        'edge_cycles':float(np.mean(raw['edge_compute_queue'])),
                    },
                    'mean_channel_gain':float(np.mean(raw['channel_gain'])),
                    'mean_rate_bytes_per_s':float(np.mean(raw['rate'])),
                    'recent_state_history':list(history),
                })
            history.append({
                "step":t, "arrival_probability":float(raw["arrival_rate"]),
                "mean_pending_cycles":float(np.mean(raw["total_queue"])),
                "mean_rate_bytes_per_s":float(np.mean(raw["rate"])),
            })
            action = np.r_[rng.uniform(0, 1, config.NUM_USERS), rng.uniform(.2, 1, 2)]
            env.step(action)
    return results


def write_jsonl(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8') as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + '\n')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--seeds', nargs='+', type=int, default=[42,43,44,45,46])
    p.add_argument('--stride', type=int, default=10)
    p.add_argument('--steps', type=int, default=500)
    p.add_argument('--out', type=str, default='datasets/semantic_states.jsonl')
    args = p.parse_args()
    if len(set(args.seeds)) != len(args.seeds):
        p.error('seeds must be unique')
    states = sample_states(args.seeds, args.stride, args.steps)
    write_jsonl(args.out, states)
    prompts = [make_teacher_query(x) for x in states]
    teacher_output = str(Path(args.out).with_name(Path(args.out).stem+'_teacher_prompts.jsonl'))
    write_jsonl(teacher_output, prompts)
    from collections import Counter
    print(f'Created {len(states)} state samples and {len(prompts)} UNLABELED teacher prompts')
    print('Dataset split:',dict(Counter(x['dataset_split'] for x in states)))
    print('Raw states:', args.out)
    print('Teacher prompts (no API calls):', teacher_output)

if __name__=='__main__':
    main()
