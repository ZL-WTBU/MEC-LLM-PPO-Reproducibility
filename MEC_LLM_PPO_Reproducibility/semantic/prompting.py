"""Prepare exact, structured, auditable teacher queries without making API calls.

Teacher outputs are hypothetical until populated by a real LLM. Do NOT use
these prompts, rule-generated examples, or empty labels as LLM experimental proof.
"""
import json
import math

OUTPUT_FIELDS = (
    'congestion_score', 'communication_pressure', 'computation_pressure',
    'load_trend', 'bottleneck_type',
)
VALID_TRENDS = ('decreasing', 'stable', 'increasing', 'unknown')
VALID_BOTTLENECKS = ('communication','local_computation','edge_computation',
                     'mixed','none','unknown')

SYSTEM_PROMPT = """You are a network engineering research assistant. Interpret a
numerical mobile edge computing state, not generate resource control actions.
All scores in [0,1] represent relative pressure; do not claim exact physical
optima. Input contains only currently observable state and historical trends if
present. Use 'unknown' when a trend cannot be inferred. Return ONLY one JSON
object with these keys: congestion_score, communication_pressure,
computation_pressure (numeric scores from 0 to 1), load_trend (one of decreasing,
stable, increasing, unknown), bottleneck_type (one of communication,
local_computation, edge_computation, mixed, none, unknown).
Do not include any allocation action, explanation or additional fields."""


def make_teacher_query(sample):
    if len(sample['observation_72d']) != 72:
        raise ValueError('expected 72 normalized inputs for this 10-user study')
    state = {
        'time_slot': sample['time_slot'],
        'arrival_probability':sample['arrival_probability'],
        'normalized_observation_72d':sample['observation_72d'],
        'raw_queue_means':sample['raw_queue_means'],
        'mean_channel_gain':sample['mean_channel_gain'],
        'mean_rate_bytes_per_s':sample['mean_rate_bytes_per_s'],
        'time_slot_duration_s':sample['time_slot_duration_s'],
        'recent_state_history':sample.get('recent_state_history', []),
    }
    return {'sample_id':sample['sample_id'], 'system_prompt':SYSTEM_PROMPT,
            'user_prompt':json.dumps(state, ensure_ascii=False, separators=(',', ':'))}


def validate_label(obj):
    if not isinstance(obj, dict) or set(obj) != set(OUTPUT_FIELDS):
        raise ValueError(f'label fields must be exactly: {OUTPUT_FIELDS}')
    for name in OUTPUT_FIELDS[:3]:
        x = obj[name]
        if isinstance(x, bool) or not isinstance(x, (int,float)) or not math.isfinite(x) or not 0 <= x <= 1:
            raise ValueError(f'invalid {name}: {x!r}')
    if obj['load_trend'] not in VALID_TRENDS:
        raise ValueError('invalid load_trend')
    if obj['bottleneck_type'] not in VALID_BOTTLENECKS:
        raise ValueError('invalid bottleneck_type')
    return obj
