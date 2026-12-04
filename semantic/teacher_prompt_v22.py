"""Versioned, physically calibrated teacher prompt (conservative evidence only).

Maintains exactly the old five-field LLM label schema and the raw 72D input.
Physical time estimates are PROXIES, not oracle bottleneck labels. Never adds
future information, resource-control actions, or leaked reward labels.
"""
import hashlib
import json
from semantic.physics_qc_v22 import physical_evidence

# Changed prompt and physical estimates: the hash must change so prior labels
# cannot accidentally be mixed into a 'same-method' data set.
PROMPT_VERSION='mec-semantic-teacher-v2.2-2-physics'
SYSTEM_PROMPT="""You are a mobile edge computing (MEC) state interpretation specialist.
Diagnose only CURRENT observable queues/capacity and STRICTLY PAST history.
Return exactly a JSON object, no extra keys, no explanation and no actions:
congestion_score, communication_pressure, computation_pressure: real numbers [0,1];
load_trend: decreasing | stable | increasing | unknown;
bottleneck_type: communication | local_computation | edge_computation | mixed | none | unknown.

PHYSICAL REASONING CONSTRAINTS:
1. First interpret queue buildup relative to service rates, not raw queue
   magnitudes alone or arrival probability alone. A current LOW arrival rate may
   coincide with SEVERE backlogs left by an earlier high-load period.
2. Compare approximate clearance times IN THE SAME UNIT, SECONDS. The provided
   uplink queue is BYTES, uplink pending workload is CPU CYCLES not BYTES.
   NEVER divide uplink pending CPU cycles by transmission bytes per second.
3. 'uplink_clearance_proxy_s_ratio_of_means' uses mean queue bytes / mean
   uplink rate: this is only a coarse aggregate proxy, NOT mean per-user delay.
   Local reference time is a RANGE from 0.5-1.5GHz CPU. Edge reference
   assumes EQUAL share of 20GHz over 10 users. Actual allocation may differ.
   Do NOT present proxy times as exact end-to-end latency or ground truth.
4. If uplink clearance proxy greatly exceeds even SLOWEST local CPU reference,
   do not declare local_computation the SOLE bottleneck without strong evidence.
   If multiple stages comparably stressed, mixed may be suitable; otherwise
   communication or unknown may be appropriate. Likewise evaluate edge evidence.
5. computation_pressure concerns LOCAL and EDGE computing queues, not uplink
   CPU workload waiting for wireless transmission. No hidden task labels.
6. For load_trend, examine TOTAL pending CPU work (local + uplink pending work
   + edge) in current and available past snapshots. Use a relative-change
   reference of +/-10% over the provided recent window: increasing >=10%,
   decreasing <=-10%, stable otherwise; unknown with insufficient history.
   Short-term variation is not a forecast, and time_slot is not a future label.
7. Pressure scores are qualitative severities on [0,1], not calibrated
   probabilities or mathematically optimal resource-control values. Prefer
   meaningful distinctions; zero means negligible current pressure.
8. Never output bandwidth/CPU/offloading actions, policy recommendations,
   future states, extra fields, Markdown or reasoning text.
Return only the five specified JSON keys."""


def _round_vector(xs):
    return [round(float(x),6) for x in xs]


def make_teacher_query_v22(sample):
    values=sample['observation_72d']
    if len(values)!=72:
        raise ValueError('exactly 72 state variables expected')
    phys=sample['raw_queue_means']
    user_payload={
        'time_slot':int(sample['time_slot']),
        'slot_duration_s':float(sample['time_slot_duration_s']),
        'user_count':10,
        'current_arrival_probability_per_user_per_slot':float(sample['arrival_probability']),
        'normalized_state':{
            'user_x_position_fraction':_round_vector(values[0:10]),
            'user_y_position_fraction':_round_vector(values[10:20]),
            'relative_channel_gain':_round_vector(values[20:30]),
            'relative_transmission_rate':_round_vector(values[30:40]),
            'local_queue_log_scaled':_round_vector(values[40:50]),
            'uplink_queue_bytes_log_scaled':_round_vector(values[50:60]),
            'edge_queue_cycles_log_scaled':_round_vector(values[60:70]),
            'arrival_probability_normalized':round(float(values[70]),6),
            'normalized_time':round(float(values[71]),6),
        },
        'physical_summaries':{
            'mean_local_queue_cycles':float(phys['local_cycles']),
            'mean_uplink_queue_bytes':float(phys['uplink_bytes']),
            'mean_uplink_pending_workload_cycles':float(phys['uplink_workload_cycles']),
            'mean_edge_queue_cycles':float(phys['edge_cycles']),
            'mean_channel_gain':float(sample['mean_channel_gain']),
            'mean_transmission_rate_bytes_per_s':float(sample['mean_rate_bytes_per_s']),
        },
        'system_capacities_reference':{
            'edge_server_cpu_cycles_per_s':20e9,
            'total_system_bandwidth_Hz':20e6,
            'local_user_cpu_frequency_range_cycles_per_s':[0.5e9,1.5e9],
        },
        'physical_evidence_estimates_not_oracle_labels':physical_evidence(sample),
        'most_recent_past_states':[
            {'time_slot':int(h['step']),
             'arrival_probability':float(h['arrival_probability']),
             'mean_pending_workload_cycles_per_user':float(h['mean_pending_cycles']),
             'mean_transmission_rate_bytes_per_s':float(h['mean_rate_bytes_per_s'])}
            for h in sample.get('recent_state_history',[])
        ],
        'measurement_notes':[
            'All physical queue means are per user; uplink workload is pending CPU cycles, not bytes.',
            'Queue vectors are monotone log-scaled values, not raw units.',
            'Time estimates and 10% short-window trend are interpretive references, not performance truth.',
            'History includes only past steps; do not infer unseen future states or take optimization actions.',
        ],
    }
    return {'sample_id':sample['sample_id'],'prompt_version':PROMPT_VERSION,
            'system_prompt':SYSTEM_PROMPT,
            'user_prompt':json.dumps(user_payload,ensure_ascii=False,separators=(',',':'))}


def prompt_hash(q,model):
    text=json.dumps({k:q[k] for k in ['prompt_version','system_prompt','user_prompt']}|{'model':model},
                    ensure_ascii=False,sort_keys=True,separators=(',',':'))
    return hashlib.sha256(text.encode('utf8')).hexdigest()
