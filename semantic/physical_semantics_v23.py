"""Fixed physics-based semantic comparator; NEVER call it LLM supervision.

All numbers are heuristic reference estimates, not optimally-calibrated labels.
No actions or future state information are read. The rule produces the same
13-dimensional output format as the student; the PPO input can be 99+13.
"""
import math
import numpy as np
from semantic.physics_qc_v22 import physical_evidence
from semantic.prompting import VALID_TRENDS,VALID_BOTTLENECKS
from semantic.student_v22 import SEMANTIC_DIMS

SCALE_SECONDS=1.0
NONE_SECONDS=0.05
MIXED_MIN_SECONDS=0.15
MIXED_RATIO=0.40


def _press(delay):
    if delay is None:
        return 1.
    return float(1.-math.exp(-max(0.,float(delay))/SCALE_SECONDS))


def rule_semantics(row):
    p=physical_evidence(row)
    u=p['uplink_clearance_proxy_s_ratio_of_means']
    l=sum(p['local_clearance_reference_range_s'])/2
    e=p['edge_clearance_proxy_s_equal_cpu_share']
    comm = 1e6 if u is None else u
    comp = max(l,e)
    scores = [ _press(max(comm,comp)), _press(comm), _press(comp) ]
    trend=p['recent_pending_workload_trend_10pct_reference']
    if max(comm,comp)<NONE_SECONDS:
        bottleneck='none'
    elif min(comm,comp)>=MIXED_MIN_SECONDS and min(comm,comp)>=MIXED_RATIO*max(comm,comp):
        bottleneck='mixed'
    elif comm>=comp:
        bottleneck='communication'
    elif l>=e:
        bottleneck='local_computation'
    else:
        bottleneck='edge_computation'
    v=np.zeros(SEMANTIC_DIMS,dtype=np.float32)
    v[:3]=scores
    v[3+VALID_TRENDS.index(trend)]=1.
    v[3+len(VALID_TRENDS)+VALID_BOTTLENECKS.index(bottleneck)]=1.
    return v
