"""No cloud calls; strict causal shape/interface tests."""
import numpy as np
import torch
from semantic.features_v22 import FEATURE_DIMS
from semantic.prompting import VALID_TRENDS
from semantic.trend_features_v23 import physical_trend_from_99,trend_aux_batch
from semantic.student_v23 import TrendAwareStudent
from semantic.physical_semantics_v23 import rule_semantics


def _bounded(q_gcycles):
    return q_gcycles/(1+q_gcycles)


def _x(current,oldest=None):
    x=np.zeros((99,),dtype=np.float32)
    x[73]=_bounded(current)
    if oldest is not None:
        for k in range(5):
            base=79+4*k
            x[base+1]=_bounded(oldest)
            x[base+3]=1
    return x


def test_causal_rule_three_categories_and_missing_history():
    assert physical_trend_from_99(_x(.3,.1))[0]=='increasing'
    assert physical_trend_from_99(_x(.1,.3))[0]=='decreasing'
    assert physical_trend_from_99(_x(.101,.100))[0]=='stable'
    assert physical_trend_from_99(_x(.1))[0]=='unknown'
    assert physical_trend_from_99(_x(.003,.002))[0]=='unknown'


def test_feature_dimensions_and_model_gradients():
    x=np.stack([_x(.3,.1),_x(.1,.3)]).astype(np.float32)
    assert trend_aux_batch(x).shape==(2,6)
    model=TrendAwareStudent()
    s,t,b=model(torch.as_tensor(x))
    assert s.shape==(2,3) and t.shape==(2,4) and b.shape==(2,6)
    assert model.encode(torch.as_tensor(x)).shape==(2,13)
    (s.sum()+t.sum()+b.sum()).backward()
    assert any(p.grad is not None for p in model.parameters())


def test_rule_13_dims_without_network_action():
    row={'raw_queue_means':{'local_cycles':1e8,'uplink_bytes':5e5,
                            'uplink_workload_cycles':1e8,'edge_cycles':0.},
         'mean_rate_bytes_per_s':1e6,'recent_state_history':[
            {'mean_pending_cycles':1.5e8} for _ in range(3)]}
    v=rule_semantics(row)
    assert v.shape==(13,) and np.all(np.isfinite(v))
    assert np.all((v>=0)&(v<=1))
    assert np.isclose(v[3:7].sum(),1)
    assert np.isclose(v[7:13].sum(),1)
