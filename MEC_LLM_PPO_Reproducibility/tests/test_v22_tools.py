"""No network calls, no genuine teacher responses, no PPO training in tests."""
import json
from pathlib import Path
import numpy as np
import pytest
from semantic.label_offline_v22 import read_jsonl,write_jsonl,planned_queries,label_batch
from semantic.features_v22 import model_input, FEATURE_DIMS, sample_from_raw,history_entry
from semantic.teacher_prompt_v22 import make_teacher_query_v22,prompt_hash,PROMPT_VERSION
from semantic.teacher_api_v22 import TeacherAPI,parse_json_label
from semantic.audit_v22 import audit
from semantic.student_v22 import SemanticStudent,predict_semantics,SEMANTIC_DIMS
from semantic.distill_v22 import load_real_supervision

DATASET=Path(__file__).parents[1]/'datasets'/'semantic_states.jsonl'
ORIGINAL_PROMPTS=Path(__file__).parents[1]/'datasets'/'semantic_states_teacher_prompts.jsonl'

@pytest.fixture(scope='module')
def states():
    return read_jsonl(DATASET)


def fake_label():
    return {'congestion_score':0.3,'communication_pressure':0.2,
            'computation_pressure':0.4,'load_trend':'stable','bottleneck_type':'mixed'}


def test_uploaded_dataset_and_split_no_leakage(states):
    prompts=read_jsonl(ORIGINAL_PROMPTS)
    result=audit(states,prompts)
    assert result['status']=='PASS'
    assert len(states)==250 and len(prompts)==250
    assert result['split_counts']=={'train':150,'validation':50,'test':50}
    assert result['nonfinite_count']==0


def test_model_student_features_have_correct_range(states):
    x=np.stack([model_input(s) for s in states])
    assert x.shape==(250,FEATURE_DIMS) and FEATURE_DIMS==99
    assert np.isfinite(x).all() and np.min(x)>=0 and np.max(x)<=1
    assert not np.allclose(x[0],x[-1])
    with pytest.raises(ValueError):
        model_input(dict(states[0],observation_72d=[0.]*71))


def test_teacher_v22_explains_72d_schema_and_physical_fields(states):
    q=make_teacher_query_v22(states[10]); payload=json.loads(q['user_prompt'])
    assert payload['normalized_state']['local_queue_log_scaled']==[round(x,6) for x in states[10]['observation_72d'][40:50]]
    assert 'mean_uplink_pending_workload_cycles' in payload['physical_summaries']
    assert payload['system_capacities_reference']['edge_server_cpu_cycles_per_s']==20e9
    assert 'model' not in q
    assert len(prompt_hash(q,'teacher-a'))==64
    assert prompt_hash(q,'teacher-a')!=prompt_hash(q,'teacher-b')


def test_teacher_payload_can_be_parsed_validated():
    assert parse_json_label(json.dumps(fake_label()))==fake_label()
    assert parse_json_label('```json\n'+json.dumps(fake_label())+'\n```')==fake_label()
    with pytest.raises((ValueError,json.JSONDecodeError)):
        parse_json_label('{"congestion_score":99}')


def test_mock_transport_annotation_records_actual_usage_without_network(states):
    seen=[]
    def fake_transport(payload):
        seen.append(payload)
        return {'model':'unit-test-model','choices':[{'message':{'content':json.dumps(fake_label())}}],
                'usage':{'prompt_tokens':101,'completion_tokens':29,'total_tokens':130}}
    api=TeacherAPI(model='test',api_key='not-a-real-key',transport=fake_transport)
    q=make_teacher_query_v22(states[0]); result=api.annotate(q)
    assert result['label']==fake_label() and result['usage']['total_tokens']==130
    assert result['latency_seconds']>=0
    assert seen[0]['response_format']=={'type':'json_object'}


def test_label_batch_resume_hash_protection_and_limit(states,tmp_path):
    count=[]
    def fake_transport(payload):
        count.append(1)
        return {'model':'unit-test-model','choices':[{'message':{'content':json.dumps(fake_label())}}],
                'usage':{'prompt_tokens':100,'completion_tokens':20,'total_tokens':120}}
    api=TeacherAPI(model='test',api_key='not-a-real-key',transport=fake_transport)
    qs=planned_queries(states[:4],'test')
    out=tmp_path/'synthetic_unit_test_only.jsonl'
    new,remain,old=label_batch(qs,'test',out,api,max_calls=2)
    assert len(new)==2 and remain==2 and old==0
    new,remain,old=label_batch(qs,'test',out,api,max_calls=2)
    assert len(new)==2 and remain==0 and old==2 and len(count)==4
    assert len(load_real_supervision(DATASET,out)[0])==4
    corrupted=make_teacher_query_v22(states[0]);corrupted['user_prompt']+=' '  # hash mismatch
    with pytest.raises(ValueError):
        label_batch([corrupted],'test',out,api,max_calls=1)


def test_manual_or_undocumented_labels_rejected(states,tmp_path):
    out=tmp_path/'invented.jsonl'
    write_jsonl(out,[{'sample_id':states[0]['sample_id'],'label':fake_label(),'source':'hand_rule'}])
    with pytest.raises(ValueError,match='non-API'):
        load_real_supervision(DATASET,out)


def test_student_outputs_normalized_probabilities():
    torch=pytest.importorskip('torch')
    student=SemanticStudent()
    x=predict_semantics(student,np.ones(FEATURE_DIMS,dtype=np.float32)*0.2)
    assert x.shape==(SEMANTIC_DIMS,) and SEMANTIC_DIMS==13
    assert np.all((x>=0)&(x<=1))
    assert np.sum(x[3:7])==pytest.approx(1.0,abs=1e-5)
    assert np.sum(x[7:13])==pytest.approx(1.0,abs=1e-5)


def test_v22_online_input_matches_sampling_state_step_zero(states):
    from environment.mec_env import MECEnvironment
    import config
    env=MECEnvironment(config);env.reset(seed=42)
    raw=env._get_state(env.get_arrival_rate())
    x=model_input(sample_from_raw(raw,config,[]))
    y=model_input(states[0])
    assert np.allclose(x,y,atol=1e-7)


def test_online_gym_wrapper_stable_if_available(states):
    pytest.importorskip('gymnasium')
    from semantic.online_env_v22 import SemanticMECEnv
    env=SemanticMECEnv()
    obs,info=env.reset(seed=42)
    assert obs.shape==(99,)
    assert np.allclose(obs,model_input(states[0]),atol=1e-7)
    nxt,r,d,tr,info=env.step(np.r_[np.ones(10)*.5,1.,1.])
    assert nxt.shape==(99,) and np.isfinite(nxt).all()
    assert env.observation_space.contains(nxt)
    env.close()


def test_synthetic_fixture_only_distillation_wiring(states,tmp_path):
    """Only a MOCK transport is exercised; files exist solely inside pytest tmp_path.

    This must never be reported as an actual LLM scientific experiment.
    """
    from semantic.distill_v22 import train_student
    q=planned_queries(states,'unit-test-teacher')
    def fake_transport(payload):
        return {'model':'unit-test-teacher',
                'choices':[{'message':{'content':json.dumps(fake_label())}}],
                'usage':{'prompt_tokens':13,'completion_tokens':14,'total_tokens':27}}
    client=TeacherAPI('unit-test-teacher','not-a-real-key',transport=fake_transport)
    labels=tmp_path/'synthetic_test_labels.jsonl'
    new,remaining,old=label_batch(q,'unit-test-teacher',labels,client,max_calls=len(states))
    assert len(new)==250 and remaining==0
    out=tmp_path/'test_training'
    report=train_student(DATASET,labels,out,epochs=3,patience=2)
    student,metadata=__import__('semantic.student_v22',fromlist=['load_student']).load_student(out/'student_encoder.pt')
    y=predict_semantics(student,model_input(states[0]))
    assert y.shape==(13,) and np.isfinite(y).all()
    assert report['sample_counts']=={'train':150,'validation':50,'test':50}
    assert metadata['teacher_model']=='unit-test-teacher'


def test_diverse_policy_sampler_split_by_seed():
    from semantic.sample_diverse_v22 import collect_diverse
    states=collect_diverse([11,12,13,14,15],['random','local'],steps=11,stride=5)
    assert len(states)==30
    groups={}
    for r in states:
        groups.setdefault(r['trajectory_seed'],set()).add(r['dataset_split'])
        assert len(model_input(r))==99
    assert all(len(s)==1 for s in groups.values())
