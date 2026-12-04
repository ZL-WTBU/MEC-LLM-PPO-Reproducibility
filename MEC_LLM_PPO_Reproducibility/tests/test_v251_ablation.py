import unittest
from semantic.ppo_control_ablation_v251 import summarize,variant_config,parse_args

class TestPPOAblation(unittest.TestCase):
    def test_factorial_configs(self):
        self.assertEqual(variant_config('baseline'),{'log_std_init':0.0,'reward_normalize':False})
        self.assertEqual(variant_config('combined'),{'log_std_init':-2.0,'reward_normalize':True})
        self.assertNotEqual(variant_config('lowstd'),variant_config('rewardnorm'))

    def test_seed_guard(self):
        with self.assertRaises(SystemExit):
            parse_args(['--stage','train','--modes','rule112','--train-seeds','801'])

    def test_benefit_sign_and_pairs(self):
        rows=[]
        for mode,r in [('rule112',-100),('student_v23',-80)]:
            for variant in ('baseline','lowstd'):
                rows.append(dict(mode=mode,variant=variant,train_seed=41,eval_seed=921,
                    total_reward=r+(10 if variant=='lowstd' else 0),
                    mean_completed_delay_s=6 if mode=='rule112' else 5,
                    mean_queue_gcycles_per_user=9 if mode=='rule112' else 7,
                    mean_slot_energy_joules_per_user=0.01,
                    completed_task_count=800 if mode=='rule112' else 810,
                    offload_mean=0.02,offload_boundary_fraction=0.9,
                    bandwidth_control_mean=0.2,edge_cpu_control_mean=0.2))
        data=summarize(rows)
        self.assertEqual(data['group_means']['baseline/rule112']['total_reward'],-100)
        comp=next(v for v in data['paired_benefits'] if v['candidate']=='lowstd/rule112')
        self.assertEqual(comp['metrics']['total_reward']['mean_benefit'],10)
        semantic=next(v for v in data['paired_benefits'] if v['candidate']=='baseline/student_v23')
        self.assertEqual(semantic['metrics']['total_reward']['mean_benefit'],20)
        self.assertEqual(semantic['metrics']['mean_completed_delay_s']['mean_benefit'],1)

    def test_duplicate_rows_rejected(self):
        row=dict(mode='rule112',variant='baseline',train_seed=41,eval_seed=921,
            total_reward=1,mean_completed_delay_s=1,mean_queue_gcycles_per_user=1,
            mean_slot_energy_joules_per_user=1,completed_task_count=1,
            offload_mean=1,offload_boundary_fraction=1,
            bandwidth_control_mean=1,edge_cpu_control_mean=1)
        with self.assertRaises(ValueError):summarize([row,row])

if __name__=='__main__':unittest.main()
