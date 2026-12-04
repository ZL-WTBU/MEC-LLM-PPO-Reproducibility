import unittest
from semantic.ppo_control_ablation_v251 import _checkpoint_targets,parse_args,summarize

class TestPostUpdateTrainingAndFactorial(unittest.TestCase):
    def test_checkpoint_alignment(self):
        self.assertEqual(_checkpoint_targets(2048,1024),[1024,2048])
        self.assertEqual(_checkpoint_targets(20480,10240),[10240,20480])
        self.assertEqual(_checkpoint_targets(3072,2048),[2048,3072])
        with self.assertRaises(ValueError):_checkpoint_targets(2049,1024)
        with self.assertRaises(ValueError):_checkpoint_targets(20480,10000)

    def test_parse_alignment(self):
        with self.assertRaises(SystemExit):
            parse_args(['--stage','train','--modes','rule112',
                        '--timesteps','3000','--eval-every','1024'])

    def test_crossed_factor_and_semantic_contrasts(self):
        rows=[]
        gains={'baseline':0,'lowstd':7,'rewardnorm':11,'combined':25}
        for v in gains:
            for mode in ['rule112','student_v23']:
                for seed in [41,42]:
                    for ev in [921,922]:
                        r=-100+gains[v]+(20 if mode=='student_v23' else 0)
                        rows.append(dict(variant=v,mode=mode,train_seed=seed,eval_seed=ev,
                            total_reward=r,mean_completed_delay_s=6,mean_queue_gcycles_per_user=8,
                            mean_slot_energy_joules_per_user=.01,completed_task_count=820,
                            offload_mean=.02,offload_boundary_fraction=.9,
                            bandwidth_control_mean=.2,edge_cpu_control_mean=.2))
        report=summarize(rows)
        effects=report['paired_benefits']
        llm_factor=next(e for e in effects if e['type']=='training_factor_within_mode'
                      and e['candidate']=='combined/student_v23')
        self.assertEqual(llm_factor['metrics']['total_reward']['mean_benefit'],25)
        llm_semantic=next(e for e in effects if e['type']=='semantic_within_variant'
                        and e['candidate']=='combined/student_v23')
        self.assertEqual(llm_semantic['metrics']['total_reward']['mean_benefit'],20)
        self.assertEqual(report['factorial_interactions']['student_v23']['metrics']
                         ['total_reward']['mean_interaction_benefit'],7)

if __name__=='__main__':unittest.main()
