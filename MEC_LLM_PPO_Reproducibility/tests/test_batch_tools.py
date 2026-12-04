import unittest
from tools.prepare_peak_pool_order import interleave
from tools.qwen_batch_status import summarize
from tools.prepare_next_batch import select_pending

class TestBatchTools(unittest.TestCase):
    def test_interleave_preserves_every_record(self):
        rows=[{'sample_id':f'{s}_{i}','dataset_split':'train','scenario':s,'sampling_stratum':'local'}
              for s in ('reference','peak','switch') for i in range(10)]
        new=interleave(rows,123)
        self.assertEqual(len(new),len(rows))
        self.assertEqual({x['sample_id'] for x in new},{x['sample_id'] for x in rows})
        self.assertEqual(len({r['scenario'] for r in new[:9]}),3)
    def test_status_progress(self):
        s=[{'sample_id':'a','dataset_split':'train','scenario':'reference'},
           {'sample_id':'b','dataset_split':'validation','scenario':'reference'}]
        lab=[{'sample_id':'a','teacher_model_requested':'q','source':'api_response',
              'label':{'x':1},'prompt_sha256':'hash','usage':{'total_tokens':22}}]
        out=summarize(s,lab,'q')
        self.assertEqual(out['remaining_per_split']['validation'],1)
        self.assertFalse(out['ready_for_training'])
    def test_cross_model_selection_skips_all_completed(self):
        states=[{'sample_id':str(i),'dataset_split':'train','scenario':'ref'} for i in range(150)]
        done=[{'sample_id':str(i),'teacher_model_requested':'model_a'} for i in range(100)]
        todo=select_pending(states,done,'train',100)
        self.assertEqual(len(todo),50)
        self.assertEqual(todo[0]['sample_id'],'100')
    def test_model_mismatch_is_flagged(self):
        s=[{'sample_id':'a','dataset_split':'train','scenario':'reference'}]
        lab=[{'sample_id':'a','teacher_model_requested':'other','source':'api_response',
              'label':{},'prompt_sha256':'h'}]
        self.assertTrue(summarize(s,lab,'q')['issues'])

if __name__=='__main__':unittest.main()
