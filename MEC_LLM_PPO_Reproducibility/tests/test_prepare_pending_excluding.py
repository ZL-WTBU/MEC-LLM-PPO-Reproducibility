import unittest
from tools.prepare_pending_excluding import prepare


class TestExcludeFailed(unittest.TestCase):
    def test_only_missing_other_states_selected(self):
        states=[{'sample_id':str(i),'dataset_split':'validation','scenario':'reference'} for i in range(5)]
        labels=[{'sample_id':'0'},{'sample_id':'1'}]
        chosen,missing=prepare(states,labels,'validation',99,['2'])
        self.assertEqual([r['sample_id'] for r in chosen],['3','4'])
        self.assertEqual(len(missing),3)

    def test_duplicate_labels_rejected(self):
        states=[{'sample_id':'a','dataset_split':'validation','scenario':'reference'}]
        with self.assertRaisesRegex(ValueError,'duplicate labeled'):
            prepare(states,[{'sample_id':'a'},{'sample_id':'a'}],'validation',1,[])

    def test_unknown_excluded_rejected(self):
        states=[{'sample_id':'a','dataset_split':'validation','scenario':'reference'}]
        with self.assertRaisesRegex(ValueError,'unknown excluded'):
            prepare(states,[],'validation',1,['not-found'])

if __name__=='__main__':unittest.main()
