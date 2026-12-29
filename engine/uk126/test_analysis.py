import unittest
import analyze as a

class ReplayTest(unittest.TestCase):
    def test_repeated(self):
        token=[list(range(8)) for _ in range(40)]
        held={1:[token]*32}
        results=a.replay(40,256,8,dict(fit=held,holdout=held))
        self.assertEqual(results['UK-126'][16]['holdout_hit'],1)
        self.assertEqual(results['UK-131/138']['holdout_lag_overlap'][1],1)
        self.assertEqual(results['UK-140']['prior_token_plus_fit'][8]['precision'],1)
        for width,v in results['UK-124/125/127/129/130/137'].items():
            self.assertEqual(v['mean_union'],8)
            self.assertEqual(v['packed_reads'],v['groups']*8*((width+3)//4))
            self.assertEqual(v['lpt_makespan'],v['perfect_lower_bound'])
    def test_no_overlap(self):
        seq=[[list(range(t*8,t*8+8)) for _ in range(40)] for t in range(32)]
        results=a.replay(40,256,8,dict(fit={0:seq},holdout={1:seq[::-1]}))
        self.assertEqual(results['UK-126'][32]['holdout_hit'],.125)
        self.assertEqual(results['UK-131/138']['holdout_lag_overlap'][1],0)
        self.assertEqual(results['UK-140']['prior_token_plus_fit'][8]['precision'],0)
        for width,v in results['UK-124/125/127/129/130/137'].items():
            self.assertEqual(v['mean_union'],8*width)
            self.assertEqual(v['packed_reads'],v['naive_reads'])
    def test_geometry(self):
        self.assertEqual(a.SLAB,1277952)
        self.assertEqual(a.pages([0]),1)
        self.assertEqual(a.pages([4]),2)
        self.assertEqual(a.pages([4,5]),2)

if __name__=='__main__': unittest.main()
