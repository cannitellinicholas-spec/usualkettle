import csv
import json
import math
import tempfile
import unittest
from pathlib import Path
from analyze import validate

class OutputTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory(dir='.')
        self.addCleanup(self.temp.cleanup)
        self.prefix=Path(self.temp.name)/'fixture'
        self.jsonpath=self.prefix.with_suffix('.jsonl')
        self.csvpath=self.prefix.with_suffix('.scores.csv')
        self.summary=[]
        with self.csvpath.open('w') as f:
            w=csv.writer(f)
            w.writerow('arm prompt token input next top1 nll replaced_routes'.split())
            for i,arm in enumerate(['stock','fixed','apex','001']):
                nll=1+i/10
                for p in range(2):
                    w.writerow([arm,p,0,12,29,29,nll,int(i>0)])
                self.summary.append(dict(arm=arm,nll=nll,positions=2,layer=3,expert_count=8,callbacks=2,matched_routes=2,
                    replaced_routes=2*int(i>0),matched_positions=2,selected_bpw=3.25,relative_rmse=i*.02,top1_correct=2,
                    top1_changed_fixed=0,top1_changed_stock=0,ppl=math.exp(nll)))
    def parse(self,expect=None):
        self.jsonpath.write_text(''.join(json.dumps(s)+'\n' for s in self.summary))
        return list(validate(self.prefix,expect))
    def test_pair(self):
        self.assertAlmostEqual(self.parse()[-1]['delta_nll_fixed'],.2)
    def test_missing(self):
        with self.assertRaises(ValueError):self.parse('both')
    def test_score(self):
        self.summary[-1]['nll']=10
        with self.assertRaises(ValueError):self.parse()
    def test_control(self):
        self.summary[1]['relative_rmse']=.2
        with self.assertRaises(ValueError):self.parse()
    def test_sequence(self):
        self.csvpath.write_text(self.csvpath.read_text().replace('001,1,0,12','001,1,0,13'))
        with self.assertRaises(ValueError):self.parse()

if __name__=='__main__':
    unittest.main()
