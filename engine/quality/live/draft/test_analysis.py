import unittest,json
from analyze import analyze

def sample(mode="none",**kw):
    n=mode!="none"
    r=dict(case="x",mode=mode,tokens=[2,9],gen_n=2,steps=2-n,proposed=int(n),accepted=int(n),threads=4,eog=0,
           prefill_s=.15,target_s=.5,draft_s=.25,decode_s=1,tps=2)
    r.update(kw)
    return r

def run(a,b):
    raw=(json.dumps(a)+"\n"+json.dumps(b)).encode()
    return analyze(raw,["x"],2,["none",b["mode"]])

class Test(unittest.TestCase):
    def test_self(self):
        a=sample(draft_k=0,draft_positions=0,skipped=0,width=2)
        b=sample("top2",draft_k=2,draft_positions=1,skipped=240,width=2)
        self.assertEqual(run(a,b)["family"],"self")
        with self.assertRaises(ValueError):run(a,dict(b,skipped=2))
        with self.assertRaises(ValueError):run(a,dict(b,width=3))
    def test_mtp(self):
        a=sample(head=0,mtp_calls=0,mtp_steps=0,sam_steps=0,sam_proposed=0,sam_accepted=0,width_hist=[2]+[0]*8,
                 draft_head_q4=False,draft_head_rows=0,extra_bytes=0,draft_kv="f16",mtp_max=3,prompt_n=8)
        b=dict(a,**sample("d32"),mtp_calls=1,mtp_steps=1,width_hist=[0,1]+[0]*7,draft_head_rows=32768,extra_bytes=55050240)
        self.assertEqual(run(a,b)["family"],"mtp")
        with self.assertRaises(ValueError):run(a,dict(b,mtp_calls=0))
        with self.assertRaises(ValueError):run(a,dict(b,draft_kv="q4_0"))
    def test_external(self):
        a=sample(source_steps=[2,0,0,0],source_proposed=[0]*4,source_accepted=[0]*4,deferred=0,skips=0,
                 sync_tokens=0,target_rollbacks=0,native_simple=False,rejected_unmapped=0,id_mismatch=0,special_mismatch=0,width=3)
        b=dict(a,**sample("external"),native_simple=True,source_steps=[0,0,0,1],source_proposed=[0,0,0,1],source_accepted=[0,0,0,1])
        self.assertEqual(run(a,b)["family"],"external")
        with self.assertRaises(ValueError):run(a,dict(b,id_mismatch=1))
        with self.assertRaises(ValueError):run(a,dict(b,skips=1))
if __name__=="__main__":unittest.main()
