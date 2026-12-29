import json, unittest
from analyze import audit

def row(kind):
    return dict(mode="mtp-"+kind,case="copy",gen_n=4,tokens=[3,2,1,2],accepted=2,proposed=3,steps=2,
        head=0,eog=0,router_layers=80,wide_layers=40,slots=1600,skipped=0,before_union=1300,after_union=1300,
        min_retained=1,mean_lost_mass=0,relaxed=0,mismatches=1,prefill_s=.5,draft_s=.2,target_s=.7,decode_s=1,tps=4,
        threads=4,draft_kv="f16",mtp_max=3,sam_max=8,prompt_n=15)

class Test(unittest.TestCase):
    def test_coverage(self):
        rows=[row("control"),row("cover"),row("relax")]
        modes=[r["mode"] for r in rows]
        def run():
            data="\n".join(map(json.dumps,rows)).encode()
            return audit(data,["copy"],modes,4)["arms"]
        rows[1].update(skipped=32,min_retained=.86,mean_lost_mass=.01,after_union=1290,tokens=[3,2,1,3])
        self.assertEqual(run()["mtp-cover"]["first_difference_0based"],{"copy":3})
        self.assertEqual(run()["mtp-relax"]["observed"],"inactive")
        for patch in (dict(min_retained=.85),dict(slots=1000),dict(relaxed=1),dict(threads=2),dict(tps=8),
                      dict(tokens=[3,2,1,248320]),dict(wide_layers=39)):
            old=rows[1]
            rows[1]=dict(old,**patch)
            with self.assertRaises(ValueError): run()
            rows[1]=old
        rows.pop()
        with self.assertRaises(ValueError): run()
if __name__=="__main__": unittest.main()
