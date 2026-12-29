import json
import tempfile
from pathlib import Path
from analyze import analyze

def run():
    with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as d:
        p=Path(d)
        first=dict(case="test",mode="none",head=0,gen_n=2,prompt_n=4,steps=2,accepted=0,proposed=0,prefill_s=.5,target_s=1.7,draft_s=0,decode_s=2,tps=1,tokens=[1,2],margin=[1,.02],rival=[4,3],rollback=0,blocks=[1,1],first_draft=[-1,-1],eog=0)
        second=dict(first,mode="mtp",steps=1,accepted=1,proposed=1,decode_s=1,target_s=.6,draft_s=.2,tps=2,blocks=[2],rollback=1,first_draft=[1])
        third=dict(second,mode="conf1",tokens=[1,3],rival=[4,2],margin=[1,.03])
        q=p/"baseOff.jsonl"
        q.write_text("".join(json.dumps(x)+"\n" for x in (first,second,third)))
        s=analyze(p,"baseOff",["test"],2)
        assert not s["issues"]
        a,b,c=s["profiles"]
        assert b["vs_greedy_off"]["paired_decode_ratio"]==2
        assert c["vs_greedy_off"]["paired_decode_ratio"]==1
        d=a["vs_greedy_off"]["first_mismatches"]["test"]
        assert d["same_two_swapped"] and d["index"]==1 and d["actual_gap"]==.03 and d["control_gap"]==.02
        q.write_text(json.dumps(dict(second,rollback=0))+"\n")
        try:analyze(p,"baseOff",["test"],2)
        except ValueError as ex:assert "rollback" in str(ex)
        else:raise AssertionError("accepted invalid rollback")
    print("OK paired replay, first mismatch, margin swap, rollback")
if __name__=="__main__":run()
