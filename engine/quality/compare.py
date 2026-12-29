"""Compare two JSONL runs from quality.cpp, by case and mode."""
import argparse,csv,json,sys
from pathlib import Path
from check import grade,prompts

def read(path):
    arms={}
    for line in path.read_text().splitlines():
        r=json.loads(line)
        case=r['case']
        assert case in prompts
        assert len(r['tokens'])==r['gen_n']==r['steps']+r['accepted']>0
        assert 0<=r['accepted']<=r['proposed'] and r['decode_s']>0 and r['prefill_s']>0
        key=(r['mode'],r['threads'],r['cache'],r['arm'])
        group=arms.setdefault(key,{})
        if case in group: raise ValueError('duplicate case')
        group[case]=r
    if not arms or any(set(x)!=set(prompts) for x in arms.values()):
        raise ValueError("incomplete bench")
    return arms

def compare(base,trial):
    modes={}
    for key,records in base.items():
        m=key[0]
        if m in modes: raise ValueError("use a single reference arm per mode")
        modes[m]=records
    for (mode,threads,cache,arm),group in trial.items():
        ref=modes.get(mode)
        n=sum(r['gen_n'] for r in group.values())
        dec=sum(r['decode_s'] for r in group.values())
        pre=sum(r['prefill_s'] for r in group.values())
        failed=[k for k,r in group.items() if grade(k,r['text'])!='pass']
        lost=[k for k in failed if ref and grade(k,ref[k]['text'])=='pass']
        exact=sum(r['tokens']==ref[k]['tokens'] for k,r in group.items()) if ref else None
        yield dict(arm=arm,mode=mode,threads=threads,kv=cache,n=n,decode_tps=round(n/dec,4),
            including_prefill=round(n/(pre+dec),4),passed=len(group)-len(failed),cases=len(group),
            exact_cases=exact,failed=' '.join(failed),new_failures=' '.join(lost) if ref else 'no paired mode')
if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    for name in ('baseline','candidate'):parser.add_argument(name,type=Path)
    a=parser.parse_args()
    rows=list(compare(read(a.baseline),read(a.candidate)))
    w=csv.DictWriter(sys.stdout,fieldnames=list(rows[0]))
    w.writeheader();w.writerows(rows)
