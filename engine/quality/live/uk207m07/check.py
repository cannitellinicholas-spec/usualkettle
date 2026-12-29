#!/usr/bin/env python3
"""Compare two live/quality.cpp JSONL files and their full process logs."""
import argparse
import json
from math import isfinite
from pathlib import Path
import re
import statistics as stats

def require(condition,reason):
    if not condition:
        raise ValueError(reason)

def collect(path):
    rows=[json.loads(line) for line in path.read_text().splitlines()]
    data={}
    for row in rows:
        key=row['arm'],row['case']
        require(key not in data, f'Duplicate arm/case {key}')
        require(row['gen_n']==len(row['tokens'])==row['accepted']+row['steps']>0,f'Invalid count {key}')
        require(0<=row['accepted']<=row['proposed'],f'Invalid draft accounting {key}')
        require(all(isfinite(row[k]) and row[k]>0 for k in ('prefill_s','decode_s','tps')),f'Invalid timing {key}')
        data[key]=row
    require(data,'Empty receipt')
    return data

def counter(log):
    rx=(r'\[uk207\] queued_ops=(\d+) bp_ops=(\d+) expected_experts=(\d+) '
        r'claimed_experts=(\d+) claimed_routes=(\d+) small_ops=(\d+)')
    found=re.findall(rx,log)
    require(len(found)==1,'Expected one queue report from one opt-in process')
    names='queued_ops bp_ops expected_experts claimed_experts claimed_routes small_ops'.split()
    return dict(zip(names,map(int,found[0])))

def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('off',type=Path)
    cli.add_argument('on',type=Path)
    cli.add_argument('--bp',type=int,choices=(0,1),required=True)
    cli.add_argument('--cases',type=int,default=8)
    cli.add_argument('--off-log',type=Path)
    cli.add_argument('--on-log',type=Path)
    args=cli.parse_args()
    a=collect(args.off)
    b=collect(args.on)
    off=(args.off_log or args.off.with_suffix('.log')).read_text(errors='replace')
    on=(args.on_log or args.on.with_suffix('.log')).read_text(errors='replace')
    require('[uk207]' not in off,'Control unexpectedly used the queue')
    c=counter(on)
    require(c['queued_ops']>0 and c['small_ops']>0,'Exercise both queue and small-route fallback')
    require(c['bp_ops']==args.bp*c['queued_ops'],'Unexpected BP dispatch')
    require(c['expected_experts']==c['claimed_experts']>0 and c['claimed_routes']>=c['claimed_experts'],
            'Expert coverage mismatch')
    if args.bp:
        rx=r'\[uk062\] slices=(\d+) bytes=(\d+) direct_routes=(\d+) grouped_routes=(\d+)'
        lhs,rhs=re.findall(rx,off),re.findall(rx,on)
        require(len(lhs)==1 and lhs==rhs,'BP counters differ')
    require(a.keys()==b.keys(),'Different case sets')
    for k in a:
        for field in ('mode','threads','cache','head','draft_kv','mtp_max','sam_max','prompt_n',
                      'gen_n','proposed','accepted','steps','eog','tokens','text'):
            require(a[k][field]==b[k][field],f'{k} mismatch for {field}')
    measures=[]
    for i in sorted(set(k[0]for k in a)):
        keys=[k for k in a if k[0]==i]
        require(len(keys)==args.cases,f'Expected {args.cases} cases for arm {i}')
        def speed(data):
            n=sum(data[k]['gen_n']for k in keys)
            prompt=sum(data[k]['prompt_n']-1 for k in keys)
            pre=sum(data[k]['prefill_s']for k in keys)
            dec=sum(data[k]['decode_s']for k in keys)
            return {'prompt_tps':prompt/pre,'decode_tps':n/dec,'warm_tps':n/(pre+dec)}
        m0,m1=speed(a),speed(b)
        measures.append(dict(arm=i,threads=a[keys[0]]['threads'],control=m0,queue=m1,
                             ratio={k:m1[k]/m0[k]for k in m0}))
    print(json.dumps(dict(counters=c,exact_pairs=len(a),arms=measures),indent=2))
if __name__=='__main__':
    main()
