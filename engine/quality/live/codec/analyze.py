#!/usr/bin/env python3
"""Validate and compare completed teacher-forced codec arms. Pure stdlib."""
import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path

FIRST = '001 002 003 004 006max 006ls 007 008 009max 009ls 010amax 010als 010bmax 010bls 012amax 012als 012bmax 012bls 015 016'.split()
SECOND = '005 011 013 014 017 018 023 024 025 026 027 028 031a 031b 032 035 036 036rot 037 042 043 044 038 045 046freq 046grad 127freq 127reverse 139'.split()
CONTROLS = ['stock','fixed','apex']
GROUPS = {'all':FIRST, 'more':SECOND, 'both':FIRST+SECOND}
ALT = {'031a':'026','031b':'026','035':'005','036':'005','036rot':'035','037':'036rot',
       '045':'017','046grad':'046freq','127freq':'127reverse'}

def check(condition, detail):
    if not condition:
        raise ValueError(detail)

def validate(prefix,expect=None):
    prefix=str(prefix)
    if prefix.endswith('.jsonl'):
        prefix=prefix[:-6]
    with open(prefix+'.jsonl') as f:
        summary=[json.loads(line) for line in f]
    arms=[s['arm'] for s in summary]
    check(arms[:3]==CONTROLS and len(set(arms))==len(arms) and len(arms)>3,'missing controls, duplicate arm or no candidate')
    if expect:
        check(arms==CONTROLS+GROUPS[expect],'incomplete or unexpected arm sequence')
    scores={a:[] for a in arms}
    with open(prefix+'.scores.csv', newline='') as f:
        for raw in csv.DictReader(f):
            a=raw['arm']
            check(a in scores,'partial arm without a summary')
            row=[int(raw[k]) for k in ('prompt','token','input','next','top1','replaced_routes')]+[float(raw['nll'])]
            check(min(row)>=0 and row[5]<=8 and math.isfinite(row[6]) and row[6]<700,'invalid score')
            scores[a].append(row)
    stock=scores['stock']
    fixed=scores['fixed']
    index=[r[:4] for r in stock]
    prompts=sorted({r[0] for r in stock})
    check(len(prompts)>1,'insufficient prompts for deletion sensitivity')
    for p in prompts:
        rows=[r for r in stock if r[0]==p]
        check([r[1] for r in rows]==list(range(len(rows))) and all(left[3]==right[2] for left,right in zip(rows,rows[1:])), 'reference token sequence')
    n=len(stock)
    for s in summary:
        a=s['arm']
        rows=scores[a]
        check(s['positions']==len(rows)==n and [r[:4] for r in rows]==index,'unpaired positions '+a)
        check(s['layer']==3 and s['expert_count']==8 and s['callbacks']>0,'unexpected hook scope '+a)
        check(sum(r[4]==r[3] for r in rows)==s['top1_correct'],'bad top1 count '+a)
        check(sum(r[4]!=r0[4] for r,r0 in zip(rows,stock))==s['top1_changed_stock'],'bad stock disagreement '+a)
        check(0<s['selected_bpw']<=8 and math.isfinite(s['relative_rmse']),'invalid size or error '+a)
        if a!='stock':
            check(sum(r[4]!=r0[4] for r,r0 in zip(rows,fixed))==s['top1_changed_fixed'],'bad fixed disagreement '+a)
            check(sum(r[5] for r in rows)==s['replaced_routes']==s['matched_routes']==summary[0]['matched_routes']>0,'bad route count '+a)
            check(sum(r[5]>0 for r in rows)==s['matched_positions']==summary[0]['matched_positions'],'bad matched count '+a)
            check([r[5] for r in rows]==[r[5] for r in fixed],'route counts changed '+a)
            check(s['relative_rmse']>0 and (a!='fixed' or s['relative_rmse']<.10),'bad F32 control or missing perturbation')
        else:
            check(sum(r[5] for r in rows)==s['replaced_routes']==0,'stock modified')
        if a=='139':
            check(0<s['low_routes']<s['matched_routes'],'gate threshold did not split')
        if a in SECOND:
            check(s.get('fit_experts')==8,'missing calibration')
        if s.get('allocation_eighths'):
            plan=[pair.split('=') for pair in s['allocation_eighths'].split(',')]
            check(len(plan)==len(set(p[0] for p in plan))==8 and math.isclose(sum(int(p[1]) for p in plan)/64,s['selected_bpw']),'allocation accounting')
        avg=statistics.fmean(r[6] for r in rows)
        check(math.isclose(avg,s['nll'],rel_tol=1.e-10,abs_tol=1.e-10) and math.isclose(math.exp(avg),s['ppl'],rel_tol=1.e-10),'NLL mismatch '+a)
    stats={s['arm']:s for s in summary}
    for s in summary:
        a=s['arm']
        rows=scores[a]
        differences=[(r[0],r[6]-base[6]) for r,base in zip(rows,fixed)]
        per_prompt=[statistics.fmean(d for i,d in differences if p==i) for p in prompts]
        leave_one_out=[statistics.fmean(d for i,d in differences if p!=i) for p in prompts]
        reference=ALT.get(a,'fixed')
        if reference not in scores:
            reference='fixed'
        yield dict(run=Path(prefix).name,arm=a,uk_id='UK-'+a[:3] if a[0].isdigit() else '',
                   prompts=len(prompts),positions=n,matched_positions=s['matched_positions'],routes_replaced=s['replaced_routes'],
                   selected_bpw=s['selected_bpw'],nll=s['nll'],ppl=s['ppl'],
                   delta_nll_stock=s['nll']-stats['stock']['nll'],delta_nll_fixed=s['nll']-stats['fixed']['nll'],
                   contrast_arm=reference,delta_nll_contrast=s['nll']-stats[reference]['nll'],
                   top1_correct=s['top1_correct'],changed_stock=s['top1_changed_stock'],
                   changed_fixed=sum(r[4]!=r0[4] for r,r0 in zip(rows,fixed)),
                   prompts_lower_than_fixed=sum(d<0 for d in per_prompt),
                   min_leave_one_out_delta_fixed=min(leave_one_out),max_leave_one_out_delta_fixed=max(leave_one_out),
                   relative_expert_rmse=s['relative_rmse'],low_routes=s.get('low_routes',0),
                   allocation_eighths=s.get('allocation_eighths',''))

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('prefixes',nargs='+',help='output prefix or JSONL file, requires sibling .scores.csv')
    p.add_argument('--expect',choices=GROUPS,help='reject missing or out-of-order arms')
    a=p.parse_args()
    results=[r for path in a.prefixes for r in validate(path,a.expect)]
    w=csv.DictWriter(sys.stdout,fieldnames=list(results[0]))
    w.writeheader()
    w.writerows(results)

if __name__=='__main__':
    main()
