#!/usr/bin/env python3
"""UK-124 through UK-140. Replay KAT-Coder route IDs. No simulated statistic is a throughput result."""
import argparse, csv, json, hashlib
from collections import Counter
from pathlib import Path
from statistics import mean

STRIDE=2048*512*26//64  # one real KQ3S_64 gate/up/down slab
SLAB=3*STRIDE
PAGE=2**21
def need(ok,msg):
    if not ok: raise ValueError(msg)

def load(prefix):
    spec=json.loads(Path(str(prefix)+'.json').read_text())
    L,E,K=spec['n_layer'],spec['n_expert'],spec['top_k']
    need(spec['mode']=='trace' and (L,E,K)==(40,256,8),'requires a complete KAT trace')
    p=Path(str(prefix)+'.routes.csv')
    tables={'fit':{},'holdout':{}}
    with p.open() as f:
        it=csv.reader(f)
        need(next(it)==['split','prompt','token','layer','rank','expert'],'bad header')
        for split,pi,ti,l,k,e in it:
            pi,ti,l,k,e=map(int,[pi,ti,l,k,e])
            need(pi>=0 and ti>=0 and 0<=l<L and 0<=e<E,'range')
            seq=tables[split].setdefault(pi,[])
            if len(seq)==ti: seq.append([[] for j in range(L)])
            need(ti<len(seq),'gap')
            line=seq[ti][l]
            need(k==len(line) and k<K and e not in line,'bad ranks')
            line.append(e)
    need(not (tables['fit'].keys() & tables['holdout'].keys()),'prompt overlap')
    for split,ds in tables.items():
        need(sum(map(len,ds.values()))==spec[split]['positions']>0,'position mismatch')
        need(all(len(row)==K for s in ds.values() for token in s for row in token),'bad layers')
    return L,E,K,tables,hashlib.sha256(p.read_bytes()).hexdigest()

def makespan(work,n=4):
    ends=[0]*n
    for cost in work:
        i=ends.index(min(ends));ends[i]+=cost
    return max(ends)

def pages(rows):
    result=set()
    for index in rows:
        start=index*STRIDE
        result.update(range(start//PAGE,(start+STRIDE-1)//PAGE+1))
    return len(result)

def replay(L,E,K,tables):
    counts={key:[Counter(e for seq in d.values() for t in seq for e in t[l]) for l in range(L)] for key,d in tables.items()}
    order={key:[sorted(range(E),key=lambda e:(-cnt[e],e)) for cnt in lst] for key,lst in counts.items()}
    perm=[{e:i for i,e in enumerate(row)} for row in order['fit']]
    hold=tables['holdout']
    total=sum(map(len,hold.values()))*L*K
    def coverage(training,n):
        return sum(counts['holdout'][l][e] for l,row in enumerate(order[training]) for e in row[:n])/total
    tiers={}
    for n in (16,32,64,128):
        h=coverage('fit',n)
        prompt_hit={p:sum(perm[l][e]<n for t in seq for l,ids in enumerate(t) for e in ids)/(len(seq)*L*K) for p,seq in hold.items()}
        layer_hit=[sum(counts['holdout'][l][e] for e in row[:n]) / (total/L) for l,row in enumerate(order['fit'])]
        tiers[n]={'prompt_hit':prompt_hit,'layer_hit_min':min(layer_hit),'layer_hit_max':max(layer_hit),'holdout_hit':h,'oracle_hit':coverage('holdout',n),'uniform_hit':n/E,
           'top_set_retention':mean(len(set(a[:n])&set(b[:n]))/n for a,b in zip(order['fit'],order['holdout'])),
           'ideal_stream_bpw':3.25-1.125*h,'ideal_stream_bytes_saved_fraction':1.125*h/3.25,
           'ideal_storage_saved_fraction':1.125*n/E/3.25}
    global_counts={s:Counter({(l,e):c for l,ct in enumerate(v) for e,c in ct.items()}) for s,v in counts.items()}
    pin={}
    for cap in (20,36,68):
        n=cap*2**20//SLAB
        pin[cap]={'slabs':n}
        for split in tables:
            hot=global_counts[split].most_common(n)
            pin[cap][split+'_selected_hit_fraction']=sum(global_counts['holdout'][z] for z,c in hot)/total
    def adjacent(seq,lag):
        return [len(set(x)&set(y))/K for u,v in zip(seq,seq[lag:]) for x,y in zip(u,v)]
    lags={lag:mean(values) for lag in (1,2,4,8,16) if (values:=[x for s in hold.values() for x in adjacent(s,lag)])}
    within=[len(set(u)&set(v))/K for s in hold.values() for t in s for u,v in zip(t,t[1:])]
    # Predict each layer's selected experts from the previous token at this
    # layer supplemented with top fitted experts in the same layer.
    predict={}
    for budget in (4,8,16):
        hit=0; den=0
        for seq in hold.values():
            for last,cur in zip(seq,seq[1:]):
                for l in range(L):
                    pred=last[l][:budget]
                    if len(pred)<budget:
                        pred.extend([e for e in order['fit'][l][:budget] if e not in pred][:budget-len(pred)])
                    hit+=len(set(pred)&set(cur[l]));den+=K
        if den:
            predict[budget]={'recall':hit/den,'precision':hit*K/(den*budget),
             'wasted_prefetch_over_required':budget/K-hit/den}
    static=[len(set(t[l])&set(order['fit'][l][:K]))/K for s in hold.values() for t in s for l in range(1,L)]
    batches={}
    for width in (2,3,4,8,16,32):
        sums=Counter()
        for seq in hold.values():
            for i in range(0,len(seq)-width+1,width):
                for l,group in enumerate(zip(*seq[i:i+width])):
                    cnt=Counter(e for tok in group for e in tok)
                    sums['groups']+=1
                    sums['assignments']+=width*K
                    sums['distinct']+=len(cnt)
                    sums['tail_2']+=sum(v%4==2 for v in cnt.values())
                    sums['tail_3']+=sum(v%4==3 for v in cnt.values())
                    sums['naive_reads']+=sum(v//4+v%4 for v in cnt.values())
                    sums['packed_reads']+=sum((v+3)//4 for v in cnt.values())
                    for cut in (4,6):
                        retained={e for tok in group for e in tok[:cut]}
                        sums['union_k'+str(cut)]+=len(retained)
                        sums['rescued_k'+str(cut)]+=sum(cnt[e] for e in retained)-width*cut
                    sums['original_pages']+=pages(cnt)
                    sums['ranked_pages']+=pages(perm[l][e] for e in cnt)
                    costs=list(cnt.values())
                    sums['first_seen_makespan']+=makespan(costs)
                    sums['lpt_makespan']+=makespan(sorted(costs,reverse=True))
                    sums['perfect_lower_bound']+=max(max(costs),(width*K+3)//4)
        if not sums['groups']:continue
        batches[width]={**sums,
          'mean_union':sums['distinct']/sums['groups'],
          'extra_tile_read_savings_fraction':1-sums['packed_reads']/sums['naive_reads'],
          'lossless_dedup_fraction':1-sums['distinct']/sums['assignments'],
          'rank_sort_page_change':sums['ranked_pages']/sums['original_pages']-1,
          'lpt_makespan_change':sums['lpt_makespan']/sums['first_seen_makespan']-1}
    share=1/(K+1)  # one shared expert the size of one routed expert
    return {'fit_positions':sum(map(len,tables['fit'].values())),'heldout_positions':total//L//K,
      'UK-124/125/127/129/130/137':batches,
      'UK-126':tiers,
      'UK-127':{'traffic_bpw_rank_16_64':3.25*coverage('fit',16)+2.5*(coverage('fit',64)-coverage('fit',16))+2.125*(1-coverage('fit',64))},
      'UK-128':pin,
      'UK-131/138':{'holdout_lag_overlap':lags,'uniform_independent_expected':K/E},
      'UK-132/133/134':'ReLU-squared skipped. KAT-Coder uses SwiGLU.',
      'UK-135':'Cannot infer within-expert activation magnitudes from routing IDs.',
      'UK-136':{'ideal_equal_cost_shared_expert_fraction':share,'ideal_expert_only_speedup':1/(1-share)},
      'UK-139':{'rank_5_to_8_e8_ideal_bpw':(3.25+2.125)/2,'actual_gate_weights_available':False},
      'UK-140':{'prior_token_plus_fit':predict,'prior_layer_same_id_hit':mean(within),'fit_most_frequent_hit':mean(static)}}

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('prefix')
    args=ap.parse_args()
    l,e,k,tables,digest=load(args.prefix)
    print(json.dumps({'scope':'Held-out route replay, synthetic cost models only. No quality or runtime speed claim.', 'input_sha256':digest,**replay(l,e,k,tables)},indent=2,allow_nan=False))
