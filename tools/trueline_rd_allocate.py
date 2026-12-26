#!/usr/bin/env python3
"""TrueLine rate-distortion reference. Python >=3.10, NumPy, SciPy >=1.9.
No arguments: print synthetic A, B-core, and B-resident planning scenarios.
--manifest file.json: one group per independently packable unit.
--exact: exponential rational Pareto DP for small instances, not large sweeps.
"""
import argparse
import itertools
import json
import math
from collections import Counter, defaultdict
from fractions import Fraction as F
from pathlib import Path

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, milp, minimize
from scipy.sparse import csc_matrix

GIB = 1 << 30
CAP = 21 * GIB // 2
TOTAL = 27 * GIB // 2
PATTERN = "MEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEM*EMEMEMEM*EMEMEMEME"


def waterfill(n, a, bits, lo=0., hi=9.):
    """min sum a_i 2^(-2b_i); budget is variable bits, not bytes."""
    n, a, lo, hi = np.broadcast_arrays(*[np.asarray(v, float) for v in (n,a,lo,hi)])
    if not all(np.isfinite(v).all() for v in (n,a,lo,hi,bits)) or (
            (n <= 0) | (a <= 0) | (lo > hi)).any() or bits < np.sum(n*lo):
        raise ValueError("invalid or infeasible continuous instance")
    if bits >= np.sum(n*hi):
        return hi.copy(), 0.
    z = np.log2(2*np.log(2)*a/n)
    left, right = np.min(z-2*hi), np.max(z-2*lo)
    for _ in range(100):
        t = (left+right)/2
        if np.sum(n*np.clip((z-t)/2,lo,hi)) > bits:
            left = t
        else:
            right = t
    return np.clip((z-right)/2,lo,hi), float(2.**right)


def metric(x, h):
    x,h = np.asarray(x,float),np.asarray(h,float)
    if x.ndim != 1 or x.shape != h.shape or not x.size or not (
            np.isfinite(x).all() and np.isfinite(h).all() and (h>=0).all()):
        raise ValueError("need finite vector and matching nonnegative diagonal")
    return x,h


def precondition(w, h, s):
    """Return scaled weight row and matched diagonal. Feed activations x/s."""
    w,h = metric(w,h)
    s = np.asarray(s,float)
    if s.shape != w.shape or not (np.isfinite(s) & (s>0)).all():
        raise ValueError("bad scale")
    return w*s, h/s**2


KQ = np.array([5,-57,41,-21,21,-41,57,-5],float)


def kq3c64(x,h):
    """Search the global minimum over all finite nonnegative binary16 scales.
    Within each nearest-code interval test the two floats bracketing its LS fit.
    Returns (cost, scale, 64 stored codes), before R8K4 transposition.
    """
    x,h = metric(x,h)
    if len(x)!=64:
        raise ValueError("one KQ3C block required")
    cuts = np.unique(np.clip(np.r_[0., (np.abs(x[:,None])/[13,31,49]).ravel(),65504.],0,65504))
    scales = (cuts[1:]+cuts[:-1])/2
    q = KQ[np.argmin(abs(x[None,:,None]-scales[:,None,None]*KQ),axis=2)]
    if not h.any():
        return 0.,0.,np.zeros(64,dtype=np.uint8)
    target = np.clip((q@(x*h))/((q*q)@h),cuts[:-1],cuts[1:])
    # Bit patterns of positive finite halfs are in numerical order.
    ids = np.unique(np.clip(target.astype(np.float16).view(np.uint16).astype(int)[:,None]
                            + [-1,0,1],0,0x7bff))
    s = ids.astype(np.uint16).view(np.float16).astype(float)
    c = np.argmin(abs(x[None,:,None]-s[:,None,None]*KQ),axis=2)
    loss = (x-s[:,None]*KQ[c])**2 @ h
    i = loss.argmin()
    return float(loss[i]),float(s[i]),c[i].astype(np.uint8)


def e8_wagner(x,h,scale=1.):
    """Exact diagonal CVP for unbounded E8, NOT an arbitrary finite shaping."""
    x,h = metric(x,h)
    if x.size!=8 or not 0<scale<math.inf:
        raise ValueError("E8 dimension or scale")
    candidates = []
    for offset in (0.,.5):
        y = x/scale-offset
        u = np.rint(y)
        if int(sum(u))%2:
            residual = y-u
            j = np.argmin(h*(1-2*abs(residual)))
            u[j] += 1 if residual[j]>=0 else -1
        v = scale*(u+offset)
        candidates.append((float(h@((x-v)**2)),v))
    return min(candidates,key=lambda t:t[0])


def finite_e8(x,h,book,scale=1.):
    """Exhaustive legal-book oracle, rows in actual wire-code order."""
    x,h=metric(x,h)
    book=np.asarray(book,float)
    if x.size!=8 or book.ndim!=2 or book.shape[1]!=8 or not len(book) or (
            not np.isfinite(book).all() or not 0<scale<math.inf):
        raise ValueError("bad book or scale")
    d = (x-scale*book)**2 @ h
    j = d.argmin()
    return float(d[j]),int(j)


E = np.arange(1024).reshape(4,256)
Z = (405*E)&1023
LEVELS = np.array([-87,-66,-52,-40,-30,-21,-12,-4,4,12,21,30,40,52,66,87])
BOOK = LEVELS[(Z^(Z>>4)^(Z>>6))&15]/32.
MULT = np.array([3,4,5,6,7,8,11,16])/8.


def viterbi(x,h,s):
    """256 states, four incoming edges per state, reset zero, free end."""
    x,h=metric(x,h)
    prev=np.full(256,np.inf)
    prev[0]=0.
    back=[]
    for t,ht in zip(x,h):
        cost=prev[E>>2]+ht*(t-s*BOOK)**2
        back.append(cost.argmin(axis=0))
        prev=cost.min(axis=0)
    j=int(prev.argmin())
    val=float(prev[j])
    symbols=[]
    for p in reversed(back):
        symbols.append(j&3)
        j=(j+256*int(p[j]))>>2
    return val,np.array(symbols[::-1],np.uint8)


def tc64(x,h,rms):
    """Inputs already in coding coordinates. rms = stored whole-row anchor."""
    x,h=metric(x,h)
    if len(x)!=64 or not 0<=rms<=65504:
        raise ValueError("bad TC block or anchor")
    anchor=float(np.float16(rms))
    if rms and not anchor:
        raise ValueError("rescale row before FP16 underflow")
    def candidate(i):
        cost,c=viterbi(x,h,anchor*MULT[i])
        return cost,i,bytes((c.reshape(-1,4)@np.array([64,16,4,1],np.uint8)).tolist())
    return min(map(candidate,range(8)),key=lambda t:t[0])


def payloads(rows,k):
    """Planning layouts only. A real manifest must give actual serialized bytes."""
    out={}
    for fmt,g,b in [('Q8_0',32,34),('Q6_K',256,210),('KQ3C_64_R8K4',64,26),
                    ('KVQ4D',64,20),('KLAT128',128,34),('KLAT64',64,18),
                    ('KQ2_128S_R8K4',128,34)]:
        if k%g==0 and ('R8K4' not in fmt or rows%8==0):
            out[fmt]=rows*(k//g)*b
    if k%64==0:
        g=k//64
        out['TC64-3']=rows*(2+(3*g+7)//8+16*g)
    # Hypothetical packing: each row, 5 trits/byte, FP16 scale per <=180.
    out['ternary']=rows*((k+4)//5+2*((k+179)//180))
    return out


def uint(x):
    if type(x) is not int or x<0:
        raise ValueError("expected a nonnegative integer byte count or width")
    return x


def rational(x):
    f=F(str(x))
    if f<0:
        raise ValueError("negative cost or weight")
    return f


def pareto(groups,budget,limit=200000):
    """Exact by rational arithmetic and dominance. Stop rather than approximate."""
    frontier={0:(F(0),())}
    for options in groups:
        new={}
        for used,(cost,prefix) in frontier.items():
            for j,(b,d) in enumerate(options):
                u=used+b
                if u<=budget and (u not in new or cost+d<new[u][0]):
                    new[u]=(cost+d,prefix+(j,))
                    if len(new)>limit:
                        raise MemoryError("DP limit; use MILP")
        frontier={}
        best=None
        for u in sorted(new):
            if best is None or new[u][0]<best:
                frontier[u]=new[u]
                best=new[u][0]
    return min(frontier.values())[1]


def allocate(spec,budget,exact=False,gap=0.):
    fixed=uint(spec.get("fixed_bytes",0))
    runtime=uint(spec["runtime_bytes"]) if "runtime_bytes" in spec else None
    ceiling=min(uint(budget),TOTAL-runtime) if runtime is not None else budget
    if not spec["groups"]:
        raise ValueError("empty manifest")
    names=set()
    groups=[]
    bysig=defaultdict(list)
    options=[]
    for i,g in enumerate(spec["groups"]):
        if g["name"] in names:
            raise ValueError("duplicate group")
        names.add(g["name"])
        k=uint(g["width"])
        if not k:
            raise ValueError("zero width")
        w=rational(g.get("weight",1))
        valid=[o for o in g["options"] if o["format"]!="Q6_K" or k%256==0]
        if not valid or len(set(o["format"] for o in valid))!=len(valid):
            raise ValueError("missing or duplicate legal option: "+g["name"])
        sig=tuple((uint(o["bytes"]),w*rational(o["D"])) for o in valid)
        groups.append(sig)
        bysig[sig].append(i)
        options.append(valid)
    minimum=fixed+sum(min(b for b,d in g) for g in groups)
    if minimum>ceiling:
        return dict(status="infeasible",min_bytes=minimum,budget=budget,ceiling=ceiling)
    if exact:
        pick=pareto(groups,ceiling-fixed)
        achieved=0.
    else:
        # Identical (byte,cost) menus admit exactly equivalent integer counts.
        row=[];col=[];data=[];obj=[];sizes=[];counts=[];bounds=[]
        for i,(sig,indices) in enumerate(bysig.items()):
            counts.append(len(indices))
            base=min(d for b,d in sig)
            for b,d in sig:
                row.append(i);col.append(len(obj));data.append(1.)
                obj.append(float(d-base));sizes.append(b)
                bounds.append(len(indices))
        unit=math.gcd(*sizes) or 1
        A=csc_matrix((data,(row,col)),shape=(len(counts),len(obj)))
        cons=[LinearConstraint(A,counts,counts),
              LinearConstraint(np.array(sizes)//unit,-np.inf,(ceiling-fixed)//unit)]
        c=np.array(obj)
        if max(c)>0:
            c=c/max(c)*1e5
        ans=milp(c,integrality=1,bounds=Bounds(0,bounds),constraints=cons,
                 options={'mip_rel_gap':gap})
        if not ans.success:
            raise RuntimeError(ans.message)
        v=np.rint(ans.x).astype(int)
        if np.max(abs(ans.x-v))>1e-5 or (v<0).any() or not np.array_equal(A@v,counts):
            raise RuntimeError("failed integrality check")
        achieved=float(ans.mip_gap or 0.)
        pick=[None]*len(groups)
        p=0
        for sig,indices in bysig.items():
            for i,j in zip(indices,np.repeat(np.arange(len(sig)),v[p:p+len(sig)]),strict=True):
                pick[i]=int(j)
            p+=len(sig)
    used=fixed+sum(g[j][0] for g,j in zip(groups,pick))
    if used>ceiling:
        raise RuntimeError("integer byte check failed")
    cost=sum(g[j][1] for g,j in zip(groups,pick))
    result=dict(status="rational-DP" if exact else "MILP",budget=budget,
                used_bytes=used,slack_bytes=ceiling-used,objective=float(cost),
                objective_fraction=str(cost),mip_gap=achieved,
                weight_cap_ok=used<=CAP,total_cap_ok=None if runtime is None else used+runtime<=TOTAL,
                plan={g["name"]:options[i][j]["format"] for i,(g,j) in
                      enumerate(zip(spec["groups"],pick))})
    return result


def scenario(model):
    """Not checkpoint calibration. One format per layer/projection (all experts)."""
    a=model=="A"
    if model not in ("A","B","B-resident"):
        raise ValueError("unknown model")
    d,v,e,k,f,shared=(2688,131072,128,6,1856,3712) if a else (2048,248320,256,8,512,512)
    pattern=PATTERN if a else 'GGG*'*10
    groups=[]
    def add(label,m,n,importance=1.,activity=1.,copies=1):
        num=m*n*copies
        opts=[]
        for fmt,b in payloads(m,n).items():
            bpw=8*b/(m*n)
            # Same smooth surrogate for all codecs, not a quality ranking.
            D=10**(-1.042)*2**(-2*(bpw-2.055))
            opts.append(dict(format=fmt,bytes=b*copies,D=round(D,12)))
        groups.append(dict(name=prefix+label,width=n,weight=round(num*activity*importance,6),
                           count=num,activity=activity,options=opts))
    prefix="global."
    add("embd",v,d,1.,1/v)
    add("head",v,d,1.5)
    if model=="B-resident":
        add("ngram",160003584,128,1.,16/160003584)
    for l,kind in enumerate(pattern):
        edge=l<3 or l>=len(pattern)-3
        prefix=f"{l:02d}."+("edge." if edge else "middle.")
        u=1.5 if edge else 1.
        if kind=='E' or not a:
            add("router",e,d,4*u)
            for name,t,rep,act in [('routed',f,e,k/e),('shared',shared,1,1.)]:
                if not a:
                    add(name+".gate",t,d,1.25*u,act,rep)
                add(name+".up",t,d,u,act,rep)
                add(name+".down",d,t,1.5*u,act,rep)
        if kind=='*':
            for p,m,n in [('q',4096 if a else 8192,d),('k',256 if a else 512,d),
                          ('v',256 if a else 512,d),('o',d,4096)]:
                add('attn.'+p,m,n,2*u)
            if not a:
                add('index',640,d,2*u)
        if kind=='M':
            add('ssm.in',10304,d,2*u)
            add('ssm.out',d,4096,2*u)
        if kind=='G':
            for p,m in [('qkv',8192),('z',4096),('a',32),('b',32)]:
                add('gdn.'+p,m,d,2*u)
            add('gdn.out',d,4096,2*u)
        if not a:
            for p in ('attn','mlp'):
                add(p+'.hc.down',256,8192,u)
                add(p+'.hc.up',8192,256,u)
            if l==1:
                add('ple.key',8192,d,u)
                add('ple.value',d,d,u)
    if not a:
        prefix="global."
        add("hc.down",256,8192)
        add("hc.up",8192,256)
    return dict(groups=groups,fixed_bytes=(16 if a else 64)<<20,
                scope="synthetic "+model+("; no MTP/vision" if not a else "")+
                      ("; n-gram backing outside RAM" if model=="B" else ""))


def sweep(model,gap=0.):
    spec=scenario(model)
    groups=spec["groups"]
    signal=sum(g["weight"] for g in groups)
    for gib in (8.5,9.5,10.5,12.):
        r=allocate(spec,int(gib*GIB),gap=gap)
        r.update(model=model,scope=spec["scope"],gib=gib)
        if "plan" in r:
            active=0.
            mix=Counter()
            for g in groups:
                fmt=r["plan"][g["name"]]
                b=next(o["bytes"] for o in g["options"] if o["format"]==fmt)
                active+=g["activity"]*b
                mix[fmt]+=b
            D=r["objective"]/signal
            r.update(mix_bytes=dict(mix),active_bytes=active,proxy_D=D,
                     proxy_db=-10*math.log10(D),ppl_ratio_if_beta1=math.exp(D),
                     stream_tps=[b*1e9/active for b in (33.36,35.96)])
        yield r


def tests():
    rng=np.random.default_rng(41)
    n=np.array([2.,3.,5.,7.]);a=np.array([.25,4.,30.,250.])
    b,lam=waterfill(n,a,52,1,4)
    check=minimize(lambda t:a@np.exp2(-2*t),np.full(4,2.),method='SLSQP',
                   bounds=[(1,4)]*4,constraints={'type':'ineq','fun':lambda t:52-n@t},
                   options={'ftol':1e-13,'maxiter':500})
    assert check.success and abs(n@b-52)<1e-9 and np.max(abs(b-check.x))<1e-5
    print("KKT vs SLSQP: max |db|",np.max(abs(b-check.x)),"lambda",lam)
    for trial in range(24):
        gs=[dict(name=str(i),width=256,weight=int(rng.integers(1,10)),
                 options=[dict(format=str(j),bytes=int(rng.integers(1,30)),
                               D=int(rng.integers(0,100))) for j in range(3)]) for i in range(5)]
        spec=dict(groups=gs,fixed_bytes=13)
        B=13+sum(min(o['bytes'] for o in g['options']) for g in gs)+20
        ref=min(sum(g['weight']*o['D'] for g,o in zip(gs,c)) for c in
                itertools.product(*(g['options'] for g in gs)) if 13+sum(o['bytes'] for o in c)<=B)
        assert ref==allocate(spec,B)['objective']==allocate(spec,B,True)['objective']
    assert allocate(spec,1)['status']=='infeasible'
    spec=dict(groups=[dict(name="test",width=1856,options=[
        dict(format="Q6_K",bytes=1,D=0),dict(format="lo",bytes=1,D=4),
        dict(format="mid",bytes=2,D=3),dict(format="hi",bytes=3,D=0)])])
    assert allocate(spec,2)["plan"]=={"test":"mid"}
    spec["runtime_bytes"]=TOTAL-1
    assert allocate(spec,2)["plan"]=={"test":"lo"}
    assert 'Q6_K' not in payloads(2688,1856) and 'KLAT128' not in payloads(2688,1856)
    assert payloads(1,1856)['TC64-3']==477 and payloads(1,2688)['TC64-3']==690
    assert sum(g["count"] for g in scenario('A')['groups'])==31576989696
    assert sum(g["count"] for g in scenario('B')['groups'])==35033186304
    assert allocate(scenario("B-resident"),CAP)["min_bytes"]==11982654464
    print("24 MILP + rational DP vs enumeration checks; sizes/infeasibility OK")
    for _ in range(3):
        x=rng.laplace(size=64);h=rng.lognormal(size=64)
        d,s,c=kq3c64(x,h)
        assert np.isclose(h@((x-s*KQ[c])**2),d)
        hs=np.arange(0x7c00,dtype=np.uint16).view(np.float16).astype(float)
        oracle=min(float(np.min(np.min((x[None,:,None]-z[:,None,None]*KQ)**2,axis=2)@h))
                   for z in np.array_split(hs,32))
        assert abs(d-oracle)<1e-9
    print("3 KQ3C blocks vs all 31744 finite nonnegative half scales OK")
    grid=np.array(list(itertools.product([0,1],repeat=8)),float)
    for _ in range(100):
        x=rng.normal(size=8);h=rng.lognormal(size=8)
        cand=[]
        for offset in [0.,.5]:
            t=np.floor(x-offset)+grid
            cand.extend(t[t.sum(1)%2==0]+offset)
        assert abs(finite_e8(x,h,cand)[0]-e8_wagner(x,h)[0])<1e-9
    print("100 weighted E8 vs parity enumeration checks OK")
    for _ in range(4):
        x=rng.normal(size=6);h=rng.lognormal(size=6)
        def err(c,s=1.):
            e=0;loss=0.
            for y,w,k in zip(x,h,c):
                e=((e<<2)+int(k))&1023
                z=(405*e)&1023
                loss+=w*(y-s*LEVELS[(z^(z>>4)^(z>>6))&15]/32)**2
            return loss
        v,c=viterbi(x,h,1.)
        assert abs(v-min(map(err,itertools.product(range(4),repeat=6))))<1e-9
        assert abs(v-err(c))<1e-9
        x=rng.normal(size=64);h=rng.lognormal(size=64)
        val,i,p=tc64(x,h,1.)
        assert abs(val-err([(byte>>j)&3 for byte in p for j in (6,4,2,0)],MULT[i]))<1e-9
        s=np.sqrt(h);y,g=precondition(x,h,s)
        assert np.allclose(g,1) and np.allclose(y/s,x)
    print("4 TC exhaustive 4^6 and 4 packed 64-step traceback checks; scaling OK")
    print("PASS numpy",np.__version__,"scipy",scipy.__version__)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    tasks=ap.add_mutually_exclusive_group()
    tasks.add_argument('--self-test',action='store_true')
    tasks.add_argument('--manifest',type=Path)
    tasks.add_argument('--template',choices=['A','B','B-resident'])
    ap.add_argument('--budget-gib',default='10.5')
    ap.add_argument('--exact',action='store_true')
    ap.add_argument('--gap',type=float)
    ap.add_argument('--out',type=Path,help="write full JSON, refuses overwrite")
    args=ap.parse_args()
    if args.self_test:
        tests()
        return
    if args.manifest:
        spec=json.loads(args.manifest.read_text(),parse_float=str)
        budget=int(rational(args.budget_gib)*GIB)
        if budget>CAP:
            ap.error("real manifests capped at 10.5 GiB; 12 GiB is scenario-only")
        data=allocate(spec,budget,args.exact,args.gap or 0.)
    elif args.template:
        data=scenario(args.template)
    else:
        if args.exact:
            ap.error("--exact requires a small --manifest")
        data=[r for m in ('A','B','B-resident') for r in sweep(m,args.gap or 0.)]
        for r in data:
            if 'plan' not in r:
                print(r)
                continue
            print("%s %4.1f GiB used=%d dB=%.5f ratio=%.6f active_MB=%.4f t/s=%.3f..%.3f gap=%.3g" %
                  (r['model'],r['gib'],r['used_bytes'],r['proxy_db'],r['ppl_ratio_if_beta1'],
                   r['active_bytes']/1e6,*r['stream_tps'],r['mip_gap']))
        if not args.out:
            return
    if args.out:
        with args.out.open("x") as f:
            json.dump(data,f,indent=2,allow_nan=False)
    else:
        print(json.dumps(data,indent=2,allow_nan=False))


if __name__=='__main__':
    main()
