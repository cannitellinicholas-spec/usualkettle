"""Produce deterministic, per-layer selections. Only fit observations influence ranks."""
import csv,json,random,hashlib
from collections import Counter,defaultdict
from pathlib import Path as P
def directory(key):
 return json.loads(next(P('dirs').glob('*'+key+'*.json')).read_text())
def main():
 base=directory('fixed'); donor=directory('all-e8')
 a,b=base['tensors'],donor['tensors']
 assert set(a)==set(b)
 ranks=[Counter() for i in range(40)]
 seen=set()
 for r in csv.DictReader(open('r01/fixed.routes.csv')):
  if r['split']!='fit': continue
  l,e=int(r['layer']),int(r['expert'])
  key=(r['prompt'],r['token'],l,e)
  assert key not in seen and 0<=l<40 and 0<=e<256
  seen.add(key)
  ranks[l][e]+=1
 assert len(seen)==json.load(open('r01/fixed.json'))['fit']['positions']*40*8
 p=P('maps');p.mkdir(exist_ok=True)
 for name,count,fields in [('all',256,'ugd'),('hot16',16,'ugd'),('hot32',32,'ugd'),('hot64',64,'ugd'),('hot96',96,'ugd'),('hot128',128,'ugd'),('cold64',64,'ugd'),('rand64',64,'ugd'),('up64',64,'ug'),('down64',64,'d'),('up128',128,'ug'),('gate64',64,'g')]:
  lines=[f"UK126v1 {donor['size']}"]
  for l in range(40):
   ids=sorted(range(256),key=lambda e:(-ranks[l][e],e))
   if name.startswith('cold'):ids=ids[::-1]
   if name.startswith('rand'):random.Random(1729+l).shuffle(ids)
   for f in ('gate','up','down'):
    if f[0] not in fields: continue
    n=f'blk.{l}.ffn_{f}_exps.weight'
    (K,N,E,D),typ,off,size=b[n]
    assert (K,N,E,D) in ((512,2048,256,1),(2048,512,256,1)) and typ==148 and size==K*N*E*34//128 and size+off<=donor['size']
    assert a[n][1]==144 and a[n][0]==b[n][0]
    lines.append(' '.join(map(str,[n,K,N,E,off,*sorted(ids[:count])])))
  s='\n'.join(lines)+'\n';dest=p/(name+'.map')
  if dest.exists():assert dest.read_text()==s
  else:dest.write_text(s)
  print(name,len(lines)-1,hashlib.sha256(s.encode()).hexdigest())
if __name__=='__main__':main()
