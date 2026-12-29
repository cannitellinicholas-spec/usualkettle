"""Calculate the original UK-207 comparison and the 6P control from raw timing CSV files."""
import csv,sys,statistics,math
from pathlib import Path

def rows(name):
 with (Path(sys.argv[1])/name).open() as f:return list(csv.DictReader(f))
def compare(raw,field,ref,candidate,windows,repeats,modes,check):
 times={}
 for r in raw:
  k=(int(r['mode']),int(r['window']),int(r['rep']))
  if k in times or r[check]!='1' or r['placement_ok']!='1':raise ValueError('duplicate, misplaced or mismatched result')
  t=float(r[field])
  if not math.isfinite(t) or t<=0:raise ValueError('invalid time')
  times[k]=t
 if set(times)!={(m,w,i)for m in range(modes) for w in range(1,windows+1)for i in range(repeats)}:raise ValueError('incomplete crossover')
 gains=[t/times[candidate,w,i]for (m,w,i),t in times.items()if m==ref]
 return f"{statistics.median(gains):.4f}x ({sum(g>1 for g in gains)}/{len(gains)})"
if __name__=='__main__':
 print('Products, calibrated vs 1.98',compare(rows('heldout.csv'),'us',1,2,3,12,4,'exact_grouped'))
 if (Path(sys.argv[1])/'ffn.csv').exists():
  f=rows('ffn.csv')
  if len(f)!=924:raise ValueError('incomplete FFN data')
  for route in ('0','1'):
   selected=[r for r in f if r['route']==route]
   for a,b,title in [(1,2,'calibrated vs 1.98'),(1,4,'dynamic vs 1.98'),(5,6,'6P dynamic vs 6P equal')]:
    print('FFN',('recorded','fresh')[int(route)],title,compare(selected,'total_us',a,b,11,6,7,'serial_exact'))
