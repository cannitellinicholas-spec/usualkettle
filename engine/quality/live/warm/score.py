import pathlib,sys,statistics as st,json,csv
base=pathlib.Path(__file__).resolve().parent.parent.parent
sys.path.insert(0,str(base))
from check import grade
def score(tag):
 root=pathlib.Path.cwd()
 rows=[];ref={};cols=None
 for spec in ['matched','tuned']:
  items=[json.loads(x)for x in (root/tag/(spec+'.jsonl')).read_text().splitlines()]
  assert len(items)==20
  for warm in [0,1]:
   a=[r for r in items if r['warmed']==warm]
   assert len(a)==10 and len(set((r['arm'],r['case'])for r in a))==10
   assert {r['arm']for r in a}==({1,2} if warm else {0,3})
   exact=0;passes=0
   for r in a:
    assert len(r['tokens'])==r['gen_n']==r['accepted']+r['steps']
    assert r['prompt_n']>128 and r['prefix_s']>0 and r['ttft']>0
    exact+=r['tokens']==ref.setdefault(r['case'],r['tokens'])
    passes+=grade(r['case'],r['text'])=='pass'
   n=sum(r['gen_n']for r in a);t=sum(r['decode_s']for r in a)
   u=sum(r['prefill_s']+r['decode_s']for r in a)
   p=sum(r['prefix_s']for r in a) if warm else 0
   x=dict(build=spec,warm=warm,total=n,decode=round(n/t,4),median_ttft=round(st.median(r['ttft'] for r in a),5),median_prefix_s=round(st.median(r['prefix_s']for r in a),4),median_complete_s=round(st.median(r['prefill_s']+r['decode_s'] for r in a),4),with_prefill=round(n/u,4),with_all_work=round(n/(u+p),4),cases=len(a),exact=exact,passed=passes)
   rows.append(x)
 with (root/tag/'warm.csv').open('w') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
 return rows
if __name__=='__main__':
 for x in score(sys.argv[1]):print(x)
