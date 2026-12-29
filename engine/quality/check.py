"""Evaluate only the requested first function or response. Never run raw completions."""
import ast,csv,json,itertools,sys,resource,subprocess,collections,functools
from pathlib import Path as P
root=P(__file__).resolve().parent
prompts={k:v.replace('\\n','\n') for k,v in (s.split('\t',1)for s in (root/'cases.tsv').read_text().splitlines())}
cases={
'clamp':[((-4,-2,2),-2),((10,3,3),3),((10,2,4),4),((1.25,-1,2),1.25),((0,0,1),0),((-2,-4,-1),-2)],
'dup': [((x,),y)for x,y in [([],None),([1],None),([1,2,1,2],1),([3,1,2,2,1],2),([0,0],0),([-1,2,-1],-1)]],
'unique': [((x,),y)for x,y in [([],[]),([3,1,3,2,1,2],[3,1,2]),([0,-1,0,-1,2],[0,-1,2]),([1],[1])]],
'runs':[((x,),y)for x,y in [([],[]),([1,1,2,1,1],[(1,2),(2,1),(1,2)]),([3],[(3,1)]),([2,2,2],[(2,3)]),([2,1,2],[(2,1),(1,1),(2,1)])]],
'rotate':[((x,n),y)for x,n,y in [([],5,[]),([1,2,3,4],-5,[4,1,2,3]),([1,2,3],7,[2,3,1]),([3,1],0,[3,1]),([1],-1,[1])]],
'edit':[((x,),y) for x,y in [(None,''),(' aBc ','abc'),('',''),('  ',''),(' A B\n','a b')]]}
names=['clamp','first_duplicate','stable_unique','runs','rotated_left','clean']
fns=dict(zip(cases,names))
allowed='Module FunctionDef arguments arg Expr Constant List Tuple Set Name Load Store Subscript Slice IfExp If For Return Assign AugAssign Continue Break Add Sub Mod USub UAdd UnaryOp BinOp BoolOp And Or Not NotIn In Eq NotEq Gt GtE Lt LtE Is IsNot Call Compare Attribute ListComp GeneratorExp comprehension Pass'.split()
import builtins
safe={k:getattr(builtins,k) for k in 'list set tuple len min max enumerate sum reversed sorted dict zip'.split()};safe['groupby']=itertools.groupby
def first_fn(key,body):
 src=prompts[key].split('Corrected function:\n')[-1].split('from itertools import groupby\n')[-1].lstrip('\n')+body
 lines=src.splitlines()
 for i,s in enumerate(lines[1:],1):
  if s and s==s.lstrip() and s[0] not in '])}':lines=lines[:i];break
 tree=ast.parse('\n'.join(lines))
 assert len(tree.body)==1 and tree.body[0].name==fns[key]
 for node in ast.walk(tree):
  if type(node).__name__ not in allowed:raise ValueError(type(node).__name__)
  if isinstance(node,ast.FunctionDef):assert node is tree.body[0] and not node.decorator_list
  if isinstance(node,ast.Name):assert node.id=='_' or not node.id.startswith('_')
  if isinstance(node,ast.Attribute):assert node.attr in ('add','append','strip','lower','count','fromkeys','index')
  if isinstance(node,ast.Call):assert isinstance(node.func,ast.Attribute) or isinstance(node.func,ast.Name) and node.func.id in safe
  if isinstance(node,ast.Constant) and isinstance(node.value,int):assert abs(node.value)<100000
 return tree
def child(key,body):
 resource.setrlimit(resource.RLIMIT_CPU,(1,1))
 try:
  resource.setrlimit(resource.RLIMIT_DATA,(96<<20,96<<20))
 except Exception:pass
 try:
  tree=first_fn(key,body)
  g={'__builtins__':{},**safe};exec(compile(tree,'<bounded function>','exec'),g)
  for args,answer in cases[key]:
   before=repr(args);out=g[fns[key]](*args)
   if repr(args)!=before or out!=answer or (key=='rotate' and out is args[0]) or isinstance(out,bool) or type(out)!=type(answer):return 'incorrect'
  return 'pass'
 except Exception as e:return type(e).__name__
@functools.lru_cache(None)
def grade(key,body):
 if key=='json':
  try:
   pairs=json.loads('{"name":"'+body.split('\n')[0],object_pairs_hook=lambda a:a)
   good=(len(pairs)==3 and dict(pairs)=={'name':'cedar','count':17,'active':False} and dict(pairs)['active'] is False and type(dict(pairs)['count']) is int)
   return 'pass' if good else 'wrong-fields'
  except Exception:return 'invalid-json'
 if key=='copy':
  response='alpha = sum('+body
  return 'pass' if '\n'.join(response.splitlines()[:3])=='\n'.join(prompts[key].splitlines()[1:4]) else 'copy-change'
 assert key in cases
 try:
  proc=subprocess.run([sys.executable,'-I','-S',__file__,'child',key],input=body,text=True,capture_output=True,timeout=2)
  return proc.stdout.strip() if proc.returncode==0 else 'guard-rejected'
 except subprocess.TimeoutExpired:return 'timeout'
def check():
 answers=['min(hi, max(lo,x))','if x in seen:\n            return x\n        seen.add(x)\n    return None','if x not in result:\n            result.append(x)\n    return result','[(k,len(list(g))) for k,g in groupby(values)]','values[n:]+values[:n]',"item is None:\n        return ''\n    return item.strip().lower()"]
 for k,a in zip(cases,answers):
  assert grade(k,a)=='pass',(k,a,grade(k,a))
  assert grade(k,'None')!='pass'
 assert grade('edit',"__import__('sys'):\n        pass")!='pass'
 assert grade('json','cedar","count":17,"active":false}')=='pass'
 assert grade('json','cedar","count":17,"active":0}')!='pass'
 assert grade('copy','x * x for x in values)\nbeta = sum(x * x for x in inputs)\ngamma = sum(x * x for x in targets)')=='pass'
 assert grade('copy','1 * 1 for x in values)')!='pass'
 print('checker fixtures pass')
if __name__=='__main__':
 if sys.argv[1:2]==['child']:print(child(sys.argv[2],sys.stdin.read()))
 else:check()
