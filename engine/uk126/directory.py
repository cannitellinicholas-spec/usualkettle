import ctypes as c,json,os,pathlib,hashlib
from pathlib import Path
lib=c.CDLL(str((Path('bin')/'libggml-base.so').resolve()))
class Params(c.Structure):
 _fields_=[('no_alloc',c.c_bool),('ctx',c.c_void_p)]
def fn(name,T,*args):
 f=getattr(lib,name);f.argtypes=list(args);f.restype=T;return f
P=c.c_void_p;I=c.c_int64
def parse(path):
 a=fn('gguf_init_from_file',P,c.c_char_p,Params)(bytes(path),Params(True,None))
 assert a
 base=fn('gguf_get_data_offset',c.c_size_t,P)(a)
 d={}
 for i in range(fn('gguf_get_n_tensors',I,P)(a)):
  def t(s,typ):return fn('gguf_get_tensor_'+s,typ,P,I)(a,i)
  n=t('name',c.c_char_p).decode()
  d[n]=[t('ne',c.POINTER(I))[:4],t('type',c.c_int),base+t('offset',I),t('size',I)]
  assert d[n][2]+d[n][3]<=path.stat().st_size
 fn('gguf_free',None,P)(a)
 return {'file':path.name,'size':path.stat().st_size,'tensors':d}
if __name__=='__main__':
 root=Path.home()/'models/kat-coder-mtp'
 for path in sorted(root.glob('*.gguf')):
  d=parse(path);print(path.name,d['tensors']['blk.0.ffn_down_exps.weight'],d['tensors']['blk.0.ffn_up_exps.weight'])
  Path(path.stem+'.directory.json').write_text(json.dumps(d,sort_keys=True))
