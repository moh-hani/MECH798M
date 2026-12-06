"""Read a PyTorch checkpoint (zip + pickle) without PyTorch and write V6_PINN_weights.npz
(same format as export_weights.py)."""
import sys,zipfile,pickle,json,numpy as np,collections
DT={'FloatStorage':np.float32,'DoubleStorage':np.float64,'LongStorage':np.int64,'IntStorage':np.int32,'BoolStorage':np.bool_,'HalfStorage':np.float16}
class Storage:
  def __init__(s,name): s.name=name
def rebuild(storage,offset,size,stride,*a):
  arr=storage
  if len(size)==0: return arr[offset]
  st=[x*arr.itemsize for x in stride]
  return np.lib.stride_tricks.as_strided(arr[offset:],shape=tuple(size),strides=st).copy()
def convert(pt,out):
  z=zipfile.ZipFile(pt);root=z.namelist()[0].split('/')[0]
  class U(pickle.Unpickler):
    def find_class(s,mod,name):
      if name=='_rebuild_tensor_v2': return rebuild
      if name.endswith('Storage'): return Storage(name)
      if mod=='collections' and name=='OrderedDict': return collections.OrderedDict
      if mod=='torch' and name=='device': return lambda *a:str(a)
      if mod.startswith('torch'): return lambda *a,**k:None
      return super().find_class(mod,name)
    def persistent_load(s,pid):
      _,stype,key,loc,numel=pid
      return np.frombuffer(z.read(f'{root}/data/{key}'),dtype=DT[stype.name if isinstance(stype,Storage) else str(stype)])
  ck=U(z.open(f'{root}/data.pkl')).load()
  arrays={k.replace('.','_'):np.asarray(v) for k,v in ck['state'].items()}
  meta=dict(cfg=ck['cfg'],step=int(ck['step']),val_mse=float(ck['val_mse']),args={k:(v if isinstance(v,(int,float,str,bool,list)) or v is None else str(v)) for k,v in ck['args'].items()})
  np.savez(out,meta=json.dumps(meta),**arrays);return meta,{k:v.shape for k,v in arrays.items()}
if __name__=='__main__':
  for pt in sys.argv[1:]:
    m,sh=convert(pt,pt.replace('V6_PINN.pt','V6_PINN_weights.npz'));print(pt,m['cfg'],m['step'],m['val_mse'],sh)
