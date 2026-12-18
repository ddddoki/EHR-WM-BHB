"""Private nested BHB replay with the realized BHB draw time removed."""
import math,sys,os,time,json,hashlib,itertools
from pathlib import Path
import numpy as np,torch
from types import SimpleNamespace
os.umask(0o077)
if not __debug__: raise RuntimeError("Enable protocol assertions")
root=Path(__file__).resolve().parent
BASE=Path(os.environ["VW_BASE"]).resolve() if "VW_BASE" in os.environ else next(
    (p for p in root.parents if (p/"veriworld_wm_20261217_v1").is_dir()),root.parent)
base=BASE/'veriworld_wm_20261217_v1'
original=BASE/'veriworld_nested_bhb_20261218_v1'
SEEDS=(1204,4921,7351)
torch.set_float32_matmul_precision("highest")
def log(msg,**kw):print(json.dumps(dict(msg=msg,**kw)),flush=True)
w=SimpleNamespace(log=log)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gpu(x):return torch.as_tensor(x,dtype=torch.double,device='cuda')
def blind_query(q):
    if q.ndim!=2 or q.shape[1]!=3: raise ValueError("Expected three query columns")
    out=np.zeros_like(q)
    out[:,1:]=q[:,1:]
    if not np.isfinite(out).all():raise ValueError("Nonfinite panel times")
    return out
def cohort():
    file=base/'input_PRIVATE.npz'
    assert digest(file)=='c0d40a89a7f30fa0055352d206d6d30e2b8789e9a5a6bc28cb4eb2126c7ab091'
    den=original/'density_PRIVATE.npy'
    assert digest(den)=='780063777bbf9cf862d264dba5b2c26d49f9b6968c3b98d60b3bc4aedec1c279'
    with np.load(file,allow_pickle=False) as raw:
        a={k:raw[k] for k in ('pid','fold','draw','w','ev','panel','y')}
        a['q']=blind_query(raw['q'])
    a['density']=np.load(den,allow_pickle=False)
    assert len(a['q'])==194 and len(set(a['pid']))==132 and len(set(a['draw']))==135
    assert np.allclose(np.bincount(a['pid'],weights=a['w']),1.)
    assert np.array_equal(a['fold'],(np.random.default_rng(20261217).permutation(132)%5)[a['pid']])
    return a
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)
def read(p):return torch.load(p,weights_only=False,map_location='cuda')
