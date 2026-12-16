import sys,os,time,json,math,hashlib
from pathlib import Path
os.umask(0o077)
start=time.monotonic()
import numpy as np,torch
root=Path(os.environ['VERIWORLD_FROZEN_ROOT'])
F=root/'bhb_fixed_three_prior_20261205'
U=root/'bhb_unified_heads_20261205'
sys.path.insert(0,str(U))
from laws import cdf,pdf,invcdf,td,gauss,qgrid,coordinates,physical
def take(x,i):
    if isinstance(x,dict):return {k:take(v,i) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return tuple(take(v,i) for v in x)
    return x[i]
# Extract only the original frozen tensor operations, avoiding legacy training imports.
src=(F/'ensemble.py').read_text()
exec(src[src.index('def tidy'):src.index('def joint_scores')])
protocol=json.loads((F/'protocol.json').read_bytes())
def info(event,**kw):
    torch.cuda.synchronize()
    print(json.dumps(dict(stage=event,s=round(time.monotonic()-start,3),**kw)),flush=True)
def load(sp):
    members=[]
    for seed in protocol['seeds']:
        x=torch.load(F/f'{seed}-{sp}-member_PRIVATE.pt',map_location='cuda',weights_only=True)
        assert x['proof']==protocol['weights'][str(seed)]
        members.append(x)
    for m in members[1:]:
        for k in ('idx','q','panel'): assert torch.equal(m[k],members[0][k])
    law=take(pool([tidy(m['alaw']) for m in members]),members[0]['idx'])
    gs=[geometry(m,slice(None)) for m in members]
    return members,law,gs
def probe():
    torch.manual_seed(20261216)
    info('cuda',device=torch.cuda.get_device_name(),torch=torch.__version__)
    m,law,gs=load('dev')
    assert all(t.is_cuda for t in law)
    ix=slice(0,2); gs=[take(g,ix) for g in gs];law=take(law,ix)
    r=m[0]['panel'][ix,None].clone().requires_grad_()
    u,w=gauss(96);p=cdf(law,torch.logit(u).expand(2,-1)).clamp(1e-14,1-1e-14)
    bounds=[invcdf(marginal(g),p) for g in gs]
    post,_=conditional(gs,r,bounds)
    loss=((post[:,0]-p).square()@(w/(1-u).square())).sum()
    loss.backward()
    assert r.grad is not None and r.grad.isfinite().all()
    v=value(law,gs)
    assert v.is_cuda and v.isfinite().all() and (v>=0).all()
    info('gradient_probe_pass',peak_MiB=torch.cuda.max_memory_allocated()/1048576)
    for sp in ['dev','outer']:
        z=np.load(F/f'{sp}-fixed_PRIVATE.npz')
        print(sp,{k:list(z[k].shape) for k in z.files})
    for file in [U/'postfreeze_scores_PRIVATE.npz', root/'bhb_sparse_routing5_20261204/inner_validation-B-meta_PRIVATE.npz',root/'bhb_equal_pool_holdout_20261204/batch_PRIVATE.npz']:
        print(file.name,np.load(file).files)
    print('tensor_schema',list(m[0]),{k:list(t.shape) for k,t in gs[0].items()})
if __name__=='__main__':probe()
