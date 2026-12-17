"""Retrain on the pre-existing no-target-time tasks, using the P0 patient split."""
from fit import Adapter,w,e
import torch,sys,os
from pathlib import Path
import numpy as np
kind=sys.argv[1]
assert kind in ['VW','EHR','Health']
assert 'veriworld_p0_' in w.__file__
torch.set_float32_matmul_precision('high')
if kind!='VW':
    def make():return Adapter(kind,12)
    w.World=e.World=make
os.chdir('large_'+kind)
# Check the actual task and backbone on a short training batch without touching held-out labels.
for k in [8,7]:
    torch.manual_seed(1204)
    data=w.split_data(k)
    x,(tr,dv,te),r,y,_,_=data
    assert (x[0][:,0]==0).all() and len(te)=={7:3235,8:674}[k]
    ix=x[1];assert not ((ix[:,:-1]==0)&(ix[:,1:]!=0)).any()
    m=w.World().cuda()
    b=tr[:24]; l=w.loss(m(x,b),r[b],y[b]);l.backward()
    gradients=[p.grad for p in m.parameters() if p.grad is not None]
    assert l.isfinite() and len(gradients)>8 and all(g.is_cuda and g.isfinite().all() for g in gradients)
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in (m.enc if kind=='VW' else m.core).parameters())
    w.log('probe_pass',kind=kind,k=k,n=len(b))
    del m,gradients
    for seed in [1204,4921,7351]:
        w.train(k,seed,data)
    e.run(k)
    if kind=='VW':
        a=np.load(f'{k}_replay_PRIVATE.npz');o=np.load(f'../../veriworld_p0_20261217_v1/{k}_replay_PRIVATE.npz')
        w.log('reproduction',k=k,max_abs_diff={key:float(abs(a[key]-o[key]).max()) for key in ('hidden','read','V')})
w.log('complete',kind=kind)
