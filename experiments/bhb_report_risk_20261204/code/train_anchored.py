"""Use patient-exclusive D4 and NCDSSM forecasts to learn the strengths of report updates."""
import hashlib
import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
from anchored_readout import AnchoredReportReadout

HERE=Path(__file__).resolve().parent
BACK=HERE.parent/'bhb_sparse_routing5_20261204'
FROZEN=HERE.parent/'bhb_sparse_readout_rerun_20261204'
sys.path.insert(0,str(BACK))
import train as base
from model import arms
from network import crps
sys.path.insert(0,str(HERE.parent/'bhb_sparse_readout_20261204'))
from selective import transport_joint
KEYS=('pi','xm','L','m','beta','sd')

def tensors(file):
    with np.load(file) as f:
        return tuple(torch.as_tensor(f[k],device='cuda',dtype=torch.float64) for k in KEYS)

def make_train_joint(seed,d):
    blocks=[];means=[];ids=[]
    for k in range(3):
        idx=(d['fold']==k).nonzero().flatten()
        file=BACK/f'{seed}-main-{k}-oof_PRIVATE.npz'
        w,x,L,m,b,s=tensors(file)
        mu,scale=base.transforms(k)
        # Fold-specific panel normalization is undone before conditioning and
        # before forming the two physical electrolyte contrasts.
        x=x*scale[2:]+mu[2:]
        L=L*scale[2:][None,:,None]
        old=(w,x,L,m,b,s)
        _,reading,_=arms(old,d['panel'][idx].double())
        with np.load(file) as f:
            assert np.max(abs(reading[0].cpu().numpy()-f['read_w']))<2e-4
        with np.load(HERE/f'ncd-fold{k}_PRIVATE.npz') as f:
            np.testing.assert_array_equal(idx.cpu().numpy(),f['rows'])
            reference=torch.as_tensor(f['moments'],device='cuda',dtype=torch.float64)
        blocks.append(transport_joint(old,reference[:,0],reference[:,1]))
        ids.append(idx)
    order=torch.cat(ids).argsort()
    assert torch.equal(torch.cat(ids)[order],torch.arange(len(d['y']),device='cuda'))
    return tuple(torch.cat([p[i] for p in blocks])[order] for i in range(6))

def calc(head,p,d,ix):
    raw=tuple(v[ix] for v in p)
    new=head(raw,d['q'][ix])
    a,r,_=arms(new,d['panel'][ix].double())
    y=d['y'][ix].double()
    prob=(r[0]*torch.special.ndtr((r[1]-math.log(3))/r[2])).sum(1)
    return crps(r,y),(prob-(y>=3).double()).square()

def fit(p,d,ix,sd):
    head=AnchoredReportReadout(sd).cuda()
    weight=d['w'][ix].double()
    weight=weight/weight.sum()
    opt=torch.optim.LBFGS(head.parameters(),lr=.8,max_iter=64,tolerance_grad=1e-9,line_search_fn='strong_wolfe')
    def loss():
        opt.zero_grad(set_to_none=True)
        c,b=calc(head,p,d,ix)
        total=weight@(c/3.104+2*b)+.03*head.coefficients.square().sum()
        total.backward()
        assert torch.isfinite(total) and torch.isfinite(head.coefficients.grad).all()
        return total
    start=float(loss().detach())
    opt.step(loss)
    end=float(loss().detach())
    assert end<=start+1e-10
    return head.eval(),[start,end]

def main(seed):
    torch.set_num_threads(1)
    start=time.time()
    torch.cuda.reset_peak_memory_stats()
    sd=json.loads((base.OLD/'cohort.json').read_text())['norm_sd']
    tr=base.arr('train-B')
    p=make_train_joint(seed,tr)
    fit(p,tr,torch.arange(12,device='cuda'),sd)
    full,loss=fit(p,tr,torch.ones_like(tr['fold'],dtype=torch.bool),sd)
    out={k:np.zeros(len(tr['y'])) for k in ('crps','brier','old_crps','old_brier')}
    independent=AnchoredReportReadout(sd).cuda()
    for k in range(3):
        ix=tr['fold']==k
        h,_=fit(p,tr,~ix,sd)
        with torch.no_grad():
            for name,vec in zip(out,(*calc(h,p,tr,ix),*calc(independent,p,tr,ix))):
                out[name][ix.cpu().numpy()]=vec.cpu().numpy()
    np.savez_compressed(HERE/f'{seed}-anchored-oof_PRIVATE.npz',**out)
    path=HERE/f'{seed}-anchored.pt'
    torch.save(full.state_dict(),path)
    va=base.arr('inner_validation-B')
    old=tensors(FROZEN/f'{seed}-B-reference_PRIVATE.npz')
    with torch.no_grad():
        law=full(old,va['q'])
        a,r,_=arms(law,va['panel'].double())
        before,old_read,_=arms(old,va['panel'].double())
        diff=max(float((x-y).abs().max()) for x,y in zip(a,before))
        assert diff<1e-12 and torch.equal(r[0],old_read[0])
        assert all(torch.equal(x,y) for x,y in zip(law[:4],old[:4]))
        pack=dict(zip(KEYS,law))
        for label,dist in [('blind',a),('read',r)]:
            pack.update({label+'_'+k:v for k,v in zip('wms',dist)})
        np.savez_compressed(HERE/f'{seed}-anchored_PRIVATE.npz',**{k:v.cpu().numpy() for k,v in pack.items()})
    torch.cuda.synchronize()
    audit=dict(seed=seed,trainable_parameters=2,params=full.coefficients.detach().cpu().tolist(),loss=loss,
               seconds=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,blind_error=diff,posterior_error=0.,
               panel_error=0.,sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    (HERE/f'{seed}-anchored-audit.json').write_text(json.dumps(audit,indent=2))
    print('anchored complete',seed,flush=True)
if __name__=='__main__':main(int(sys.argv[1]))
