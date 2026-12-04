"""Fit on the registered training B windows, and export predictions for frozen evaluation."""
import json
import math
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from risk_readout import ReportRiskReadout

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent/'bhb_large_pretrain_20261204'
BACK=HERE.parent/'bhb_sparse_routing5_20261204'
FROZEN=HERE.parent/'bhb_sparse_readout_rerun_20261204'
sys.path.insert(0,str(ROOT))
from network import crps
sys.path.insert(0,str(BACK))
from model import arms

def read(name):
    with np.load(ROOT/(name+'.npz')) as src,np.load(BACK/(name+'-meta_PRIVATE.npz')) as meta:
        return {k:torch.as_tensor(f[k],device='cuda') for f in (src,meta) for k in f.files if k in ('x','q','y','w','panel','fold','person','natural')}

def objectives(head,d,ids):
    params=head.parameters_for(d['x'][ids],d['q'][ids])
    y=d['y'][ids].double()
    w,m,s=head.conditional(params,d['panel'][ids].double())
    event=(y>=3).double()
    high=(w*torch.special.ndtr((m-math.log(3))/s)).sum(1)
    brier=(high-event).square()
    cp=crps((w,m,s),y)
    log_y=y.log()[:,None]
    nll=-torch.logsumexp(w.clamp_min(1e-14).log()-s.log()-.5*((log_y-m)/s).square(),dim=1)
    state=(y>=1).long()+(y>=3).long()
    ce=-w.gather(1,state[:,None]).squeeze(1).clamp_min(1e-10).log()
    return cp,brier,cp/3.104+2*brier+.075*nll+.06*ce

def fit(d,ids,sd):
    head=ReportRiskReadout(sd).cuda()
    w=d['w'][ids].double()
    w=w/w.sum()
    opt=torch.optim.LBFGS(head.parameters(),lr=.7,max_iter=110,tolerance_grad=1e-8,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True)
        _,_,rows=objectives(head,d,ids)
        loss=(rows*w).sum()+.035*(head.history[1:].square().sum()+head.shared_shift.square().sum())+.012*(head.chem+.9).square().sum()
        loss.backward()
        assert torch.isfinite(loss) and all(torch.isfinite(p.grad).all() for p in head.parameters())
        return loss
    before=float(objective().detach())
    opt.step(objective)
    after=float(objective().detach())
    assert after<before
    return head.eval(),[before,after]

def main(seed,fold):
    torch.set_num_threads(1)
    torch.cuda.reset_peak_memory_stats()
    start=time.time()
    sd=json.loads((ROOT/'cohort.json').read_text())['norm_sd']
    tr=read('train-B')
    va=read('inner_validation-B')
    assert len(tr['y'])==279 and len(va['y'])==70
    ix=tr['fold']==fold
    assert set(tr['person'][ix].tolist()).isdisjoint(tr['person'][~ix].tolist())
    smoke,_=fit(tr,torch.arange(12,device='cuda'),sd)
    held,_=fit(tr,~ix,sd)
    with torch.no_grad():
        c,b,_=objectives(held,tr,ix)
        np.savez_compressed(HERE/f'{seed}-oof_PRIVATE.npz',rows=ix.nonzero().flatten().cpu().numpy(),crps=c.cpu().numpy(),brier=b.cpu().numpy())
    head,loss=fit(tr,torch.ones_like(ix),sd)
    torch.save(head.state_dict(),HERE/f'{seed}-report.pt')
    with np.load(FROZEN/f'{seed}-B-reference_PRIVATE.npz') as archived,torch.no_grad():
        joint=tuple(torch.as_tensor(archived[k],device='cuda',dtype=torch.float64) for k in ('pi','xm','L','m','beta','sd'))
        panel=va['panel'].double()
        blind,readout=head(joint,va['x'],va['q'],panel)
        blind_only=head.blind(joint,va['x'],va['q'])
        assert all(torch.allclose(a,b,atol=1e-12,rtol=1e-12) for a,b in zip(blind,blind_only))
        ob,orr,_=arms(joint,panel)
        for arm,dist in [('blind',ob),('read',orr)]:
            for k,v in zip('wms',dist):
                assert np.allclose(archived[arm+'_'+k],v.cpu().numpy(),rtol=1e-9,atol=1e-9)
        def asnp(t):return t.cpu().numpy()
        parts=head.parameters_for(va['x'],va['q'])
        pack={tag+'_'+k:asnp(v) for tag,dist in [('blind',blind),('read',readout)] for k,v in zip('wms',dist)}
        pack.update({k:asnp(v) for k,v in zip(('loc','direction','cuts','centers','scales'),parts)})
        for dist in (blind,readout):
            assert (dist[0]>=0).all() and torch.allclose(dist[0].sum(1),torch.ones_like(dist[0][:,0]))
        np.savez_compressed(HERE/f'{seed}-new_PRIVATE.npz',**pack)
    torch.cuda.synchronize()
    audit=dict(seed=seed,fold=fold,rows_total=len(ix),heldout_rows=int(ix.sum()),heldout_patients=int(tr['person'][ix].unique().numel()),
               training_patients=int(tr['person'].unique().numel()),parameters=sum(p.numel() for p in head.parameters()),
               loss=loss,seconds=time.time()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
               gpu=os.environ['CUDA_VISIBLE_DEVICES'],device=torch.cuda.get_device_name(),smoke_gradient_check=True,
               full_fit={k:v.detach().cpu().tolist() for k,v in head.named_parameters()})
    (HERE/f'{seed}-audit.json').write_text(json.dumps(audit,indent=2),'utf8')
    print('completed',seed,flush=True)
if __name__=='__main__':main(int(sys.argv[1]),int(sys.argv[2]))
