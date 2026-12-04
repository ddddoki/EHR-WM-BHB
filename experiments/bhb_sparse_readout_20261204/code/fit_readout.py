"""Fit the readout once on archived patient-out-of-fold forecasts; evaluate frozen weights."""
from pathlib import Path
import hashlib,json,sys,time
import numpy as np
import torch
from readout import SparseBHBReadout,FrozenD4WithReadout
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'bhb_sparse_routing5_20261204'
sys.path.insert(0,str(PREV))
import train as previous
from model import arms
from network import bh_loss,crps
INFO=json.loads((previous.OLD/'cohort.json').read_text())
def gethead():
    return SparseBHBReadout(INFO['norm_mu'],INFO['norm_sd']).double().cuda()
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def tensors(path):
    with np.load(path) as z:return {k:torch.as_tensor(z[k],dtype=torch.float64,device='cuda') for k in z.files}
def data(seed,head):
    sets={}
    for task in 'AB':
        d=previous.arr('train-'+task);vals=tensors(HERE/f'{seed}-{task}-oof_PRIVATE.npz')
        f=head.features(d['x'],d['group'],d['q'],task=='B')
        a=tuple(vals['blind_'+k] for k in 'wms');e=tuple(vals['read_'+k] for k in 'wms')
        sets[task]=(f,a,e,d['y'].double(),d['w'].double(),d['fold'])
    return sets
def score(dist,y):
    w,m,s=dist
    prob=(w*torch.special.ndtr((m-np.log(3.))/s)).sum(1)
    return bh_loss(dist,y)+.25*(prob-(y>=3).double()).square()
def fit(seed):
    head=gethead();sets=data(seed,head)
    opt=torch.optim.LBFGS(head.parameters(),lr=.8,max_iter=100,tolerance_grad=1e-7,line_search_fn='strong_wolfe')
    def objective():
        opt.zero_grad(set_to_none=True);total=torch.zeros((),dtype=torch.float64,device='cuda')
        for task,(f,a,e,y,w,_) in sets.items():
            c=head.correction(f,a)
            loss=score(head.apply_dist(a,c),y)
            if task=='B':loss=.5*(loss+score(head.apply_dist(e,c),y))
            total+=.5*((loss+.025*c.shift.square())*w).sum()/w.sum()
        total+=.025*head.history_coef[1:].square().sum()+.02*head.history_gate[1:].square().sum()+.025*head.low_gate[1:].square().sum()+.015*head.extra_scale[1].square()
        total.backward()
        assert torch.isfinite(total) and all(torch.isfinite(p.grad).all() for p in head.parameters())
        return total
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    initial=float(objective().detach());opt.step(objective);final=float(objective().detach());assert final<=initial
    path=HERE/f'{seed}-readout.pt';torch.save(head.state_dict(),path)
    return head,dict(seed=seed,original_loss=initial,final_loss=final,seconds=time.perf_counter()-start,active_MiB=torch.cuda.max_memory_allocated()/2**20,
                     trainable_parameters=sum(p.numel() for p in head.parameters()),fit_hash=sha(path),folds=3,
                     training_A_rows=len(sets['A'][3]),training_B_rows=len(sets['B'][3]))
@torch.no_grad()
def evaluate(seed,head,meta):
    path=PREV/f'{seed}-main-final.pt';raw_hash=sha(path)
    base=previous.Model('main').cuda();base.load_state_dict(previous.load(f'{seed}-main-final'))
    net=FrozenD4WithReadout(base,head).eval()
    assert sum(p.requires_grad for p in base.parameters())==0
    checks=dict(original_replay_error=0.,prior_weight_error=0.,posterior_weight_error=0.,fixed_panel_error=0.,paired_log_update_error=0.,coherence_error=0.)
    for task in 'AB':
        d=previous.dataset('inner_validation-'+task,-1);chunks=[]
        orig=tensors(PREV/f'{seed}-main--1-{task}_PRIVATE.npz')
        for i in range(0,len(d['x']),48):
            b=previous.take(d,slice(i,i+48));raw,p=net(b,scheduled=task=='B');raw=tuple(t.double() for t in raw)
            ra,re,_=arms(raw,b['panel'].double());a,e,_=arms(p,b['panel'].double())
            f=head.features(b['x'],b['group'],b['q'],task=='B');corr=head.correction(f,ra)
            def err(k,x,y):checks[k]=max(checks[k],float((x-y).abs().max()))
            err('prior_weight_error',a[0].reshape(len(b['x']),4,2).sum(-1),raw[0])
            err('fixed_panel_error',p[1][:,::2],raw[1]);err('fixed_panel_error',p[1][:,1::2],raw[1]);err('fixed_panel_error',p[2],raw[2])
            err('posterior_weight_error',e[0].reshape(len(b['x']),4,2).sum(-1),re[0])
            err('paired_log_update_error',e[1]-a[1],(re[1]-ra[1]).repeat_interleave(2,1))
            for v,x in zip(e,head.apply_dist(re,corr)):err('coherence_error',v,x)
            if task=='A':e=a;re=ra
            for label,v in [('blind',ra),('read',re)]:
                for k,t in zip('wms',v):err('original_replay_error',t,orig[label+'_'+k][i:i+len(t)])
            out={label+'_'+k:t for label,dist in [('blind',a),('read',e)] for k,t in zip('wms',dist)}
            if task=='B':out.update(dict(zip(('pi','xm','L','m','beta','sd'),p)))
            out.update(shift=corr.shift,low_prob=corr.low_prob,low_offset=corr.low_offset,extra_sd=corr.extra_sd)
            chunks.append({k:v.cpu().numpy() for k,v in out.items()})
        np.savez_compressed(HERE/f'{seed}-{task}-updated_PRIVATE.npz',**{k:np.concatenate([z[k] for z in chunks]) for k in chunks[0]})
    assert checks['original_replay_error']<1e-4 and max(v for k,v in checks.items() if k!='original_replay_error')<1e-8,checks
    assert sha(path)==raw_hash
    meta.update(backbone_sha256=raw_hash,checks=checks)
    (HERE/f'{seed}-audit.json').write_text(json.dumps(meta,indent=2))
    print(json.dumps(meta),flush=True)
if __name__=='__main__':
    torch.set_num_threads(1);torch.set_float32_matmul_precision('highest')
    for seed in previous.SEEDS:
        head,meta=fit(seed);evaluate(seed,head,meta)

