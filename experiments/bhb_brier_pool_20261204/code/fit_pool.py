"""Fit risk modules exclusively on natural-gap, out-of-fold training forecasts."""
from collections import Counter
import gzip
import json
from pathlib import Path
import pickle
import sys

import numpy as np
import torch
from risk_pool import BrierPool,BetaReadout,exceedance,THRESHOLD
HERE=Path(__file__).resolve().parent
PREV=HERE.parent/'bhb_report_risk_20261204'
sys.path.insert(0,str(PREV))
import train_anchored as old
from model import arms

def patient_weights(keys):
    duplicates=Counter((r['pid'],r['target']) for r in keys)
    counts=Counter(pid for pid,target in duplicates)
    return np.array([1/(counts[r['pid']]*duplicates[r['pid'],r['target']]*len(counts)) for r in keys])

def fit_model(ps,pn,y,keys):
    weight=ps.new_tensor(patient_weights(keys))
    assert abs(float(weight.sum())-1)<1e-9
    patients=len({r['pid'] for r in keys})
    linear=BrierPool().cuda().fit_oof(ps,pn,y,weight,patients)
    beta=BetaReadout().cuda().fit_oof(ps,y,weight)
    # Independent finite grid checks the constrained analytic optimum.
    grid=torch.linspace(0,1,1001,device='cuda',dtype=ps.dtype)
    denom=((pn-ps).square()*weight).sum(-1).mean()
    def risk(a):
        return (((ps+a*(pn-ps)-y).square()*weight).sum(-1).mean()
                +4*denom/patients*(a-.5).square())
    best=min(float(risk(a)) for a in grid)
    assert float(risk(linear.ncd_weight))<=best+1e-10
    return linear,beta

def main():
    torch.set_num_threads(1)
    old.HERE=HERE  # read matched blind moments generated for this experiment
    d=old.base.arr('train-B')
    with gzip.open(PREV/'train-B-keys_PRIVATE.gz','rb') as f: allkeys=pickle.load(f)
    idx=d['natural'].bool()
    keys=[r for r,m in zip(allkeys,idx.cpu().tolist()) if m]
    assert all(r['mode']=='natural' for r in keys)
    y=(d['y'][idx]>=THRESHOLD).double()
    pn_all=torch.empty(len(allkeys),dtype=y.dtype,device='cuda')
    folds=d['fold'][idx]
    for f in range(3):
        with np.load(HERE/f'ncd-fold{f}_PRIVATE.npz') as z:
            mm=torch.as_tensor(z['read_moments'],dtype=y.dtype,device='cuda')
            pn_all[z['rows']]=torch.special.ndtr((mm[:,0]-np.log(THRESHOLD))/mm[:,1])
    pn=pn_all[idx]
    probabilities=[]
    for seed in (1204,4921,7351):
        law=old.make_train_joint(seed,d)
        read=arms(law,d['panel'].double())[1]
        probabilities.append(exceedance(read)[idx])
    ps=torch.stack(probabilities)
    full,beta=fit_model(ps,pn,y,keys)
    out={}
    names=('selective','NCDSSM-NL','equal_pool','brier_pool','beta')
    for name in names:out[name]=np.zeros((3,len(y)))
    folds_info=[]
    for k in range(3):
        sub=folds!=k
        used=[r for r,inside in zip(keys,sub.cpu().tolist()) if inside]
        held=[r for r,inside in zip(keys,sub.cpu().tolist()) if not inside]
        assert {r['pid'] for r in used}.isdisjoint({r['pid'] for r in held})
        l,b=fit_model(ps[:,sub],pn[sub],y[sub],used)
        folds_info.append(dict(fold=k,training_patients=len({r['pid'] for r in used}),excluded_patients=len({r['pid'] for r in held}),weight=float(l.ncd_weight)))
        test=~sub; a,c=ps[:,test],pn[test]
        vals=(a,c.expand_as(a),(a+c)*.5,l(a,c),b(a))
        for n,v in zip(names,vals):out[n][:,test.cpu().numpy()]=v.detach().cpu().numpy()
    np.savez_compressed(HERE/'oof-risk_PRIVATE.npz',**out)
    meta=dict(ncd_weight=float(full.ncd_weight),beta_a=float(beta.theta[0].exp().detach()),
              beta_b=float(beta.theta[1].exp().detach()),beta_c=float(beta.theta[2].detach()),
              natural_patients=len({r['pid'] for r in keys}),natural_windows=len({(r['pid'],r['win']) for r in keys}),
              natural_views=len(keys),distinct_targets=len({r['target'] for r in keys}),high_targets=len({r['target'] for r,v in zip(keys,y.tolist()) if v}),
              folds=folds_info,weighting='equal patients, then targets, then repeated observations',
              base_train_patients=int(d['person'].unique().numel()),base_train_views=len(allkeys))
    (HERE/'fitted.json').write_text(json.dumps(meta,indent=2))
    torch.save({'pool':full.state_dict(),'beta':beta.state_dict()},HERE/'risk-head.pt')
    print(json.dumps(meta),flush=True)
if __name__=='__main__':main()
