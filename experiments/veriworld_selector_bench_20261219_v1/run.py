"""Small paired BHB baseline study. Only aggregate data may leave this environment."""
import sys, time, json, csv, hashlib
from pathlib import Path
import numpy as np
import torch
ROOT = Path(__file__).resolve().parent
SRC = ROOT.parent/'veriworld_frozen_p0_20261218_v1'
sys.path.insert(0,str(SRC))
from metrics import MAIN, E, init, frozen, ref, load, get_data, blind, G, OUT, outcomes, constant
LOCK='2e8531b02c595c08e59ec2b0529101d9999b75096873e5b0682a25329e7bd0d8'
WORLD='998e317fdb74a50d38884bb9a058251b501ebf0e3e678aa0c7cf9673364b386e'
ALPHAS=(0.001,0.01,0.1,1.,10.)
COUNTS=(5,10,20,40)
TYPES=('Ridge','kNN','RBF-KRR')
def solve(K,H,y,w):
    eye=torch.eye(len(y),dtype=y.dtype,device=y.device)
    center=eye-torch.ones_like(y)[:,None]*w[None]
    resid=y-w@y
    kernel=center@K@center.T
    test=(H-w@K)@center.T
    v=w.sqrt()
    coef=torch.linalg.solve(kernel[None]*v[None,:,None]*v[None,None,:]+
        w.new_tensor(ALPHAS)[:,None,None]*eye[None],(v*resid)[None,:,None].expand(len(ALPHAS),-1,-1))
    return (v[None]*coef[:,:,0])@test.T+w@y

def fit_all(X,Y,y,wt):
    w=wt/wt.sum()
    x,z=G.scaled(w[None],X,Y)
    x,z=x[0,:,1:],z[0,:,1:]
    linear=solve(x@x.T,z@x.T,y,w)
    D=torch.cdist(x,x).square()
    H=torch.cdist(z,x).square()
    scale=D[D>1e-9].median().clamp_min(1e-5)
    rbf=solve(torch.exp(-D/scale),torch.exp(-H/scale),y,w)
    order=torch.argsort(H,dim=1,stable=True)
    knn=[]
    for k in COUNTS:
        near=order[:,:k]
        knn.append((w[near]*y[near]).sum(1)/w[near].sum(1))
    return dict(zip(TYPES,(linear,torch.stack(knn),rbf)))

def learners(x,z):
    # Exactly the same 15 pre-read summaries as the no-simulation control.
    assert len(G.BASE)==15
    X,Z=[torch.stack([d[k] for k in G.BASE],1).double() for d in [x,z]]
    y,w=x['delta'].double(),x['wt'].double()
    risk={k:0. for k in TYPES}
    assert len(x['group'].unique())==4
    for g in range(4):
        va=x['group']==g
        p=fit_all(X[~va],X[va],y[~va],w[~va])
        for k in TYPES: risk[k]=risk[k]+(p[k]-y[va]).square()@w[va]
    preds=fit_all(X,Z,y,w)
    return {k:constant(preds[k][risk[k].argmin()]) for k in TYPES}

def check():
    X=torch.arange(900,device='cuda',dtype=torch.double).view(60,15).sin().requires_grad_(True)
    y=X[:,2].detach()
    one=torch.ones_like(y)
    d=fit_all(X,X[:4],y,one)
    (d['Ridge'].mean()+d['RBF-KRR'].mean()).backward()
    assert torch.isfinite(X.grad).all()
    for v in fit_all(X.detach(),X[:4].detach(),one,one).values():
        torch.testing.assert_close(v,torch.ones_like(v))
    print('CUDA fit and gradient checks passed',flush=True)

@torch.no_grad()
def main():
    st=time.time()
    out=ROOT/'results'
    assert not (out/'summary.json').exists()
    assert ref.digest(OUT/'freeze.json')==LOCK
    assert ref.digest(OUT/'world'/'locks.json')==WORLD
    m=json.loads((OUT/'world'/'locks.json').read_text())
    states=frozen()
    sealed=[]
    for j,state in enumerate(states):
        x,z=get_data(j)
        path=SRC/'matched_PRIVATE'/f'{j}.pt'
        assert ref.digest(path)==m['folds'][j]
        W=load(path)
        scores={key:state['scores'][key] for key in (MAIN,'random','no_sim','V_only','MI_only','prior_iqr')}
        for key in scores: torch.testing.assert_close(scores[key],W[key])
        for ext in ('EHR-WM_raw','Health-WM_raw','CircuITS_raw'):
            scores[ext]=W[ext]
            assert torch.equal(scores[ext],constant(scores[ext][0]))
        scores.update(learners(x,z))
        assert all(s.isfinite().all() and s.shape==(4,len(z['V'])) for s in scores.values())
        sealed.append(scores)
    print('All rankings fixed before replay',flush=True)
    a,target=outcomes()
    folds=[];worst=0.;H=F=0.
    for j,scores in enumerate(sealed):
        n,weights=ref.samples(a,j)
        assert weights.shape[0]==4001
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        v,c,e=E.calc(scores,weights,h,r)
        H=H+n/132*(weights@h).cpu().numpy()
        F=F+n/132*(weights@r).cpu().numpy()
        worst=max(e,worst); folds.append((n,v,c))
        print('Fold',j,'elapsed',round(time.time()-st,1),flush=True)
    data,point=E.aggregate(folds)
    vals={k:data['patient',k] for k in sealed[0]}
    checks=[]
    for r in csv.DictReader((OUT/'world'/'gains.csv').open()):
        if r['allocation']!='patient' or r['policy'] not in vals: continue
        z=vals[r['policy']][:,E.BUDGETS.index(r['budget'])]
        checks.extend(np.abs(np.array(E.ci(z[:,0])+E.ci(z[:,1]))-
            [float(r[key]) for key in ('gain','low','high','crps','crps_low','crps_high')]))
    assert len(checks)>=240 and max(checks)<1e-9
    assert abs(H[0]-1.343212967476738)<1e-9 and abs(F[0]-1.2246880149510266)<1e-9
    gains=[];pairs=[]
    for k,v in vals.items():
        d=vals[MAIN][:,:,0]-v[:,:,0]
        for idx,b in enumerate(E.BUDGETS):
            c=v[:,idx,1]
            g=v[:,idx,0]
            q=float(v[0,idx,2])
            share=(H[0]-c[0])/(H[0]-F[0])
            assert abs(share-(q+g[0]/(H[0]-F[0])))<1e-9
            gains.append([k,b,*E.ci(c),*E.ci(g),100*share])
            if k!=MAIN:
                x=point['patient',MAIN][:,idx,0]-point['patient',k][:,idx,0]
                pairs.append([k,b,*E.ci(d[:,idx]),int((x>1e-12).sum())])
    out.mkdir(exist_ok=True)
    ref.write_csv(out/'gains.csv','policy budget crps crps_low crps_high gain gain_low gain_high retained_pct',gains)
    ref.write_csv(out/'paired.csv','baseline budget vw_minus_baseline low high winning_folds',pairs)
    meta=dict(cohort=[132,135,194],budgets=E.BUDGETS,replicates=4000,
        controls=len(vals)-1,verified_aggregates=len(checks),max_error=float(max(checks)),
        max_quota_error=worst,hidden=float(H[0]),all_read=float(F[0]),
        peak_MiB=torch.cuda.max_memory_allocated()//2**20,
        seconds=round(time.time()-st,2),lock=LOCK,world=WORLD,
        hashes={p.name:ref.digest(p) for p in [out/'gains.csv',out/'paired.csv',Path(__file__)]})
    ref.write_json(out/'summary.json',meta)
    print('Completed',meta['seconds'],meta['peak_MiB'],flush=True)
if __name__=='__main__':
    init()
    check()
    main()
