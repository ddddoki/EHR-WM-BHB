"""Patient-paired selective versus full report reading, using locked per-window CRPS.
Run in the authorized directory of veriworld_budget_adaptive_20261217_v1.
No individual scores, weights, IDs or assignments are written.
"""
import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from train import (H, C, data, gradients, grouped, frac, weights, interval,
                   score, channels, td, gates, vec, X1, X2)
from audit import batchfit
import selector

B=4000
out=Path('full_read_check')
out.mkdir(exist_ok=True)
def save(name,columns,rows):
    with (out/(name+'.csv')).open('w',newline='') as f:
        writer=csv.writer(f,lineterminator='\n')
        writer.writerow(columns.split())
        writer.writerows(rows)

def check():
    raw=Path('support.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()=='384272c2407e47f8e72ee9961e715e2f1497dcd61ae24495832b4556e7907d0c'
    cfg=json.loads(raw)
    spec=cfg['policies'][0]
    assert spec['name']=='support'
    x,w,p,n,src=data(False)
    old=np.load('../veriworld_20261216_r1/outer_PRIVATE.npz')
    assert all(np.array_equal(src[k],old[k]) for k in ['ix','times','blind','read','V','MI'])
    assert np.array_equal(src['ix'],np.arange(47))
    meta=np.load(C/'input_PRIVATE.npz')
    pid=meta['pid'][:47]
    assert np.array_equal(pid[:,None]==pid[None],src['pid'][:,None]==src['pid'][None])
    assert np.allclose(src['times'],meta['q'][:47])
    keys=list(zip(pid,meta['draw'][:47]))
    assert n==30 and len(set(keys))==31 and len(keys)==47
    for key in set(keys):
        assert np.ptp(meta['y'][:47][[k==key for k in keys]])<1e-6
    target_counts={i:sum(k[0]==i for k in set(keys)) for i in set(pid)}
    mass=np.array([1/(n*target_counts[k[0]]*keys.count(k)) for k in keys])
    assert np.allclose(mass,src['w'],atol=1e-12,rtol=0)
    assert np.allclose(mass,meta['w'][:47]/n)
    b=td(H)/100
    Z=channels(x,[td(u) for u in cfg['params']])
    S=score(spec,Z,Z[None],b,w[None])[0]
    inp={k:v.cpu().numpy() for k,v in x.items()}
    native=np.stack([selector.score(inp,h/100) for h in H])
    assert np.abs(native-S.cpu().numpy()).max()<1e-10
    def assign(W,raw_scores):
        return torch.stack([frac(grouped(v.expand_as(W),W),t) for v,t in zip(raw_scores,b)],1)
    def quota(A,W):
        assert ((A*W[:,None,:]).sum(2)-b).abs().max()<1e-10
    A0=assign(w[None],S)[0]
    # Independent NumPy allocation from greater and tied mass. No outcome used for ranking.
    for j,h in enumerate(H):
        k=native[j].round(12)
        A=np.array([np.clip((h/100-mass[k>z].sum())/mass[k==z].sum(),0,1) for z in k])
        assert np.max(abs(A-A0[j].cpu().numpy()))<1e-9
    # Scores enter only after the pre-read decisions are made.
    hidden,full=td(src['blind']),td(src['read'])
    d=hidden-full
    assert torch.isfinite(d).all()
    assert abs(float(w@hidden)-1.1896501223318325)<1e-10
    assert abs(float(w@full)-.9617847407180238)<1e-10
    def evaluate(W):
        A=assign(W,S)
        quota(A,W)
        q=W[:,None,:]
        read=(q*A)
        skip=q*(1-A)
        h=(W@hidden)[:,None].expand(-1,len(H))
        f=(W@full)[:,None].expand_as(h)
        r=h*(1-b)+b*f
        policy=read@full+skip@hidden
        gain=r-policy
        vs_all=f-policy
        sel=read@d/b
        rej=skip@d/(1-b)
        assert (vs_all-(gain-(1-b)*(h-f))).abs().max()<1e-10
        assert (vs_all+(1-b)*rej).abs().max()<1e-10
        assert (gain-b*(1-b)*(sel-rej)).abs().max()<1e-10
        fixed=(((A0-1)*d)@W.T).T
        stats=dict(hidden=h,all_read=f,random_read=r,selective=policy,
                   vs_random=gain,vs_full=vs_all,vs_hidden=h-policy,
                   selected_mean=sel,skipped_mean=rej,
                   fixed_allocation_vs_full=fixed,
                   harm_avoided=skip@(-d).clamp_min(0),
                   benefit_forgone=skip@d.clamp_min(0),
                   skipped_harm_share=skip@(d<0).double()/(1-b),
                   selected_harm_share=read@(d<0).double()/b)
        return torch.stack(list(stats.values()),2),list(stats)
    allW=list(weights('BHB',w,p,n,B))
    blocks,names=zip(*(evaluate(W) for W in allW))
    stats=torch.cat(blocks).cpu().numpy()
    assert stats.shape==(B+1,4,len(names[0]))
    metric={k:stats[:,:,i] for i,k in enumerate(names[0])}
    assert np.abs(metric['vs_full']-metric['harm_avoided']+metric['benefit_forgone']).max()<1e-10
    with open('support_frozen_scores.csv') as f:
        for r in csv.DictReader(f):
            if r['policy']=='support':
                z=metric['vs_random'][:,H.index(int(r['budget']))]
                np.testing.assert_allclose(interval(z),[float(r[k]) for k in ['gain','lower','upper']],atol=1e-10,rtol=0)
    assert (d!=0).all()
    metric['harm_share_gap']=metric['skipped_harm_share']-metric['selected_harm_share']
    metric['selected_minus_skipped']=metric['selected_mean']-metric['skipped_mean']
    metric['full_harm_share']=metric['skipped_harm_share']*(1-np.array(H)/100)+metric['selected_harm_share']*(np.array(H)/100)
    loo=evaluate(w[None]*(p[None]!=torch.arange(n,device='cuda')[:,None])*n/(n-1))[0][:,:,names[0].index('vs_full')].cpu().numpy()
    rows=[];sus=[]
    for j,h in enumerate(H):
        for k,a in metric.items():
            rows.append([h,k,*interval(a[:,j])])
        v=metric['vs_full'][:,j]
        sus.append([h,float((v[1:]>0).mean()),float(loo[:,j].min()),float(loo[:,j].max()),int((loo[:,j]>0).sum()),int((loo[:,j]<0).sum()),
                    int((A0[j]>1-1e-9).sum()),int(((A0[j]>1e-9)&(A0[j]<1-1e-9)).sum()),int((A0[j]<1e-9).sum())])
    save('paired','budget metric estimate lower upper',rows)
    save('stability','budget boot_positive_fraction deletion_min deletion_max deletion_positive deletion_negative read_windows fractional_windows skipped_windows',sus)
    save('incremental','lower_budget higher_budget reduction lower upper',[[a,c,*interval(metric['selective'][:,i]-metric['selective'][:,i+1])] for i,(a,c) in enumerate(zip(H[:-1],H[1:]))])
    print('50% paired', [row for row in rows if row[0]==50 and row[1] in ['vs_full','harm_share_gap','selected_minus_skipped']])
    print('stability',sus)
    # Refit the two ridge corrections, as in the previously archived sensitivity check.
    tr,tw,tp,tn,train=data(True)
    dt=td(train['blind']-train['read'])
    gen=torch.Generator(device='cuda').manual_seed(20261218)
    mom=td(np.zeros((tn,2)))
    for j in (0,1):mom[:,j].scatter_add_(0,tp,tn*tw*dt.clamp_min(0).pow(j+1))
    ref=[]
    for i,W in enumerate(allW):
        m=len(W)
        chosen=torch.randint(tn,(m,tn),generator=gen,device='cuda')
        mult=td(torch.zeros_like(chosen)).scatter_add_(1,chosen,td(torch.ones_like(chosen)))
        trainw=mult[:,tp]*tw
        assert torch.allclose(trainw.sum(1),td(torch.ones(m)))
        ss=torch.randint(tn,(m,512,tn),generator=gen,device='cuda')
        sample=chosen.gather(1,ss.flatten(1)).reshape(m,512,tn)
        moments=mom[sample].mean(2)
        supp=moments[:,:,0].square()/moments[:,:,1].clamp_min(1e-18)
        alpha=((supp*1000).round()[:,:,None]>(b*1000).round()).double().mean(1)
        r=Z[:,0]+batchfit(vec(tr,X1),dt-tr['V'],trainw,10.,vec(x,X1))
        rich=Z[:,0]+batchfit(vec(tr,X2),dt-tr['V'],trainw,2.,vec(x,X2))
        if i==0:
            r[0]=Z[:,3];rich[0]=Z[:,4];alpha[0]=gates(spec,b)
        A=assign(W,r[None]+alpha.T[:,:,None]*(rich-r)[None])
        quota(A,W)
        ref.append(((A-1)*W[:,None,:])@d)
    rf=torch.cat(ref).cpu().numpy()
    with open('refit.csv') as f:
        for r in csv.DictReader(f):
            j=H.index(int(r['budget']))
            v=rf[:,j]+(1-H[j]/100)*(metric['hidden'][:,j]-metric['all_read'][:,j])
            np.testing.assert_allclose(interval(v),[float(r[k]) for k in ['gain','gain_lo','gain_hi']],atol=1e-9,rtol=0)
    save('refitted','budget estimate lower upper',[[h,*interval(rf[:,j])] for j,h in enumerate(H)])
    print('refitted @ 50',interval(rf[:,2]),'all checks passed')
if __name__=='__main__':
    gradients()
    check()
