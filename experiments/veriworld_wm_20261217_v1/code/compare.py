"""All policies receive the same observed reader gains. Bootstrap by patient."""
import numpy as np, torch, csv, sys, os
from pathlib import Path
os.umask(0o077)
a=np.load('input_PRIVATE.npz')
r=np.load('../veriworld_20261216_r1/outer_locked_PRIVATE.npz')
assert np.allclose(a['q'][:47],r['times'])
assert np.allclose(a['w'][:47]/30,r['w'])
assert np.array_equal(a['pid'][:47,None]==a['pid'][None,:47],r['pid'][:,None]==r['pid'][None,:])
rows=[];reader=[];foldrows=[]
td=lambda x:torch.as_tensor(x,device='cuda',dtype=torch.double)
def alloc(v,w):
    idx=torch.unique(-v,sorted=True,return_inverse=True)[1].expand_as(w)
    mass=torch.zeros_like(w).scatter_add_(1,idx,w)
    return (mass.cumsum(1)-mass).gather(1,idx),mass.gather(1,idx).clamp_min(1e-20)
def ci(x):
    u=x.detach().cpu().numpy()
    assert np.isfinite(u).all()
    return (float(u[0]),*np.quantile(u[1:],[.025,.975]).tolist())
def eval_group(protocol,folds,legacy):
    # All ranks stored before using a held-out draw.
    cv=protocol=='fivefold'
    frozen=protocol=='outer'
    bhs=('VW','EHR','Health')
    cases=[]
    for i in folds:
        models={k:np.load(f'{k}_{i}_PRIVATE.npz') for k in bhs}
        ix=models['VW']['ix']
        for z in models.values(): assert np.array_equal(z['ix'],ix)
        assert np.array_equal(ix,np.flatnonzero(a['fold']==i) if cv else np.arange(47))
        n=len(set(a['pid'][ix]))
        scores={k:models[k]['V'] for k in ('EHR','Health')}
        if frozen:
            scores.update(V=r['V'],MI=r['MI'],SD=r['iqr'],short=-r['ell'],MTGP=r['MTGP'],OracleImitator=r['OracleImitator'],EIG_max=r['EIG-Cost'],EDDI=r['EDDI'])
            scores.update(dict(np.load('other_PRIVATE.npz')))
            if legacy:
                extras=dict(np.load('legacy/scores_PRIVATE.npz'))
                for k,v in extras.items():
                    assert v.shape==(47,) and np.isfinite(v).all()
                    scores[k]=v
            pid=r['pid'].astype(int)
            gains=r['blind']-r['read']
        else:
            scores.update({k:models['VW'][k] for k in ('V','MI','SD','short')})
            if legacy:
                prefix="cv" if cv else "matched"
                others=dict(np.load("legacy/"+prefix+"_scores_PRIVATE.npz"))
                assert set(others)=={"MTGP","CircuITS"}
                for k in others:
                    assert len(others[k])==(194 if cv else 47)
                    scores[k]=others[k][ix]
            pid=np.unique(a['pid'][ix],return_inverse=True)[1]
            gains=models['VW']['blind']-models['VW']['read']
        assert all(np.isfinite(v).all() for v in scores.values())
        wt=td(a['w'][ix]/n) if not frozen else td(r['w'])
        assert np.allclose(np.bincount(pid,weights=wt.cpu().numpy()),1/n)
        V=td(gains)
        P=torch.as_tensor(pid,device='cuda')
        torch.manual_seed(20261216+max(i+1,0))
        weights=[]
        for start in range(0,4001,256):
            m=min(256,4001-start)
            samp=torch.randint(n,(m,n),device='cuda')
            mult=td(torch.zeros_like(samp)).scatter_add_(1,samp,td(torch.ones_like(samp)))
            if start==0:mult[0]=1
            weights.append(mult[:,P]*wt)
        W=torch.cat(weights)
        assert (W.sum(1)-1).abs().max()<1e-10
        val={}
        for k,u in scores.items():
            gt,eq=alloc(td(u),W)
            for b in [.1,.25,.5,.75]:
                pos=W*((b-gt)/eq).clamp(0,1)
                assert (pos.sum(1)-b).abs().max()<1e-9
                val[(k,b)]=(pos-b*W)@V
        raw={}
        for k in (['original'] if frozen else [])+list(bhs):
            zz=r if k=='original' else models[k]
            raw[k]=torch.stack((W@td(zz['blind']),W@td(zz['read'])))
        if legacy and not frozen:
            fc=np.load("legacy/"+prefix+"_forecast_PRIVATE.npz")
            for k in ('MTGP','CircuITS'):
                raw[k]=torch.stack([W@td(fc[k+'_'+stat][ix]) for stat in ('blind','read')])
        cases.append((n,val,raw))
        for k in scores:foldrows.append([protocol,i,n,len(ix),k,float(val[k,.5][0]),float(W[0]@V)])
    N=sum(n for n,_,_ in cases)
    assert N==(132 if cv else 30)
    for k in raw:
        h,g=sum(n/N*rc[k] for n,_,rc in cases)
        reader.append([protocol,k,N,float(h[0]),float(g[0]),*ci(h-g),*ci(100*(h-g)/h)])
    avg={key:sum(n/N*u[key] for n,u,_ in cases) for key in val}
    for (m,b),g in avg.items():
        row=[protocol,m,N,int(100*b),*ci(g),*ci(avg['V',b]-g)]
        rows.append(row)
        if b==.5:print(' '.join(map(str,row[:4])),np.round(row[4:],5))
    if frozen:
        for name,expect in [('V',.088914672435),('MI',.08006636156),('SD',.073642455345),('ACTMED',.074299739088),('EIG_joint',.0671318653868)]:
            assert abs(float(avg[name,.5][0])-expect)<1e-8, name
def save(name,header,lines):
    with open(name+'.csv','w',newline='') as f:
        c=csv.writer(f);c.writerow(header.split());c.writerows(lines)
if __name__=='__main__':
    final='--legacy' in sys.argv
    eval_group('outer',[-1],final)
    eval_group('matched',[-1],final)
    eval_group('fivefold',range(5),final)
    save('budget_runs','setting method patients budget gain lower upper V_minus_method paired_lower paired_upper',rows)
    save('reader_runs','setting method patients blind read gain lower upper percent percent_lower percent_upper',reader)
    save('split_runs','setting fold patients windows method half_gain all_gain',foldrows)
    print('OK',len(rows),len(reader),len(foldrows))
