"""Patient-blocked cross-fitting and matched outer-only scores. See README for parent-array layout."""
from pathlib import Path
import argparse,sys,time,json,os,csv
from collections import defaultdict
import numpy as np
from run import probe,legacy,circfit,torch,SimpleNamespace,circuits_laws,uniforms,reveal
SEEDS=(1204,4921,7351)
ROOT=Path(__file__).resolve().parent
def fold_input(d,i):
    pat=d['pid'];draw=d['draw'];fold=d['fold']
    test=(np.arange(194)<47) if i==-1 else fold==i
    tr,te=np.flatnonzero(~test),np.flatnonzero(test)
    assert set(pat[tr]).isdisjoint(pat[te]) and set(draw[tr]).isdisjoint(draw[te])
    assert np.array_equal(te,np.load(ROOT.parent/f'VW_{i}_PRIVATE.npz')['ix'])
    def record(k):
        seq=defaultdict(lambda:[None]*5)
        for ch,x,t in d['ev'][k]:
            if ch==0:continue
            j=int(ch-1)
            assert j in (0,2,3,4) and -1.001<=t<=0 and seq[float(t*72)][j] is None
            seq[float(t*72)][j]=float(x)
        end,ps,c=d['q'][k]*12
        assert 0<ps<=c+1e-8 and c<end<=12+1e-8
        return dict(pid=int(pat[k]),target=int(draw[k]),win=int(k),c=float(c),ps=float(ps),t=float(end),
                    seq=tuple((t,tuple(items)) for t,items in sorted(seq.items())))
    history=[record(k) for k in te]
    # Only the fitting indices receive outcomes and panel values.
    trn=[dict(record(k),y=float(y),px=tuple(px)) for k,y,px in zip(tr,d['y'][tr],d['panel'][tr],strict=True)]
    feats=[[] for _ in range(5)]
    for r in trn:
        for t,values in r['seq']:
            for j,x in enumerate(values):
                if x is not None:feats[j].append(x)
        feats[1].append(np.log(r['y']))
    assert all(len(v)>1 for v in feats)
    mu=np.array([np.mean(v) for v in feats]);sd=np.array([max(.1,np.std(v)) for v in feats])
    assert np.isfinite(mu).all() and np.isfinite(sd).all()
    return tr,te,trn,history,mu,sd

def run(name,d,i):
    start=time.monotonic()
    tr,te,trn,test,mu,sd=fold_input(d,i)
    assert all({'px','y'}.isdisjoint(r) for r in test)
    sub=ROOT/f'crossfit_{name}_{i}'
    sub.mkdir(exist_ok=False,mode=0o700)
    def fold_weight(rows):
        w=np.array([d['w'][r['win']] for r in rows])
        assert set(r['win'] for r in rows)==set(tr)
        return w
    circfit.fit_weights=legacy.fit_weights=fold_weight
    legacy.PRIVATE=sub
    probe(name,trn,mu,sd)
    byseed=[];models=[]
    for seed in SEEDS:
        if name=='CircuITS':
            args=SimpleNamespace(source=ROOT,cases=(trn,[],mu,sd),task='B',device='cuda',seed=seed,out=sub)
            net,m,s,log=circfit.train(args)
            laws=list(circuits_laws(net,m,s,test))
            u=uniforms(seed)
            vals=[law.joint(None,None,None,u)['value'] for law in laws]
            models.append(laws)
        else:
            assert name=='MTGP'
            legacy.SEED=seed
            pairs=[r1 for r in trn for r1 in (r,reveal(r,r['px']))]
            net=legacy.fit(name,'B',pairs,mu,sd,'cuda','all')
            path=sub/f'{seed}_PRIVATE.pt'
            (sub/'MTGP-B.pt').rename(path)
            gp=legacy.gp_joint(torch.load(path,weights_only=True,map_location='cpu'))
            vals=[legacy.report_value(r,gp) for r in test]
            models.append(net)
        assert len(vals)==len(te) and np.all(np.isfinite(vals)) and min(vals)>=-1e-12
        byseed.append(vals)
    np.savez_compressed(sub/'preread_PRIVATE.npz',ix=te,byseed=byseed,values=np.mean(byseed,axis=0))
    # Score own paired forecasts separately, after locking held-out ranks.
    ys=d['y'][te]
    px=d['panel'][te]
    priors=[];posts=[]
    for item in models:
        if name=='CircuITS':
            priors.append([l.marginal(y,l.prior)['crps'] for l,y in zip(item,ys,strict=True)])
            posts.append([l.marginal(y,l.posterior((v-l.mu[2:])/l.sd[2:]))['crps'] for l,y,v in zip(item,ys,px,strict=True)])
        else:
            def errors(rows):
                labels=[dict(y=y) for y in ys]
                legacy.scores(legacy.evaluate(item,rows,mu,sd,'cuda'),labels,None)
                return [r['crps'] for r in labels]
            priors.append(errors(test));posts.append(errors([reveal(r,v) for r,v in zip(test,px,strict=True)]))
    hidden=np.mean(priors,axis=0);read=np.mean(posts,axis=0)
    assert np.isfinite(hidden).all() and np.isfinite(read).all()
    np.savez_compressed(sub/'forecasts_PRIVATE.npz',ix=te,blind=hidden,read=read)
    elapsed=round(time.monotonic()-start,3)
    print('VERIFIED',name,i,len(tr),len(te),elapsed,flush=True)

def combine(d):
    cases=[];rows=[]
    for setting,folds,n in [('matched',[-1],47),('cv',range(5),194)]:
        vals={};errors={}
        for name in ['MTGP','CircuITS']:
            value=np.full(n,np.nan);h=value.copy();r=value.copy();seen=np.zeros(n)
            for i in folds:
                base=ROOT/f'crossfit_{name}_{i}'
                p=np.load(base/'preread_PRIVATE.npz');sc=np.load(base/'forecasts_PRIVATE.npz')
                target=np.arange(47) if i==-1 else np.flatnonzero(d['fold']==i)
                assert np.array_equal(target,p['ix']) and np.array_equal(target,sc['ix'])
                assert p['byseed'].shape==(3,len(target))
                seen[target]+=1
                value[target]=p['values'];h[target]=sc['blind'];r[target]=sc['read']
            assert (seen==1).all() and np.isfinite(value+h+r).all()
            vals[name]=value
            errors[name+'_blind']=h;errors[name+'_read']=r
            w=d['w'][:n];N=len(set(d['pid'][:n]));assert np.isclose(w.sum(),N)
            a=w@h/N;b=w@r/N
            rows.append([setting,name,N,n,len(set(d['draw'][:n])),a,b,a-b,100*(a-b)/a])
        np.savez_compressed(ROOT/f'{setting}_scores_PRIVATE.npz',**vals)
        np.savez_compressed(ROOT/f'{setting}_forecast_PRIVATE.npz',**errors)
    with (ROOT/'cv_forecasts.csv').open('w',newline='') as f:
        out=csv.writer(f,lineterminator='\n')
        out.writerow('setting model patients windows draws hidden_crps revealed_crps gain percent'.split())
        out.writerows(rows)
    print('Verified both score arrays against all parent held-out indices',flush=True)

if __name__=='__main__':
    d=np.load(ROOT.parent/'input_PRIVATE.npz')
    assert len(d['pid'])==194 and len(set(d['pid']))==132 and len(set(d['draw']))==135
    assert np.allclose(np.bincount(d['pid'],weights=d['w']),1)
    name=sys.argv[1]
    if name=='combine':combine(d)
    else:
        for i in map(int,sys.argv[2:]):run(name,d,i)
