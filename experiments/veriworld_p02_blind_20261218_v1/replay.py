"""Patient-paired outcome replay after locking predictions on all five folds."""
import csv,time,sys,os
from collections import defaultdict
from lock import *
from selector_ablation import grouped,frac
from window_sensitivity import window_weights
from decision import rank_scores
def ci(v):return list(map(float,ref.ci(v)))
def calc(methods,W,h,r):
    U,copies=window_weights(W)
    b=W.new_tensor(D.B)
    out={}
    delta=h-r
    worst=0.
    for rule,Q in [('patient',W),('window',U)]:
        for name,m in methods.items():
            if isinstance(m,tuple):
                values,gate=m
                s=gate@rank_scores(values,Q)
            else:s=m[None]
            assert s.shape[1:]==(4,len(h)) and s.isfinite().all()
            actions=torch.stack([frac(grouped(v.expand_as(Q),Q),budget) for v,budget in zip(s.unbind(1),D.B)],1)
            err=float(((Q[:,None]*actions).sum(2)-b).abs().max())
            worst=max(worst,err)
            assert err<1e-9
            # Point-estimate check by explicitly comparing all pairs.
            v=(s[0]*1.e12).round()
            higher=(v[:,None,:]>v[:,:,None]).double()@Q[0]
            same=(v[:,None,:]==v[:,:,None]).double()@Q[0]
            torch.testing.assert_close(actions[0],((b[:,None]-higher)/same).clamp(0,1),atol=1e-9,rtol=0.)
            for estimand,A in ([('patient',W)] if rule=='patient' else [('matched',W),('window',U)]):
                mass=(A[:,None]*actions).sum(2)
                gain=(A[:,None]*(actions-mass[:,:,None]))@delta
                crps=(A[:,None]*(1-actions))@h+(A[:,None]*actions)@r
                torch.testing.assert_close((A@h)[:,None]-(A@delta)[:,None]*mass-crps,gain,atol=1e-10,rtol=0.)
                out[estimand,name]=torch.stack([gain,crps,mass],2).cpu().numpy()
    return out,copies.cpu().numpy(),worst
def aggregate(folds):
    n=sum(f[0] for f in folds)
    windows=sum(f[2] for f in folds)
    assert n==132 and windows[0]==194
    allrows={}
    point={}
    for key in folds[0][1]:
        x=sum(s[key]*(cnt[:,None,None] if key[0]=='window' else num) for num,s,cnt in folds)
        x=x/(windows[:,None,None] if key[0]=='window' else n)
        allrows[key]=np.concatenate([x,x.mean(1,keepdims=True)],1)
        f=np.stack([s[key][0] for num,s,cnt in folds])
        point[key]=np.concatenate([f,f.mean(1,keepdims=True)],1)
    return allrows,point
def verify(allrows):
    diffs=[]
    with (v2/'ablate/both/gains.csv').open() as f:
        for r in csv.DictReader(f):
            key=('patient','prior_'+r['policy'])
            if r['mode']!='blind' or key not in allrows:continue
            i=['10','25','50','75','mean'].index(r['budget'])
            diffs.extend(np.array(ci(allrows[key][:,i,0]))-[float(r[z]) for z in ('gain','low','high')])
    with (v2/'ablate/window_both/summary.csv').open() as f:
        for r in csv.DictReader(f):
            policy='prior_'+r['policy']
            if r['mode']!='blind' or r['quota']!='window' or ('window',policy) not in allrows:continue
            i=['10','25','50','75','mean'].index(r['budget'])
            for key,m in [('matched','patient_gain_at_mass'),('window','window_gain')]:
                diffs.extend(np.array(ci(allrows[key,policy][:,i,0]))-[float(r[m+z]) for z in ('','_low','_high')])
    assert max(np.abs(diffs))<1e-9 and len(diffs)>=450, (len(diffs),max(np.abs(diffs)))
    return len(diffs),float(max(np.abs(diffs)))
def report(allrows,pt,result,families):
    rows=[];folds=[];pairs=[];diagnostics=[]
    budgets=[10,25,50,75,'mean']
    for (q,name),v in allrows.items():
        for i,b in enumerate(budgets):
            rows.append([q,name,b,*ci(v[:,i,0]),*ci(v[:,i,1]),v[0,i,2]])
            for j in range(5):
                folds.append([q,name,b,j,*pt[q,name][j,i]])
    for family in families:
        name=family+'_full'
        for q in ('patient','window','matched'):
            for mode,c in allrows:
                if q!=mode or c==name:continue
                delta=allrows[q,name]-allrows[q,c]
                df=pt[q,name]-pt[q,c]
                for i,b in enumerate(budgets):
                    wins=int((df[:,i,0]>1e-10).sum());loss=int((df[:,i,0]<-1e-10).sum())
                    pairs.append([q,name,c,b,*ci(delta[:,i,0]),*ci(delta[:,i,1]),wins,loss])
                if c.startswith(family+'_') or c in ('prior_full','prior_calibrated','prior_history_only'):
                    v=delta[:,-1,0];l,h=np.quantile(v[1:],[.025,.975])
                    diagnostics.append([q,name,c,v[0],l,h,int((delta[0,:4,0]>1e-10).sum()),int((df[:,-1,0]>1e-10).sum())])
    ref.write_csv(result/'gains.csv','allocation policy budget gain low high crps crps_low crps_high realized_fraction',rows)
    ref.write_csv(result/'folds.csv','allocation policy budget fold gain crps realized_fraction',folds)
    ref.write_csv(result/'paired.csv','allocation left right budget diff low high crps_diff crps_low crps_high wins losses',pairs)
    ref.write_csv(result/'summary.csv','allocation left right diff low high budget_wins fold_wins',diagnostics)
    for q,name,c,d,l,h,w,f in diagnostics:
        if q=='patient':print(name,c,*(round(a,6) for a in (d,l,h)),w,f)
    print('policy means')
    for (q,k),v in allrows.items():
        if q=='patient':print(k,np.round(v[0,:,0],5))
@torch.no_grad()
def run(folder='results',private='lock_PRIVATE',families=('utility','signed','moments')):
    init()
    result=here/folder
    path=result/'locks.json'
    sha=ref.digest(path);m=json.loads(path.read_bytes())
    assert len(m['folds'])==5 and all(ref.digest(here/key)==v for key,v in m['source'].items())
    states=[]
    for j,info in enumerate(m['folds']):
        p=here/private/f'{j}.pt'
        assert info['fold']==j and info['seal']==ref.digest(p)
        v=load(p)
        assert list(v)==m['policies']
        states.append(v)
    print('confirmed locks',sha,flush=True)
    sys.path.insert(0,str(blind))
    from joint import full_replay
    a=cohort()
    with np.load(base/ref.INPUT,allow_pickle=False) as data:
        target={'y':data['y']}
    folds=[];worst=0
    for j,state in enumerate(states):
        n,W=ref.samples(a,j)
        p=blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'
        assert ref.digest(p)==m['folds'][j]['checks'][j][0]
        hidden,revealed=full_replay(load(p),target)
        scores,count,err=calc(state,W,hidden,revealed)
        worst=max(worst,err)
        folds.append((n,scores,count))
        print('scored',j,'peak',torch.cuda.max_memory_allocated()//2**20,flush=True)
    allrows,pt=aggregate(folds)
    checks,err=verify(allrows)
    report(allrows,pt,result,families)
    assert ref.digest(path)==sha
    metrics=dict(locks=sha,checks=checks,max_err=err,max_budget_err=worst,patients=132,windows=194,replicates=4000,
                 policies=len(states[0]),hashes={f:ref.digest(result/f) for f in ('summary.csv','paired.csv','folds.csv','gains.csv')})
    ref.write_json(result/'verified.json',metrics)
    print('verified',metrics,flush=True)
if __name__=='__main__':run()
