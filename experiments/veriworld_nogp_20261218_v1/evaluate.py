"""Paired replay, quota re-selection and simultaneous lower confidence limits."""
import csv
from prep import *
import gates as D
from selector_ablation import grouped,frac
from window_sensitivity import window_weights
from joint import full_replay
BUDGETS=['10','25','50','75','mean']
def ci(v):return list(map(float,ref.ci(v)))
def calc(methods,W,h,r):
    U,copies=window_weights(W)
    b=W.new_tensor(D.B)
    out={}
    delta=h-r
    worst=0.
    for rule,Q in [('patient',W),('window',U)]:
        for name,m in methods.items():
            s=m[None]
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
def verify(rows):
    diffs=[]
    refs=set()
    with (old/'membership/gains.csv').open() as f:
        for r in csv.DictReader(f):
            key=(r['allocation'],r['policy'])
            if key not in rows:continue
            refs.add(key[1])
            y=rows[key][:,BUDGETS.index(r['budget'])]
            diffs.extend(np.array(ci(y[:,0])+ci(y[:,1])+[y[0,2]])-
                         [float(r[k]) for k in 'gain low high crps crps_low crps_high realized_fraction'.split()])
    worst=float(np.max(np.abs(diffs)))
    assert len(refs)==8 and len(diffs)==840 and worst<1e-9,(sorted(refs),len(diffs),worst)
    return len(diffs),worst

def simultaneous(d):
    # Bootstrap samples follow point in row 0. One-sided max statistic across
    # ALL budgets AND principal rivals. Constant/tied differences are kept.
    sigma=d[1:].std(0,ddof=1)
    z=(d[1:]-d[0])/np.where(sigma>1e-12,sigma,np.inf)
    c=float(np.quantile(z.reshape(len(z),-1).max(1),.95))
    return d[0]-c*sigma,c

def report(data,pt,result,groups):
    rows=[];folds=[];pairs=[];scores=[];bounds=[]
    for (q,k),v in data.items():
        for i,b in enumerate(BUDGETS):
            rows.append([q,k,b,*ci(v[:,i,0]),*ci(v[:,i,1]),v[0,i,2]])
            for j,num in enumerate(pt[q,k][:,i,0]):folds.append([q,k,b,j,num])
    for q in ['patient','matched','window']:
        for main,arms in groups.items():
            rivals=[main+'_'+a for a in arms]
            def diff(k):return data[q,main][:,:,0]-data[q,k][:,:,0]
            d=np.stack([diff(k)[:,:4] for k in rivals],1)
            lb,c=simultaneous(d)
            for j,rival in enumerate(rivals):
                for i,b in enumerate(BUDGETS[:4]):bounds.append([q,main,rival,b,d[0,j,i],lb[j,i],c])
            for allocation,k in data:
                if q!=allocation or k==main:continue
                y=diff(k)
                z=pt[q,main][:,:,0]-pt[q,k][:,:,0]
                for i,b in enumerate(BUDGETS):
                    pairs.append([q,main,k,b,*ci(y[:,i]),int((z[:,i]>1e-12).sum()),
                                  int((z[:,i]<-1e-12).sum()),(y[1:,i]>1e-12).mean()])
            scores.append([q,main,len(arms),*ci(data[q,main][:,4,0]),int((d[0]>1e-12).sum()),
                           int((lb>1e-12).sum()),d[0].min(),lb.min(),int((d[0]>1e-12).all(0).sum()),
                           np.mean((d[1:]>1e-12).all((1,2)))])
    ref.write_csv(result/'gains.csv','allocation policy budget gain low high crps crps_low crps_high realized_fraction',rows)
    ref.write_csv(result/'folds.csv','allocation policy budget fold gain',folds)
    ref.write_csv(result/'paired.csv','allocation model control budget difference low high winning_folds losing_folds positive_fraction',pairs)
    ref.write_csv(result/'simultaneous.csv','allocation model control budget difference lower_joint critical',bounds)
    ref.write_csv(result/'summary.csv','allocation model controls average low high positive_pairs positive_lower worst_difference worst_lower all_won_budgets all_won_resample_fraction',scores)
    for s in scores[:len(groups)]:print(s[1],round(s[3],6),'wins',s[6],s[7],'worst',round(s[8],6))

@torch.no_grad()
def run():
    init()
    start=time.time()
    result=here/'results'
    path=result/'locks.json'
    sha=ref.digest(path);m=json.loads(path.read_bytes())
    assert len(m['folds'])==5 and all(ref.digest(here/key)==v for key,v in m['source'].items())
    states=[]
    for j,info in enumerate(m['folds']):
        p=here/'sealed_PRIVATE'/f'{j}.pt'
        assert info['fold']==j and info['seal']==ref.digest(p)
        assert ref.digest(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')==info['reader']
        v=load(p)
        assert list(v)==m['policies']
        states.append(v)
    print('confirmed locks',sha)
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:target={'y':raw['y']}
    folds=[];worst=0.
    for j,state in enumerate(states):
        n,W=ref.samples(a,j)
        hidden,read=full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        scores,count,err=calc(state,W,hidden,read)
        worst=max(worst,err)
        folds.append((n,scores,count))
        print('scored',j,'peak_MiB',torch.cuda.max_memory_allocated()//2**20,'seconds',round(time.time()-start,2))
    data,pt=aggregate(folds)
    checks,err=verify(data)
    report(data,pt,result,m['control_families'])
    assert ref.digest(path)==sha
    metrics=dict(locks=sha,checks=checks,max_err=err,max_budget_err=worst,patients=132,draws=135,windows=194,
                 replicates=4000,policies=len(states[0]),evaluation=ref.digest(here/'evaluate.py'),
                 hashes={f:ref.digest(result/f) for f in ('summary.csv','paired.csv','folds.csv','gains.csv','simultaneous.csv')})
    ref.write_json(result/'verified.json',metrics)
    print('verified',checks,err,worst)
if __name__=='__main__':run()
