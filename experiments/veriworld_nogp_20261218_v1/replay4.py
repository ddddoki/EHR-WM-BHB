"""Follow-up, after viewing first-round aggregates. No re-use of evaluation
labels as selector inputs. The entire cohort has been used for exploration.
"""
from prep import *
import downside as C
import evaluate as E
import gates
def delete_weights(a,j,n):
    ids,p=np.unique(a['pid'][a['fold']==j],return_inverse=True)
    assert len(ids)==n
    return ref.td((p[None]!=np.arange(n)[:,None])*a['w'][a['fold']==j][None]/(n-1))
def delete_gain(state,W,d):
    # Delete one evaluation patient and reallocate the remaining budget.
    # Fitted scores stay fixed. All replicates remain private.
    b=W.new_tensor(gates.B)
    vals={}
    for k,score in state.items():
        act=torch.stack([E.frac(E.grouped(s.expand_as(W),W),q) for s,q in zip(score,gates.B)],1)
        assert ((W[:,None]*act).sum(2)-b).abs().max()<1e-9
        g=((act-b[None,:,None])*W[:,None])@d
        vals[k]=torch.cat([g,g.mean(1,keepdim=True)],1).cpu().numpy()
    return vals
def deletion(folds,deleted,data,groups,result):
    out=[]
    policies=deleted[0].keys()
    def loo(name):
        key=('patient',name)
        point=132*data[key][0,:,0]
        parts=[]
        for (n,agg,_),part in zip(folds,deleted):
            baseline=agg[key][0,:,0]
            total=point-n*np.r_[baseline,baseline.mean()]
            parts.append((total+(n-1)*part[name])/131.)
        return np.concatenate(parts)
    for name,arms in groups.items():
        for other in [name+'_'+a for a in arms]+['moments_no_gp','moments_neither']:
            d=loo(name)-loo(other)
            assert d.shape==(132,5)
            for i,b in enumerate(E.BUDGETS):
                out.append([name,other,b,(d[:,i]>1e-12).sum(),d[:,i].min(),d[:,i].max()])
    ref.write_csv(result/'deletion.csv','model control budget positive_of_132 min_difference max_difference',out)

@torch.no_grad()
def run():
    init()
    start=time.time()
    folder=here/'guard'
    dst=here/'guard_PRIVATE'
    for path in (folder,dst):path.mkdir(exist_ok=True)
    oldlock=here/'results/locks.json'
    prior=json.loads(oldlock.read_bytes())
    assert ref.digest(oldlock)==json.loads((here/'results/verified.json').read_bytes())['locks']
    assert all(ref.digest(here/k)==v for k,v in prior['source'].items())
    m=dict(primary='floor',second_lock=ref.digest(here/'reliable/locks.json'),diagnostic=ref.digest(here/'diagnostic/verified.json'),control_families={k:C.CONTROLS for k in C.VARIANTS},budgets=gates.B,
           first_lock=ref.digest(oldlock),source={k:ref.digest(here/k) for k in ['downside.py','evaluate.py','replay4.py']},folds=[])
    lock=folder/'locks.json'
    if not lock.exists():
        for j,row in enumerate(prior['folds']):
            p=here/'sealed_PRIVATE'/f'{j}.pt'
            assert row['seal']==ref.digest(p)
            v=load(p)
            a=load(here/'packs_PRIVATE'/f'{j}.pt')
            scores=C.predict(a['x'],a['z'])
            prev=here/'reliable_PRIVATE'/f'{j}.pt'
            assert ref.digest(prev)==json.loads((here/'reliable/locks.json').read_bytes())['folds'][j]['seal']
            torch.testing.assert_close(scores['floor_unprotected'],load(prev)['agreement'])
            for k in v:
                if k in ('joint','joint_fixed','joint_no_sim','V_only','MI_only') or k.startswith(('moments_','admission_','ensemble_')):
                    scores[k]=v[k]
            for k,l in [('moments_no_gp','full'),('moments_neither','no_sim')]:
                w=a['x']['wt'][None]/a['x']['wt'].sum()
                s,t=gates.fit(a['x'],a['z'],w,l)
                torch.testing.assert_close(scores[k],s+(.5-w.new_tensor(gates.B)[:,None])*t)
            torch.testing.assert_close(scores['floor_linear'],scores['moments_no_gp'])
            assert all(t.shape==(4,len(a['z']['wt'])) and t.isfinite().all() for t in scores.values())
            if j==0:m.update(policies=list(scores))
            assert m['policies']==list(scores)
            torch.testing.assert_close(scores['floor_no_sim'],scores['moments_neither'])
            p=dst/f'{j}.pt'
            torch.save(scores,p)
            m['folds'].append(dict(fold=j,seal=ref.digest(p)))
            print('sealed',j,len(scores),'policies, elapsed',round(time.time()-start,2))
        ref.write_json(lock,m)
    sha=ref.digest(lock)
    m=json.loads(lock.read_bytes())
    assert len(m['folds'])==5 and ref.digest(oldlock)==m['first_lock']
    assert all(ref.digest(here/k)==v for k,v in m['source'].items())
    states=[]
    for j,row in enumerate(m['folds']):
        p=dst/f'{j}.pt'
        assert row['fold']==j and row['seal']==ref.digest(p)
        assert ref.digest(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')==prior['folds'][j]['reader']
        states.append(load(p))
    print('sealed all',sha)
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:target={'y':raw['y']}
    folds=[];worst=0.;deleted=[]
    for j,state in enumerate(states):
        n,W=ref.samples(a,j)
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        scores,count,err=E.calc(state,W,h,r)
        deleted.append(delete_gain(state,delete_weights(a,j,n),h-r))
        worst=max(worst,err)
        folds.append((n,scores,count))
        print('scored',j,'peak_MiB',torch.cuda.max_memory_allocated()//2**20,'seconds',round(time.time()-start,2))
    data,pt=E.aggregate(folds)
    checks,err=E.verify(data)
    E.report(data,pt,folder,m['control_families'])
    deletion(folds,deleted,data,m['control_families'],folder)
    assert ref.digest(lock)==sha
    metrics=dict(locks=sha,checks=checks,max_err=err,max_budget_err=worst,patients=132,draws=135,windows=194,
                 replicates=4000,policies=len(states[0]),hashes={f:ref.digest(folder/f) for f in
                 ('summary.csv','paired.csv','folds.csv','gains.csv','simultaneous.csv','deletion.csv')})
    ref.write_json(folder/'verified.json',metrics)
    print('verified',checks,err,worst)
if __name__=='__main__':run()
