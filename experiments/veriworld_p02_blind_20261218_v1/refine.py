"""Patient-resampled, scenario-calibrated alternatives. Exploratory only."""
import csv
from lock import *
from mechanistic import _BASE
import replay as R
import inspect
from selector_ablation import merge
N=128
def training_weights(x,j):
    # Balanced treatment of each patient, keeping all windows in the cluster.
    W=x["wt"]
    groups=[]
    gen=torch.Generator(device=W.device).manual_seed(19280+j)
    for t in x['group'].unique(sorted=True):
        p=x['patient'][x['group']==t]
        number=int(p.max())+1
        ii=torch.randint(number,(N,number),device=W.device,generator=gen)
        groups.append(torch.zeros_like(ii).scatter_add_(1,ii,torch.ones_like(ii))[:,p])
    weights=torch.cat(groups,1)*W[None]
    assert torch.allclose(weights.sum(1),W.sum().expand(N))
    return weights/weights.sum(1,keepdim=True)
def scaled(w,X,Y):
    m=w@X
    sd=((w@X.square()-m.square()).clamp_min(0.)).sqrt().clamp_min(1e-8)
    def trans(x):
        Z=((x[None]-m[:,None])/sd[:,None]).clamp(-3,3)
        return torch.cat([torch.ones_like(Z[:,:,:1]),Z],2)
    return trans(X),trans(Y)
def project(F,T,w,mass,y):
    # Solve a separate regularized moment equation for each clustered resample.
    penalty=torch.eye(F.size(2),dtype=F.dtype,device=F.device)*2.
    penalty[0,0]=.1
    M=mass[None] if mass.ndim==1 else mass
    W=w*M
    G=F.transpose(1,2)@(W[:,:,None]*F)
    G=G+W.sum(1)[:,None,None].clamp_min(1.e-12)*penalty
    rhs=F.transpose(1,2)@(w[:,:,None]*y)
    return T@torch.linalg.solve(G,rhs)
def fit(x,z,w,kind,s,g):
    d=x['delta']
    y=torch.stack([d,d.abs()],1)
    ones=torch.ones_like(d)
    keys=list(_BASE)
    if s:keys+=['V','MI','conf']
    if g and (not s or kind=='ensemble'):keys+=['mtf']
    def features(a):
        X=torch.stack([a[k] for k in keys],1)
        if s and g and kind=='split':
            contrast=torch.log(a['mtf'].clamp_min(1.e-10))-torch.log(a['V'].clamp_min(1.e-10))
            X=torch.cat((X,contrast[:,None]),1)
        return X
    F,T=scaled(w,features(x),features(z))
    if not s:
        offset=lambda a:a['mtf'] if g and kind=='consensus' else torch.zeros_like(a['wt'])
        ab=project(F,T,w,ones,(y-offset(x)[:,None])[None])+offset(z)[None,:,None]
    elif kind=='split':
        # The support functions of positive and negative gain differ and are
        # corrected separately, with a neutral, bounded ratio shrinkage target.
        both=[]
        for col,target in [('sup',d.relu()),('sdown',(-d).relu())]:
            v=x[col]
            q=project(F,T,w,target+v,(target-v)[None,:,None]).squeeze(2).clamp(-.8,.8)
            both.append(z[col][None]*(1+q)/(1-q))
        ab=torch.stack([both[0]-both[1],both[0]+both[1]],2)
    else:
        A=x['A']
        if kind=='consensus' and g:
            factor=(w@x['V'])/(w@x['mtf']).clamp_min(1e-12)
            def blend(a):
                # Use the GP only to the extent that native reader members disagree.
                lam=(1.-a['conf'])[None]
                return (1-lam)*a['V'][None]+lam*factor[:,None]*a['mtf'][None]
        else:
            def blend(a):return a['V'][None]
        v=blend(x)
        q=project(F,T,w,A[None]+v,(A[None]-v)[:,:,None]).squeeze(2).clamp(-.8,.8)
        magnitude=blend(z)*(1+q)/(1-q)
        adj=project(F,T,w,A,(y-A[:,None])[None])
        ab=magnitude[:,:,None]*(1.+adj)
    assert ab.isfinite().all()
    mean=ab[:,:,0]
    width=torch.maximum(ab[:,:,1],mean.abs())
    return mean,width
def predict(train,z,j):
    for k,block in enumerate(train):block['group']=torch.full_like(block['patient'],k)
    x=merge(train);w=training_weights(x,j)
    assert not set('A delta end ell lag y panel'.split()).intersection(z)
    b=w.new_tensor(D.B)
    out={}
    for kind in ('consensus','split','ensemble'):
        for name,s,g in [('full',True,True),('no_sim',False,True),('no_gp',True,False),('neither',False,False)]:
            m,t=fit(x,z,w,kind,s,g)
            out[kind+'_'+name]=torch.quantile(m,1.-b,dim=0)
            out[kind+'_tilt_'+name]=m.mean(0)[None]+(.5-b[:,None])*t.mean(0)[None]
            if name=='full':
                out[kind+'_fixed']=torch.quantile(m,1.-b.mean(),dim=0)[None].expand(4,-1)
                out[kind+'_mean']=m.mean(0)[None].expand(4,-1)
                out[kind+'_tilt_fixed']=m.mean(0)[None].expand(4,-1)+(.5-b.mean())*t.mean(0)[None]
            if kind=='ensemble':
                # Confirm the batched implementation matches the original nonbagged estimator.
                ones=x['wt'][None]/x['wt'].sum()
                m0,t0=fit(x,z,ones,kind,s,g)
                torch.testing.assert_close(m0+(.5-b[:,None])*t0,D.estimate(x,z,s,g,True),atol=1.e-7,rtol=1.e-6)
    return out
@torch.no_grad()
def run():
    init()
    a=cohort()
    result=here/'followup'
    result.mkdir(exist_ok=True)
    dest=here/'follow_PRIVATE'
    dest.mkdir(exist_ok=True)
    old=here/'results/locks.json'
    prior=json.loads(old.read_bytes())
    assert prior['primary']=='utility_full'
    assert all(ref.digest(here/f)==sha for f,sha in prior['source'].items())
    entries=[]
    for j in range(5):
        stamp=prior['folds'][j]
        p=here/'lock_PRIVATE'/f'{j}.pt'
        assert ref.digest(p)==stamp['seal']
        state=load(p)
        train,z,checks=blocks(a,j)
        assert stamp['checks']==checks
        state.update(predict(train,z,j))
        q=dest/f'{j}.pt';torch.save(state,q)
        entries.append(dict(fold=j,seal=ref.digest(q),checks=checks))
        print('sealed',j,len(state),flush=True)
    files=['refine.py','refinement.md','replay.py']
    ref.write_json(result/'locks.json',dict(source={f:ref.digest(here/f) for f in files},initial=ref.digest(old),
                                      folds=entries,policies=list(state),replicates=N))
    R.run('followup','follow_PRIVATE',('consensus','split','ensemble','consensus_tilt','split_tilt','ensemble_tilt'))
    def index(path):
        return {(r['allocation'],r['policy'],r['budget']):r for r in csv.DictReader(path.open())}
    before=index(here/'results/gains.csv');after=index(result/'gains.csv')
    for key,r in before.items():
        for c in ('gain','low','high','crps'):
            assert abs(float(r[c])-float(after[key][c]))<1e-10
    print('reproduced',len(before),'prior rows')
if __name__=='__main__':run()
