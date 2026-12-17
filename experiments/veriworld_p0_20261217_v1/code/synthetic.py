"""P0. Exact discrete CRPS integrals and independent synthetic replays."""
import csv,time,numpy as np
from pathlib import Path
start=time.monotonic()
rng=np.random.default_rng(20261217)
def dump(name,rows):
    with open(name+'.csv','w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
def alloc(v,b):
    ordered=np.sort(v)[::-1]
    cutoff=ordered[int(np.ceil(b*len(v)))-1]
    g=(v>cutoff).astype(float)
    g[v==cutoff]=np.clip((b*len(v)-g.sum())/(v==cutoff).sum(),0,1)
    assert abs(g.mean()-b)<1e-12
    return g,cutoff
N=40
h=np.linspace(0,1,N)
f0=np.stack([.215+.02*h,.54-.02*h,.87+.02*h],1)
change=(.03+.14*h)[:,None,None]*np.array([-1.,0.,1.])[None,:,None]*np.array([1.,.78,0.])[None,None,:]
q=f0[:,None,:]+change
qmass=.5
D=(change**2).sum(-1)
V=qmass*D[:,0]
# Y has support 0,1,2,3. CRPS is the sum over the three unit-width intervals.
step=(np.arange(4)[:,None]<=np.arange(3)).astype(float)
gain=((f0[:,None,None,:]-step)**2-(q[:,:,None,:]-step)**2).sum(-1)
assert np.allclose((q*np.array([.25,.5,.25])[None,:,None]).sum(1),f0)
stats=[];rank=[];coverage=[]
for name in ['correct','panel','outcome','both','cancellation','orthogonal']:
    mass=.80-.64*h if name in ['panel','both'] else np.full(N,.5)
    amp=1.15-.89*h if name in ['outcome','both'] else np.ones(N)
    if name=='cancellation':
        mass=np.full(N,.8)
        amp=np.full(N,.5*(1+.5/.8))
    w=np.stack([mass/2,1-mass,mass/2],1)
    u=f0[:,None,:]+change*amp[:,None,None]
    if name=='orthogonal':u[:,:,2]+=.045
    py=np.diff(u,axis=-1,prepend=0.,append=1.)
    assert py.min()>0 and np.allclose(py.sum(2),1)
    prob=w[:,:,None]*py
    star=(prob*gain).sum((1,2))
    A=V-(w*D).sum(1)
    B=(w*(2*(q-f0[:,None,:])*(q-u)).sum(-1)).sum(1)
    assert np.max(abs(V-star-A-B))<1e-12
    if name in ['correct','outcome','orthogonal']:assert abs(A).max()<1e-12
    if name in ['correct','panel','orthogonal']:assert abs(B).max()<1e-12
    if name in ['correct','cancellation','orthogonal']:assert abs(V-star).max()<1e-12
    stats.append(dict(scenario=name,V=V.mean(),truth=star.mean(),A=A.mean(),B=B.mean(),gap=(V-star).mean(),
        max_abs_A=abs(A).max(),max_abs_B=abs(B).max(),cdf_error=((q-u)**2).sum(-1).mean(),max_identity_err=abs(V-star-A-B).max()))
    decisions=[]
    for b in [.1,.25,.5,.75]:
        opt,tau=alloc(star,b)
        # Reverse the two ranks on each side of the cutoff, or shift ALL estimates by matched RMSE.
        order=np.argsort(-star); j=round(N*b)
        flip=star.copy();idx=order[j-2:j+2];flip[idx]=star[idx[::-1]]
        rmse=np.mean((flip-star)**2)**.5
        for method,v in [('model',V),('shift',star+rmse),('cutoff_swap',flip),('constant',np.full(N,star.mean()))]:
            a,_=alloc(v,b)
            reg=((opt-a)*star).mean();bound=(2*min(b,1-b)*np.mean((v-star)**2))**.5
            rhs=(np.abs(opt-a)*abs(star-tau)).mean()
            err=abs(reg-rhs)
            decisions.append((opt-a)[:,None,None]*gain)
            assert -1e-12<=reg<=bound+1e-12 and err<1e-12
            rank.append(dict(scenario=name,budget=b,method=method,mse=np.mean((v-star)**2),G=((a-b)*star).mean(),optimal_G=((opt-b)*star).mean(),regret=reg,cutoff=tau,cutoff_rhs=rhs,bound=bound,identity_err=err))
    arr=np.stack([np.broadcast_to(V[:,None,None]-D[:,:,None],gain.shape),D[:,:,None]-gain,V[:,None,None]-gain,gain],-1).reshape(-1,4)
    for n in [512,4096,32768]:
        reps=2000
        counts=rng.multinomial(n,prob.ravel()/N,size=reps)
        avg=counts@arr/n
        if n==32768:
            # These are frozen population policies, with budget enforced in expectation.
            sims=counts@np.array(decisions).reshape(len(decisions),-1).T/n
            for col,row in enumerate(rank[-len(decisions):]):
                row.update(replay_mean=sims[:,col].mean(),replay_mcse=sims[:,col].std(ddof=1)/np.sqrt(reps))
        se=np.sqrt(np.maximum(counts@(arr*arr)/n-avg**2,0)/(n-1))
        for k,(key,target) in enumerate(zip(['A','B','gap','gain'],[A.mean(),B.mean(),(V-star).mean(),star.mean()])):
            e=avg[:,k]-target
            coverage.append(dict(scenario=name,n=n,reps=reps,metric=key,truth=target,estimate=avg[:,k].mean(),rmse=np.mean(e**2)**.5,coverage=np.mean(abs(e)<=1.959964*se[:,k])))
    print(name,stats[-1],round(time.monotonic()-start,2),flush=True)
dump('synthetic',stats);dump('regret',rank);dump('coverage',coverage)
Path('synthetic.done').touch()
