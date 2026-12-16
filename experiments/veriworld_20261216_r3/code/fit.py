"""Freeze patient-specific predictions prior to evaluation. GPU double precision."""
from pathlib import Path
import torch as t,os,json,sys,time
t.set_num_threads(1)
os.umask(0o077)
start=time.monotonic()
REG=[.01,.1,.5,2.,10.,100.,1.e6]
def load(task):
    return t.load(task+'_PRIVATE.pt',map_location='cuda',weights_only=True)
def gains(y,d,a):return a*y+a*(1-a)*d
def probe():
    t.manual_seed(20261217)
    x=t.randn(32,4,dtype=t.double,device='cuda')
    b=t.zeros(4,device='cuda',dtype=t.double,requires_grad=True)
    D=x[:,0].square();y=x[:,1]
    loss=gains(y,D,x@b).mean()
    loss.backward()
    assert b.grad.is_cuda and t.allclose(b.grad,x.T@(y+D)/len(x))
    assert t.allclose(gains(y,D,t.ones_like(D)),y)
    print('gradient ok',t.cuda.get_device_name())
def design(x,z,w):
    mu=w@x
    sd=(w@(x-mu).square()).sqrt().clamp_min(1.e-9)
    return (x-mu)/sd,(z-mu)/sd
def solve(X,w,rhs):
    eye=t.eye(X.shape[1],device='cuda',dtype=t.double)
    L=(X.T*w)@X+X.new_tensor(REG)[:,None,None]*eye
    return t.linalg.solve(L,(X.T@rhs).expand(len(REG),-1,-1))
def value(x,z,w,Y):
    # n x 4 targets: delta, V-delta, V-D, D-delta
    X,Z=design(x,z,w)
    b=solve(X,w,w[:,None]*Y)
    preds=w@Y+Z@b
    assert t.allclose(preds[:,:,1],preds[:,:,2]+preds[:,:,3],atol=1.e-9)
    return preds
def gate(x,z,w,d,y):
    # Unclipped regularized quadratic optimum, clipped for use. CV uses clipped gain.
    X,Z=design(x,z,w)
    scale=(w@d).clamp_min(1.e-12)
    q=w*d/scale
    alpha=(w@(d+y))/(2*scale)
    m=q@X
    rhs=w*((d+y)*.5-alpha*d)/scale
    beta=solve(X-m,q,rhs[:,None])
    return (alpha+((Z-m)@beta)[:,:,0]).clamp(0,1),alpha.clamp(0,1)
def fit(tr,X,Z):
    w=tr['w'];pid=tr['pid'].long();np=int(pid.max())+1
    v=tr['V'];d=tr['D'];y=tr['blind']-tr['read'];T=t.stack([y,v-y,v-d,d-y],1)
    x=tr['X'];z=tr['post']
    fold=(t.randperm(np,device='cuda',generator=t.Generator(device='cuda').manual_seed(20261217))%5)[pid]
    assert t.unique(fold).numel()==5
    score=0.;util=0.
    for i in range(5):
        it=fold!=i;iv=~it;wt=w[it]/w[it].sum()
        pred=value(x[it],x[iv],wt,T[it])
        score=score+(w[iv][None,:,None]*(pred-T[iv]).square()).sum(1)
        a,_=gate(z[it],z[iv],wt,d[it],y[it])
        util=util+gains(y[iv],d[iv],a)@w[iv]
    j=score.argmin(0).tolist();g=int(util.argmax())
    raw=value(x,X,w,T)
    u=X[:,0]
    V=dict(raw=u,direct=raw[j[0],:,0],residual=u-raw[j[1],:,1],
           decomp=u-raw[j[2],:,2]-raw[j[3],:,3],mean=(w@y).expand_as(u))
    a,fixed=gate(z,Z,w,d,y)
    A=dict(full=t.ones_like(u),fixed=fixed.expand_as(u),adaptive=a[g])
    assert all(h.is_cuda and h.isfinite().all() for h in [*V.values(),*A.values()])
    meta=dict(nfit=np,penalties=[REG[k] for k in j+[g]],fixed=float(fixed),same_AB=j[2]==j[3])
    return V,A,meta
def bootstrap(test,V,A):
    # Predictions fixed. Re-solve weighted budget for each paired patient bootstrap.
    pid=test['pid'].long();n=int(pid.max())+1;w=test['w']
    y=test['blind']-test['read'];d=test['D'];V['MI']=test['MI']
    assert t.allclose(t.bincount(pid,w),w.new_full((n,),1/n))
    rank={k:t.unique(-v,sorted=True,return_inverse=True)[1] for k,v in V.items() if k!='mean'}
    h={k:gains(y,d,a) for k,a in A.items()}
    assert t.allclose(h['full'],y)
    # Identical draws to prior stats.py
    t.manual_seed(20261216)
    rows={}
    for i in range(0,4001,256):
        sz=min(256,4001-i)
        ix=t.randint(n,(sz,n),device='cuda')
        W=t.zeros_like(ix,dtype=t.double).scatter_add_(1,ix,t.ones_like(ix,dtype=t.double))
        if not i: W[0]=1
        W=W[:,pid]*w
        result={'blind':W@test['blind'],'delta':W@y,'D':W@d,'V':W@test['V']}
        for k,v in V.items():
            if k!='MI':
                result['mse_'+k]=W@(v-y).square()
                result['bias_'+k]=W@(v-y)
        for k,b in A.items():
            result['alpha_'+k]=W@b
            result['gain_'+k]=W@h[k]
            result['percent_'+k]=100*(W@h[k])/result['blind']
            result['crps_'+k]=result['blind']-W@h[k]
        for k,idx in rank.items():
            idx=idx.expand_as(W)
            mass=t.zeros_like(W).scatter_add_(1,idx,W)
            gt=(mass.cumsum(1)-mass).gather(1,idx);eq=mass.gather(1,idx).clamp_min(1e-20)
            for pct in [10,25,50,75]:
                b=pct/100
                a=W*((b-gt)/eq).clamp(0,1)
                assert (a.sum(1)-b).abs().max()<1e-8
                result[f'G{pct}_'+k]=(a-b*W)@y
                if pct==50 and k in ['raw','decomp']:
                    for mode,val in h.items():
                        result['joint_'+k+'_'+mode]=a@val
        for pref,main,refs in [('mse_','decomp',['raw','direct','residual','mean']),('G50_','decomp',['raw','direct','residual','MI']),
                               ('gain_','adaptive',['fixed','full']),('percent_','adaptive',['fixed','full']),
                               ('joint_','decomp_adaptive',['raw_full','raw_adaptive','decomp_full','decomp_fixed'])]:
            for ref in refs:result[pref+main+'_vs_'+ref]=result[pref+main]-result[pref+ref]
        for key,v in result.items():rows.setdefault(key,[]).append(v)
    out={}
    for key,vals in rows.items():
        y=t.cat(vals)
        assert y.isfinite().all()
        out[key]=[float(y[0]),*t.quantile(y[1:],y.new_tensor([.025,.975])).tolist()]
    return n,out
def run(key):
    tr=load('train' if key in ['dev','outer'] else 'val'+key)
    z=load(key)
    pred,alpha,meta=fit(tr,z['X'],z['post'])
    t.save((pred,alpha),f'locked_{key}_PRIVATE.pt')
    n,out=bootstrap(z,pred,alpha)
    meta.update(task=key,n=n,metrics=out,peak_MB=round(t.cuda.max_memory_allocated()/2**20,1))
    Path('result_'+key+'.json').write_text(json.dumps(meta,indent=1,allow_nan=False))
    print('done',key,n,round(time.monotonic()-start,2),meta['peak_MB'],flush=True)
if __name__=='__main__':
    probe()
    for key in sys.argv[1:]:run(key)
