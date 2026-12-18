"""Patient-nested BHB. Fit transforms and networks inside each split, seal ranks before paired replay."""
import math,sys,os,time,json,hashlib,itertools
from pathlib import Path
import numpy as np,torch
from torch import nn
os.umask(0o077)
root=Path.cwd()
base=root.parent/'veriworld_wm_20261217_v1'
sys.path[:0]=[str(root),str(root.parent/'veriworld_20261216_r2')]
import world as w, evaluate as e
torch.set_float32_matmul_precision('highest')
SEEDS=(1204,4921,7351)
def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def gpu(x):return torch.as_tensor(x,dtype=torch.double,device='cuda')
def cohort():
    file=base/'input_PRIVATE.npz'
    assert digest(file)=='c0d40a89a7f30fa0055352d206d6d30e2b8789e9a5a6bc28cb4eb2126c7ab091'
    a=dict(np.load(file))
    a['density']=np.load('density_PRIVATE.npy')
    assert np.allclose(np.bincount(a['pid'],weights=a['w']),1.)
    assert np.array_equal(a['fold'],(np.random.default_rng(20261217).permutation(132)%5)[a['pid']])
    return a
def split(a,test):
    assert set(a['pid'][test]).isdisjoint(a['pid'][~test])
    tr,te=[torch.as_tensor(np.flatnonzero(u),device='cuda') for u in (~test,test)]
    q,ev,p,y,wt=map(w.gpu,[a[k] for k in ('q','ev','panel','y','w')])
    j=ev[:,:,0].long();v=ev[:,:,1].clone()
    for k in (1,3,4,5):
        u=v[tr][j[tr]==k]
        assert len(u)>1
        v[j==k]=((v[j==k]-u.mean())/u.std().clamp_min(.05)).clamp(-5,5)
    t=ev[:,:,2]
    gap=torch.cat([torch.zeros_like(t[:,:1]),t[:,1:]-t[:,:-1]],1)
    xv=torch.stack([v,t,gap],-1)*(j>0)[:,:,None]
    cen=p[tr].median(0).values;scale=(p[tr]-cen).abs().median(0).values.clamp_min(1)*1.4826
    ym=y[tr].log().mean();ys=y[tr].log().std().clamp(.12,1.)
    return (q,j,xv),tr,te,(p-cen)/scale,(y.log()-ym)/ys,ym,ys,wt/wt[tr].mean(),y,cen,scale
def loss(f,r,y,wt):
    l,m,s,p=w.cond(f,r.clamp(-6,6));y=y.clamp(-5,5)
    return ((-w.logden(l,m,s,y)-.35*p-.6*w.logden(*w.marginal(f),y))*wt).mean()
def learn(kind,seed,data,smoke=False):
    x,tr,te,r,y,ym,ys,wt,truth,_,_=data
    torch.manual_seed(seed)
    net=w.World().cuda()
    opt=torch.optim.AdamW(net.parameters(),lr=.001,weight_decay=.01)
    for epoch in range(16):
        for b in tr[torch.randperm(len(tr),device='cuda')].split(32):
            opt.zero_grad(set_to_none=True)
            obj=loss(net(x,b),r[b],y[b],wt[b]);obj.backward()
            norm=nn.utils.clip_grad_norm_(net.parameters(),2.,error_if_nonfinite=True)
            if smoke:
                assert torch.isfinite(obj) and obj.is_cuda and norm>0
                pars=[p.grad for p in net.parameters() if p.grad is not None]
                assert len(pars)>8 and all(g.is_cuda and g.isfinite().all() for g in pars)
                assert any(p.grad is not None and p.grad.abs().sum()>0 for p in net.enc.parameters())
                w.log('gradient_pass',model=kind,card=torch.cuda.get_device_name(),n=len(b),gradients=len(pars))
                return
            opt.step()
    return net.eval()

def features(f,ym,ys,a,ix,sim=e.simulate):
    pre=e.native(w.marginal(f),ym,ys)
    v1,i1=sim(f,ym,ys,5839,512);v2,i2=sim(f,ym,ys,6173,512)
    l,m,s=pre
    def cdf(mid):return (l.exp()*torch.special.ndtr((mid[:,None]-m)/s)).sum(1)
    def quant(alpha):
        lo=(m-11*s).amin(1);hi=(m+11*s).amax(1)
        for _ in range(55):
            mid=.5*(lo+hi)
            test=cdf(mid)<alpha
            lo=torch.where(test,mid,lo);hi=torch.where(test,hi,mid)
        return mid.exp()
    u=cdf(m[:,0]*0+math.log(3.))
    L=l.view(len(ix),-1,4).log_softmax(2)
    q=gpu(a['q'][ix])*12.
    x=dict(V=.5*(v1+v2),MI=.5*(i1+i2),iqr=quant(.75)-quant(.25),med=quant(.5),u=u,risk=1-u,
           entropy=-(L.exp()*L).sum(2).mean(1),ell=q[:,0]-q[:,2],ta=q[:,2],density=gpu(a['density'][ix]))
    assert all(v.is_cuda and v.isfinite().all() for v in x.values()) and x['V'].min()>=-1e-8
    return x
def replay(pack,a):
    f,ym,ys,cen,scale,ix=[pack[k] for k in ('f','ym','ys','cen','scale','ix')]
    r=((w.gpu(a['panel'][ix])-cen)/scale).double()
    t=w.gpu(a['y'][ix]).double().log()
    post=e.native(w.cond(f,r)[:3],ym,ys)
    blind=e.crps(e.native(w.marginal(f),ym,ys),t);read=e.crps(post,t)
    assert all(v.isfinite().all() and v.min()>=-1e-8 for v in (blind,read))
    return blind,read
def save(p,obj):
    tmp=p.with_suffix('.tmp')
    torch.save(obj,tmp)
    tmp.replace(p)
def read(p):return torch.load(p,weights_only=False,map_location='cuda')
def run(a,held,smoke=False):
    test=np.isin(a['fold'],held)
    tr=np.flatnonzero(~test)
    ix=np.flatnonzero(test)
    assert set(a['pid'][tr]).isdisjoint(a['pid'][ix]) and set(a['draw'][tr]).isdisjoint(a['draw'][ix])
    # Zero withheld outcomes and panels before estimating any quantities.
    part={k:a[k].copy() for k in ('ev','q','w','y','pid','panel')}
    part['y'][test]=1.;part['panel'][test]=0.
    data=split(part,test)
    x,_,te,_,_,ym,ys,_,_,cen,scale=data
    assert all(v.is_cuda for v in list(x)+list(data[1:]))
    if smoke:
        learn('VW',1204,data,True)
        with torch.no_grad():
            f=e.pack([w.World().cuda().eval()],x,te[:2])
            features(f,ym,ys,a,ix[:2])
        return
    nets=[learn('VW',s,data) for s in SEEDS]
    with torch.no_grad():
        for j in held:
            mask=a['fold'][ix]==j
            idx=ix[mask]
            f=e.pack(nets,x,te[torch.as_tensor(mask,device='cuda')])
            pack=dict(ix=idx,x=features(f,ym,ys,a,idx),f=f,ym=ym,ys=ys,cen=cen,scale=scale,tr=tr)
            if len(held)==2:
                outer=next(k for k in held if k!=j)
                pack['blind'],pack['read']=replay(pack,a)
                save(dest/f'i{outer}_{j}_PRIVATE.pt',pack)
            else:save(dest/f'o{j}_PRIVATE.pt',pack)
if __name__=='__main__':
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.10)
    dest=Path('compact_PRIVATE');dest.mkdir(exist_ok=True)
    a=cohort()
    run(a,(0,1),True)
    tasks=list(itertools.combinations(range(5),2))+[(j,) for j in range(5)]
    for k,held in enumerate(tasks):
        run(a,held)
        torch.cuda.synchronize()
        w.log('fit_complete',number=k+1,total=len(tasks),held=held,peak_MB=torch.cuda.max_memory_allocated()//2**20)
        time.sleep(.2)
    w.log('done')

