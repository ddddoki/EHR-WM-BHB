from pathlib import Path
import numpy as np, torch as t,sys,os
os.umask(0o077)
P=Path(__file__).resolve().parent
R2=Path.cwd()
R1=R2.parent/'veriworld_20261216_r1'
sys.path[:0]=[str(R2),str(R1)]
from world import split_data
from stats import data,td
import frozen as f
def probe():
    t.manual_seed(42)
    x=t.tensor([.3,.6],device='cuda',dtype=t.double,requires_grad=True)
    d=x.new_tensor([.1,.05]);y=x.new_tensor([-.05,.12])
    g=(x*y+x*(1-x)*d).sum()
    g.backward()
    assert x.is_cuda and t.allclose(x.grad,y+(1-2*x)*d)
    assert (x.grad.isfinite()).all()
    print('gate gradient ok',t.cuda.get_device_name())
@t.no_grad()
def bhb(s):
    tr=s=='train'
    z=data(R1/('train_align_PRIVATE.npz' if tr else s+'_locked_PRIVATE.npz'))
    if tr:
        ms=[t.load(R1/f'{seed}-train_PRIVATE.pt',map_location='cuda',weights_only=True) for seed in f.protocol['seeds']]
        for m in ms[1:]:
            for k in ['q','panel','fold','person','y']:assert t.equal(m[k],ms[0][k])
        assert t.equal(ms[0]['fold'].flatten().double(),z['fold'].flatten())
        law=f.pool([f.tidy(m['alaw']) for m in ms])
        gs=[f.geometry(m,slice(None)) for m in ms]
        panel=ms[0]['panel']
        from replay import scores
        b,h=scores(law,gs,panel,ms[0]['y'],160)
        assert t.allclose(z['blind'],b,atol=1e-7) and t.allclose(z['read'],h,atol=1e-7)
    else:
        ms,law,gs=f.load(s)
        ix=z['ix'].long();panel=ms[0]['panel'][ix]
        law=f.take(law,ix);gs=[f.take(g,ix) for g in gs]
    u,w=f.gauss(96)
    p=f.cdf(law,t.logit(u).expand(len(panel),-1)).clamp(1e-14,1-1e-14)
    bounds=[f.invcdf(f.marginal(g),p) for g in gs]
    q=f.conditional(gs,panel[:,None],bounds)[0][:,0]
    D=(q-p).square()@(w/(1-u).square())
    if not tr:assert t.allclose(z['D'],D,atol=1e-9)
    z['D']=D
    z['X']=t.stack([z[k] for k in ['V','iqr','ell','ta','density','entropy','u']],1)
    z['panel']=panel.double().reshape(len(p),-1)
    return z
@t.no_grad()
def other(k):
    x,(_,dv,te),r,*_=split_data(k)
    for subset,ix in [('dev',dv),('',te)]:
        z=data(f'{subset}{k}_replay_PRIVATE.npz')
        assert t.allclose(-z['short'],(x[0][ix,0]-x[0][ix,2]).double())
        z['X']=t.stack([z['V'],z['SD'],-z['short'],x[0][ix,2].double(),(x[1][ix]>0).sum(1).double()],1)
        z['blind']=z['hidden'];z['panel']=r[ix].double()
        z['pid']=t.arange(len(ix),device='cuda');z['w']=t.ones_like(z['V'])/len(ix)
        yield z

def save(z,s):
    w=z['w'];pid=z['pid'].long()
    assert t.allclose(t.bincount(pid,w),w.new_full((int(pid.max())+1,),1/(int(pid.max())+1)))
    assert z['D'].min()>=-1e-9 and (z['V']>=0).all()
    z['D']=z['D'].clamp_min(0)
    z['post']=t.cat([z['X'],z['D'][:,None],(z['D']+1e-8).log()[:,None],z['panel']],1)
    keep=['X','post','pid','w','blind','read','D','V']+(['MI'] if 'MI' in z else [])
    assert all(z[k].is_cuda and z[k].isfinite().all() for k in keep)
    t.save({k:z[k].contiguous().clone() for k in keep},P/(s+'_PRIVATE.pt'))
    print('verified',s,len(w),len(t.unique(pid)),z['X'].shape[1],z['post'].shape[1],flush=True)
if __name__=='__main__':
    probe()
    for k in sys.argv[1:]:
        if k=='bhb':
            for s in ['train','dev','outer']:save(bhb(s),s)
        else:
            tr,te=other(int(k));save(tr,'val'+k);save(te,k)
    print('done',round(t.cuda.max_memory_allocated()/2**20,1),'MiB')
