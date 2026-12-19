"""Refit three BHB readers on the original training folds. Keep all per-window data private."""
import os, sys, json, hashlib, time
from pathlib import Path
import numpy as np
import torch

os.umask(0o077)
HERE=Path(__file__).resolve().parent
SRC=HERE.parent/'veriworld_frozen_p0_20261218_v1'
sys.path.insert(0,str(SRC))
import wm_fit as F
LOCK='998e317fdb74a50d38884bb9a058251b501ebf0e3e678aa0c7cf9673364b386e'
def check_model(kind,j,ix):
    m=SRC/'results'/'world'/'locks.json'
    assert F.digest(m)==LOCK
    ref=json.loads(m.read_bytes())['models'][kind]
    p=SRC/'wm_PRIVATE'/kind/f's{j}.pt'
    assert F.digest(p)==ref['hashes'][j]
    cache=torch.load(p,map_location='cuda',weights_only=False)
    assert np.array_equal(cache['ix'],ix) and cache['held']==(j,)
    assert cache['seeds']==F.SEEDS and cache['blind_target']
    for k,v in ref['code'].items():
        loc=SRC/k if k.startswith('wm_') else (F.LEGACY/k if kind=='CircuITS' else F.BASE/'veriworld_20261216_r2'/k)
        assert F.digest(loc)==v,k
    return cache['V']
def labels(ix):
    with np.load(F.DATA,allow_pickle=False) as raw:
        return raw['panel'][ix].copy(),raw['y'][ix].copy()
def compact(kind,a,tr,ix,probe,old):
    import wm_adapt as A
    train,x=F.compact_inputs(a,tr,ix)
    if probe: A.learn(kind,F.SEEDS[0],train,smoke=True)
    nets=[A.learn(kind,s,train) for s in F.SEEDS]
    with torch.no_grad():
        assert all(next(net.parameters()).is_cuda for net in nets)
        fs=[]; vv=[]
        ym,ys=train[5:7]
        for batch in torch.arange(len(ix),device='cuda').split(24):
            f=A.e.pack(nets,x,batch)
            fs.append(f)
            vv.append(sum(A.e.simulate(f,ym,ys,seed,512)[0]*.5 for seed in (5839,6173)))
        v=torch.cat(vv)
        torch.testing.assert_close(v,old,rtol=1e-4,atol=1e-6)
        f=[torch.cat(parts) for parts in zip(*fs)]
        pre=A.e.native(A.w.marginal(f),ym,ys)
        panel,y=labels(ix)
        p=A.w.gpu(a['panel'])
        cen=p.median(0).values
        sc=(p-cen).abs().median(0).values.clamp_min(1)*1.4826
        r=((A.w.gpu(panel)-cen)/sc).double()
        post=A.e.native(A.w.cond(f,r)[:3],ym,ys)
        t=torch.as_tensor(y,device='cuda',dtype=torch.double).log()
        h=A.e.crps(pre,t)
        read=A.e.crps(post,t)
        return h,read,v
def circuit(kind,a,tr,ix,probe,old):
    import wm_circuit as C
    train,test,w,mu,sd=C.encode(a,tr,ix)
    sets=[]; values=[]
    for seed in F.SEEDS:
        net=C.train(train,w,seed,probe)
        assert next(net.parameters()).is_cuda
        probe=False
        laws=list(C.laws(net,test,mu,sd))
        sets.append(laws)
        u=C.uniforms(seed)
        values.append([l.joint(None,None,None,u)['value'] for l in laws])
    def dev(v):return torch.as_tensor(np.mean(v,axis=0),device='cuda',dtype=torch.double)
    v=dev(values)
    torch.testing.assert_close(v,old,rtol=1e-4,atol=1e-6)
    panel,y=labels(ix)
    h=[];r=[]
    for ls in sets:
        h.append([l.marginal(t,l.prior)['crps'] for l,t in zip(ls,y,strict=True)])
        r.append([l.marginal(t,l.posterior((p-l.mu[2:])/l.sd[2:]))['crps'] for l,p,t in zip(ls,panel,y,strict=True)])
    return dev(h),dev(r),v
def main():
    t=time.time()
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.05)
    torch.set_float32_matmul_precision('highest')
    kind=sys.argv[1]
    assert kind in ('EHR','Health','CircuITS')
    assert F.digest(F.DATA)=='c0d40a89a7f30fa0055352d206d6d30e2b8789e9a5a6bc28cb4eb2126c7ab091'
    if kind=='CircuITS':
        sys.path.insert(0,str(F.LEGACY))
        fn=circuit
    else:
        sys.path.insert(0,str(F.BASE/'veriworld_20261216_r2'))
        import wm_adapt
        wm_adapt.init(kind)
        fn=compact
    # Importing the R2 backbone sets "high" globally. Restore the original wm_fit setting.
    torch.set_float32_matmul_precision("highest")
    assert torch.get_float32_matmul_precision()=="highest"
    target=HERE/'native_PRIVATE'
    target.mkdir(exist_ok=True)
    assert not (target/(kind+'.pt')).exists()
    out=[]
    for j in range(5):
        a,tr,ix=F.inputs((j,))
        old=check_model(kind,j,ix)
        h,r,v=fn(kind,a,tr,ix,j==0,old)
        assert all(x.is_cuda and x.isfinite().all() and x.shape==old.shape and x.min()>=-1e-8 for x in (h,r,v))
        err=float((v-old).abs().max())
        out.append(dict(ix=ix,h=h,r=r,v=v,max_error=err))
        print(kind,'completed fold',j,'V error',err,'seconds',round(time.time()-t,1),'MiB',torch.cuda.max_memory_allocated()//2**20,flush=True)
    tmp=target/(kind+'.tmp')
    torch.save(out,tmp)
    tmp.replace(target/(kind+'.pt'))
    print('FINISHED',kind,flush=True)
if __name__=='__main__':main()
