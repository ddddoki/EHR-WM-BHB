"""Seal every policy before scoring any outer outcome. Run from this directory."""
import sys,os,hashlib,json,time
from pathlib import Path
import numpy as np,torch
import decision as D
base=Path(__file__).resolve().parent.parent
here=Path(__file__).resolve().parent
v2=base/'veriworld_p0_20261218_v2'
blind=v2/'blind'
sys.path.insert(0,str(v2/'ablate'))
import run_ablation as ref
from selector_ablation import fit,controls,merge
def init():
    os.umask(0o077)
    assert __debug__ and torch.cuda.device_count()==1
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    torch.cuda.set_per_process_memory_fraction(.064)
def cohort():
    a=ref.cohort(base)
    with np.load(base/ref.INPUT,allow_pickle=False) as raw:
        a['query']=raw['q'][:,1:].copy()
    assert a['query'].shape==(194,2)
    return a
def load(p):return torch.load(p,weights_only=False,map_location='cuda')
def blocks(a,j):
    train=[];digests=[]
    for k in range(5):
        inner=j!=k
        stem=f'i{j}_{k}' if inner else f'o{j}'
        u,checks=ref.read_block(a,blind/'large_PRIVATE',blind/'work_PRIVATE',j,k,True)
        cache=load(blind/'work_PRIVATE'/f'{stem}.pt')
        u['dis']=cache['extra']['dis']
        ix=cache['ix']
        if inner:
            u['A']=cache['extra']['A']
            # Fixed subfold assignment by patient within this excluded reader block.
            ids,p=np.unique(a['pid'][ix],return_inverse=True)
            sub=np.random.default_rng(81731+k).permutation(len(ids))%4
            u['subfold']=torch.as_tensor(sub[p],device='cuda')
            u['patient']=torch.as_tensor(p,device='cuda')
        checks=list(checks)
        for d in ('sim_PRIVATE','gp_PRIVATE'):
            path=here/d/(stem+'.pt')
            q=load(path)
            assert q['blind_target'] and all(np.array_equal(q[n],cache[n]) for n in ('ix','tr'))
            assert not set(q['extra']).intersection(u)
            u.update(q['extra']);checks.append(ref.digest(path))
        torch.testing.assert_close(u['V'],u['sv'],atol=2.e-9,rtol=1.e-7)
        torch.testing.assert_close(u['dis'],u['sdis'],atol=2.e-9,rtol=1.e-7)
        assert not {'end','ell','lag','prop','y','panel','blind','read'}.intersection(u)
        assert all(v.isfinite().all() and v.shape==(len(ix),) for v in u.values())
        if inner:train.append(u)
        else:
            assert not {'A','delta','patient','subfold'}.intersection(u)
            z=u
        digests.append(checks)
    return train,z,digests
def original(train,z):
    x=merge(train)
    out={}
    for name in ('full','no_sim','no_gp','neither'):
        m=fit(x,z,name,True)
        q=m.values
        E=torch.eye(len(q),device=q.device,dtype=q.dtype)
        branches=[E[list(m.small)].mean(0),E[list(m.broad)].mean(0)]
        if m.gp:branches.extend([E[-2],E[-1]])
        coeff=m.gate@torch.stack(branches)
        out['prior_'+name]=(q,coeff)
        if name=='full':
            out['prior_calibrated']=q[-1][None].expand(4,-1)
            out['prior_mtgp']=q[-2][None].expand(4,-1)
    for key,v in controls(x,z,True).items():out['prior_'+key]=v[None].expand(4,-1)
    return out
def build(j,a):
    train,z,inputs=blocks(a,j)
    methods,gates=D.predict(train,z)
    methods.update(original(train,z))
    assert len(methods)==34
    for k,v in methods.items():
        if isinstance(v,tuple):
            q,m=v
            assert m.shape==(4,len(q)) and (m>=0).all() and torch.allclose(m.sum(1),m.new_ones(4))
        else:q=v
        assert q.shape[1]==len(z['wt']) and q.isfinite().all()
    return methods,dict(fold=j,gates=gates,checks=inputs)
@torch.no_grad()
def run():
    init()
    start=time.monotonic()
    dest=here/'lock_PRIVATE';dest.mkdir(exist_ok=True)
    a=cohort();manifest=[]
    for j in range(5):
        methods,info=build(j,a)
        p=dest/f'{j}.pt';torch.save(methods,p)
        info.update(seal=ref.digest(p));manifest.append(info)
        print('sealed',j,len(methods),round(time.monotonic()-start,1),'s',flush=True)
    files=['forward_gp.py','scenario.py','lock.py','mechanistic.py','decision.py','protocol.md']
    path=here/'results'/'locks.json'
    ref.write_json(path,dict(folds=manifest,source={f:ref.digest(here/f) for f in files},
                               policies=list(methods),primary='utility_full'))
    print('locked',ref.digest(path),'peak',torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':run()
