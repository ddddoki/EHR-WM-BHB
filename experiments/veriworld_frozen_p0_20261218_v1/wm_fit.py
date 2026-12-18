"""Fold-disjoint BHB world-model rankings, without target draw time.

Run one process per assigned GPU. Task IDs 0..4 exclude one outer fold.
IDs 5..14 exclude the pairs (0,1), (0,2), ... (3,4) in lexicographic order.
Only the training indices supply panel values and BHB outcomes. The common
forecasting reader, calibration and policy evaluation are separate steps.
"""
import os,sys,hashlib,time,itertools,json,argparse
from pathlib import Path
import numpy as np
import torch
os.umask(0o077)
HERE=Path(__file__).resolve().parent
BASE=HERE.parent
WM=BASE/'veriworld_wm_20261217_v1'
DATA=WM/'input_PRIVATE.npz'
LEGACY=WM/'legacy'
SEEDS=(1204,4921,7351)
TASKS=[(j,) for j in range(5)]+list(itertools.combinations(range(5),2))
KINDS=('EHR','Health','VW','CircuITS')
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
def report(**d):
    print(json.dumps(d,allow_nan=False),flush=True)
def inputs(held):
    with np.load(DATA,allow_pickle=False) as raw:
        a={k:raw[k] for k in ('pid','draw','fold','w','ev')}
        assert len(a['pid'])==194 and len(set(a['pid']))==132 and len(set(a['draw']))==135
        assert np.array_equal(a['fold'],(np.random.default_rng(20261217).permutation(132)%5)[a['pid']])
        assert np.allclose(np.bincount(a['pid'],weights=a['w']),1.)
        mask=np.isin(a['fold'],held)
        tr=np.flatnonzero(~mask)
        ix=np.flatnonzero(mask)
        for k in ['pid','draw']:
            assert set(a[k][tr]).isdisjoint(a[k][ix])
        q=np.zeros((len(mask),3),dtype=np.float64)
        q[:,1:]=raw['q'][:,1:]
        assert not q[:,0].any() and (q[:,1]>0).all() and (q[:,2]+1.e-8>=q[:,1]).all()
        a['q']=q
        # No held-out panel or target is retained in training tensors.
        a['panel']=raw['panel'][tr].copy()
        a['y']=raw['y'][tr].copy()
        assert a['panel'].shape==(len(tr),3) and a['y'].shape==(len(tr),)
    return a,tr,ix

def compact_inputs(a,tr,ix):
    # Reproduce the compact BHB adaptations' training-only transforms.
    from wm_adapt import w
    q,ev,p,y,wt=map(w.gpu,[a[k] for k in ('q','ev','panel','y','w')])
    assert q[:,0].count_nonzero()==0 and len(q)==len(tr)+len(ix)
    ti=torch.as_tensor(tr,device='cuda')
    j=ev[:,:,0].long();v=ev[:,:,1].clone()
    for k in (1,3,4,5):
        u=v[ti][j[ti]==k]
        assert len(u)>1
        v[j==k]=((v[j==k]-u.mean())/u.std().clamp_min(.05)).clamp(-5,5)
    t=ev[:,:,2]
    gap=torch.cat([torch.zeros_like(t[:,:1]),t[:,1:]-t[:,:-1]],1)
    xv=torch.stack([v,t,gap],-1)*(j>0)[:,:,None]
    cen=p.median(0).values;scale=(p-cen).abs().median(0).values.clamp_min(1)*1.4826
    ym=y.log().mean();ys=y.log().std().clamp(.12,1.)
    x=(q,j,xv)
    train_x=tuple(z[ti] for z in x)
    te=torch.as_tensor(ix,device='cuda')
    test_x=tuple(z[te] for z in x)
    train=(train_x,torch.arange(len(tr),device='cuda'),None,(p-cen)/scale,
           (y.log()-ym)/ys,ym,ys,wt[ti]/wt[ti].mean(),None)
    return train,test_x
def compact(kind,a,tr,ix,probe):
    import wm_adapt as A
    train,x=compact_inputs(a,tr,ix)
    if probe:A.learn(kind,SEEDS[0],train,smoke=True)
    nets=[A.learn(kind,seed,train) for seed in SEEDS]
    with torch.no_grad():
        # Each history is scored using only locked fitted laws and panel times.
        # Chunking reuses common Sobol draws across all windows.
        chunks=[]
        for idx in torch.arange(len(ix),device='cuda').split(24):
            f=A.e.pack(nets,x,idx)
            u,_=A.e.simulate(f,train[5],train[6],5839,512)
            v,_=A.e.simulate(f,train[5],train[6],6173,512)
            chunks.append(.5*(u+v))
        return torch.cat(chunks)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('kind',choices=KINDS)
    parser.add_argument('ids',nargs='*',type=int)
    args=parser.parse_args()
    ids=args.ids or list(range(len(TASKS)))
    assert __debug__ and torch.cuda.device_count()==1 and len(set(ids))==len(ids)
    assert set(ids)<=set(range(15))
    assert digest(DATA)=='c0d40a89a7f30fa0055352d206d6d30e2b8789e9a5a6bc28cb4eb2126c7ab091'
    torch.set_num_threads(1)
    torch.cuda.set_per_process_memory_fraction(.064)
    kind=args.kind
    if kind=='CircuITS':
        sys.path.insert(0,str(LEGACY))
        import wm_circuit
        fn=wm_circuit.compute
    else:
        r2=Path(os.environ.get('WM_R2',BASE/'veriworld_20261216_r2')).resolve()
        if (r2/'world.py').exists():sys.path.insert(0,str(r2))
        import wm_adapt
        wm_adapt.init(kind)
        fn=compact
    torch.set_float32_matmul_precision('highest')
    path=HERE/'wm_PRIVATE'/kind
    path.mkdir(exist_ok=True,parents=True)
    report(event='start',kind=kind,tasks=ids,gpu=torch.cuda.get_device_name())
    files=[Path(__file__).resolve(),HERE/('wm_circuit.py' if kind=='CircuITS' else 'wm_adapt.py')]
    if kind=='CircuITS':
        files+=[LEGACY/n for n in ['circfit.py','circuit_law.py']]
    else:
        files+=[Path(m.__file__) for m in (wm_adapt.w,wm_adapt.e)]
    code={f.name:digest(f) for f in files}
    probe=True
    for t in ids:
        hung=TASKS[t]
        out=path/f's{t}.pt'
        a,tr,ix=inputs(hung)
        if out.exists():
            old=torch.load(out,weights_only=False,map_location='cpu')
            assert old['code']==code and old['held']==hung and old['seeds']==SEEDS
            assert old['blind_target'] and old['model']==kind
            assert np.array_equal(old['tr'],tr) and np.array_equal(old['ix'],ix)
            assert old['V'].shape==(len(ix),) and old['V'].isfinite().all()
            report(event='cached',kind=kind,task=t)
            continue
        start=time.monotonic()
        v=fn(kind,a,tr,ix,probe)
        probe=False
        assert v.dtype==torch.float64 and v.is_cuda and v.shape==(len(ix),)
        assert v.isfinite().all() and v.min()>=-1e-8
        body=dict(held=hung,tr=tr,ix=ix,V=v.detach().clone(),seeds=SEEDS,model=kind,blind_target=True,code=code)
        tmp=out.with_suffix('.tmp')
        torch.save(body,tmp)
        tmp.replace(out)
        torch.cuda.synchronize()
        report(event='done',kind=kind,task=t,seconds=round(time.monotonic()-start,2),
               peak_MiB=torch.cuda.max_memory_allocated()//2**20)
    report(event='complete',kind=kind)
if __name__=='__main__':main()
