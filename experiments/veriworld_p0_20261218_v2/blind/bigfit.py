"""Fold re-training, retaining only the joint-law parameters needed for internal replay."""
import large
from nested import save,cohort,digest,SEEDS,Path,itertools,torch,np,w,os,time,sys
assert torch.cuda.device_count()==1 and torch.cuda.is_bf16_supported()
torch.cuda.set_per_process_memory_fraction(.12)
os.umask(0o077)
assert digest(large.FULL)=='ebae682279c85e18e2f9ec383b85472b8918c5ffef378e1abf4967b482bd1b93'
dest=large.Path(__file__).resolve().parent/'fullfit_PRIVATE'
dest.mkdir(exist_ok=True)
a=cohort()
tasks=list(itertools.combinations(range(5),2))+[(i,) for i in range(5)]
def run(held,seed,smoke):
    mask=np.isin(a['fold'],held)
    tr=np.flatnonzero(~mask);ix=np.flatnonzero(mask)
    assert set(a['draw'][tr]).isdisjoint(a['draw'][ix])
    assert set(a['pid'][tr]).isdisjoint(a['pid'][ix])
    p,_,mu,sd=large.train_large(tr,ix,seed,smoke=smoke)
    assert all(t.is_cuda and t.isfinite().all() for t in (*p,mu,sd))
    assert p[0].shape==(len(ix),4) and torch.allclose(p[0].sum(1),torch.ones_like(p[0][:,0]))
    return dict(p=p,mu=mu,sd=sd,tr=tr,ix=ix,blind_target=True,seed=seed)
run(tasks[0],SEEDS[0],True)
w.log('gradient_pass',card=torch.cuda.get_device_name())
for i,held in enumerate(tasks):
    for seed in SEEDS:
        file=dest/f's{i}_{seed}.pt'
        if file.exists():continue
        claim=file.with_suffix('.lock')
        try:claim.touch(exist_ok=False)
        except FileExistsError: continue
        t=time.monotonic()
        try:save(file,run(held,seed,False))
        finally:claim.unlink(missing_ok=True)
        torch.cuda.synchronize()
        w.log('finished',task=i,seed=seed,n=len(list(dest.glob('*.pt'))),total=45,dt=round(time.monotonic()-t,2),
              peak_MB=torch.cuda.max_memory_allocated()//2**20)
        time.sleep(.75)
w.log('worker_done')
