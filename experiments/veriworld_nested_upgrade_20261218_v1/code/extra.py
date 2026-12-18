from pathlib import Path
import sys,os,time,math,json,itertools
os.umask(0o077)
root=Path.cwd()
prior=root.parent/'veriworld_nested_bhb_20261218_v1'
sys.path.insert(0,str(prior))
import numpy as np,torch
from nested import digest,save,read,cohort,gpu
from assess import check,wp,H,boot,ci,td,ints,grouped,frac,vec,linefit,gradients
import direction
import mtexpert
src=prior/'large_PRIVATE'
private=Path('work_PRIVATE')
private.mkdir(exist_ok=True)
start=time.monotonic()
def log(msg,**kwargs):
    print(json.dumps({'sec':round(time.monotonic()-start,2),'msg':msg,**kwargs}),flush=True)
def setup():
    assert torch.cuda.is_available() and torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.055)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    return cohort()

def prepare():
    a=setup()
    t=read(src/'i0_1_PRIVATE.pt')
    assert direction.smoke(t)
    mtexpert.mt_scores(t['tr'],np.flatnonzero(np.isin(a['fold'],[0,1])),smoke=True)
    log("gradient pass",gpu=torch.cuda.get_device_name())
    for held in [(0,)]+list(itertools.combinations(range(5),2))+[(i,) for i in range(1,5)]:
        mask=np.isin(a['fold'],held)
        tr,te=np.flatnonzero(~mask),np.flatnonzero(mask)
        st=time.monotonic()
        mt=mtexpert.mt_scores(tr,te).detach()
        for j in held:
            inner=len(held)==2
            o=next((i for i in held if i!=j),j)
            name=f'i{o}_{j}' if inner else f'o{j}'
            t=read(src/(name+'_PRIVATE.pt'))
            check(o,j,t,a)
            assert np.array_equal(tr,t['tr']) and np.array_equal(t['ix'],te[a['fold'][te]==j])
            aug=direction.augment(t,a,inner)
            aug['mt']=mt[ints(np.flatnonzero(a['fold'][te]==j))]
            if not inner:
                ref=td(np.load(src/f'gate{j}/rank.npz')['MTGP'])
                rank=(ref.argsort().argsort()-mt.argsort().argsort()).abs()
                log('mt_check',j=j,max_abs_diff=float((ref-mt).abs().max()),max_rank_diff=int(rank.max()))
            save(private/f'{name}.pt',dict(ix=t['ix'],tr=tr,extra=aug))
        log("fit",held=held,elapsed=round(time.monotonic()-st,2),peak=int(torch.cuda.max_memory_allocated()/2**20))
        time.sleep(1)
    log("done")
if __name__=='__main__':prepare()
