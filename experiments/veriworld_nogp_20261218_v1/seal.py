"""Lock all five held-out rankings before any replay."""
from prep import *
import gates
@torch.no_grad()
def run():
    init()
    t=time.time()
    dst=here/'sealed_PRIVATE'
    dst.mkdir(exist_ok=True)
    out=here/'results'/'locks.json'
    assert not out.exists()
    sources={key:ref.digest(here/key) for key in ('prep.py','conditional.py','gates.py','seal.py')}
    m=dict(primary=gates.PRIMARY,control_families=gates.FAMILIES,source=sources,folds=[],
           budgets=list(gates.B),train_resamples=gates.N,paired_bootstrap=4000)
    for j in range(5):
        a=load(here/'packs_PRIVATE'/f'{j}.pt')
        predictions,tilt=gates.predict(a['x'],a['z'],j)
        if j==0:m.update(policies=list(predictions))
        assert m['policies']==list(predictions)
        p=dst/f'{j}.pt'
        torch.save(predictions,p)
        m['folds'].append(dict(fold=j,seal=ref.digest(p),fixed_tilt=tilt,
                               reader=ref.digest(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt')))
        print('sealed',j,'policies',len(predictions),'elapsed',round(time.time()-t,2),'peak_MiB',torch.cuda.max_memory_allocated()//2**20)
    ref.write_json(out,m)
    print('verified lock',ref.digest(out))
if __name__=='__main__':run()
