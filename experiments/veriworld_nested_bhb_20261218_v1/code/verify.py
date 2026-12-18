"""Independent point checks on already scored ranks, using a sorted cumulative budget allocation."""
from nested import *
import csv
from joint import full_replay
def independent(v,w,b):
    # Evaluate each distinct score threshold, including ties.
    higher=(v[None,:]>v[:,None]).double()@w
    equal=(v[None,:]==v[:,None]).double()@w
    return ((b-higher)/equal).clamp(0,1)
def check(a,kind):
    folder=Path(kind+'_PRIVATE')
    out=Path(kind+'_results')
    res=list(csv.DictReader((out/'results.csv').open()))
    folds=list(csv.DictReader((out/'folds.csv').open()))
    meta=json.loads((out/'locks.json').read_bytes())
    err=0.;total=0;coverage=[]
    for j,info in enumerate(meta):
        p=folder/f'gate{j}';z=read(folder/f'o{j}_PRIVATE.pt');ix=z['ix']
        coverage.extend(ix.tolist())
        assert digest(p/'rank.npz')==info['rank_sha'] and digest(p/'selector.json')==info['sha256']
        values=dict(np.load(p/'rank.npz'))
        y0,y1=(replay if kind=='compact' else full_replay)(z,a)
        d=y0-y1
        wgt=gpu(a['w'][ix]);wgt/=wgt.sum()
        for i,h in enumerate([10,25,50,75]):
            for name,val in values.items():
                v=gpu(val[i] if val.ndim==2 else val)
                b=h/100
                act=independent(v,wgt,b)
                assert abs(float(wgt@act)-b)<1e-9
                # Directly compare two average CRPS levels (rather than a vector of gains).
                gain=(wgt@((1-b)*y0+b*y1)-wgt@((1-act)*y0+act*y1)).item()
                target,=[float(k['estimate']) for k in folds if int(k['budget'])==h and k['metric']==name and int(k['fold'])==j]
                err=max(err,abs(gain-target));total+=1
    assert sorted(coverage)==list(range(194)) and err<1e-9
    for k in res:
        f=[t for t in folds if t['budget']==k['budget'] and t['metric']==k['metric']]
        assert len(f)==5 and sum(int(t['n']) for t in f)==132
        assert abs(sum(int(t['n'])*float(t['estimate']) for t in f)/132-float(k['estimate']))<1e-10
    print(kind,total,err)
    return dict(reader=kind,allocations=total,maximum_absolute_difference=err,coverage=len(coverage),patients=132)
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.08)
    b=gpu([.2,.5,.3]); v=gpu([1,2,2]).requires_grad_()
    (b@v).backward()
    assert v.grad.is_cuda and torch.equal(v.grad,b)
    assert torch.allclose(independent(v,b,.4),gpu([0,.5,.5]))
    a=cohort()
    results=[check(a,k) for k in ('compact','large')]
    Path('checks.json').write_text(json.dumps(results,indent=2))
