"""Patient weighting, fold checks and reallocation helpers from the nested study."""
from nested import *
import csv
prior=BASE/'veriworld_budget_adaptive_20261217_v1'
sys.path[1:1]=[str(prior),str(BASE/'veriworld_quarter_20261217_v1'),str(BASE/'veriworld_mi_fusion_20261217_v1')]
from train import linefit, vec, X1, X2, channels, gates, score, weights, td, ints, frac, grouped, gradients, H
import selector
def check(outer,inner,t,a):
    assert t.get('blind_target') is True
    assert not np.any(a['q'][:,0]) and not t['x']['ell'].count_nonzero()
    assert torch.equal(t['x']['ta'],td(a['q'][t['ix'],2])*12.)
    ix=t['ix']
    assert np.array_equal(ix,np.flatnonzero(a['fold']==inner))
    ok=~np.isin(a['fold'],[outer,inner])
    assert np.array_equal(np.flatnonzero(ok),t['tr'])
    assert set(a['pid'][ok]).isdisjoint(a['pid'][~ok])
    assert set(t['x'])==set(selector.NAMES+['u'])
def wp(a,idx):
    n,p=np.unique(a['pid'][idx],return_inverse=True)
    n=len(n)
    wt=a['w'][idx]/n
    assert np.allclose(np.bincount(p,weights=wt),1/n)
    return td(wt),ints(p),n
def boot(wgt,p,n,j):
    torch.manual_seed(20261216+j+1)
    for start in range(0,4001,256):
        m=min(256,4001-start)
        samp=torch.randint(n,(m,n),device='cuda')
        mult=td(torch.zeros_like(samp)).scatter_add_(1,samp,td(torch.ones_like(samp)))
        if start==0:mult[0]=1
        yield mult[:,p]*wgt
def ci(x):
    assert len(x)==4001 and np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
