"""A half budget in each observable horizon stratum, with tie randomization."""
import numpy as np
def allocated(score,w,late):
    out=np.zeros_like(w);late=np.asarray(late,bool)
    for mask in (late,~late):
        if not mask.any():continue
        ww=w[:,mask]
        _,ix=np.unique(-score[mask],return_inverse=True)
        m=ww@np.eye(ix.max()+1)[ix];before=np.cumsum(m,axis=1)-m;budget=ww.sum(1,keepdims=True)/2
        out[:,mask]=ww*np.clip((budget-before)/m.clip(1e-18),0,1)[:,ix]
    np.testing.assert_allclose(out.sum(1),.5*w.sum(1),atol=1e-10)
    return out
def choose_rule(x,w,person,late,gain):
    _,idx=np.unique(person,return_inverse=True);n=idx.max()+1
    w=w/w.sum();rng=np.random.default_rng(9531)
    counts=np.vstack([np.ones(n),*[np.bincount(i,minlength=n) for i in rng.integers(n,size=(1000,n))]])
    W=counts[:,idx]*w[None];W/=W.sum(1,keepdims=True)
    picks=[];diagnostics=[]
    for group in (False,True):
        mask=late==group;wg=W*mask[None]
        vals=np.stack([allocated(x[:,i],wg,late)@gain-.5*(wg@gain) for i in range(x.shape[1])],1)
        safe=vals[0]-vals[1:].std(0)
        picks.append(int(np.argmax(safe)));diagnostics.append(dict(mean=vals[0].tolist(),se=vals[1:].std(0).tolist()))
    return picks,diagnostics
