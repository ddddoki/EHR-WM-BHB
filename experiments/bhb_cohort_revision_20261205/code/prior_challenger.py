"""Secondary B1 experiment: patient-exclusive local calibration of the prior CDF."""
from pathlib import Path
import os,sys,json,hashlib
import numpy as np
import torch
SRC=Path(__file__).resolve().parent;OLD=SRC.parent/"bhb_unified_heads_20261205"
sys.path[:0]=[str(OLD),str(SRC.parent/"bhb_locked_reader_20261205")]
from data import p,folds,crossfit,SEED,eval_data
from laws import cdf,qgrid,td
from unified_fit import take
from residuals import guard,GRID
from run import store_np,save
os.umask(0o077)
def features(d,law):
    level,rel=p.last_labs(d);h=p.history(d)
    return torch.cat((h[:,1:],(rel*level).clamp(-4,4),rel,((law[0]*law[1]).sum(1))[:,None]),1)
def pit(law,y):return torch.special.ndtri(cdf(law,y.log()[:,None])[:,0].clamp(.002,.998))
def pred(test,bank,z,w,u):
    # Locally weighted PIT kernel. The kernel preserves uniformity in expectation
    # under a calibrated continuous forecast and independently uniform PIT.
    scale=bank.std(0).clamp_min(.35)
    dist=torch.cdist(test/scale,bank/scale).square()/bank.shape[1]
    bw=dist.kthvalue(min(50,len(bank)),dim=1).values.clamp_min(.08)
    logits=w.clamp_min(1e-16).log()[None]-dist/bw[:,None]
    assert torch.isfinite(logits).all()
    mass=(logits-logits.amax(1,keepdim=True)).exp()
    weights=mass/mass.sum(1,keepdim=True)
    torch.testing.assert_close(weights.sum(1),torch.ones_like(bw),atol=1e-10,rtol=0)
    ans=[]
    for i in range(0,len(u),24):
        rank=torch.special.ndtri(u[i:i+24].clamp(1e-14,1-1e-14))
        smoothed=torch.special.ndtr((rank[:,:,None]-.93675*z)/.35)
        ans.append((smoothed*weights[i:i+24,None]).sum(-1))
    result=torch.cat(ans)
    assert torch.isfinite(result).all() and (result.diff(dim=1)>=-1e-10).all()
    if u[:,-1].min()>.9999:assert result[:,-1].min()>.999
    return result
def score(u,w):
    ind=torch.arange(u.shape[1],device=u.device)>=u.shape[1]//2
    return (w*(u-ind.double()).square()).sum(1)
def run():
    if "--probe" in sys.argv:
        feat=td(np.arange(80).reshape(20,4))/80;z=td(np.linspace(-2,2,20));u=td([[.1,.25,.6,.9]])
        v=pred(feat[:1],feat[1:],z[1:],torch.ones_like(z[1:]),u)
        assert (v.diff()>0).all();g=td(.25).requires_grad_();score(u+g*(v-u),u*0+1).sum().backward()
        assert g.grad.abs()>1e-12;print("GPU probe passed");return
    pp,aa,bb=[p.base.arr("train-"+k) for k in "PAB"];meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    a=p.base.take(aa,meta["A_mask"].bool());b=p.base.take(bb,meta["B_mask"].bool())
    grp=folds(b["person"],pp["person"]);fold=grp[a["person"].long()]
    law=crossfit(p,grp);y=a["y"].double();w=meta["A_weights"].double()
    x=features(a,law);z=pit(law,y);xx,iw=qgrid(y,80);u=cdf(law,xx.log())
    vv=torch.empty_like(u)
    for f in range(10):
        te=fold==f;tr=~te
        assert set(a["person"][te].tolist()).isdisjoint(a["person"][tr].tolist())
        vv[te]=pred(x[te],x[tr],z[tr],w[tr],u[te])
    scores=torch.stack([score(u+g*(vv-u),iw) for g in GRID],1)
    chosen,stats=guard(scores,1,a["person"],w,y)
    ck=SRC/f"{SEED}-local-prior.pt";save(ck,dict(gate=chosen,x=x,z=z,w=w))
    sha=hashlib.sha256(ck.read_bytes()).hexdigest()
    for sp in ("dev","outer"):
        ae,_=eval_data(sp)
        with np.load(OLD/"postfreeze_scores_PRIVATE.npz") as f:ye=td(f[sp+"_A"])
        xx,iw=qgrid(ye,180);u=cdf(ae["law"],xx.log())
        alt=pred(features(ae,ae["law"]),x,z,w,u)
        with np.load(OLD/f"{SEED}-{sp}-bridge_PRIVATE.npz") as f:torch.testing.assert_close(score(u,iw),td(f["A"]),atol=2e-7,rtol=0)
        store_np(SRC/f"{SEED}-{sp}-localprior_PRIVATE.npz",dict(old=u,new=u+chosen*(alt-u),full=alt,weight=iw,gate=td(chosen)))
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==sha
    (SRC/f"{SEED}-localprior.json").write_text(json.dumps(dict(seed=SEED,gate=chosen,stats=stats,sha256=sha)))
    print("complete",SEED,chosen,flush=True)
if __name__=="__main__":run()
