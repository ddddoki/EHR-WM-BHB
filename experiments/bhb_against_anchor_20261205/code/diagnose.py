"""Reconstruct the previous box-constrained M4 objective from patient-held-out training forecasts."""
import json
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_latent_response_20261205"))
import train_response as old
from transfer import fit_expert,alternative,mix_posts,fit_gate
from regimes import risk


def audit(d,check_saved=True):
    nat=d["natural"];v=old.subset(d,nat);w=v["natw"]/v["natw"].sum()
    left=old.p.arms(v["source"],v["panel"])[1]
    right=tuple(torch.empty_like(t) for t in left)
    for f in range(3):
        tr=old.subset(d,d["fold"]!=f);te=old.subset(d,nat&(d["fold"]==f))
        assert set(tr["person"].tolist()).isdisjoint(te["person"].tolist())
        pred=old.p.arms(alternative(te,fit_expert(tr)),te["panel"])[1]
        for o,z in zip(right,pred):o[v["fold"]==f]=z
    y=v["y"];rb=risk(old.prev.before(v["source"]));u=4*rb*(1-rb)
    recovered=fit_gate(left,right,y,w,rb,old.p)
    saved=torch.load(old.HERE/f"{old.SEED}-response.pt",weights_only=True,map_location="cuda")["gate"]
    if check_saved and not old.p.smoke:torch.testing.assert_close(recovered,saved,rtol=1e-9,atol=1e-9)
    def terms(knots):
        a=(1-u)*knots[0]+u*knots[1]
        law=mix_posts(left,right,a)
        return old.p.crps(law,y),(risk(law)-(y>=3).double()).square()
    knots=w.new_tensor([.65,.65],requires_grad=True)
    c,b=terms(knots)
    ridge=.002*(knots-.35).square().sum()
    funcs=[w@c/3.104,.85*(w@b),ridge]
    derivatives=[torch.autograd.grad(t,knots,retain_graph=True)[0] for t in funcs]
    grid=[]
    for a in (0.,.35,.65,.85,1.):
        kk=w.new_full((2,),a);cc,bb=terms(kk);obj=w@cc/3.104+.85*(w@bb)+.002*(kk-.35).square().sum()
        grid.append(dict(weight=a,crps=float(w@cc),brier=float(w@bb),objective=float(obj)))
    fold_stats=[]
    c0,b0=terms(w.new_zeros(2))
    for f in range(3):
        ix=v["fold"]==f;wf=w[ix]/w[ix].sum()
        fold_stats.append(dict(fold=f,crps_improvement=float(wf@(c0[ix]-c[ix])),brier_improvement=float(wf@(b0[ix]-b[ix]))))
    return dict(seed=old.SEED,weights=recovered.tolist(),grid=grid,at_cap_derivatives={
        n:x.tolist() for n,x in zip(("CRPS_scaled","Brier_scaled","ridge","total"),[*derivatives,sum(derivatives)])},
        u_mean=float(w@u),u_sd=float((w@(u-(w@u)).square()).sqrt()),mean_abs_risk_difference=float(w@(risk(left)-risk(right)).abs()),
        folds=fold_stats)


if __name__=="__main__":
    data,_=old.prepare()
    diag=audit(data)
    (HERE/f"{old.SEED}-diagnostic.json").write_text(json.dumps(diag,indent=2))
    print(json.dumps(diag))
