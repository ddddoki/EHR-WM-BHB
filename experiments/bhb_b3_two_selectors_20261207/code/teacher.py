"""Construct the three-member M1+M2 teacher using held-out training patients."""
from pathlib import Path
import sys
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
TMP=HERE.parents[4]/"tmp"/HERE.name
STAGE=TMP/"reader"
sys.path.insert(0,str(STAGE/"bhb_fixed_three_prior_20261205"))
from ensemble import p,geometry,conditional,marginal,pool,tidy,td,qgrid,cdf,invcdf
from data import old,expanded,crossfit
from laws import get_geom
from modules_new import Heads,condition,energy


def calibrate(source,data,tr,fold):
    ctx=dict(source=source,features=old.prev.features(data,source),geom=old.geometry(source))
    h=Heads().cuda()
    w=data["weight"]/data["weight"].sum()
    grids=[p.sobol_grid(p.seed+891+i,4096) for i in range(4)]
    optimizer=torch.optim.Adam([h.calibration],lr=.03)
    for i in range(84):
        optimizer.zero_grad()
        joint=h(ctx,5)
        _,nll=condition(joint,data["panel"].double())
        es=energy(joint,grids[i%4],data["panel"].double(),data["y"].double(),p.sd[1])
        loss=w@(es+.12*nll)+.018*h.calibration.square().sum()
        loss.backward()
        assert torch.isfinite(h.calibration.grad).all()
        optimizer.step()
    return h.calibration.detach()


def member():
    aa,bb,pp=[p.base.arr("train-"+k) for k in "ABP"]
    group=torch.zeros(int(pp["person"].max())+1,device="cuda",dtype=torch.long)
    group[pp["person"].long()]=pp["fold"].long()
    assert torch.equal(group[pp["person"].long()],pp["fold"].long())
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    ma,mb=[meta[k+"_mask"].bool() for k in "AB"]
    d=p.base.take(bb,mb);d["weight"]=meta["B_weights"].double()
    lut=torch.as_tensor(np.load(STAGE/"bhb_unified_heads_20261205/train-BtoA_PRIVATE.npy"),device="cuda")
    link=(ma.long().cumsum(0)-1)[lut[mb]]
    assert ma[lut[mb]].all() and torch.equal(aa["y"][ma][link],d["y"])
    raw=p.at(p.prior.make_train_joint(p.seed,bb),mb)
    folds=d["fold"];assert len(d["y"])==147 and d["person"].unique().numel()==102
    probe="--probe" in sys.argv
    if probe:
        head=Heads().cuda()
        s=p.at(raw,slice(0,4));ds=p.base.take(d,slice(0,4))
        # Source state from the historical head has a shared slope; match that
        # shape by applying its initialized calibration for this computation.
        cal=p.PanelCalibration(p.sd,mixture=True).cuda()
        source=cal(s,*p.inputs(ds))
        ctx=dict(source=source,features=old.prev.features(ds,source),geom=old.geometry(source))
        obj=energy(head(ctx,5),p.sobol_grid(1204,128),ds["panel"].double(),ds["y"].double(),p.sd[1]).mean()
        obj.backward()
        assert torch.isfinite(head.calibration.grad).all() and head.calibration.grad.norm()>0
        print("Teacher CUDA loss/gradient probe passed.",flush=True);return
    laws=p.at(crossfit(p,group),link)
    geoms={}
    for f in range(3):
        tr=folds!=f;te=~tr
        assert set(d["person"][tr].tolist()).isdisjoint(d["person"][te].tolist())
        ds=p.base.take(d,tr);vs=p.base.take(d,te)
        fit=p.fit_joint(p.at(raw,tr),p.inputs(ds),ds["y"].double(),ds["panel"].double(),ds["weight"],"main")
        with torch.no_grad():
            train_src=fit(p.at(raw,tr),*p.inputs(ds))
            test_src=fit(p.at(raw,te),*p.inputs(vs))
        cal=calibrate(train_src,ds,tr,f)
        ctx=dict(source=test_src,features=old.prev.features(vs,test_src),geom=old.geometry(test_src))
        geom=get_geom(old.transfer_panel(expanded(test_src),ctx,cal))
        for key,v in geom.items():
            if key not in geoms:geoms[key]=v.new_empty((len(folds),*v.shape[1:]))
            geoms[key][te]=v
        print("Teacher held-out fold complete",p.seed,f,flush=True)
    torch.save(dict(law=[v.detach().cpu() for v in laws],geom={k:v.cpu() for k,v in geoms.items()},
                    panel=d["panel"].cpu(),y=d["y"].cpu(),person=d["person"].cpu(),fold=folds.cpu()),TMP/f"teacher-{p.seed}_PRIVATE.pt")


@torch.no_grad()
def combine():
    members=[torch.load(TMP/f"teacher-{s}_PRIVATE.pt",weights_only=True,map_location="cuda") for s in (1204,4921,7351)]
    for m in members[1:]:
        for k in ("panel","y","person","fold"):assert torch.equal(m[k],members[0][k])
    y=members[0]["y"].double();panel=members[0]["panel"].double()
    law=pool([tidy(m["law"]) for m in members]);gs=[geometry(m,slice(None)) for m in members]
    x,w=qgrid(y,160);u=cdf(law,x.log()).clamp(1e-14,1-1e-14)
    post,_=conditional(gs,panel[:,None],[invcdf(marginal(g),u) for g in gs])
    ind=(x>=y[:,None]).double()
    gain=((u-ind).square()-(post[:,0]-ind).square()).mul(w).sum(1)
    assert gain.isfinite().all()
    np.savez_compressed(TMP/"teacher_PRIVATE.npz",gain=gain.cpu().numpy(),y=y.cpu().numpy(),panel=panel.cpu().numpy(),fold=members[0]["fold"].cpu().numpy())


if __name__=="__main__":
    if "--combine" in sys.argv:combine()
    else:member()
