"""Patient-blocked near-final readouts and two jointly coherent, post-report updates."""
from pathlib import Path
import hashlib
import json
import math
import os
import sys
import time

import numpy as np
import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_against_anchor_20261205"))
from diagnose import old
from heads_anchor import expanded
from transfer import coordinates

p=old.p
SEED=p.seed
os.umask(0o077)

def prepared():
    raw=p.base.arr("train-B")
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    keep=meta["B_mask"].bool()
    data=p.base.take(raw,keep)
    base=p.at(p.prior.make_train_joint(SEED,raw),keep)
    inputs=p.inputs(data)
    weights=meta["B_weights"].double()
    assert data["natural"].all() and abs(float(weights.sum())-1)<1e-7
    y=data["y"].double();panel=data["panel"].double()
    people=data["person"];unique=people.unique(sorted=True)
    assert len(people)==147 and len(unique)==102
    g=torch.Generator(device="cpu").manual_seed(20261205)
    perm=unique[torch.randperm(len(unique),generator=g).to(people.device)]
    folds=torch.empty_like(people)
    for i,person in enumerate(perm):folds[people==person]=i%10
    source=tuple(torch.empty_like(v) for v in base)
    counts=[]
    for f in range(10):
        test=folds==f;train=~test
        assert set(people[train].tolist()).isdisjoint(people[test].tolist())
        counts.append(len(people[train].unique()))
        readout=p.fit_joint(p.at(base,train),p.at(inputs,train),y[train],panel[train],weights[train],"main")
        with torch.no_grad():
            for buf,val in zip(source,readout(p.at(base,test),*p.at(inputs,test))):buf[test]=val
    return dict(source=source,features=old.prev.features(data,source),panel=panel,y=y,w=weights,
                person=people,fold=folds),counts

def data_slice(d,idx):
    return old.archived.with_geometry(old.prev.take(d,idx))

class Update(nn.Module):
    def __init__(self):
        super().__init__()
        self.shift=nn.Parameter(torch.zeros(3,2,dtype=torch.float64))
        self.tail=nn.Parameter(torch.zeros(3,2,dtype=torch.float64))

    def forward(self,d,stage):
        src=d["source"];w,x,L,m,b,s=expanded(src)
        axes=coordinates(src,d["geom"])
        ones,short,_,prior,history=d["features"]["context"].T
        feats=torch.stack((ones,short,history),1)
        moderate=.7*(feats@self.shift).tanh() if stage in (2,4) else x.new_zeros(len(x),2)
        # Marginal chance of the event within each BHB branch, before seeing the panel.
        total=(s.square()+b.square().sum(2)).sqrt()
        event=torch.special.ndtr((m-math.log(3.))/total)
        contrast=event-(w*event).sum(1,keepdim=True)
        tail_feats=torch.stack((ones,prior,history),1)
        tilt=1.3*(tail_feats@self.tail).tanh() if stage in (3,4) else torch.zeros_like(moderate)
        # Both terms modify only the two directions carrying blood-ketone information.
        offset=(moderate[:,None,:]+contrast[:,:,None]*tilt[:,None,:])@axes
        moved=offset@L.transpose(1,2)
        return (w,x+moved,L,m,b,s),offset

def panel_transport(j,offset,d,cal):
    if cal is None:return j
    az=old.transfer_panel(j,d,cal)
    null=d["geom"][3];sparse=d["features"]["context"][:,2]
    eye=torch.eye(3,device=null.device,dtype=null.dtype)
    scale=(.65*(cal[4]+cal[5]*sparse).tanh()).exp()
    shear=(null@(.55*cal[6:].tanh().view(3,3)))@(eye-null)
    basis=d["source"][2]@(eye+(scale-1)[:,None,None]*null+shear)
    return (az[0],az[1]+offset@basis.transpose(1,2),*az[2:])

def losses(law,y):
    w,m,s=law
    grid=torch.linspace(3,15,49,dtype=y.dtype,device=y.device)
    cdf=(w[:,:,None]*torch.special.ndtr((grid.log()-m[:,:,None])/s[:,:,None])).sum(1)
    tail=torch.trapezoid((cdf-(y[:,None]<=grid).double()).square(),grid,dim=1)
    return p.crps(law,y),tail,(old.risk(law)-(y>=3).double()).square()

def fit(h,d,stage):
    par=h.shift if stage==2 else h.tail
    opt=torch.optim.Adam([par],lr=.035)
    w=d["w"]/d["w"].sum()
    for it in range(2 if p.smoke else 100):
        h.zero_grad(set_to_none=True)
        j,_=h(d,stage)
        c,t,br=losses(old.condition(j,d["panel"])[0],d["y"])
        scores=(c+.6*t)/3.104 if stage==2 else br+.12*c/3.104
        obj=w@scores+.012*par.square().sum()
        obj.backward()
        assert torch.isfinite(obj) and par.grad.isfinite().all()
        if it==0:assert par.grad.norm()>1e-12
        opt.step()
    return h.eval()

def run():
    start=time.monotonic()
    spec=next(s for s in json.loads((HERE/"anchor.json").read_bytes())["checkpoints"] if s["seed"]==SEED)
    for k in ("parent","panel"):assert old.digest(p.ROOT/spec[k+"_file"])==spec[k+"_sha256"]
    cal=torch.load(p.ROOT/spec["panel_file"],weights_only=True,map_location="cuda")["report"]["calibration"]
    d,counts=prepared()
    whole=data_slice(d,slice(None))
    # Each M4 training window sees an M2 learned without its own patient.
    held_offsets=torch.empty_like(whole["source"][1])
    for g in range(3):
        te=(d["fold"]%3)==g
        ht=fit(Update().cuda(),data_slice(d,~te),2)
        with torch.no_grad():held_offsets[te]=ht(data_slice(d,te),2)[1]
    # Fixed additive offsets allow cross-fitted M2 predictions in M4's loss.
    class WithOOF(Update):
        def forward(self,ds,stage):
            joint,offset=super().forward(ds,3)
            w,x,L,m,b,s=joint
            return (w,x+held_offsets@L.transpose(1,2),L,m,b,s),offset+held_offsets
    m2=fit(Update().cuda(),whole,2)
    m4=fit(WithOOF().cuda(),whole,4)
    solo=fit(Update().cuda(),whole,3)
    with torch.no_grad():m2.tail.copy_(m4.tail)
    err=0.
    def check(raw,adapted,panel):
        nonlocal err
        a=old.condition(raw,panel)[0];b=old.condition(adapted,panel)[0]
        for u,v in zip(a,b):
            torch.testing.assert_close(u,v,atol=2e-7,rtol=2e-7)
            err=max(err,float((u-v).abs().max()))
    with torch.no_grad():
        j,dx=m2(whole,4)
        check(j,panel_transport(j,dx,whole,cal),whole["panel"])
    if p.smoke:
        print("GPU smoke and both gradients passed; frozen M5 posterior error",err,flush=True);return
    ck=HERE/f"{SEED}-candidate.pt"
    torch.save(dict(shift=m2.shift.detach(),tail=m2.tail.detach(),solo=solo.tail.detach(),
               parent=spec["parent_sha256"],M5=spec["panel_sha256"]),ck)
    with torch.no_grad():
        for sp in ("dev","outer"):
            bb=p.base.arr("inner_validation-B") if sp=="dev" else p.bundle(p.FIX/"outer-B-input_PRIVATE.npz")
            z=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz")
            src=tuple(z[k] for k in p.tag)
            prior=old.prev.before(src); panel=bb["panel"].double()
            data=dict(source=src,features=old.prev.features(bb,src),geom=old.geometry(src))
            for stage in (1,2,3,4):
                j,offset=(solo if stage==3 else m2)(data,stage)
                az=panel_transport(j,offset,data,cal);check(j,az,panel)
                for u,v in zip((az[0],az[3],(az[4].square().sum(2)+az[5].square()).sqrt()),prior):
                    torch.testing.assert_close(u,v,rtol=2e-7,atol=2e-7)
                out=old.archived.encode_joint(az,prior,panel)
                out.update(policy=z["policy"],train_policy=z["train_policy"])
                np.savez_compressed(HERE/f"{SEED}-{sp}-{stage}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    audit=dict(seed=SEED,seconds=time.monotonic()-start,readout_training_patients=counts,natural_patients=102,
               windows=147,checkpoint_sha256=old.digest(ck),frozen_parent=spec["parent_sha256"],
               frozen_M5=spec["panel_sha256"],max_M5_error=err,
               center=m2.shift.tolist(),tail=m2.tail.tolist(),solo_tail=solo.tail.tolist())
    (HERE/f"{SEED}-done.json").write_text(json.dumps(audit,indent=2))
    print("completed",SEED,audit["seconds"],flush=True)
if __name__=="__main__":run()
