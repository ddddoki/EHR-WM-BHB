"""Freeze the six-revision main parent, crossfit each residual, then apply to archived parent outputs."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from addons import AddOn,features,prob

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"bhb_six_revision_20261205"
sys.path.insert(0,str(PARENT))
import worker as prev
from modules import SparseCalibration
sys.path.insert(0,str(HERE.parent/"bhb_sparse_readout_20261204"))
from readout import SparseBHBReadout

seed=prev.seed
smoke=prev.smoke
tag=prev.tag
theta_hash=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
os.umask(0o077)


def quantile(v,w):
    order=v.argsort(stable=True);i=(w[order].cumsum(0)<.5*w.sum()).sum().clamp(max=len(w)-1)
    return v[order[i]]


def get_resources():
    ck=PARENT/f"{seed}-freeze.pt"
    assert theta_hash(ck)==json.loads((PARENT/f"{seed}-done.json").read_bytes())["fit_sha256"]
    saved=torch.load(ck,weights_only=True,map_location="cuda")
    meta=prev.bundle(prev.LONG/"folds_PRIVATE.npz")
    a,d=[prev.base.take(prev.base.arr("train-"+k),meta[k+"_mask"].bool()) for k in "AB"]
    p=prev.at(prev.prior.make_train_joint(seed,prev.base.arr("train-B")),meta["B_mask"].bool())
    inp=prev.inputs(d);panel=d["panel"].double();y=d["y"].double();w=meta["B_weights"].double()
    with torch.no_grad():
        z=prev.bundle(prev.ARCH/f"{seed}-A-oof_PRIVATE.npz")
        raw=tuple(z["blind_"+k][meta["A_mask"].bool()].double() for k in "wms")
        norm=json.loads((prev.base.OLD/"cohort.json").read_bytes())
        read=SparseBHBReadout(norm["norm_mu"],norm["norm_sd"]).double().cuda()
        read.load_state_dict(torch.load(prev.ARCH/f"{seed}-readout.pt",map_location="cuda",weights_only=True))
        corrected=read.apply_dist(raw,read.correction(read.features(a["x"],a["group"],a["q"],False),raw))
        m1=SparseCalibration().cuda()
        m1.load_state_dict(torch.load(prev.LONG/f"{seed}-heads.pt",map_location="cuda",weights_only=True)["M1"])
        h=prev.MarginalCalibration().cuda();h.load_state_dict(saved["heads"]["main_A"])
        left=m1(corrected,prev.history(a));right=h(raw,prev.context(a))
        law=(torch.cat((.5*left[0],.5*right[0]),1),torch.cat((left[1],right[1]),1),torch.cat((left[2],right[2]),1))
        h=prev.PanelCalibration(prev.sd,True).cuda();h.load_state_dict(saved["heads"]["main"])
        joint=h(p,*inp);pre,post,_=prev.arms(joint,panel)
        d=dict(d,**dict(zip(tag,joint)))
        tr=saved["policy_reference"];pol=prev.policy(tr,w,tr)[:,None]
    gain=torch.empty_like(y)
    for k in range(3):
        for block in range(2):
            fit=(meta["B_fold"]==k)&(meta["B_block"]!=block)
            test=(meta["B_fold"]==k)&(meta["B_block"]==block)
            assert set(d["person"][fit].tolist()).isdisjoint(d["person"][test].tolist())
            hh=prev.fit_joint(prev.at(p,fit),prev.at(inp,fit),y[fit],panel[fit],w[fit],"main",small=True)
            with torch.no_grad():
                jp=hh(prev.at(p,test),*prev.at(inp,test));b,r,_=prev.arms(jp,panel[test])
                gain[test]=prev.crps(b,y[test])-prev.crps(r,y[test])
                if not smoke:
                    torch.testing.assert_close(prev.base.expected(jp).double(),tr[0][test],rtol=1e-5,atol=1e-6)
    training={}
    for t,source in enumerate((law,post,pol,prob(post)[:,None],joint),1):
        data=a if t==1 else d
        arr=(source,) if t in (3,4) else source
        x=features(t,source,data,prev.history)
        k="A" if t==1 else "B"
        training[t]=dict(source=arr,x=x,y=gain if t==3 else data["y"].double(),
                         panel=data["panel"].double(),w=meta[k+"_weights"].double(),
                         fold=meta[k+"_fold"],person=data["person"])
    return training,theta_hash(ck)


def predict(head,batch,strength):
    s=batch["source"]
    return head(s[0] if head.task in (3,4) else s,batch["x"],strength)


def subset(data,ix):
    return {k:(prev.at(v,ix) if k=="source" else v[ix]) for k,v in data.items()}


def risk(t,out,batch,grid=None):
    y=batch["y"]
    if t in (1,2):return prev.crps(out,y)
    if t==4:return (out[0]-(y>=3).double()).square()
    return prev.score_energy(out,batch["panel"],y,grid,prev.sd[1])


def train_head(t,d,grids):
    head=AddOn(t).cuda();opt=torch.optim.Adam(head.parameters(),lr=.025)
    w=d["w"]/d["w"].sum()
    if t==3:
        delta=d["y"][:,None]-d["y"][None,:]
        pair_w=w[:,None]*w[None,:]*delta.abs().clamp(max=1)
    for i in range(3 if smoke else 100):
        opt.zero_grad();out=predict(head,d,1)
        if t==3:
            score=out[0]
            ranking=F.softplus(-delta.sign()*(score[:,None]-score[None,:])/.20)
            loss=(pair_w*ranking).sum()/pair_w.sum().clamp_min(1e-9)
        else:loss=w@risk(t,out,d,grids[i%len(grids)] if t==5 else None)
        loss=loss+.035*head.coef.square().sum()
        loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(head.coef.grad).all()
        if i==0:assert head.coef.grad.norm().item()>1e-10
        opt.step()
    return head.eval()


def policy_gain(score,y,w,threshold):
    use=(score>threshold).double()
    return w@(use*y)-(w@use)*(w@y)


def run():
    start=time.monotonic();training,parent_hash=get_resources()
    heads={};audit={};states={}
    grids=[prev.sobol_grid(seed+150+i,128 if smoke else 4096) for i in range(4)]
    audit_grid=prev.sobol_grid(seed+190,256 if smoke else 8192)
    for t,data in training.items():
        gains=[];mass=[];fold=data["fold"]
        for k in range(3):
            fit=subset(data,fold!=k);held=subset(data,fold==k)
            assert set(fit["person"].tolist()).isdisjoint(held["person"].tolist())
            h=train_head(t,fit,grids)
            with torch.no_grad():
                w=held["w"]/held["w"].sum()
                on=predict(h,held,1);off=predict(h,held,0)
                if t==3:
                    def score(o,s):
                        cut=quantile(predict(h,fit,s)[0],fit["w"])
                        return policy_gain(o[0],held["y"],w,cut)
                    diff=score(on,1)-score(off,0)
                else:diff=w@(risk(t,off,held,audit_grid)-risk(t,on,held,audit_grid))
                gains.append(float(diff));mass.append(float(held["w"].sum()))
        gate=int(np.average(gains,weights=mass)>0 and sum(x>0 for x in gains)>=2)
        h=train_head(t,data,grids);heads[t]=h
        audit[t]=dict(gate=gate,fold_improvements=gains,coefficients=h.coef.detach().tolist())
        states[t]=dict(state=h.state_dict(),gate=gate)
    if smoke:
        print("All five GPU gradient and training-fold checks passed",flush=True);return
    ck=HERE/f"{seed}-additions.pt"
    torch.save(dict(parent_sha256=parent_hash,branches=states),ck)
    with torch.no_grad():
        maxerr=0.
        for sp in ("dev","outer"):
            def inputs(k):
                return prev.base.arr("inner_validation-"+k) if sp=="dev" else prev.bundle(prev.FIX/f"outer-{k}-input_PRIVATE.npz")
            aa,dd=inputs("A"),inputs("B")
            az=prev.bundle(PARENT/f"{seed}-mainA-{sp}_PRIVATE.npz");z=prev.bundle(PARENT/f"{seed}-main-{sp}_PRIVATE.npz")
            a=tuple(az[k] for k in "wms");post=tuple(z["read_"+k] for k in "wms")
            data=dd|{k:z[k] for k in tag}
            for t,src in enumerate((a,post,z["policy"][:,None],prob(post)[:,None],tuple(z[k] for k in tag)),1):
                x=features(t,src,aa if t==1 else data,prev.history)
                zero=heads[t](src,x,0);on=heads[t](src,x,1)
                expected=(src[:,0],) if t in (3,4) else src
                for xx,yy in zip(zero,expected):
                    err=(xx-yy).abs().max().item();maxerr=max(maxerr,err)
                    torch.testing.assert_close(xx,yy,atol=1e-12,rtol=0)
                fields=("w","m","s") if t in (1,2) else ("policy",) if t==3 else ("prob",) if t==4 else tag
                out=dict(zip(fields,on));out["gate"]=torch.tensor(audit[t]["gate"])
                if t==3:
                    train=training[t];out["train_policy"]=predict(heads[t],train,1)[0]
                    torch.testing.assert_close(train["source"][0][:,0],z["train_policy"],rtol=0,atol=1e-12)
                np.savez_compressed(HERE/f"{seed}-S{t}-{sp}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    (HERE/f"{seed}-audit.json").write_text(json.dumps(dict(seed=seed,parent_sha256=parent_hash,
        checkpoint_sha256=theta_hash(ck),zero_strength_max_error=maxerr,branches=audit,seconds=time.monotonic()-start),indent=2))
    print("Frozen and verified",seed,flush=True)


if __name__=="__main__":run()
