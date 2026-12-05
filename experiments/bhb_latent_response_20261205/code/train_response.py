"""Patient-blocked response transfer, frozen M5 and exact-budget selection."""
from collections import Counter
import gzip
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time

import numpy as np
import torch

from transfer import alternative,fit_expert,fit_gate,fraction,joint_mix,mix_posts,transfer_panel

HERE=Path(__file__).resolve().parent
POOL=HERE.parent/"bhb_conditional_pool_20261205"
sys.path.insert(0,str(POOL))
import train_new as archived
from modules_new import condition,geometry,sample
from regimes import risk
p=archived.p
prev=archived.previous
SEED=p.seed
os.umask(0o077)


def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def equal_weights(rows,device):
    targets=Counter((r["pid"],r["target"]) for r in rows)
    people=Counter(pid for pid,target in targets)
    return torch.tensor([1/(len(people)*people[r["pid"]]*targets[r["pid"],r["target"]]) for r in rows],
                        dtype=torch.float64,device=device)


def prepare():
    all_d=p.base.arr("train-B")
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    with gzip.open(p.ROOT/"bhb_report_risk_20261204"/"train-B-keys_PRIVATE.gz","rb") as f:keys=pickle.load(f)
    mask=~all_d["keep"].bool()
    assert mask.tolist()==[r["mode"]!="keep" for r in keys]
    rows=[r for r,keep in zip(keys,mask.tolist()) if keep]
    d=p.base.take(all_d,mask)
    natural=d["natural"].bool()
    assert natural.tolist()==[r["mode"]=="natural" for r in rows]
    assert (d["x"][:,:,1]!=2).all()
    w=equal_weights(rows,natural.device)
    wn=equal_weights([r for r in rows if r["mode"]=="natural"],w.device)
    torch.testing.assert_close(wn,meta["B_weights"].double())
    raw=p.at(p.prior.make_train_joint(SEED,all_d),mask)
    ins=p.inputs(d);y=d["y"].double();panel=d["panel"].double()
    fold=d["fold"];block=meta["B_allblock"][mask]
    source=tuple(torch.empty_like(t) for t in raw)
    marked=torch.zeros_like(natural)
    natw=torch.zeros_like(w);natw[natural]=wn
    for f in range(3):
        for k in range(2):
            fit=natural&(fold==f)&(block!=k);test=(fold==f)&(block==k)
            assert not set(d["person"][fit].tolist())&set(d["person"][test].tolist())
            h=p.fit_joint(p.at(raw,fit),p.at(ins,fit),y[fit],panel[fit],natw[fit],"main",small=True)
            with torch.no_grad():
                for out,val in zip(source,h(p.at(raw,test),*p.at(ins,test))):out[test]=val
            assert not marked[test].any()
            marked[test]=True
    assert marked.all() and len(w)==213 and int(natural.sum())==147 and len(d["person"].unique())==124
    audit=dict(windows=len(w),unique_patients=len(d["person"].unique()),unique_targets=len({(r["pid"],r["target"]) for r in rows}),
               natural_windows=int(natural.sum()),masked_windows=int((~natural).sum()))
    return dict(source=source,w=w,y=y,panel=panel,fold=fold,person=d["person"],natural=natural,natw=natw,
                features=prev.features(d,source)),audit


def subset(d,mask):
    return archived.with_geometry(prev.take(d,mask))


def oof_pairs(d,allow):
    # Fit each response expert without any training patient in its scoring fold.
    idx=allow&d["natural"]
    data=subset(d,idx)
    left=p.arms(data["source"],data["panel"])[1]
    right=tuple(torch.empty_like(t) for t in left)
    for f in data["fold"].unique().tolist():
        fit=subset(d,allow&(d["fold"]!=f));test=subset(d,idx&(d["fold"]==f))
        assert set(fit["person"].tolist()).isdisjoint(test["person"].tolist())
        law=alternative(test,fit_expert(fit))
        pred=p.arms(law,test["panel"])[1]
        for t,v in zip(right,pred):t[data["fold"]==f]=v
    rb=risk(prev.before(data["source"]))
    return fit_gate(left,right,data["y"],data["natw"],rb,p)


@torch.no_grad()
def information(joint,prior):
    # Integrate over panels available in the future; no observed panel values enter here.
    n=1024 if p.smoke else 16384
    grid=p.sobol_grid(50113,n)[:,:5]
    batch=int(os.environ.get("BHB_VALUE_BATCH","16"))
    out=[]
    for start in range(0,len(prior[0]),batch):
        ix=slice(start,start+batch)
        j=p.at(joint,ix)
        w,x,L,m,b,s=j
        panels=sample(j,grid,p.sd[1])[:,:,:3]
        residual=(panels[:,:,None]-x[:,None]).unsqueeze(-1)
        z=torch.linalg.solve_triangular(L[:,None,None],residual,upper=False).squeeze(-1)
        post=((w.clamp_min(1e-30).log()[:,None]-.5*z.square().sum(-1)).softmax(-1),
              m[:,None]+(z*b[:,None]).sum(-1),s[:,None])
        pre=tuple(t[ix,None] for t in prior)
        value=(p.base.min_mean(pre,pre)+p.base.min_mean(post,post)-2*p.base.min_mean(pre,post)).mean(1)
        threshold=risk(post).std(1,unbiased=False)
        out.append(torch.stack((value,threshold),1))
    return torch.cat(out)


def rank_features(ref,w,x):
    return .75*archived.rank(ref[:,0],w,x[:,0])+.25*archived.rank(ref[:,1],w,x[:,1])


def utility(score,gain,w):
    w=w/w.sum()
    _,inv=torch.unique(-score,sorted=True,return_inverse=True)
    mass=w.new_zeros(int(inv.max())+1).scatter_add_(0,inv,w)
    prior=mass.cumsum(0)-mass
    use=((.5-prior)/mass.clamp_min(1e-15)).clamp(0,1)[inv]
    torch.testing.assert_close(w@use,w.new_tensor(.5))
    return w@(use*gain)-.5*(w@gain)


def select_strength(parent,signals,gain,w,fold):
    diffs=[]
    sums={}
    for eta in (0.,.25,.5,.75):
        gains=[]
        for f in range(3):
            held=fold==f;tr=~held
            wf=w[tr]/w[tr].sum()
            alt=rank_features(signals[tr],wf,signals[held])
            base=parent[held]
            gains.append(float(utility((1-eta)*base+eta*alt,gain[held],w[held])-utility(base,gain[held],w[held])))
        avg=float(np.mean(gains));se=float(np.std(gains,ddof=1)/np.sqrt(3))
        sums[str(eta)]=dict(fold_improvements=gains,mean=avg,se=se)
        if eta==0 or (sum(v>0 for v in gains)>=2 and avg>se):diffs.append((avg-se,-eta))
    return -max(diffs)[1],sums


def run():
    t0=time.monotonic()
    d,audit=prepare()
    cal_file=POOL/f"{SEED}-pool.pt"
    cal_hash=digest(cal_file)
    assert cal_hash==json.loads((POOL/f"{SEED}-done.json").read_bytes())["checkpoint_sha256"]
    calibration=torch.load(cal_file,map_location="cuda",weights_only=True)["report"]["calibration"]
    nat=d["natural"];fold=d["fold"][nat];wn=d["natw"][nat]
    parent_ck=torch.load(p.HERE/f"{SEED}-freeze.pt",weights_only=True,map_location="cuda")
    parent_train=p.policy(parent_ck["policy_reference"],wn,parent_ck["policy_reference"])
    signals=wn.new_empty((len(wn),2));gain=torch.empty_like(wn)
    for f in range(3):
        fit=d["fold"]!=f;held=subset(d,nat&~fit)
        model=fit_expert(subset(d,fit))
        knots=oof_pairs(d,fit)
        before=prev.before(held["source"])
        j=joint_mix(held["source"],alternative(held,model),fraction(knots,risk(before)))
        post=condition(j,held["panel"])[0]
        gain[fold==f]=p.crps(before,held["y"])-p.crps(post,held["y"])
        signals[fold==f]=information(j,before)
    coef=fit_expert(subset(d,torch.ones_like(nat)))
    knots=oof_pairs(d,torch.ones_like(nat))
    eta,cv=select_strength(parent_train,signals,gain,wn,fold)
    rank_train=rank_features(signals,wn,signals)
    mini=subset(d,torch.arange(len(nat),device=wn.device)<7)
    u=prev.before(mini["source"]);alt=alternative(mini,coef)
    zero=joint_mix(mini["source"],alt,torch.zeros_like(u[0][:,0]))
    test=condition(zero,mini["panel"])[0]
    expected=p.arms(mini["source"],mini["panel"])[1]
    torch.testing.assert_close(p.crps(test,mini["y"]),p.crps(expected,mini["y"]),rtol=1e-9,atol=1e-9)
    a=wn.new_full((len(mini["y"]),),.35).requires_grad_(True)
    j=joint_mix(mini["source"],alt,a);post=condition(j,mini["panel"])[0]
    grad=torch.autograd.grad(p.crps(post,mini["y"]).mean(),a)[0]
    assert torch.isfinite(grad).all() and grad.norm()>1e-12
    adapted=condition(transfer_panel(j,mini,calibration),mini["panel"])[0]
    for t,v in zip(post,adapted):torch.testing.assert_close(t,v,rtol=2e-7,atol=2e-7)
    if p.smoke:
        print("GPU gate gradient, exact budget, identity and M5 invariance passed",flush=True);return
    ck=HERE/f"{SEED}-response.pt"
    torch.save(dict(coef=coef,gate=knots,policy_strength=eta,signals=signals,weights=wn,parent_train=parent_train,
                    calibration=calibration,calibration_source_sha256=cal_hash),ck)
    maxerr=0.
    with torch.no_grad():
        for sp in ("dev","outer"):
            raw=p.base.arr("inner_validation-B") if sp=="dev" else p.bundle(p.FIX/"outer-B-input_PRIVATE.npz")
            parent=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz")
            src=tuple(parent[k] for k in p.tag)
            data=dict(source=src,features=prev.features(raw,src),geom=geometry(src))
            torch.testing.assert_close(parent_train,parent["train_policy"],atol=1e-10,rtol=1e-10)
            before=prev.before(src);panel=raw["panel"].double();alt=alternative(data,coef)
            a=fraction(knots,risk(before))
            j2=joint_mix(src,alt,torch.full_like(a,.35))
            j4=joint_mix(src,alt,a)
            parentj=(src[0],src[1],src[2],src[3],src[4][:,None].expand_as(src[1]),src[5][:,None].expand_as(src[0]))
            full=transfer_panel(j4,data,calibration);anchor=transfer_panel(parentj,data,calibration)
            for left,right in ((parentj,anchor),(j4,full)):
                for v,t in zip(condition(left,panel)[0],condition(right,panel)[0]):
                    maxerr=max(maxerr,float((v-t).abs().max()))
                    torch.testing.assert_close(v,t,rtol=2e-7,atol=2e-7)
            for joint in (j2,j4,full):
                half=src[0].shape[1]
                # Archived float32 masses can sum to 1 +/- 1e-7. The scorer normalizes each row.
                prior_weights=before[0]/before[0].sum(1,keepdim=True)
                torch.testing.assert_close(joint[0][:,:half]+joint[0][:,half:],prior_weights,rtol=1e-12,atol=1e-12)
                for mu,sd in zip(joint[3].split(half,1),(joint[4].square().sum(2)+joint[5].square()).sqrt().split(half,1)):
                    torch.testing.assert_close(mu,before[1]);torch.testing.assert_close(sd,before[2])
            score=rank_features(signals,wn,information(j4,before))
            for level,joint in ((1,anchor),(2,j2),(4,j4),(5,full)):
                out=archived.encode_joint(joint,before,panel)
                out.update(policy=parent["policy"],train_policy=parent_train)
                if level==5:
                    for stem,frac in (("fixed",.5),("new",eta)):
                        out[stem+"_policy"]=(1-frac)*parent["policy"]+frac*score
                        out[stem+"_train_policy"]=(1-frac)*parent_train+frac*rank_train
                np.savez_compressed(HERE/f"{SEED}-{sp}-{level}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    audit.update(seed=SEED,seconds=time.monotonic()-t0,peak_mib=torch.cuda.max_memory_allocated()/2**20,
                 stage5_source_sha256=cal_hash,checkpoint_sha256=digest(ck),post_invariance_max_error=maxerr,
                 coefficients=coef.tolist(),weights_low_high_uncertainty=knots.tolist(),policy_strength=eta,
                 training_budget_selection=cv)
    (HERE/f"{SEED}-done.json").write_text(json.dumps(audit))
    print("frozen and exported",SEED,round(audit["seconds"],1),flush=True)


if __name__=="__main__":run()
