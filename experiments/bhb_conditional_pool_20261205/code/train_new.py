"""GPU training, invariance checks and frozen export for all five modules."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from modules_new import Heads, blind_pool, condition, energy, geometry, moments, prior_bank, sample

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_robust_panel_20261205"))
import fit_report as previous

p=previous.p
SEED=p.seed
SMOKE=p.smoke
os.umask(0o077)


def with_geometry(data):
    return dict(data,geom=geometry(data["source"]))


def robust_loss(delta,weights,fold):
    """Equal emphasis on overall regret and a smooth worst training-fold regret."""
    pooled=weights@delta
    values=torch.stack([(weights[fold==k]@delta[fold==k])/weights[fold==k].sum() for k in fold.unique()])
    return .5*pooled+.5*.08*torch.logsumexp(values/.08,0)


def train_updates(data):
    h=Heads().cuda()
    w=data["w"]/data["w"].sum()
    parent=p.arms(data["source"],data["panel"])[1]
    reference=p.crps(parent,data["y"])/3.104
    for level,param in ((2,h.magnitude),(4,h.threshold)):
        def per_case(law):
            v=p.crps(law,data["y"])/3.104
            if level==4:v=v+.85*p.score_risk(law,data["y"])
            return v
        if level==4:
            with torch.no_grad():reference=per_case(condition(h(data,2),data["panel"])[0])
        optimizer=torch.optim.Adam([param],lr=.03)
        for step in range(2 if SMOKE else 85):
            optimizer.zero_grad()
            read=condition(h(data,level),data["panel"])[0]
            loss=robust_loss(per_case(read)-reference,w,data["fold"])+.025*param.square().sum()
            loss.backward()
            assert torch.isfinite(param.grad).all()
            if step==0:assert param.grad.norm()>1e-12
            optimizer.step()
        param.requires_grad_(False)
    return h


def train_panel(h,d):
    num=256 if SMOKE else 262144
    chunk=min(num,int(os.environ.get("BHB_ENERGY_CHUNK",num)))
    grids=[p.sobol_grid(SEED+891+i,num) for i in range(4)]
    w=d["w"]/d["w"].sum()
    opt=torch.optim.Adam([h.calibration],lr=.03)
    for i in range(2 if SMOKE else 84):
        opt.zero_grad()
        _,nll=condition(h(d,5),d["panel"])
        (.12*(w@nll)+.018*h.calibration.square().sum()).backward()
        for grid in grids[i%4].split(chunk):
            es=energy(h(d,5),grid,d["panel"],d["y"],p.sd[1])
            ((len(grid)/num)*(w@es)).backward()
        assert torch.isfinite(h.calibration.grad).all()
        if i==0:assert h.calibration.grad.norm()>1e-12
        opt.step()
    return h.eval()


@torch.no_grad()
def policy_features(j,d):
    # Prior-to-report expectation. No measured electrolyte or outcome is consulted.
    grid=p.sobol_grid(28631,512)[:,:5]
    w,x,L,m,b,s=j
    z=sample(j,grid,p.sd[1])[:,:,:3]
    delta=z[:,:,None]-x[:,None]
    white=torch.linalg.solve_triangular(L[:,None,None],delta.unsqueeze(-1),upper=False).squeeze(-1)
    weights=(w.clamp_min(1e-30).log()[:,None]-.5*white.square().sum(-1)).softmax(-1)
    pred=(weights*(m[:,None]+(white*b[:,None]).sum(-1))).sum(-1)
    info=pred.var(1,unbiased=False).clamp_min(0).sqrt()
    _,short,sparse,tail,_=d["features"]["context"].T
    return torch.stack((info,short,sparse,tail.abs()),1)


def fit_rank(x,g,w):
    w=w/w.sum()
    # Winsorize signed gains to temper rare large outcome errors.
    y=g.clamp(-1,1)
    mean=w@x
    sd=(w@(x-mean).square()).sqrt().clamp_min(.06)
    z=((x-mean)/sd).clamp(-4,4)
    rhs=z.T@(w*(y-w@y))
    theta=torch.linalg.solve(z.T@(w[:,None]*z)+1.25*torch.eye(x.shape[1],device=x.device,dtype=x.dtype),rhs)
    return mean,sd,theta


def predict_rank(params,x):
    mu,sd,coef=params
    return ((x-mu)/sd).clamp(-4,4)@coef


def rank(train,w,x):
    return ((x[:,None]>train).double()+.5*(x[:,None]==train).double())@w


def encode_joint(joint,prior,panel):
    post,_=condition(joint,panel)
    w,x,L,m,b,s=joint
    out=dict(zip(p.tag,(w,x,L[:,None].expand(-1,w.shape[1],-1,-1),m,b,s)))
    for stem,law in (("blind",prior),("read",post)):
        out.update({stem+"_"+k:t for k,t in zip("wms",law)})
    return out


def run():
    start=time.monotonic()
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    aa=p.base.take(p.base.arr("train-A"),meta["A_mask"].bool())
    a_oof=p.bundle(p.ARCH/f"{SEED}-A-oof_PRIVATE.npz")
    a_raw=tuple(a_oof["blind_"+k][meta["A_mask"].bool()].double() for k in "wms")
    wa=meta["A_weights"].double()
    assert len(aa["person"].unique())==267
    bank=prior_bank(a_raw,aa["y"].double(),p.history(aa)[:,1],wa)
    data=previous.train_inputs()
    w=data["w"]/data["w"].sum()
    ref=w.new_empty((len(w),4))
    gain=torch.empty_like(w)
    for f in range(3):
        tr=data["fold"]!=f
        train=with_geometry(previous.take(data,tr))
        held=with_geometry(previous.take(data,~tr))
        assert not set(train["person"].tolist())&set(held["person"].tolist())
        h=train_updates(train)
        with torch.no_grad():
            j=h(held,4);post=condition(j,held["panel"])[0]
            blind=previous.before(held["source"])
            gain[~tr]=p.crps(blind,held["y"])-p.crps(post,held["y"])
            ref[~tr]=policy_features(j,held)
    data=with_geometry(data)
    params=[];ranks=[]
    oof=torch.empty_like(w)
    for f in range(3):
        ix=data["fold"]!=f;wf=w[ix]/w[ix].sum()
        fit=fit_rank(ref[ix],gain[ix],wf)
        ref_score=predict_rank(fit,ref[ix])
        oof[~ix]=rank(ref_score,wf,predict_rank(fit,ref[~ix]))
        params.append(fit);ranks.append((ref_score,wf))
    h=train_panel(train_updates(data),data)
    with torch.no_grad():
        read4=condition(h(data,4),data["panel"])[0]
        read5=condition(h(data,5),data["panel"])[0]
        for v,t in zip(read4,read5):torch.testing.assert_close(v,t,rtol=2e-7,atol=2e-7)
    if SMOKE:
        print("GPU gradients, all five modules and posterior invariance passed",flush=True);return
    ck=HERE/f"{SEED}-pool.pt"
    torch.save(dict(report=h.state_dict(),bank=bank,selectors=params,rank_reference=ranks,train_policy_oof=oof),ck)
    net=p.load_net("main")
    maxerr=0.
    with torch.no_grad():
        for split in ("dev","outer"):
            def batch(k):
                return p.base.arr("inner_validation-"+k) if split=="dev" else p.bundle(p.FIX/f"outer-{k}-input_PRIVATE.npz")
            a=batch("A");dd=batch("B")
            ap=p.bundle(p.HERE/f"{SEED}-mainA-{split}_PRIVATE.npz")
            raw=p.arms(p.net_outputs(net,a),a["panel"].double())[0]
            anew=blind_pool(tuple(ap[k] for k in "wms"),raw,p.history(a)[:,1],bank)
            z=p.bundle(p.HERE/f"{SEED}-main-{split}_PRIVATE.npz")
            src=tuple(z[k] for k in p.tag)
            data_eval=with_geometry(dict(source=src,features=previous.features(dd,src)))
            prior=previous.before(src)
            for level in (2,4,5):
                joint=h(data_eval,level)
                post,_=condition(joint,dd["panel"].double())
                total=(joint[4].square().sum(2)+joint[5].square()).sqrt()
                torch.testing.assert_close(total,prior[2],rtol=1e-8,atol=1e-8)
                if level==4:post4=post
                if level==5:
                    for v,t in zip(post4,post):
                        maxerr=max(maxerr,float((v-t).abs().max()))
                        torch.testing.assert_close(v,t,rtol=2e-7,atol=2e-7)
                out=encode_joint(joint,prior,dd["panel"].double())
                out.update({"A_"+k:v for k,v in zip("wms",anew)})
                out.update(policy=z["policy"],train_policy=z["train_policy"])
                if level==5:
                    x=policy_features(h(data_eval,4),data_eval)
                    learned=torch.stack([rank(a0,ww,predict_rank(fit,x)) for fit,(a0,ww) in zip(params,ranks)]).mean(0)
                    out.update(new_policy=.65*rank(z["train_policy"],w,z["policy"])+.35*learned,
                               new_train_policy=.65*rank(z["train_policy"],w,z["train_policy"])+.35*oof)
                np.savez_compressed(HERE/f"{SEED}-{split}-{level}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    audit=dict(seed=SEED,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
               post_invariance_max_error=maxerr,train_A_people=267,train_A_views=len(wa),train_B_windows=len(w),
               train_B_people=int(data["person"].unique().numel()),train_null_fraction=float((data["geom"][3].diagonal(dim1=1,dim2=2).sum(1)>.5).double().mean()),
               checkpoint_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),device=torch.cuda.get_device_name())
    (HERE/f"{SEED}-done.json").write_text(json.dumps(audit))
    print("completed",SEED,round(audit["seconds"],1),flush=True)


if __name__=="__main__":run()
