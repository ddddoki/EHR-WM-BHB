"""Fit six training-only revisions, freeze them, then emit both retrospective partitions."""
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LONG = ROOT/"bhb_full_m1_m5_20261205"
ORTH = ROOT/"bhb_orthogonal_read_20261205"
FIX = ROOT/"bhb_fixed_risk_five_20261204"
ARCH = ROOT/"bhb_sparse_readout_rerun_20261204"
sys.path[:0] = [str(ORTH),str(LONG),str(ROOT/"bhb_report_risk_20261204")]
import train_anchored as prior
from model import arms, qf
from modules import JointHead, history, score_energy, score_risk
from network import crps
from heads import MarginalCalibration, PanelCalibration, RiskCalibration, context, last_labs
from read_head import OrthogonalReportHead
sys.path.insert(0,str(ORTH))
from fit import sobol_grid

base = prior.base
prior.HERE = ROOT/"bhb_brier_pool_20261204"
tag = ("pi","xm","L","m","beta","sd")
seed = int(sys.argv[1])
smoke = "--smoke" in sys.argv
torch.manual_seed(seed)
torch.set_num_threads(1)
os.umask(0o077)
start = time.monotonic()
sd = json.loads((base.OLD/"cohort.json").read_bytes())["norm_sd"]


def bundle(path):
    with np.load(path) as z:
        return {k:torch.as_tensor(z[k],device="cuda") for k in z.files}


def at(values,i):
    return tuple(x[i] for x in values)


def save_np(label,split,fields):
    np.savez_compressed(HERE/f"{seed}-{label}-{split}_PRIVATE.npz",
                        **{k:v.detach().cpu().numpy() for k,v in fields.items()})


def load_net(name):
    model = base.Model(name).cuda().eval()
    if name=="s3":
        model.enc.load_state_dict(base.load(base.pname(seed,"s3",-1)))
    else:
        model.load_state_dict(base.load(f"{seed}-{name}--1"))
    return model.requires_grad_(False)


@torch.no_grad()
def net_outputs(net,d):
    out=[]
    for begin in range(0,len(d["q"]),48):
        batch=base.take(d,slice(begin,begin+48))
        if net.name in ("s1","s4"):
            out.append(base.marginal(net,batch,net.name=="s4"))
        else:
            tokens,meta,n=net.encode(batch)
            if net.name=="s3":
                out.append((tokens[:,0],))
            else:
                out.append(net.joint(tokens[:,0],meta,n,batch["q"]))
    return tuple(torch.cat(xs).double() for xs in zip(*out))


def optimize(head,w,objective,steps):
    w=w/w.sum()
    opt=torch.optim.Adam(head.parameters(),lr=.022)
    for step in range(2 if smoke else steps):
        opt.zero_grad()
        loss=w @ objective(step) + .025*sum(p.square().sum() for p in head.parameters())
        loss.backward()
        norms=torch.stack([p.grad.norm() for p in head.parameters()])
        assert torch.isfinite(loss) and torch.isfinite(norms).all()
        if step==0: assert norms.max().item()>1e-9
        opt.step()
    return head.eval()


def inputs(d):
    return (d["q"].double(),*last_labs(d),history(d)[:,1])


def fit_joint(p,inp,y,panel,w,kind,small=False):
    h=PanelCalibration(sd,mixture=kind=="main").cuda()
    pairs=128 if smoke else (256 if small else 4096)
    grids=[sobol_grid(seed+11+i,pairs) for i in range(4)]
    def objective(i):
        jp=h(p,*inp)
        _,post,nll=arms(jp,panel)
        c=crps(post,y)/3.104
        e=score_energy(jp,panel,y,grids[i%4],sd[1])
        if kind=="s2":return c+.15*e+.05*nll
        if kind=="s5":return .3*c+e+.25*nll
        return c+.4*e+.10*nll+.45*score_risk(post,y)
    optimize(h,w,objective,60 if small else 160)
    with torch.no_grad():
        after=arms(h(p,*inp),panel)[0]
        for v,u in zip(after,arms(p,panel)[0]):
            torch.testing.assert_close(v,u,rtol=1e-8,atol=2e-7)
    return h


def logit(law):
    w,m,s=law
    prob=(w*torch.special.ndtr((m-math.log(3))/s)).sum(1)/w.sum(1)
    return torch.logit(prob.clamp(1e-7,1-1e-7))


def design_selector(embed,d,blind_value):
    return torch.cat((embed,context(d),qf(d["q"]).double(),blind_value[:,None]),1)


def fit_selector(embed,d,blind_value,y,w):
    mean=w@embed
    _,_,right=torch.linalg.svd((embed-mean)*w.sqrt()[:,None],full_matrices=False)
    axes=right[:6].T
    x=design_selector((embed-mean)@axes,d,blind_value)
    center=w@x
    scale=(w@(x-center).square()).sqrt().clamp_min(.08)
    z=((x-center)/scale).clamp(-4,4)
    bias=w@y
    robust=w
    for _ in range(4):
        cov=z.T@(robust[:,None]*z)
        beta=torch.linalg.solve(cov+.5*torch.eye(z.shape[1],device=z.device,dtype=z.dtype),z.T@(robust*(y-bias)))
        robust=w*(.25/(y-bias-z@beta).abs().clamp_min(.25))
        robust=robust/robust.sum()
        bias=robust@(y-z@beta)
    return mean,axes,center,scale,bias,beta


def selector(params,embed,d,blind_value):
    mean,axes,center,scale,bias,beta=params
    x=design_selector((embed-mean)@axes,d,blind_value)
    return bias+((x-center)/scale).clamp(-4,4)@beta


def policy(inputs_train,w,values):
    # Weighted training midranks keep timing, expected gain and learned gain comparable.
    def percentile(train,v):
        return ((v[:,None]>train).double()+.5*(v[:,None]==train).double())@w
    return sum(a*percentile(t,v) for t,v,a in zip(inputs_train,values,(.4,.4,.2)))


def records(p,d):
    pre,post,_=arms(p,d["panel"].double())
    result=dict(zip(tag,p))
    for stem,law in (("blind",pre),("read",post)):
        result.update({stem+"_"+k:v for k,v in zip("wms",law)})
    return result


def main():
    metadata=bundle(LONG/"folds_PRIVATE.npz")
    train={}; weights={}
    for k in "AB":
        train[k]=base.arr("train-"+k)
        weights[k]=metadata[k+"_weights"].double()
    full=prior.make_train_joint(seed,train["B"])
    mask=metadata["B_mask"].bool()
    p=at(full,mask)
    for k in "AB":train[k]=base.take(train[k],metadata[k+"_mask"].bool())
    a,d=train["A"],train["B"]
    wa,w=weights["A"],weights["B"]
    assert len(w)==147 and len(d["person"].unique())==102 and len(a["person"].unique())==267
    assert abs(w.sum().item()-1)<1e-8 and abs(wa.sum().item()-1)<1e-8
    nets={name:load_net(name) for name in ("main","s1","s2","s3","s4","s5")}
    checkpoints={}
    a_oof=bundle(ARCH/f"{seed}-A-oof_PRIVATE.npz")
    laws_a={"main":tuple(a_oof["blind_"+k][metadata["A_mask"].bool()].double() for k in "wms"),
            "s1":net_outputs(nets["s1"],a)}
    ctx=context(a); ya=a["y"].double()
    for name,law in laws_a.items():
        head=MarginalCalibration().cuda()
        checkpoints[name+"_A"]=optimize(head,wa,lambda i:crps(head(law,ctx),ya)/3.104,160)
    y=d["y"].double();panel=d["panel"].double();inp=inputs(d)
    for name in ("main","s2","s5"):
        raw=p if name=="main" else net_outputs(nets[name],d)
        checkpoints[name]=fit_joint(raw,inp,y,panel,w,name)
    core_logit=logit(net_outputs(nets["s4"],d))
    gap=d["q"][:,0].double()-d["q"][:,2].double()
    risk=RiskCalibration().cuda()
    checkpoints["s4"]=optimize(risk,w,lambda i:(risk(core_logit,panel,gap)-(y>=3).double()).square(),160)
    label=torch.empty_like(y);vtrain=torch.empty_like(y);done=torch.zeros_like(y,dtype=torch.bool)
    for fold in range(3):
        for block in range(2):
            fit=(metadata["B_fold"]==fold)&(metadata["B_block"]!=block)
            held=(metadata["B_fold"]==fold)&(metadata["B_block"]==block)
            assert not set(d["person"][fit].tolist())&set(d["person"][held].tolist())
            h=fit_joint(at(p,fit),at(inp,fit),y[fit],panel[fit],w[fit],"main",small=True)
            with torch.no_grad():
                held_joint=h(at(p,held),*at(inp,held))
                blind,read,_=arms(held_joint,panel[held])
                label[held]=crps(blind,y[held])-crps(read,y[held])
                vtrain[held]=base.expected(held_joint).double()
                assert not done[held].any()
                done[held]=True
    assert done.all()
    embed=net_outputs(nets["s3"],d)[0]
    pars=fit_selector(embed,d,vtrain,label,w)
    ts=selector(pars,embed,d,vtrain)
    tr=(vtrain,-gap,ts)
    trainpolicy=policy(tr,w,tr)
    if smoke:
        print("GPU smoke and gradient checks passed for six models",flush=True)
        return
    ck=HERE/f"{seed}-freeze.pt"
    torch.save(dict(heads={k:v.state_dict() for k,v in checkpoints.items()},selector=pars,policy_reference=tr,
                    training_weights=w,protocol_sha256=hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest()),ck)
    print("Six training heads frozen",seed,flush=True)
    original=JointHead(sd,True).cuda()
    original.load_state_dict(torch.load(LONG/f"{seed}-heads.pt",weights_only=True,map_location="cuda")["long"])
    orth=OrthogonalReportHead(sd[2],sd[3]).cuda()
    orth.load_state_dict(torch.load(ORTH/f"{seed}-direction.pt",weights_only=True,map_location="cuda")["additional_head"])
    with torch.no_grad():
        for split in ("dev","outer"):
            def data(task):
                return base.arr("inner_validation-"+task) if split=="dev" else bundle(FIX/f"outer-{task}-input_PRIVATE.npz")
            aa=data("A");ctx=context(aa)
            raw=net_outputs(nets["main"],aa)
            raw=arms(raw,aa["panel"].double())[0]
            new=checkpoints["main_A"](raw,ctx)
            prev=bundle(LONG/f"{seed}-M1-{split}_PRIVATE.npz")
            mix=(torch.cat((prev["w"]*.5,new[0]*.5),1),torch.cat((prev["m"],new[1]),1),torch.cat((prev["s"],new[2]),1))
            save_np("mainA",split,dict(zip("wms",mix)))
            save_np("s1",split,dict(zip("wms",checkpoints["s1_A"](net_outputs(nets["s1"],aa),ctx))))
            dd=data("B");ins=inputs(dd);gp=dd["q"][:,0].double()-dd["q"][:,2].double()
            archived=bundle(FIX/f"{seed}-{split}-B_PRIVATE.npz");pp=tuple(archived[k].double() for k in tag)
            oldorth=orth(original(pp,ins[0]),ins[0],ins[-1])
            archive=bundle(LONG/f"{seed}-long-{split}_PRIVATE.npz")
            save_np("orth",split,records(oldorth,dd)|{"policy":archive["policy"],"train_policy":archive["train_policy"]})
            joint=checkpoints["main"](pp,*ins);value=base.expected(joint).double()
            ss=selector(pars,net_outputs(nets["s3"],dd)[0],dd,value)
            save_np("main",split,records(joint,dd)|{"policy":policy(tr,w,(value,-gp,ss)),"train_policy":trainpolicy})
            save_np("s3",split,{"policy":ss,"train_policy":ts})
            for name in ("s2","s5"):
                save_np(name,split,records(checkpoints[name](net_outputs(nets[name],dd),*ins),dd))
            prob=risk(logit(net_outputs(nets["s4"],dd)),dd["panel"].double(),gp)
            save_np("s4",split,{"prob":prob})
    torch.cuda.synchronize()
    report=dict(seed=seed,seconds=time.monotonic()-start,device=torch.cuda.get_device_name(),
                peak_mib=torch.cuda.max_memory_allocated()/2**20,fit_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
                base_parameters=base.COUNT,additional_parameters={k:sum(v.numel() for v in h.parameters()) for k,h in checkpoints.items()},
                train_A_rows=len(wa),train_B_rows=len(w),train_A_people=267,train_B_people=102)
    (HERE/f"{seed}-done.json").write_text(json.dumps(report,indent=2))
    print("Finished",seed,flush=True)


if __name__=="__main__":
    main()
