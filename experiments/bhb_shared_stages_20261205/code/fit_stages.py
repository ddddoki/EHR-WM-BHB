"""Train sequential stages and export cumulative predictions for the identical evaluation windows."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F
from stages import SharedStages,midrank,probability,selector

HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"bhb_parent_addons_20261205"
sys.path.insert(0,str(OLD))
spec=importlib.util.spec_from_file_location("previous_residuals",OLD/"train.py")
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
p=old.prev
SEED=p.seed;SMOKE=p.smoke
os.umask(0o077)


def select(d,ix):
    return {k:(p.at(v,ix) if isinstance(v,tuple) else v[ix]) for k,v in d.items()}


def optimize(param,objective,steps):
    opt=torch.optim.Adam([param],lr=.035)
    for i in range(2 if SMOKE else steps):
        opt.zero_grad();loss=objective(i);loss.backward()
        assert torch.isfinite(loss) and torch.isfinite(param.grad).all()
        if i==0:assert param.grad.norm()>1e-11
        opt.step()
    param.requires_grad_(False)


def fit(a,b,small):
    h=SharedStages().cuda()
    wa=a["w"]/a["w"].sum();wb=b["w"]/b["w"].sum()
    def first(i):
        law=h.prior(a["source"],a["sparse"],1)
        return wa@p.crps(law,a["y"])/3.104+.06*h.history_scale.square()
    optimize(h.history_scale,first,65)
    joint=lambda level:h.joint(b["source"],b["sparse"],b["q"],level)
    h.fit_panel(joint(1),b["panel"],wb)
    num=256 if SMOKE else (65536 if small else 262144)
    grids=[p.sobol_grid(SEED+400+i,num) for i in range(4)]
    optimizer=torch.optim.Adam([h.coupling],lr=.035)
    chunk=min(num,int(os.environ.get("BHB_ENERGY_CHUNK",num)))
    for i in range(2 if SMOKE else (80 if small else 140)):
        optimizer.zero_grad()
        _,post,_=p.arms(joint(4),b["panel"])
        objective=wb@p.crps(post,b["y"])/3.104+.045*h.coupling.square().sum()
        objective.backward()
        for grid in grids[i%4].split(chunk):
            energy=p.score_energy(joint(4),b["panel"],b["y"],grid,p.sd[1])
            (.15*(len(grid)/num)*(wb@energy)).backward()
        assert torch.isfinite(h.coupling.grad).all()
        if i==0:assert h.coupling.grad.norm()>1e-11
        optimizer.step()
    h.coupling.requires_grad_(False)
    def fifth(i):
        jp=joint(5);_,post,_=p.arms(jp,b["panel"])
        event=(b["y"]>=3).double()
        return wb@((probability(post)-event).square()+.15*p.crps(post,b["y"])/3.104)+.04*h.tail.square().sum()
    optimize(h.tail,fifth,70)
    return h.eval()


def prepare():
    bank,signature=old.get_resources()
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    out=[]
    for task,index in (("A",1),("B",5)):
        raw=p.base.take(p.base.arr("train-"+task),meta[task+"_mask"].bool())
        d=bank[index]
        out.append(dict(source=d["source"],w=d["w"],y=d["y"],fold=d["fold"],person=d["person"],
                        panel=d["panel"],sparse=p.history(raw)[:,1],q=raw["q"].double()))
    return *out,bank[3]["source"][0][:,0],signature


def run():
    start=time.monotonic()
    a,b,parent_policy,signature=prepare();ws=b["w"]/b["w"].sum()
    infos={i:torch.zeros_like(ws) for i in (3,4,5)}
    gains={i:torch.zeros_like(ws) for i in infos}
    for fold in range(3):
        at=a["fold"]!=fold;bt=b["fold"]!=fold
        for data,ix in ((a,at),(b,bt)):
            assert set(data["person"][ix].tolist()).isdisjoint(data["person"][~ix].tolist())
        h=fit(select(a,at),select(b,bt),True);v=select(b,~bt)
        with torch.no_grad():
            for level in infos:
                jp=h.joint(v["source"],v["sparse"],v["q"],level)
                pre,post,_=p.arms(jp,v["panel"])
                infos[level][~bt]=p.base.expected(jp).double()
                gains[level][~bt]=p.crps(pre,v["y"])-p.crps(post,v["y"])
        if fold==0:print("first training fold complete",SEED,round(time.monotonic()-start,2),flush=True)
    h=fit(a,b,False)
    fractions={};train_policies={}
    for level,info in infos.items():
        rank=midrank(info,ws,info)
        delta=gains[level][:,None]-gains[level][None,:]
        # Distinct patients only. max weight of the new information rank is 0.45.
        weight=ws[:,None]*ws[None,:]*delta.abs().clamp(max=1)*(b["person"][:,None]!=b["person"][None,:])
        alpha=torch.zeros((),device="cuda",dtype=torch.float64,requires_grad=True)
        def third(i):
            frac=.45*alpha.sigmoid();z=selector(parent_policy,rank,frac)
            v=F.softplus(-delta.sign()*(z[:,None]-z[None,:])/.15)
            return (v*weight).sum()/weight.sum()+.2*frac.square()
        optimize(alpha,third,80)
        with torch.no_grad():
            fractions[level]=float(.45*alpha.sigmoid());train_policies[level]=selector(parent_policy,rank,fractions[level])
    with torch.no_grad():
        sample=select(b,slice(0,7))
        base=h.joint(sample["source"],sample["sparse"],sample["q"],0)
        for before,after in zip(sample["source"],base):assert torch.equal(before,after)
        for level in range(2,6):
            jp=h.joint(sample["source"],sample["sparse"],sample["q"],level)
            before,post,_=p.arms(jp,sample["panel"])
            prior=p.arms(h.joint(sample["source"],sample["sparse"],sample["q"],1),sample["panel"])[0]
            for x,y in zip(before,prior):torch.testing.assert_close(x,y,rtol=1e-10,atol=1e-10)
            assert torch.isfinite(probability(post)).all()
    if SMOKE:
        print("GPU gradient, identity and blind-law checks passed",round(time.monotonic()-start,2),flush=True);return
    ck=HERE/f"{SEED}-stages.pt"
    torch.save(dict(state=h.state_dict(),parent_sha256=signature,information_reference=infos,
                    policy_fractions=fractions,train_weights=ws,train_policies=train_policies),ck)
    print("stages frozen",SEED,flush=True)
    with torch.no_grad():
        for sp in ("dev","outer"):
            def data(task):
                return p.base.arr("inner_validation-"+task) if sp=="dev" else p.bundle(p.FIX/f"outer-{task}-input_PRIVATE.npz")
            aa,dd=data("A"),data("B")
            az=p.bundle(p.HERE/f"{SEED}-mainA-{sp}_PRIVATE.npz");z=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz")
            src_a=tuple(az[k] for k in "wms");src_b=tuple(z[k] for k in p.tag)
            for level in range(6):
                aout=h.prior(src_a,p.history(aa)[:,1],level)
                jp=h.joint(src_b,p.history(dd)[:,1],dd["q"].double(),level)
                rec=p.records(jp,dd)
                if level<3:
                    pol=z["policy"];trainpol=z["train_policy"]
                else:
                    v=p.base.expected(jp).double();pol=selector(z["policy"],midrank(infos[level],ws,v),fractions[level]);trainpol=train_policies[level]
                if level==0:
                    for k in ("blind_w","blind_m","blind_s","read_w","read_m","read_s"):
                        torch.testing.assert_close(rec[k],z[k],rtol=1e-10,atol=1e-10)
                rec.update(dict(zip(("A_w","A_m","A_s"),aout)),policy=pol,train_policy=trainpol)
                np.savez_compressed(HERE/f"{SEED}-{sp}-{level}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in rec.items()})
    (HERE/f"{SEED}-done.json").write_text(json.dumps(dict(seed=SEED,seconds=time.monotonic()-start,
        peak_mib=torch.cuda.max_memory_allocated()/2**20,parent_sha256=signature,sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),
        policy_fractions=fractions,gpu=torch.cuda.get_device_name(),train_A=len(a["y"]),train_B=len(b["y"])),indent=2))


if __name__=="__main__":run()
