"""Prepare patient-blocked inputs. No validation outcomes enter fitting."""
from pathlib import Path
import hashlib
import json
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_against_anchor_20261205"))
from diagnose import old
from heads_anchor import expanded
from fold_prior import crossfit
p=old.p
SEED=p.seed

def say(stage,**fields):
    print(json.dumps(dict(stage=stage,clock=time.time(),**fields)),flush=True)

def folds(person_b,all_person):
    rng=np.random.default_rng(20261205)
    b=np.unique(person_b.cpu().numpy()); others=np.setdiff1d(all_person.cpu().numpy(),b)
    group=torch.empty(int(all_person.max())+1,dtype=torch.long,device="cuda")
    for block in [b,others]:
        order=rng.permutation(block)
        group[torch.as_tensor(order,device="cuda",dtype=torch.long)]=torch.arange(len(order),device="cuda")%10
    return group

def indexed(d,ix):return {k:v[ix] for k,v in d.items()}

def encode(net,d,mu,sd,mask_view=False):
    values=[]; counts=[]
    with torch.no_grad():
        for start in range(0,len(d["x"]),192):
            batch=p.base.take(d,slice(start,start+192));x=batch["x"].clone()
            ch=x[:,:,1].long();valid=ch>0;ix=(ch-1).clamp(0,4)
            x[:,:,2]=torch.where(valid,(x[:,:,2]-mu[ix])/sd[ix],0)
            if mask_view:
                ids=batch["draw"].long()
                pick=torch.rand((len(x),x.shape[1]+1),device=x.device)
                available=torch.zeros_like(pick).scatter_add_(1,ids,valid.float())>0
                rank=pick.masked_fill(~available,2.).argsort(1).argsort(1)
                cap=torch.randint(1,4,(len(x),1),device=x.device)
                valid=valid&(rank.gather(1,ids)<cap)&(ch!=2)
            z,_,n=net.encode(dict(batch,x=x),valid)
            pieces=[z[:,0]]
            for k in range(1,6):
                mask=valid&(ch==k)
                pieces.append((z[:,1:]*mask[:,:,None]).sum(1)/mask.sum(1,keepdim=True).clamp_min(1))
            values.append(torch.stack(pieces,1).to(torch.bfloat16));counts.append(n)
    return torch.cat(values),torch.cat(counts)

def load_net(f):
    net=p.base.Model("main").cuda().eval().requires_grad_(False)
    net.load_state_dict(p.base.load(f"{SEED}-main-{f}"))
    return net

def signature():
    cert=json.loads((HERE/"anchor.json").read_bytes())
    entry=next(x for x in cert["checkpoints"] if x["seed"]==SEED)
    for k in ("parent","panel"):assert old.digest(p.ROOT/entry[k+"_file"])==entry[k+"_sha256"]
    return torch.load(p.ROOT/entry["panel_file"],weights_only=True,map_location="cuda")["report"]["calibration"]

def joint(src,d,cal):
    ctx=dict(source=src,features=old.prev.features(d,src),geom=old.geometry(src))
    return old.transfer_panel(expanded(src),ctx,cal)

def train_data():
    pp,aa,bb=[p.base.arr("train-"+k) for k in "PAB"]
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    ma,mb=meta["A_mask"].bool(),meta["B_mask"].bool()
    a=p.base.take(aa,ma); b=p.base.take(bb,mb)
    group=folds(b["person"],pp["person"])
    cert=signature()
    with torch.no_grad():
        for data in (pp,a,b):
            data["emb"]=torch.empty(len(data["x"]),6,224,device="cuda",dtype=torch.bfloat16)
            data["n"]=torch.empty(len(data["x"]),device="cuda")
        pp["sparse"]=torch.empty_like(pp["emb"])
        for f in range(3):
            net=load_net(f);mu,sd=p.base.transforms(f)
            for data in (pp,a,b):
                ix=data["fold"]==f;subset=p.base.take(data,ix)
                data["emb"][ix],data["n"][ix]=encode(net,subset,mu,sd)
                if data is pp:data["sparse"][ix]=encode(net,subset,mu,sd,True)[0]
        del net
    a["law"]=crossfit(p,group)
    lut=torch.as_tensor(np.load(HERE/"train-BtoA_PRIVATE.npy"),device="cuda")
    inv=ma.long().cumsum(0)-1;assert ma[lut[mb]].all()
    link=inv[lut[mb]];torch.testing.assert_close(a["y"][link],b["y"])
    b["aidx"]=link
    raw=p.at(p.prior.make_train_joint(SEED,bb),mb);inp=p.inputs(b)
    gb=group[b["person"].long()]
    src=tuple(torch.empty_like(v) for v in raw)
    for f in range(10):
        h=gb==f;t=~h
        assert len(b["person"][t].unique()) in (91,92)
        model=p.fit_joint(p.at(raw,t),p.at(inp,t),b["y"][t].double(),b["panel"][t].double(),meta["B_weights"][t].double(),"main")
        with torch.no_grad():
            for buf,val in zip(src,model(p.at(raw,h),*p.at(inp,h))):buf[h]=val
    b["joint"]=joint(src,b,cert)
    for data,k in [(a,"A"),(b,"B")]:
        data["weight"]=meta[k+"_weights"].double()
        data["g"]=group[data["person"].long()]
    pp["g"]=group[pp["person"].long()]
    return pp,a,b

def eval_data(sp):
    def data(t):return p.base.arr("inner_validation-"+t) if sp=="dev" else p.bundle(p.FIX/f"outer-{t}-input_PRIVATE.npz")
    a,b=data("A"),data("B")
    z=p.bundle(p.HERE/f"{SEED}-mainA-{sp}_PRIVATE.npz");a["law"]=tuple(z[k].double() for k in "wms")
    z=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz")
    b["joint"]=joint(tuple(z[k] for k in p.tag),b,signature())
    b["old_policy"]=z["policy"];b["old_train_policy"]=z["train_policy"]
    b["aidx"]=torch.as_tensor(np.load(HERE/f"{sp}-BtoA_PRIVATE.npy"),device="cuda")
    net=load_net(-1);mu,sd=p.base.transforms(-1)
    for ds in (a,b):ds["emb"],ds["n"]=encode(net,ds,mu,sd)
    return a,b
