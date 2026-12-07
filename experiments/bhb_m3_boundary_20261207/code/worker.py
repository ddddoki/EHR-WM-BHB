"""GPU fit and outer evaluation for the frozen-reader M3 revision."""
import csv
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import numpy as np
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
P=json.loads((HERE/"protocol.json").read_bytes())
SEEDS=P["seeds"]
AUDIT=json.loads((HERE/"input_audit.json").read_bytes())


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def gpu(x):return torch.as_tensor(x,device="cuda",dtype=torch.float64)


def load_np(name):
    path=HERE/name
    assert sha(path)==AUDIT["files"][name]
    with np.load(path,allow_pickle=False) as f:return {k:gpu(v) for k,v in f.items()}


def uncertainty(laws,geoms):
    # In each component Z=offset+epsilon, log BHB=m+b*epsilon+s*noise.
    # The squared multiple correlation quantifies how much log-BHB variance a
    # linear use of the unobserved panel can explain, conditional on history.
    fractions=[]
    for g in geoms:
        w=g["w"];w=w/w.sum(1,keepdim=True)
        m=g["m"];offset=g["off"]-(w[:,:,None]*g["off"]).sum(1,keepdim=True)
        dm=m-(w*m).sum(1,keepdim=True)
        panel_cov=torch.eye(3,device=w.device,dtype=w.dtype)+(offset*w[:,:,None]).transpose(1,2)@offset
        cross=(w[:,:,None]*(g["b"]+dm[:,:,None]*offset)).sum(1)
        var=(w*(g["t"].square()+dm.square())).sum(1)
        frac=(cross*torch.linalg.solve(panel_cov,cross[:,:,None]).squeeze(-1)).sum(1)/var
        assert (frac>=-1e-9).all() and (frac<=1+1e-9).all()
        fractions.append(frac.clamp(0,1))
    fraction=torch.stack(fractions).mean(0)
    w,m,s=(torch.cat([law[i]/(len(laws)*law[0].sum(1,keepdim=True)) if i==0 else law[i] for law in laws],1) for i in range(3))
    var=(w*(s.square()+(m-(w*m).sum(1,keepdim=True)).square())).sum(1)
    mean=(w*(m+.5*s.square()).exp()).sum(1)
    scale=(var/2).sqrt()
    proxy=2*mean*(torch.special.ndtr(-scale*(1-fraction).sqrt())-torch.special.ndtr(-scale))
    result=torch.stack((proxy,fraction),1)
    assert result.isfinite().all() and (result>=0).all()
    return result


def train_signals(d):
    return uncertainty([[d[f"{s}_law{i}"] for i in range(3)] for s in SEEDS],
                       [{k:d[f"{s}_{k}"] for k in ("w","m","t","b","off")} for s in SEEDS])


def outer_signals(d):
    laws=[];geoms=[]
    for seed in SEEDS:
        member=torch.load(HERE/"members"/f"{seed}-outer-member_PRIVATE.pt",weights_only=True,map_location="cpu")
        assert list(member["proof"])==AUDIT["weights"][str(seed)]
        mask=d["ix"].bool().cpu();idx=member["idx"][mask].long()
        schedule=member["q"][mask].double()
        torch.testing.assert_close(schedule[:,0]*12,d["times"][:,-1].cpu(),rtol=1e-6,atol=2e-6)
        torch.testing.assert_close(schedule[:,1]*12,d["times"][:,0].cpu(),rtol=1e-6,atol=2e-6)
        laws.append([gpu(a[idx]) for a in member["alaw"]])
        geoms.append({k:gpu(member["geom"][k][mask]) for k in ("w","m","t","b","off")})
    return uncertainty(laws,geoms)


def train_ranks(ref,weights,x):
    weights=weights/weights.sum()
    delta=x[:,None]-ref[None]
    return (weights[None,:,None]*((delta>0).double()+.5*(delta==0))).sum(1)


def fit(features,gain,weight,person):
    feat=train_ranks(features,weight,features);dg=gain[:,None]-gain
    pair=(weight[:,None]*weight)*((person[:,None]!=person)&(dg>0))*dg.abs().clamp_max(P["pair_gain_cap"])
    assert pair.sum()>0
    pair=pair/pair.sum()
    theta=gpu(0.).requires_grad_(True)
    optim=torch.optim.LBFGS([theta],max_iter=60,tolerance_grad=1e-10,line_search_fn="strong_wolfe")
    def closure():
        optim.zero_grad();alpha=theta.sigmoid()
        s=alpha*feat[:,0]+(1-alpha)*feat[:,1]
        loss=(pair*F.softplus(-(s[:,None]-s)/P["rank_temperature"])).sum()+P["mix_penalty"]*(alpha-.5).square()
        loss.backward();assert loss.isfinite() and theta.grad.isfinite()
        return loss
    optim.step(closure)
    return theta.detach().sigmoid()


def train(probe):
    d=load_np("train_PRIVATE.npz");x=train_signals(d)
    assert len(x)==147 and len(d["person"].unique())==102
    if probe:
        val=fit(x[:18],d["gain"][:18],d["weight"][:18],d["person"][:18]);assert 0<=val<=1
        z={k:d[f"{SEEDS[0]}_{k}"][:8].clone() for k in ("w","m","b","t","off")}
        z["b"].zero_();z["off"].zero_()
        zero=uncertainty([[d[f"{SEEDS[0]}_law{i}"][:8] for i in range(3)]],[z])
        assert zero.abs().max()<1e-12
        print("CUDA smoke: finite gradient and zero-information invariant passed",flush=True);return
    fold_alpha=[]
    for f in d["fold"].unique():
        train=d["fold"]!=f
        assert set(d["person"][train].tolist()).isdisjoint(d["person"][~train].tolist())
        fold_alpha.append(float(fit(x[train],d["gain"][train],d["weight"][train],d["person"][train])))
    alpha=fit(x,d["gain"],d["weight"],d["person"])
    path=HERE/"revision_PRIVATE.pt"
    torch.save(dict(features=x.cpu(),weight=d["weight"].cpu(),alpha=alpha.cpu(),fold_alpha=fold_alpha),path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)
    print("Froze revision on training patients",round(float(alpha),6),sha(path),flush=True)


def mtgp(d):
    B=d["gp_factor"]@d["gp_factor"].T;noise=d["gp_raw_noise"].exp()+.002
    length=d["gp_log_length"].clamp(-1,5).exp();mu=d["gp_mu"];sd=d["gp_sd"];bias=d["gp_bias"]
    channels=torch.tensor([2,3,4,1],device="cuda")
    e=d["events"];idx=e[:,:,1].long();tm=e[:,:,0]
    valid=torch.arange(e.shape[1],device="cuda")[None]<d["n_events"][:,None]
    def kernel(t,i,u,j):return B[i[:,:,None],j[:,None,:]]*(-(t[:,:,None]-u[:,None,:]).abs()/length).exp()
    targets=channels[None].expand(len(e),-1);times=d["times"]
    K=kernel(tm,idx,tm,idx)*valid[:,:,None]*valid[:,None,:]+torch.diag_embed(noise[idx])
    cross=kernel(tm,idx,times,targets)*valid[:,:,None]
    sol=torch.cholesky_solve(cross,torch.linalg.cholesky(K))
    h=((e[:,:,2]-mu[idx])/sd[idx]-bias[idx])*valid
    mean=mu[channels]+sd[channels]*(bias[channels]+(sol*h[:,:,None]).sum(1))
    cov=kernel(times,targets,times,targets)+torch.diag(noise[channels])-cross.transpose(1,2)@sol
    cov=cov*sd[channels][None,:,None]*sd[channels][None,None,:]
    c=cov[:,:3,3];v=cov[:,3,3];cv=v-(c*torch.linalg.solve(cov[:,:3,:3],c.unsqueeze(2)).squeeze(2)).sum(1)
    return 2*(mean[:,3]+.5*v).exp()*(torch.special.ndtr(-(cv/2).sqrt())-torch.special.ndtr(-(v/2).sqrt()))


def masses(score,W):
    gap=score[:,:,None]-score[:,None,:]
    greater=((gap<0)*W[:,None,:]).sum(2);equal=((gap==0)*W[:,None,:]).sum(2)
    return greater,equal


def allocate(score,W):
    greater,equal=masses(score,W)
    allocation=W*((P["budget"]-greater)/equal.clamp_min(1e-20)).clamp(0,1)
    torch.testing.assert_close(allocation.sum(1),torch.full_like(W[:,0],P["budget"]),rtol=0,atol=2e-12)
    return allocation


def revision(base,evidence,W):
    greater,equal=masses(base,W);rank=1-greater-.5*equal
    tail=P["protected_tail_mass"];width=.5-tail
    gate=P["max_boundary_mix"]*(1-(rank-.5).abs()/width).clamp_min(0)
    mixed=rank+gate*(evidence-rank)
    return torch.where(gate>0,mixed.clamp(tail+1e-10,1-tail-1e-10),rank)


def infer():
    ck=torch.load(HERE/"revision_PRIVATE.pt",map_location="cuda",weights_only=True)
    d=load_np("outer_blind_PRIVATE.npz");x=outer_signals(d)
    r=train_ranks(ck["features"],ck["weight"],x)
    ev=ck["alpha"]*r[:,0]+(1-ck["alpha"])*r[:,1]
    scores={k:d[k] for k in ("M3","OracleImitator","EIG-Cost","EDDI")}
    scores.update(MTGP=mtgp(d),Random=torch.zeros_like(ev))
    assert all(v.shape==(47,) and v.isfinite().all() for v in [ev,*scores.values()])
    payload=dict(evidence=ev,**scores)
    path=HERE/"scores_PRIVATE.npz"
    np.savez_compressed(path,**{k:v.cpu().numpy() for k,v in payload.items()})
    # No outer labels were required up to and including this digest.
    return dict(ck_hash=sha(HERE/"revision_PRIVATE.pt"),blind_hash=sha(path),alpha=float(ck["alpha"]),
                fold_alpha=ck["fold_alpha"]),d,payload


def evaluate(audit,d,scores):
    outcomes=load_np("outer_gain_PRIVATE.npz");gain=outcomes["gain"]
    n=int(d["person"].max())+1
    draws=np.random.default_rng(P["bootstrap_seed"]).integers(n,size=(P["bootstrap_replicates"],n))
    mult=gpu(np.vstack([np.ones(n),[np.bincount(row,minlength=n) for row in draws]]))
    W=mult[:,d["person"].long()]*d["weight"];torch.testing.assert_close(W.sum(1),torch.ones_like(W[:,0]))
    curves={k:[] for k in ("M3-revised","M3","MTGP","OracleImitator","EIG-Cost","EDDI","Random")}
    diagnostics={}
    for start in range(0,len(W),96):
        w=W[start:start+96]
        policies={k:scores[k].expand(len(w),-1) for k in curves if k!="M3-revised"}
        policies["M3-revised"]=revision(policies["M3"],scores["evidence"],w)
        alloc={k:allocate(v,w) for k,v in policies.items()}
        for k,v in alloc.items():curves[k].append((v-.5*w)@gain)
        if start==0:
            old,new,mt=[alloc[k][0] for k in ("M3","M3-revised","MTGP")]
            for name,base in (("old",old),("MTGP",mt)):
                plus=(new-base).clamp_min(0);minus=(base-new).clamp_min(0)
                diagnostics[name]=dict(mass=float(plus.sum()),added_gain=float(plus@gain),removed_gain=float(minus@gain),
                        affected_patients=int(d["person"][(new-base).abs()>1e-10].unique().numel()))
    curves={k:torch.cat(v).cpu().numpy() for k,v in curves.items()}
    for k,v in AUDIT["controls"].items():np.testing.assert_allclose(curves[k][0],v,rtol=0,atol=1e-10)
    records=[]
    for name,x in curves.items():
        for other,y in curves.items():
            delta=x-y;lo,hi=np.quantile(delta[1:],[.025,.975])
            records.append(dict(method=name,comparator=other,score=x[0],difference=delta[0],lower=lo,upper=hi))
    with (HERE/"paired.csv").open("w",newline="",encoding="utf-8") as f:
        writer=csv.DictWriter(f,fieldnames=list(records[0]));writer.writeheader();writer.writerows(records)
    audit.update(diagnostics=diagnostics,patients=n,windows=len(gain),targets=31,
                 platform=sys.platform,device=torch.cuda.get_device_name(0),gpu=os.environ.get("CUDA_VISIBLE_DEVICES","0"),
                 peak_gpu_MiB=torch.cuda.max_memory_allocated()/2**20,torch_version=str(torch.__version__))
    return audit


if __name__=="__main__":
    os.umask(0o077);torch.set_num_threads(1)
    start=time.monotonic()
    assert torch.cuda.is_available()
    if "--probe" in sys.argv:train(True)
    else:
        train(False)
        with torch.no_grad():result=evaluate(*infer())
        result["seconds"]=time.monotonic()-start
        (HERE/"run_audit.json").write_text(json.dumps(result,indent=2)+"\n")
        print("Completed GPU fitting, blind inference and 4000 paired bootstraps",flush=True)
