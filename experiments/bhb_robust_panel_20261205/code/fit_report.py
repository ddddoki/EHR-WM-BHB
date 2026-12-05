"""Fit on published training partitions, then export the frozen replay."""
import hashlib
import json
import os
from pathlib import Path
import sys
import time

import numpy as np
import torch

from regimes import ReportLaw, before, condition, draw, energy, pack, risk

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/"bhb_six_revision_20261205"))
import worker as p

SEED=p.seed
SMOKE=p.smoke
os.umask(0o077)


def features(d,source):
    prior=before(source)
    hist=p.history(d)
    levels,fresh=p.last_labs(d)
    gap=(d["q"][:,0]-d["q"][:,2]).double().clamp_min(0)
    short=(-3*gap).exp()
    context=torch.stack((torch.ones_like(gap),2*short-1,hist[:,1]-.5,
                         2*risk(prior)-1,(levels[:,-1]*fresh[:,-1]).tanh()),1)
    return dict(context=context,latest=levels[:,1:],fresh=fresh[:,1:])


def take(d,idx):
    return {k:(p.at(v,idx) if k=="source" else {f:t[idx] for f,t in v.items()}
               if k=="features" else v[idx]) for k,v in d.items()}


def train_inputs():
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz")
    all_data=p.base.arr("train-B")
    mask=meta["B_mask"].bool()
    d=p.base.take(all_data,mask)
    base=p.at(p.prior.make_train_joint(SEED,all_data),mask)
    y=d["y"].double();panel=d["panel"].double();w=meta["B_weights"].double()
    fold=meta["B_fold"];block=meta["B_block"]
    source=tuple(torch.empty_like(t) for t in base)
    seen=torch.zeros_like(fold,dtype=torch.bool)
    for f in range(3):
        for k in range(2):
            fit=(fold==f)&(block!=k);test=(fold==f)&(block==k)
            assert not set(d["person"][fit].tolist())&set(d["person"][test].tolist())
            ins=p.inputs(d)
            head=p.fit_joint(p.at(base,fit),p.at(ins,fit),y[fit],panel[fit],w[fit],"main",small=True)
            with torch.no_grad():
                for arr,value in zip(source,head(p.at(base,test),*p.at(ins,test))):
                    arr[test]=value
            assert not seen[test].any()
            seen[test]=True
    assert seen.all() and len(y)==147 and len(d["person"].unique())==102
    return dict(source=source,features=features(d,source),w=w,y=y,panel=panel,fold=fold,person=d["person"])


def fit(d,small):
    head=ReportLaw().cuda()
    w=d["w"]/d["w"].sum()
    num=128 if SMOKE else (8192 if small else 32768)
    grids=[p.sobol_grid(SEED+640+i,num) for i in range(4)]
    batch=min(num,int(os.environ.get("BHB_ENERGY_CHUNK",num)))
    opt=torch.optim.Adam(head.parameters(),lr=.025)
    for step in range(2 if SMOKE else (64 if small else 96)):
        opt.zero_grad()
        laws=head(d["source"],d["features"],5)
        post,nll=condition(pack(*laws),d["panel"][:,None])
        post=tuple(t[:,0] for t in post)
        loss=w@(p.crps(post,d["y"])/3.104+.65*p.score_risk(post,d["y"])+.035*nll[:,0])
        (loss+.018*sum(t.square().sum() for t in head.parameters())).backward()
        for grid in grids[step%4].split(batch):
            laws=head(d["source"],d["features"],5)
            es=energy(*laws,grid,d["panel"],d["y"],p.sd[1])
            (.35*len(grid)/num*(w@es)).backward()
        for t in head.parameters():
            assert torch.isfinite(t.grad).all()
            if step==0:assert t.grad.norm()>1e-12
        opt.step()
    return head.eval()


@torch.no_grad()
def information(laws,prior):
    # Integrate over both possible report regimes, using a shared Sobol grid.
    n=len(prior[0])
    grid=p.sobol_grid(28631,256)[:,:5]
    values=[]
    for i in range(0,n,24):
        ix=slice(i,i+24)
        sub=[p.at(law,ix) for law in laws[:2]]
        weak=laws[2][ix];jp=pack(*sub,weak)
        pre=tuple(x[ix,None,:] for x in prior)
        blind=p.base.min_mean(pre,pre)
        terms=[]
        for law in sub:
            panels=draw(law,grid,p.sd[1])[:,:,:3]
            post,_=condition(jp,panels)
            terms.append((blind+p.base.min_mean(post,post)-2*p.base.min_mean(pre,post)).mean(1))
        values.append((1-weak)*terms[0]+weak*terms[1])
    return torch.cat(values)


def read_features(head,d,level):
    laws=head(d["source"],d["features"],level)
    jp=pack(*laws)
    pri=before(d["source"])
    post,_=condition(jp,d["panel"][:,None])
    post=tuple(t[:,0] for t in post)
    if level!=5:return jp,pri,post,None
    value=information(laws,pri)
    w,m,s=pri
    spread=(w*(s.square()+(m-(w*m).sum(1,keepdim=True)).square())).sum(1).sqrt()
    short,sparse,tail,bicarb=d["features"]["context"][:,1:].T
    x=torch.stack((value,short,spread,tail.abs(),sparse,bicarb),1)
    return jp,pri,post,x


def ranks(reference,weights,values):
    return ((values[:,None]>reference).double()+.5*(values[:,None]==reference).double()).transpose(1,2)@weights


def policy(par,ref,w,x):
    rx=2*ranks(ref,w,x)-1
    fixed=.6*rx[:,0]+.4*rx[:,1]
    return fixed+.55*(rx@par).tanh()


def fit_policy(ref,w,gain):
    par=torch.zeros(ref.shape[1],device=ref.device,dtype=ref.dtype,requires_grad=True)
    opt=torch.optim.Adam([par],lr=.035)
    target=gain.clamp(-2,2);target=target-w@target
    for _ in range(2 if SMOKE else 100):
        opt.zero_grad()
        scores=policy(par,ref,w,ref)
        order=scores.detach().argsort()
        cuts=scores.detach()[order[torch.searchsorted(w[order].cumsum(0),w.new_tensor([.25,.5,.75]))]]
        soft=((scores[:,None]-cuts)/.15).sigmoid()
        utility=((w*target)@soft).mean()
        (-utility+.015*par.square().sum()).backward()
        assert torch.isfinite(par.grad).all()
        opt.step()
    return par.detach()


def run():
    start=time.monotonic()
    d=train_inputs()
    ws=d["w"]/d["w"].sum()
    ref=ws.new_empty((len(ws),6));gain=torch.empty_like(ws)
    for f in range(3):
        tr=d["fold"]!=f;held=take(d,~tr)
        assert not set(d["person"][tr].tolist())&set(held["person"].tolist())
        h=fit(take(d,tr),True)
        with torch.no_grad():
            _,pri,post,x=read_features(h,held,5)
            ref[~tr]=x;gain[~tr]=p.crps(pri,held["y"])-p.crps(post,held["y"])
    par=fit_policy(ref,ws,gain)
    h=fit(d,False)
    with torch.no_grad():
        sample=take(d,slice(0,5))
        laws=h(sample["source"],sample["features"],5)
        jp=pack(*laws)
        prior=before(sample["source"])
        combined=(jp[5].square()+jp[4].square().sum(2)).sqrt()
        for block in combined.chunk(2,1):torch.testing.assert_close(block,prior[2])
        # In the broad regime alone, even an extreme report returns the blind weights and means.
        broad=laws[1]
        pp,rr,_=p.arms(broad,sample["panel"]+5)
        for left,right in zip(pp,rr):torch.testing.assert_close(left,right,rtol=1e-7,atol=1e-9)
    if SMOKE:
        print("smoke passed",SEED,round(time.monotonic()-start,1),flush=True);return
    ck=HERE/f"{SEED}-regime.pt"
    torch.save(dict(report=h.state_dict(),selector=par,reference=ref,weights=ws),ck)
    trainpol=policy(par,ref,ws,ref)
    print("model frozen",SEED,round(time.monotonic()-start,1),flush=True)
    with torch.no_grad():
        for sp in ("dev","outer"):
            dd=p.base.arr("inner_validation-B") if sp=="dev" else p.bundle(p.FIX/"outer-B-input_PRIVATE.npz")
            z=p.bundle(p.HERE/f"{SEED}-main-{sp}_PRIVATE.npz")
            source=tuple(z[k] for k in p.tag)
            data=dict(source=source,features=features(dd,source),panel=dd["panel"].double())
            for level in (2,4,5):
                jp,pri,post,x=read_features(h,data,level)
                for t,k in zip(pri,"wms"):torch.testing.assert_close(t,z["blind_"+k],rtol=1e-8,atol=2e-8)
                out=dict(zip(p.tag,jp))
                for stem,law in (("blind",pri),("read",post)):
                    out.update({stem+"_"+k:v for k,v in zip("wms",law)})
                out.update(policy=z["policy"],train_policy=z["train_policy"])
                if level==5:out.update(new_policy=policy(par,ref,ws,x),new_train_policy=trainpol)
                np.savez_compressed(HERE/f"{SEED}-{sp}-{level}_PRIVATE.npz",**{k:v.cpu().numpy() for k,v in out.items()})
    (HERE/f"{SEED}-done.json").write_text(json.dumps(dict(seed=SEED,seconds=time.monotonic()-start,
        train_windows=len(ws),patients=int(d["person"].unique().numel()),peak_mib=torch.cuda.max_memory_allocated()/2**20,
        ck_sha256=hashlib.sha256(ck.read_bytes()).hexdigest(),policy_coef=par.tolist(),device=torch.cuda.get_device_name())))


if __name__=="__main__":run()
