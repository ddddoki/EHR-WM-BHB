"""Run one seed on one GPU in the archived shared-directory layout."""
import hashlib,json,os,sys,time
from pathlib import Path
import numpy as np
import torch
from modules import JointHead,SparseCalibration,history,moments,score_risk,score_energy,ridge_train,ridge_predict

HERE=Path(__file__).resolve().parent
R=HERE.parent
ROUTER=R/"bhb_sparse_routing5_20261204"; ARCH=R/"bhb_sparse_readout_rerun_20261204"
FIX=R/"bhb_fixed_risk_five_20261204"; POOL=R/"bhb_brier_pool_20261204"
sys.path.insert(0,str(R/"bhb_report_risk_20261204"))
import train_anchored as prior
prior.HERE=POOL
from model import arms
from network import crps
from readout import SparseBHBReadout
import fit_readout as oldfit
from branch import predict as retained
from branch import design, transport, mix

SEED=int(sys.argv[1])
torch.set_default_dtype(torch.float64)
torch.set_num_threads(1)
torch.manual_seed(SEED)
INFO=json.loads((prior.base.OLD/"cohort.json").read_text())
sd=INFO["norm_sd"]
tag=("pi","xm","L","m","beta","sd")
def tensor(a):return torch.as_tensor(a,device="cuda",dtype=torch.float64)
def read(path):
    with np.load(path) as z:return {k:z[k] for k in z.files}
def take(p,ix):return tuple(v[ix] for v in p)
def array(x):return x.detach().cpu().numpy()
def select(d,ix):return {k:v[ix] for k,v in d.items()}
def cuda_mask(x):return torch.as_tensor(x,device="cuda",dtype=torch.bool)
def head_a():return SparseBHBReadout(INFO["norm_mu"],sd).double().cuda()
meta=read(HERE/"folds_PRIVATE.npz")
raw={task:prior.base.arr("train-"+task) for task in "AB"}
train={s:select(raw[s],cuda_mask(meta[s+"_mask"])) for s in "AB"}
weights={s:tensor(meta[s+"_weights"]) for s in "AB"}
torch.cuda.reset_peak_memory_stats()
timings={};state={};summaries={}
start=time.perf_counter()
def save_split(method,split,**data):
    np.savez_compressed(HERE/f"{SEED}-{method}-{split}_PRIVATE.npz",**{k:array(v) for k,v in data.items()})


def fit_m1():
    # Regenerate the previous 30-parameter nuisance head within the same excluded base fold.
    oldsets={}
    for s in "AB":
        z=read(ARCH/f"{SEED}-{s}-oof_PRIVATE.npz")
        d=raw[s]
        oldsets[s]=(head_a().features(d["x"],d["group"],d["q"],s=="B"),
                    *[tuple(tensor(z[arm+"_"+v]) for v in "wms") for arm in ("blind","read")])
    oof=None
    for k in range(3):
        for block in range(2):
            h=head_a()
            subsets={}
            for s,(f,a,r) in oldsets.items():
                mask=cuda_mask((meta[s+"_allblock"]!=block)) & (raw[s]["fold"]==k)
                subsets[s]=(take(f,mask),take(a,mask),take(r,mask),raw[s]["y"][mask].double(),raw[s]["w"][mask].double())
            opt=torch.optim.LBFGS(h.parameters(),max_iter=45,line_search_fn="strong_wolfe")
            def closure():
                opt.zero_grad();loss=0.
                for task,(f,a,r,y,w) in subsets.items():
                    corr=h.correction(f,a);v=oldfit.score(h.apply_dist(a,corr),y)
                    if task=="B":v=(v+oldfit.score(h.apply_dist(r,corr),y))/2
                    loss=loss+.5*(w@(v+.025*corr.shift.square()))/w.sum()
                loss=loss+.025*h.history_coef[1:].square().sum()+.02*h.history_gate[1:].square().sum()+.025*h.low_gate[1:].square().sum()+.015*h.extra_scale[1].square()
                loss.backward();return loss
            opt.step(closure)
            ix=cuda_mask(meta["A_mask"] & (meta["A_allblock"]==block)) & (raw["A"]["fold"]==k)
            with torch.no_grad():
                f,a,_=oldsets["A"];law=take(a,ix)
                dist=h.apply_dist(law,h.correction(take(f,ix),law))
                if oof is None:oof=tuple(v.new_zeros(len(ix),v.shape[1]) for v in dist)
                for buf,v in zip(oof,dist):buf[ix]=v
    a=take(oof,cuda_mask(meta["A_mask"]));x=history(train["A"]);y=train["A"]["y"].double()
    h=SparseCalibration().cuda()
    opt=torch.optim.LBFGS(h.parameters(),max_iter=65,line_search_fn="strong_wolfe")
    def closure():
        opt.zero_grad();v=weights["A"]@crps(h(a,x),y)/3.104+.06*h.theta.square().sum()
        v.backward();return v
    opt.step(closure);state["M1"]=h.state_dict()
    for sp in ("dev","outer"):
        z=read(FIX/f"{SEED}-{sp}-A_PRIVATE.npz")
        a=tuple(tensor(z["blind_"+v]) for v in "wms")
        d=prior.base.arr("inner_validation-A") if sp=="dev" else {k:tensor(v) for k,v in read(FIX/"outer-A-input_PRIVATE.npz").items()}
        with torch.no_grad():save_split("M1",sp,**dict(zip("wms",h(a,history(d)))))


def make_grid(n,seed):
    grid=torch.quasirandom.SobolEngine(10,scramble=True,seed=seed).draw(n,dtype=torch.float64).cuda().clamp(1e-10,1-1e-10)
    for j in (1,6):grid[:,j:j+4]=torch.special.ndtri(grid[:,j:j+4])
    return grid


def fit_joint(p,d,w,name,seq):
    timed=name!="static"
    long=name.startswith("long")
    steps,samples=(180,4096) if long else (40,64)
    grids=[make_grid(samples,SEED+seq*10+i) for i in range(4)]
    h=JointHead(sd,timed,fixed_axis=name=="short_fixed_axis").cuda()
    opt=torch.optim.Adam(h.parameters(),lr=.022)
    w=w/w.sum();y=d["y"].double();panel=d["panel"].double()
    for step in range(steps):
        opt.zero_grad()
        pp=h(p,d["q"].double());_,readlaw,nll=arms(pp,panel)
        v=crps(readlaw,y)/3.104+.1*nll+.4*score_energy(pp,panel,y,grids[step%4],sd[1])
        if name!="long_norisk":v=v+.45*score_risk(readlaw,y)
        loss=w@v+.04*h.theta.square().sum()
        loss.backward()
        if step==0 or step+1==steps:
            assert torch.isfinite(loss) and torch.isfinite(h.theta.grad).all()
        opt.step()
    return h.eval()


def features(d,p):
    a=arms(p,p[1][:,0])[0];mu,s=moments(a)
    f=history(d)
    v=prior.base.expected(p).double()
    return torch.cat((f[:,1:],mu[:,None],s[:,None],v[:,None],(d["q"][:,0:1]-d["q"][:,2:3]).double()),1)


def reference_train():
    zz=[]
    for k in range(3):zz.append(read(POOL/f"ncd-fold{k}_PRIVATE.npz"))
    idx=np.concatenate([v["rows"] for v in zz]).argsort()
    return [tensor(np.concatenate([v[key] for v in zz])[idx][meta["B_mask"]]) for key in ("moments","read_moments")]


def retained_crossfit(allp,d,ref,return_coefs=False):
    # Re-estimate the two coefficients shared by all three seeds using only the fit half
    # of the very same excluded backbone fold. No held-label patient enters any base fit.
    from scipy.optimize import minimize
    y=d["y"].double();ps=[]
    for p in allp:
        a,r,_=arms(p,d["panel"].double())
        alt=transport(a,*ref)
        c0,c1=crps(r,y),crps(alt,y)
        q=2*(c0+c1-2*crps(mix(r,alt,torch.full_like(y,.5)),y))
        ps.append(torch.stack((q,c1-c0-q)))
    q,b=array(torch.stack(ps).mean(0));xx=array(design(*ref));w=array(weights["B"])
    labels=torch.empty_like(y);coefs={};own=allp[(1204,4921,7351).index(SEED)]
    a,r,_=arms(own,d["panel"].double())
    for k in range(3):
        for block in range(2):
            fit=(meta["B_fold"]==k)&(meta["B_block"]!=block);test=(meta["B_fold"]==k)&~fit
            ww=w[fit]/w[fit].sum();n=len(torch.unique(d["person"][cuda_mask(fit)]))
            z=xx[fit];lam=(ww@q[fit])*8/n
            def fun(t):
                alpha=z@t
                return ww@(q[fit]*alpha**2+b[fit]*alpha)+lam*((t-.5)**2).sum(), z.T@(ww*(2*q[fit]*alpha+b[fit]))+2*lam*(t-.5)
            res=minimize(fun,[.5,.5],method="L-BFGS-B",jac=True,bounds=[(0,1)]*2,options={"gtol":1e-10,"ftol":1e-14})
            assert res.success
            coefs[k,block]=tensor(res.x)
            ix=cuda_mask(test)
            post=retained(take(a,ix),(take(r,ix),ref[0][ix],ref[1][ix]),tensor(res.x))
            labels[ix]=crps(take(a,ix),y[ix])-crps(post,y[ix])
    return (labels,coefs) if return_coefs else labels


def main():
    diagnostic=len(sys.argv)>2 and sys.argv[2]=="axis"
    if not diagnostic:
        fit_m1();timings["M1"]=time.perf_counter()-start
    print("M1 fitted",flush=True)
    mask=cuda_mask(meta["B_mask"]);d=train["B"];w=weights["B"]
    bank=[take(prior.make_train_joint(s,raw["B"]),mask) for s in (1204,4921,7351)]
    p=bank[(1204,4921,7351).index(SEED)];ref=reference_train()
    a,r,_=arms(p,d["panel"].double())
    checks=JointHead(sd,True).cuda()(p,d["q"].double())
    for lhs,rhs in zip(p,checks):torch.testing.assert_close(lhs,rhs,atol=2e-6,rtol=1e-6)
    devsets={}
    for sp in ("dev","outer"):
        z=read(FIX/f"{SEED}-{sp}-B_PRIVATE.npz")
        dp=tuple(tensor(z[k]) for k in tag)
        data=prior.base.arr("inner_validation-B") if sp=="dev" else {k:tensor(v) for k,v in read(FIX/"outer-B-input_PRIVATE.npz").items()}
        rr=read(FIX/f"{sp}-B-reference_PRIVATE.npz")
        devsets[sp]=(dp,data,tensor(rr["blind"]),tensor(rr["read"]))
    modes=("short_fixed_axis",) if diagnostic else ("retained_relabel","static","short","long","long_norisk")
    for name in modes:
        begin=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        if name=="retained_relabel":
            lab=retained_crossfit(bank,d,ref);x=features(d,p)
        else:
            lab=torch.empty_like(d["y"],dtype=torch.float64);x=None
            for k in range(3):
                for block in range(2):
                    i=cuda_mask((meta["B_fold"]==k)&(meta["B_block"]!=block))
                    j=cuda_mask((meta["B_fold"]==k)&(meta["B_block"]==block))
                    assert set(d["person"][i].tolist()).isdisjoint(d["person"][j].tolist())
                    head=fit_joint(take(p,i),select(d,i),w[i],name,2*k+block)
                    with torch.no_grad():
                        sub=select(d,j);fold_joint=head(take(p,j),sub["q"].double())
                        ab,readlaw,_=arms(fold_joint,sub["panel"].double())
                        yy=sub["y"].double()
                        lab[j]=crps(ab,yy)-crps(readlaw,yy)
                        ff=features(sub,fold_joint)
                        if x is None:x=torch.empty(len(w),ff.shape[1],device="cuda")
                        x[j]=ff
            head=fit_joint(p,d,w,name,7);state[name]=head.state_dict()
        with torch.no_grad():
            value=ridge_train(x,lab,w);trainval=ridge_predict(value,x)
            state[name+"_selector"]=value
            for sp,(dp,data,rb,rr) in devsets.items():
                base,old,_=arms(dp,data["panel"].double())
                if name=="retained_relabel":
                    jp=dp
                    post=retained(base,(old,rb,rr),tensor(json.loads((HERE/"retained-fit.json").read_bytes())["coefficients"]))
                else:
                    jp=head(dp,data["q"].double());ab,post,_=arms(jp,data["panel"].double())
                    for u,v in zip(ab,base):torch.testing.assert_close(u,v,rtol=1e-10,atol=1e-10)
                scores=ridge_predict(value,features(data,jp))
                terms=dict(zip(tag,jp))
                for k,law in (("blind",base),("read",post)):
                    terms.update({k+"_"+key:val for key,val in zip("wms",law)})
                save_split(name,sp,**terms,policy=scores,train_policy=trainval)
        torch.cuda.synchronize();timings[name]=time.perf_counter()-begin
        summaries[name]=dict(seconds=timings[name],peak_MiB=torch.cuda.max_memory_allocated()/2**20,
                             label_mean=float(w@lab),parameters=0 if name=="retained_relabel" else head.theta.numel())
        print(name,summaries[name],flush=True)
    suffix="-axis" if diagnostic else ""
    torch.save(state,HERE/f"{SEED}{suffix}-heads.pt")
    audit=dict(seed=SEED,gpu=torch.cuda.get_device_name(),timings=timings,budgets=summaries,seconds=time.perf_counter()-start)
    (HERE/f"{SEED}{suffix}-done.json").write_text(json.dumps(audit,indent=2))

if __name__=="__main__":
    main()
