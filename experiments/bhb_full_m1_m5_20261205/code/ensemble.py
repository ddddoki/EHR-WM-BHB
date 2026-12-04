import json,time
import torch
from torch.func import functional_call,vmap
from worker import (HERE,FIX,SEED,JointHead,prior,raw,train,weights,meta,tensor,cuda_mask,
                    take,select,reference_train,retained_crossfit,retained,arms,crps,score_risk,
                    score_energy,make_grid,sd,features,ridge_train,ridge_predict,save_split,read,tag)
from evaluate_gpu import min_mean

C=json.loads((HERE/"ensemble_protocol.json").read_text())
E=C["members"]
device="cuda"


def fit(p,d,w,ref,coeff,seq):
    model=JointHead(sd,True).cuda()
    par=torch.nn.Parameter(torch.zeros(E,model.theta.numel(),device=device))
    gen=torch.Generator(device=device).manual_seed(SEED+seq)
    ids,inverse=d["person"].unique(return_inverse=True)
    u=torch.rand(E,len(ids),device=device,generator=gen).clamp_min(1e-12)
    boot=-u.log();boot[0]=1.
    mass=boot[:,inverse]*w
    mass=mass/mass.sum(1,keepdim=True)
    y=d["y"].double();panel=d["panel"].double();q=d["q"].double()
    priorlaw,old,_=arms(p,panel)
    teacher=retained(priorlaw,(old,*ref),coeff)
    self_term=min_mean(teacher,teacher)
    grids=[make_grid(C["sobol_pairs_per_member"],SEED+seq*10+i) for i in range(4)]
    def loss(theta,weight,grid):
        joint=functional_call(model,{"theta":theta},(p,q))
        _,law,nll=arms(joint,panel)
        gap=(min_mean(law,law)+self_term-2*min_mean(law,teacher))
        v=(crps(law,y)+C["teacher_weight"]*gap)/3.104+.1*nll+.45*score_risk(law,y)+.4*score_energy(joint,panel,y,grid,sd[1])
        return weight@v+.04*theta.square().sum()
    opt=torch.optim.Adam([par],lr=.022)
    for it in range(C["steps"]):
        opt.zero_grad()
        losses=vmap(loss,in_dims=(0,0,None))(par,mass,grids[it%4])
        losses.sum().backward()
        if it==0 or it+1==C["steps"]:assert torch.isfinite(losses).all() and torch.isfinite(par.grad).all()
        opt.step()
    return par.detach()


@torch.no_grad()
def output(theta,p,d):
    model=JointHead(sd,True).cuda();joints=[];posts=[];nll=[];xx=[]
    base=arms(p,d["panel"].double())[0]
    for par in theta:
        j=functional_call(model,{"theta":par},(p,d["q"].double()))
        a,e,n=arms(j,d["panel"].double())
        for u,v in zip(a,base):torch.testing.assert_close(u,v,atol=1e-10,rtol=1e-10)
        joints.append(j);posts.append(e);nll.append(n);xx.append(features(d,j))
    mate=torch.softmax(-torch.stack(nll,1),1)
    merged=(torch.cat([mate[:,i,None]*v[0] for i,v in enumerate(posts)],1),
            torch.cat([v[1] for v in posts],1),torch.cat([v[2] for v in posts],1))
    w=torch.cat([j[0]/len(theta) for j in joints],1)
    x=torch.cat([j[1] for j in joints],1);m=torch.cat([j[3] for j in joints],1)
    K=joints[0][0].shape[1]
    L=torch.cat([j[2][:,None].expand(-1,K,-1,-1) for j in joints],1)
    b=torch.cat([j[4][:,None].expand(-1,K,-1) for j in joints],1)
    s=torch.cat([j[5][:,None].expand(-1,K) for j in joints],1)
    torch.testing.assert_close(merged[0].sum(1),torch.ones_like(w[:,0]),atol=1e-7,rtol=0)
    return {"long_teacher":(base,posts[0],xx[0],joints[0]),
            "ensemble_teacher":(base,merged,torch.stack(xx).mean(0),(w,x,L,m,b,s))}


def main():
    start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
    mask=cuda_mask(meta["B_mask"]);d=train["B"];w=weights["B"]
    bank=[take(prior.make_train_joint(s,raw["B"]),mask) for s in (1204,4921,7351)]
    p=bank[(1204,4921,7351).index(SEED)];ref=reference_train()
    _,coefs=retained_crossfit(bank,d,ref,True);ys={};xs={}
    for k in range(3):
        for block in range(2):
            i=cuda_mask((meta["B_fold"]==k)&(meta["B_block"]!=block))
            j=cuda_mask((meta["B_fold"]==k)&(meta["B_block"]==block))
            assert set(d["person"][i].tolist()).isdisjoint(d["person"][j].tolist())
            par=fit(take(p,i),select(d,i),w[i],take(ref,i),coefs[k,block],2*k+block)
            dd=select(d,j)
            for mode,(a,r,x,_) in output(par,take(p,j),dd).items():
                if mode not in ys:
                    ys[mode]=torch.empty(len(w),device=device);xs[mode]=torch.empty(len(w),x.shape[1],device=device)
                ys[mode][j]=crps(a,dd["y"].double())-crps(r,dd["y"].double());xs[mode][j]=x
            print("fold block",k,block,round(time.perf_counter()-start,1),flush=True)
    coef=tensor(json.loads((HERE/"retained-fit.json").read_bytes())["coefficients"])
    par=fit(p,d,w,ref,coef,7)
    gates={m:ridge_train(xs[m],ys[m],w) for m in xs}
    for sp in ("dev","outer"):
        z=read(FIX/f"{SEED}-{sp}-B_PRIVATE.npz");p=tuple(tensor(z[k]) for k in tag)
        dd=prior.base.arr("inner_validation-B") if sp=="dev" else {k:tensor(v) for k,v in read(FIX/"outer-B-input_PRIVATE.npz").items()}
        for mode,(a,r,x,jp) in output(par,p,dd).items():
            pack=dict(zip(tag,jp))
            for arm,law in (("blind",a),("read",r)):pack.update({arm+"_"+k:v for k,v in zip("wms",law)})
            save_split(mode,sp,**pack,policy=ridge_predict(gates[mode],x),train_policy=ridge_predict(gates[mode],xs[mode]))
    torch.cuda.synchronize()
    torch.save(dict(theta=par,selectors=gates),HERE/f"{SEED}-ensemble-heads.pt")
    (HERE/f"{SEED}-ensemble-done.json").write_text(json.dumps(dict(seed=SEED,members=E,seconds=time.perf_counter()-start,
                            peak_MiB=torch.cuda.max_memory_allocated()/2**20),indent=2))
if __name__=="__main__":main()
