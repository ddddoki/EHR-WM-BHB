"""Compare against equally pooled CircuITS joint forecasts, including cross-seed pairs."""
import itertools,os,sys
from pathlib import Path
import numpy as np
import torch
from scipy.special import expit,logsumexp
from scipy.stats import qmc
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[4];os.chdir(ROOT)
sys.path.insert(0,str(HERE.parent/"bhb_unified_heads_20261205"))
from score_sources import b,pe,ep
from circuit_law import CircuitLaw,unit,weight
TMP=ROOT/"tmp"/HERE.name

@torch.no_grad()
def params_a(rows,seed):
    ck=torch.load(ep.PRODUCT/f"{seed}-A-weights_PRIVATE.pt",map_location="cpu",weights_only=True)
    mu,sd=np.asarray(ck["mu"]),np.asarray(ck["sd"])
    model=ep.CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),device="cuda",components=2).cuda()
    model.activate_copula();model.load_state_dict(ck["state"]);model.eval()
    seq=ep.fit.encode([dict(r,y=1.,px=(0.,0.,0.)) for r in rows],mu,sd,"A")
    for i in range(0,len(seq),32):
        ids=list(range(i,min(i+32,len(seq))))
        x,m,q,mq,_=ep.fit.batch(seq,ids,"cuda")
        ctx,sw,fw=model.encoder(x,m,q,mq)
        pa=model.DSF.marginal_conditioner(torch.stack(ctx.chunk(2,dim=-1),2)).cpu().numpy()
        logs=[]
        for state in (0,1):
            leaf=torch.zeros(len(ids),2,5,device="cuda");leaf[:,1-state,1]=-1e6
            logs.append(model.circuit(leaf,sw,fw))
        for par,pi in zip(pa,torch.stack(logs,-1).exp().cpu().numpy()):yield CircuitLaw(par,pi,mu,sd)

def report_density(law,raw):
    z=(raw-law.mu[2:])/law.sd[2:]
    t=z[:,None,None]*law.a[1:]+law.b[1:]
    leaf=(law.w[1:]*law.a[1:]*expit(t)*expit(-t)).sum(-1)/law.sd[2:,None]
    ll=np.log(law.pi)+np.log(leaf[np.arange(3),law.states[:,1:]]).sum(-1)
    return logsumexp(ll),law.posterior(z)

def crps(f,y):
    n=len(unit);return y*(weight@f[:n]**2)+weight@(((1-f[n:2*n])/(1-unit))**2)

def energy(laws,row,grid):
    side=[[],[]]
    for law in laws:
        for i in range(2):
            draw=law.sample(grid[:,9*i:9*(i+1)])
            z=draw[:,0]*law.sd[1]+law.mu[1]
            q=np.column_stack(((draw[:,1:]*law.sd[2:]+law.mu[2:])/b.SD[2:],np.log(np.logaddexp(0,z).clip(1e-300))/b.SD[1]))
            side[i].append(q)
    t=np.r_[np.asarray(row["px"])/b.SD[2:],np.log(row["y"])/b.SD[1]]
    return (sum(np.linalg.norm(x-t,axis=1).mean() for x in side[0]+side[1])/6-
            sum(np.linalg.norm(x-y,axis=1).mean() for x in side[0] for y in side[1])/18)

def main():
    _,val,*_=b.read(b.PRIV/"cases_PRIVATE.pgz")
    grids=[qmc.Sobol(18,scramble=True,seed=s).random_base2(15).clip(1e-14,1-1e-14) for s in (7101,9337)]
    for sp in ("dev","outer"):
        result={}
        for task in ("A","B"):
            keys,_,mask,_,_=pe.case_data(sp,task)
            raw=[r for r in val if r["task"]==task and r["arm"]=="blind"] if sp=="dev" else b.outer_rows()[task]
            rows=[r for r,i in zip(raw,mask,strict=True) if i]
            assert list(map(b.old.casekey,rows))==list(map(b.old.casekey,keys))
            gen=params_a if task=="A" else ep.circuit_params
            models=[list(gen(rows,s)) for s in b.SEEDS]
            collected=[]
            for row,laws in zip(rows,zip(*models,strict=True),strict=True):
                y=row["y"];x=np.r_[y*unit,y+unit/(1-unit),3.]
                cc=[law.cdf(x) for law in laws]
                prior=sum(f@np.array([1-l.prior,l.prior]) for f,l in zip(cc,laws))/3
                blind=crps(prior,y)
                if task=="A":collected.append([blind]);continue
                evidence,ph=map(np.array,zip(*(report_density(l,np.asarray(row["px"])) for l in laws)))
                weights=np.exp(evidence-logsumexp(evidence))
                post=sum(w*(f@np.array([1-p,p])) for w,p,f in zip(weights,ph,cc))
                rd=crps(post,y);ens=[energy(laws,row,u) for u in grids]
                collected.append([blind-rd,(1-post[-1]-(y>=3))**2,np.mean(ens),rd,*ens])
            names=["B1"] if task=="A" else ["B2","B4","B5","read_crps","energy0","energy1"]
            result.update(dict(zip(names,np.array(collected).T,strict=True)))
        np.savez_compressed(TMP/f"{sp}-circuit_PRIVATE.npz",**result)
        print("CircuITS pooled",sp,flush=True)
if __name__=="__main__":main()
