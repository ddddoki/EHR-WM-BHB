"""Supplement the outer reference with available frozen forecasting and acquisition models."""
import gzip
import itertools
import pickle
import sys
import numpy as np
import torch
from prepare_inputs import TMP,OPS,LARGE,PRIV,old,Path,json,dump,outer_rows
sys.path[:0]=[str(OPS/"bhb_circuits_eddi_20261204"),str(Path("tmp/bhb_circuits_eddi_20261204/CircuITS").resolve())]
import fit_circuits as fit
import fit_eddi as eddi
from circuit_law import CircuitLaw,uniforms
from src.circuits.circuits import CircuITS
from scipy.special import ndtr

PRODUCT=Path("tmp/bhb_circuits_eddi_20261204/products")


@torch.no_grad()
def circuits(seed,rows,task,scale):
    ck=torch.load(PRODUCT/f"{seed}-{task}-weights_PRIVATE.pt",map_location="cpu",weights_only=True)
    mu,sd=map(np.array,(ck["mu"],ck["sd"]))
    net=CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),device="cuda",components=2).cuda()
    net.activate_copula();net.load_state_dict(ck["state"]);net.eval()
    # Only history, masks and scheduled times reach the learned circuit.
    clean=[dict(r,y=1.,px=(0.,0.,0.)) for r in rows]
    seq=fit.encode(clean,mu,sd,task);u=uniforms(seed);out=[]
    for start in range(0,len(seq),32):
        ids=list(range(start,min(start+32,len(seq))))
        x,m,q,mq,_=fit.batch(seq,ids,"cuda")
        ctx,sw,fw=net.encoder(x,m,q,mq);ctx=torch.stack(ctx.chunk(2,dim=-1),2)
        params=net.DSF.marginal_conditioner(ctx).cpu().numpy()
        comp=[]
        for state in itertools.product(range(2),repeat=q.shape[1]):
            leaf=torch.zeros(len(ids),2,5,device="cuda")
            for j,c in enumerate(state):leaf[:,1-c,j+1]=-1e6
            comp.append(net.circuit(leaf,sw,fw))
        weights=torch.stack(comp,-1).exp().cpu().numpy()
        for ix,v,w in zip(ids,params,weights):
            r=rows[ix];law=CircuitLaw(v,w,mu,sd);a=law.marginal(r["y"],law.prior)
            if task=="A":out.append({"B1":a["crps"]});continue
            p=law.posterior((np.asarray(r["px"])-mu[2:])/sd[2:])
            e=law.marginal(r["y"],p);joint=law.joint(r["y"],r["px"],scale,u)
            out.append(dict(B2=a["crps"]-e["crps"],B4=e["brier"],B5=joint["energy4"],read_crps=e["crps"],value=joint["value"]))
    return {k:np.array([r[k] for r in out]) for k in out[0]}


def non_circuit(rows,task,model):
    from train import make,evaluate
    ck=torch.load(PRIV/f"{model}-{task}.pt",weights_only=True,map_location="cpu")
    n=make(model).cuda().eval();n.load_state_dict(ck["state"])
    def score(arm):
        yy=np.array([r["y"] for r in arm])
        clean=[{k:r[k] for k in ("seq","c","t")} for r in arm]
        m,s=evaluate(n,clean,np.array(ck["mu"]),np.array(ck["sd"]),"cuda").T
        if model=="GraFITi":
            with gzip.open(Path("tmp/bhb_five_supp_20261204")/f"{model}-{task}-restored_PRIVATE.gz","rb") as f:cal=pickle.load(f)
            w=np.array(cal["weight"]);x=np.exp(m[:,None]+cal["residual"])
            crps=abs(x-yy[:,None])@w-x@(w*(2*w.cumsum()-w-1))
            p=(x>=3)@w
            return crps,(p-(yy>=3))**2
        ans=old.sc.score_dist((np.ones_like(m[:,None]),m[:,None],s[:,None]),yy)
        return ans["crps"],ans["brier"]
    blind,_=score(rows)
    if task=="A":return {"B1":blind}
    read=[dict(r,seq=r["seq"]+((r["c"],(None,None,*r["px"])),)) for r in rows]
    crps,brier=score(read)
    return dict(B2=blind-crps,B4=brier,read_crps=crps)


def main():
    torch.set_num_threads(1)
    data=outer_rows()
    scale=np.array(json.loads((LARGE/"cohort.json").read_bytes())["norm_sd"])
    out={}
    for task,rows in data.items():
        for model in ("GRU-D","GraFITi","MTGP"):
            out[model,task]=non_circuit(rows,task,model)
        for seed in old.SEEDS:
            out["CircuITS",task,seed]=circuits(seed,rows,task,scale)
        print("Outer forecasts",task,flush=True)
    for seed in old.SEEDS:
        ck=torch.load(PRODUCT/f"{seed}-EDDI-weights_PRIVATE.pt",map_location="cpu",weights_only=True)
        mu,sd=map(np.array,(ck["mu"],ck["sd"]))
        mat=eddi.inputs(data["B"],False)
        with torch.device("cuda"),torch.no_grad():
            n=eddi.PanelVAE(len(mu)).eval();n.load_state_dict(ck["state"])
            x=torch.tensor(np.nan_to_num((mat-mu)/sd),dtype=torch.float32);mask=torch.tensor(np.isfinite(mat),dtype=torch.float32)
            out["EDDI",seed]=eddi.acquisition(n,x,mask,seed)[0]
    dump("outer-extra_PRIVATE.gz",out)
    print("Outer controls completed.",flush=True)
if __name__=="__main__":main()
