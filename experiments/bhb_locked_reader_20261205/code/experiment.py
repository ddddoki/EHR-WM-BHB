"""Train four individually gated residuals, freeze them, then open evaluation outcomes."""
from pathlib import Path
import hashlib
import json
import os
import sys
import time
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
OLD=HERE.parent/"bhb_unified_heads_20261205"
sys.path.insert(0,str(OLD))
from data import train_data,eval_data,p,SEED,say
from nets import PriorHead,Head
from unified_fit import take,prepare_b,value as expected_gain
from run import store_np,save,a_scores
from laws import td
from residuals import history,prepare,worlds,fit,evaluate,guard,GRID
os.umask(0o077)
def read(path):
    return torch.load(path,map_location="cuda",weights_only=True)
def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()
def px(x,base,v):
    return torch.cat((x[:,1:],v.clamp(0,3)[:,None].tanh(),(2*base[:,None]-1)),1)
def context(d,y,x,base,v,gain,order,n):
    return dict(c=prepare(d,y,x,order),worlds=worlds(d,y,n),base=base,px=px(x,base,v),gain=gain)
def train():
    start=time.monotonic();smoke="--probe" in sys.argv
    path=OLD/f"{SEED}-frozen.pt"
    assert sha(path)==json.loads((HERE/"parent_hashes.json").read_bytes())[str(SEED)]
    ck=read(path);assert ck["lam"]==0.
    pp,a,b=train_data()
    hp=PriorHead().cuda().eval();hp.load_state_dict(ck["prior"]);hp.requires_grad_(False)
    enc=Head(3).cuda().eval().requires_grad_(False)
    d=prepare_b(a,b,hp,0.);y=b["y"].double();w=b["weight"].double()
    folds=b["g"];person=b["person"];n=len(y)
    assert n==147 and len(person.unique())==102
    base_ck=read(p.HERE/f"{SEED}-freeze.pt")
    base=p.policy(base_ck["policy_reference"],w,base_ck["policy_reference"]).double()
    gain=torch.empty_like(y);value=torch.empty_like(y);x=y.new_empty(n,5)
    for f in range(10):
        ix=folds==f
        enc.load_state_dict(read(OLD/f"{SEED}-policybase-{f}_PRIVATE.pt"))
        x[ix]=history(take(d,ix),enc)
        frozen=read(OLD/f"{SEED}-fold{f}_PRIVATE.pt")
        gain[ix]=frozen["gain0"];value[ix]=frozen["v0"]
    say("aligned_inputs",patients=len(person.unique()),windows=n,sec=time.monotonic()-start)
    # Keep the same prior/conditional as the previous experiment. Smoke uses a
    # smaller integration grid only, with all eligibility and training weights intact.
    if not smoke:
        zeros=[y.new_zeros(n,dim) for dim in (12,10,18)]
        value=expected_gain(d,zeros,(),256,96)
    cases=context(d,y,x,base,value,gain,32 if smoke else 80,512 if smoke else 4096)
    ref=evaluate(2,cases,y.new_zeros(8),0.)
    target=cases["c"]["u"][:,:-2]
    indicator=torch.arange(target.shape[1],device=y.device)>=target.shape[1]//2
    pre=((target-indicator.double()).square()*cases["c"]["iw"]).sum(1)
    # Archived gains were computed at integration order 80, on folds that may
    # choose a nonzero training-only prior gate. Use exactly the fixed M1 gain here.
    actual=(pre-ref).detach()
    cases["gain"]=actual
    say("prior_replay",max_training_gain_difference=float((actual-gain).abs().max()))
    if smoke:
        for k in (2,3,4,5):
            theta=fit(k,cases,w,2)
            vals=evaluate(k,cases,theta,1.)
            assert vals.shape==y.shape and torch.isfinite(vals).all()
            torch.testing.assert_close(evaluate(k,cases,theta,0.),evaluate(k,cases,theta*0,0.))
        say("gpu_gradient_probe_passed",seconds=time.monotonic()-start);return
    gates={};states={};stats={}
    pred={k:y.new_empty(n,4) for k in (2,3,4,5)}
    for f in range(10):
        tr=folds!=f;te=~tr
        assert set(person[tr].tolist()).isdisjoint(person[te].tolist())
        tc=take(cases,tr);ec=take(cases,te)
        for k in pred:
            th=fit(k,tc,w[tr],32)
            for j,frac in enumerate(GRID):pred[k][te,j]=evaluate(k,ec,th,frac)
        say("heldout_fold",fold=f,elapsed=time.monotonic()-start)
    for k in pred:
        gates[k],stats[k]=guard(pred[k],k,person,w,actual)
        states[k]=fit(k,cases,w,32)
    out=HERE/f"{SEED}-residual.pt"
    save(out,dict(parent_sha256=sha(path),gates=gates,states=states,grid=GRID))
    digest=sha(out);say("new_heads_frozen",gates=gates,sha256=digest)
    enc.load_state_dict(ck["heads"][3])
    for sp in ("dev","outer"):
        ae,be=eval_data(sp);de=prepare_b(ae,be,hp,0.)
        with np.load(OLD/"postfreeze_scores_PRIVATE.npz") as lab:ya,ye=[td(lab[sp+"_"+s]) for s in "AB"]
        with np.load(OLD/f"{SEED}-{sp}-bridge_value_PRIVATE.npz") as z:v=td(z["policy"])
        with np.load(OLD/f"{SEED}-{sp}-bridge_PRIVATE.npz") as z:locked={k:td(z[k]) for k in ("A","blind","read","energy","risk","brier","policy","train_policy")}
        torch.testing.assert_close(locked["train_policy"],base,atol=1e-6,rtol=1e-6)
        torch.testing.assert_close(be["old_policy"].double(),locked["policy"])
        ar=a_scores(ae,hp,0.,ya,180)
        torch.testing.assert_close(ar,locked["A"],atol=1e-8,rtol=0)
        result={key:[] for key in ("blind","read","policy","brier","energy","raw_read","raw_policy","raw_brier","raw_energy")}
        for startrow in range(0,len(ye),32):
            ix=slice(startrow,startrow+32); ds=take(de,ix); yy=ye[ix]
            c=context(ds,yy,history(ds,enc),locked["policy"][ix],v[ix],yy*0,160,16384)
            pr=c["c"]["u"][:,:-2]
            ind=torch.arange(pr.shape[1],device=yy.device)>=pr.shape[1]//2
            blind=((pr-ind.double()).square()*c["c"]["iw"]).sum(1)
            torch.testing.assert_close(blind,locked["blind"][ix],rtol=0,atol=2e-8)
            result["blind"].append(blind)
            for k,key in ((2,"read"),(3,"policy"),(4,"brier"),(5,"energy")):
                anchor=evaluate(k,c,states[k],0.)
                torch.testing.assert_close(anchor,locked[key][ix],rtol=2e-7,atol=2e-7)
                result[key].append(evaluate(k,c,states[k],gates[k]))
                result["raw_"+key].append(evaluate(k,c,states[k],1.))
        store_np(HERE/f"{SEED}-{sp}_PRIVATE.npz",dict(A=ar,**{k:torch.cat(v) for k,v in result.items()}))
        say("scored_split",cohort=sp)
    assert sha(out)==digest and sha(path)==json.loads((HERE/"parent_hashes.json").read_bytes())[str(SEED)]
    rec=dict(seed=SEED,gates=gates,oof=stats,seconds=time.monotonic()-start,peak_mib=torch.cuda.max_memory_allocated()/2**20,
             parent_sha256=sha(path),residual_sha256=digest,rows=n,patients=len(person.unique()))
    (HERE/f"{SEED}-done.json").write_text(json.dumps(rec,indent=2))
    say("completed",**rec)
if __name__=="__main__":train()
