"""Patient-cross-fitted physiology-informed residuals. Open evaluation labels after freeze."""
from pathlib import Path
import os,sys,json,time,hashlib
import torch
import numpy as np
HOME_DIR=Path(__file__).resolve().parent; OLD=HOME_DIR.parent/"bhb_unified_heads_20261205"
LOCK=HOME_DIR.parent/"bhb_locked_reader_20261205"
sys.path[:0]=[str(OLD),str(LOCK)]
from data import train_data,eval_data,p,SEED,say
from nets import PriorHead,Head
from unified_fit import take,prepare_b,value
from run import store_np,save
from laws import prior_u,td
import residuals as last
from chemistry import train_panel,predict_panel,prior_features,prior_law,crps,fit_prior
from stages import read_design,report,joint_axes,worlds,policy_x,policy_model,risk_x,fit_risk,risk
os.umask(0o077)
F=last.GRID
def read(path):return torch.load(path,map_location="cuda",weights_only=True)
def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def scatter(parts,groups):
    first=parts[0]
    if isinstance(first,dict):return {k:scatter([v[k] for v in parts],groups) for k in first}
    if isinstance(first,tuple):return tuple(scatter([v[j] for v in parts],groups) for j in range(len(first)))
    a=first.new_empty((len(groups),*first.shape[1:]))
    for i,part in enumerate(parts):a[groups==i]=part
    return a
def evalvalue(d):
    y=d["dt"]; return value(d,[y.new_zeros(len(y),dim) for dim in (12,10,18)],(),256,96)
def prior_b(d,law):
    d=dict(d,law=law)
    d["u3"]=prior_u(law,d["kn"],torch.full_like(d["u3"][:,None],np.log(3.)))[:,0]
    return d
def choose(z,k,ds,gain):
    return last.guard(z,k,ds["person"],ds["weight"].double(),gain)
def main():
    start=time.monotonic();probe="--probe" in sys.argv;steps=3 if probe else 55
    checks=json.loads((HOME_DIR/"hashes.json").read_bytes())[str(SEED)]
    ckpath=OLD/f"{SEED}-frozen.pt";prevpath=LOCK/f"{SEED}-residual.pt"
    assert [digest(i) for i in (ckpath,prevpath)]==checks
    ck=read(ckpath);prev=read(prevpath)
    pp,a,b=train_data();hp=PriorHead().cuda().eval();hp.load_state_dict(ck["prior"])
    enc=Head(3).cuda().eval().requires_grad_(False)
    d0=prepare_b(a,b,hp,0.);fy=a["y"].double();y=b["y"].double();ww=b["weight"].double()
    ids=a["g"];fold=b["g"]
    baseck=read(p.HERE/f"{SEED}-freeze.pt")
    base=p.policy(baseck["policy_reference"],ww,baseck["policy_reference"]).double()
    ac=[];bc=[];hx=[];sync=[]
    for f in range(10):
        mpp=pp["g"]!=f
        assert set(pp["person"][mpp].tolist()).isdisjoint(a["person"][ids==f].tolist())
        st=train_panel(pp,mpp);sync.append(st[-1]); at=ids==f;bt=fold==f
        ac.append(predict_panel(st,{"x":a["x"][at],"draw":a["draw"][at],"q":a["q"][at]},a["q"][at,0].double()))
        bc.append(predict_panel(st,{"x":b["x"][bt],"draw":b["draw"][bt],"q":b["q"][bt]},b["q"][bt,1].double()))
        enc.load_state_dict(read(OLD/f"{SEED}-policybase-{f}_PRIVATE.pt"))
        hx.append(last.history(take(d0,bt),enc))
    ca=scatter(ac,ids);cb=scatter(bc,fold);hx=scatter(hx,fold)
    xa=prior_features(a,ca);apred=fy.new_empty(len(fy),4);priorfits=[]
    say("chemistry_ready",sync_rows=sync,elapsed=time.monotonic()-start)
    for f in range(10):
        te=ids==f;tr=~te
        th=fit_prior(take(a["law"],tr),xa[tr],fy[tr],a["weight"][tr],steps)
        priorfits.append(th)
        for j,frac in enumerate(F):apred[te,j]=crps(prior_law(take(a["law"],te),xa[te],th,frac),fy[te],90)
    gates={};audit={};theta={}
    gates[1],audit[1]=choose(apred,1,a,fy)
    theta[1]=fit_prior(a["law"],xa,fy,a["weight"],steps)
    crosslaw=scatter([prior_law(take(a["law"],ids==f),xa[ids==f],t,gates[1]) for f,t in enumerate(priorfits)],ids)
    d=prior_b(d0,take(crosslaw,b["aidx"]));dg=read_design(d,cb,y,80)
    blind,rd0,_=report(d,cb,dg,0.);gain=blind-rd0
    va=evalvalue(d);x3=policy_x(d,cb,base,va)
    # Refit the preceding risk coefficients strictly outside each held patient.
    # Deploy the verified old coefficients on the new threshold coordinates.
    oldc=last.prepare(d0,y,hx,80);newc=last.prepare(d,y,hx,80)
    oldp=y.new_empty(len(y))
    for f in range(10):
        te=fold==f;tr=~te
        st=last.fit(4,{"c":take(oldc,tr),"px":x3[tr]},ww[tr],32)
        oldp[te]=last.conditional(take(newc,te),st,4)
    x4=risk_x(d,cb,oldp);event=(y>=3).double()
    power={k:y.new_empty(len(y),4) for k in (2,3,4,5)}
    wr=worlds(d,y,4096 if not probe else 512)
    for j,frac in enumerate(F):
        power[2][:,j]=report(d,cb,dg,frac)[1]
        power[5][:,j]=joint_axes(d,cb,wr,frac)[:,-1]
    for f in range(10):
        tr=fold!=f;te=~tr
        pt=policy_model(x3[tr],base[tr],gain[tr],ww[tr],steps)
        rt=fit_risk(x4[tr],oldp[tr],event[tr],ww[tr],steps)
        for j,frac in enumerate(F):
            power[3][te,j]=base[te]+frac*.5*(x3[te]@pt).tanh()
            power[4][te,j]=(risk(x4[te],oldp[te],rt,frac)-event[te]).square()
    for k,z in power.items():gates[k],audit[k]=choose(z,k,b,gain)
    theta[3]=policy_model(x3,base,gain,ww,steps);theta[4]=fit_risk(x4,oldp,event,ww,steps)
    allst=train_panel(pp,torch.ones_like(pp["g"],dtype=torch.bool))
    assert all(torch.isfinite(v).all() for v in (*theta.values(),*power.values()))
    if probe:
        # Gradient checks also covered all ridge/learned heads. Transports are invertible.
        from chemistry import transport,transform
        m,L,T=transport(d,cb,.5);o=d["panel"][:,None];center=d["g"]["center"]
        torch.testing.assert_close(transform(transform(o,center,m,L,T,False),center,m,L,T,True),o)
        say("gpu_gradient_probe_passed",seconds=time.monotonic()-start);return
    cp=HOME_DIR/f"{SEED}-revision.pt";save(cp,dict(gates=gates,theta=theta,panel=allst,parents=checks))
    checksum=digest(cp);say("frozen",gates=gates,sha256=checksum)
    enc.load_state_dict(ck["heads"][3])
    for sp in ("dev","outer"):
        a,b=eval_data(sp)
        with np.load(OLD/"postfreeze_scores_PRIVATE.npz") as z:ya,ye=[td(z[sp+"_"+s]) for s in "AB"]
        ca=predict_panel(allst,a,a["q"][:,0].double());cb=predict_panel(allst,b,b["q"][:,1].double())
        alaw=prior_law(a["law"],prior_features(a,ca),theta[1],gates[1])
        ar=crps(alaw,ya,180)
        raw_a=crps(prior_law(a["law"],prior_features(a,ca),theta[1],1.),ya,180)
        d0=prepare_b(a,b,hp,0.);d=prior_b(d0,take(alaw,b["aidx"]))
        with np.load(OLD/f"{SEED}-{sp}-bridge_PRIVATE.npz") as z:base=td(z["policy"]);arch=td(z["energy"])
        probs=[];rd=[];sc=[];enes=[];baselines=[];axes=[];oldaxes=[];bridge_risk=[]
        for i in range(0,len(ye),32):
            ix=slice(i,i+32);de=take(d,ix);ch=take(cb,ix);yy=ye[ix]
            g=read_design(de,ch,yy,160)
            bl,ref,p0=report(de,ch,g,0.);rr=report(de,ch,g,gates[2])[1]
            v=evalvalue(de);pol=base[ix]+.5*gates[3]*(policy_x(de,ch,base[ix],v)@theta[3]).tanh()
            fr=last.history(de,enc);pr=last.conditional(last.prepare(de,yy,fr,160),prev["states"][4],4)
            pr=risk(risk_x(de,ch,pr),pr,theta[4],gates[4])
            world=worlds(de,yy,16384);ax=joint_axes(de,ch,world,gates[5]);baseax=joint_axes(de,ch,world,0.)
            was=take(d0,ix);oldax=joint_axes(was,ch,worlds(was,yy,16384),0.)
            torch.testing.assert_close(oldax[:,-1],arch[ix],atol=2e-7,rtol=0)
            probs.append(pr);rd.append(rr);sc.append(pol);enes.append(ax[:,-1]);axes.append(ax);oldaxes.append(oldax)
            baselines.append(torch.stack((bl,ref,p0,baseax[:,-1]),1));bridge_risk.append(p0)
        z=torch.cat(baselines);pr=torch.cat(probs)
        event=(ye>=3).double()
        store_np(HOME_DIR/f"{SEED}-{sp}_PRIVATE.npz",dict(A=ar,raw_A=raw_a,blind=z[:,0],default_read=z[:,1],default_brier=(z[:,2]-event).square(),
              default_energy=z[:,3],read=torch.cat(rd),policy=torch.cat(sc),brier=(pr-event).square(),risk=pr,
              energy=torch.cat(enes),axes=torch.cat(axes),old_axes=torch.cat(oldaxes)))
    assert digest(cp)==checksum
    record=dict(seed=SEED,gates=gates,oof=audit,seconds=time.monotonic()-start,sync_windows=allst[-1],pretraining_patients=int(pp["person"].unique().numel()),parents=checks,sha256=checksum)
    (HOME_DIR/f"{SEED}-done.json").write_text(json.dumps(record))
    say("complete",seconds=record["seconds"])
if __name__=="__main__":main()
