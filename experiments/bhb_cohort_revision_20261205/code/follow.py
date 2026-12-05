"""Retain prior M1; directly condition the blood response and match half-budgets by time."""
from pathlib import Path
import json,sys,time,os,hashlib
import numpy as np
import torch
SRC=Path(__file__).resolve().parent;OLD=SRC.parent/"bhb_unified_heads_20261205";LAST=SRC.parent/"bhb_locked_reader_20261205"
sys.path[:0]=[str(OLD),str(LAST)]
from data import p,SEED,train_data,eval_data
from nets import PriorHead,Head
from unified_fit import take,prepare_b
from laws import cdf,td
from run import save,store_np
import residuals as prev
from chemistry import optimize,predict_panel
from stages import risk_x,risk,joint_axes
from stratified import choose_rule
os.umask(0o077)
def inputs(c,lag):
    x=c["x"];t=lag.clamp(0,2)
    return torch.stack((torch.ones_like(t),torch.exp(-3*t),t/(t+.25),2*x[:,2].sigmoid()-1,x[:,3],x[:,4]),1)
def cdf_response(c,x,t):
    # The first coordinate is a shared responsiveness change. The remaining
    # coordinates adjust response to standardized Na, Cl and bicarbonate innovations.
    h=(x@t).tanh();ratio=c["b"]/c["s"][:,:,None]
    v=ratio*(1+.5*h[:,:1,None])+.30*h[:,None,1:]
    sd=c["t"]/(1+v.square().sum(-1)).sqrt()
    m=c["m"]+(c["delta"]*v*sd[:,:,None]).sum(-1)
    return cdf((c["cw"],m,sd),c["yb"][:,:-2])
def fit(c,x,late,w,steps):
    w=w/w.sum()
    balanced=sum(.5*w*m/(w@m.double()).clamp_min(1e-9) for m in (late,~late))
    return optimize(x.new_zeros(x.shape[1],4),lambda t:balanced@prev.score(2,cdf_response(c,x,t),c)+.028*t.square().sum(),steps)
def rules(d,base,v):
    p_hi=1-d["u3"]
    return torch.stack((base*0,base,v,4*p_hi*(1-p_hi),-d["dt"],v*(.25+4*p_hi*(1-p_hi))),1)
def run():
    start=time.monotonic();probe="--probe" in sys.argv
    if probe:
        torch.manual_seed(17);x=torch.randn(16,6,device="cuda",dtype=torch.double)
        b=torch.randn(16,3,3,device="cuda",dtype=torch.double)*.25;s=x[:,:3]*0+1
        c=dict(x=x,cw=s/3,b=b,s=s,t=(s.square()+b.square().sum(-1)).sqrt(),m=x[:,:3],delta=b*.5,
               yb=x[:,:1].expand(-1,10),iw=x.new_ones(16,8))
        fit(c,x,x[:,0]>0,s[:,0],2);print("GPU response gradient passed");return
    load=lambda f:torch.load(f,weights_only=True,map_location="cuda")
    expected=json.loads((SRC/"hashes.json").read_bytes())[str(SEED)]
    for path,h in zip((OLD/f"{SEED}-frozen.pt",LAST/f"{SEED}-residual.pt"),expected):
        assert hashlib.sha256(path.read_bytes()).hexdigest()==h
    revfile=SRC/f"{SEED}-revision.pt";revsha=json.loads((SRC/f"{SEED}-done.json").read_bytes())["sha256"]
    assert hashlib.sha256(revfile.read_bytes()).hexdigest()==revsha
    ck=load(OLD/f"{SEED}-frozen.pt");rev=load(revfile);last=load(LAST/f"{SEED}-residual.pt")
    pp,a,b=train_data();hp=PriorHead().cuda().eval();hp.load_state_dict(ck["prior"]);enc=Head(3).cuda().eval()
    d=prepare_b(a,b,hp,0.);y=b["y"].double();w=b["weight"].double();fold=b["g"];late=(d["dt"]*43200).round()>10800
    h=y.new_empty(len(y),5)
    for f in range(10):
        te=fold==f;enc.load_state_dict(load(OLD/f"{SEED}-policybase-{f}_PRIVATE.pt"));h[te]=prev.history(take(d,te),enc)
    pck=load(p.HERE/f"{SEED}-freeze.pt");base=p.policy(pck["policy_reference"],w,pck["policy_reference"]).double()
    c=prev.prepare(d,y,h,80);x=inputs(c,d["dt"]);null=cdf_response(c,x,x.new_zeros(6,4))
    u=c["u"][:,:-2];gain=prev.score(2,u,c)-prev.score(2,null,c);vals=y.new_empty(len(y),4)
    for f in range(10):
        te=fold==f;tr=~te;v=take(c,te)
        assert set(b["person"][te].tolist()).isdisjoint(b["person"][tr].tolist())
        th=fit(take(c,tr),x[tr],late[tr],w[tr],48);alt=cdf_response(v,x[te],th)
        for j,frac in enumerate(prev.GRID):vals[te,j]=prev.score(2,null[te]+frac*(alt-null[te]),v)
    gate,stats=prev.guard(vals,2,b["person"],w,gain);th=fit(c,x,late,w,48)
    from unified_fit import value
    zeros=[y.new_zeros(len(y),k) for k in (12,10,18)]
    v=value(d,zeros,(),256,96)
    numpy=lambda a:a.detach().cpu().numpy()
    picks,details=choose_rule(*[numpy(t) for t in (rules(d,base,v),w,b["person"],late,gain)])
    cp=SRC/f"{SEED}-follow.pt";save(cp,dict(gate=gate,theta=th,rules=picks,parents=expected,revision=revsha))
    digest=hashlib.sha256(cp.read_bytes()).hexdigest()
    enc.load_state_dict(ck["heads"][3])
    for sp in ("dev","outer"):
        ae,be=eval_data(sp);d=prepare_b(ae,be,hp,0.)
        with np.load(OLD/"postfreeze_scores_PRIVATE.npz") as zz:y=td(zz[sp+"_B"])
        with np.load(OLD/f"{SEED}-{sp}-bridge_value_PRIVATE.npz") as zz:v=td(zz["policy"])
        with np.load(OLD/f"{SEED}-{sp}-bridge_PRIVATE.npz") as zz:base,rd,es=[td(zz[k]) for k in ("policy","read","energy")]
        chem=predict_panel(rev["panel"],be,be["q"][:,1].double());hx=prev.history(d,enc)
        c=prev.prepare(d,y,hx,160);x=inputs(c,d["dt"])
        u0=cdf_response(c,x,th*0);u1=cdf_response(c,x,th)
        torch.testing.assert_close(prev.score(2,u0,c),rd,atol=2e-7,rtol=0)
        read=prev.score(2,u0+gate*(u1-u0),c);late=(d["dt"]*43200).round()>10800
        rr=rules(d,base,v);pol=torch.where(late,rr[:,picks[1]],rr[:,picks[0]])
        bp=prev.conditional(c,last["states"][4],4)
        pr=risk(risk_x(d,chem,bp),bp,rev["theta"][4],rev["gates"][4])
        ax=[]
        for i in range(0,len(y),32):
            ix=slice(i,i+32);de=take(d,ix);ce=take(chem,ix);world=prev.worlds(de,y[ix],16384)
            torch.testing.assert_close(joint_axes(de,ce,world,0.)[:,-1],es[ix],atol=2e-7,rtol=0)
            ax.append(joint_axes(de,ce,world,rev["gates"][5]))
        axes=torch.cat(ax)
        store_np(SRC/f"{SEED}-{sp}-follow_PRIVATE.npz",dict(read=read,full_read=prev.score(2,u1,c),score=pol,late=late,
               brier=(pr-(y>=3).double()).square(),risk=pr,energy=axes[:,-1],axes=axes))
    assert digest==hashlib.sha256(cp.read_bytes()).hexdigest()
    (SRC/f"{SEED}-follow.json").write_text(json.dumps(dict(seed=SEED,gate=gate,training=stats,rule_ids=picks,rules=details,sha256=digest,seconds=time.monotonic()-start)))
if __name__=="__main__":run()
