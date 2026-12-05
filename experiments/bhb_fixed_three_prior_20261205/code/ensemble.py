"""Frozen probability ensemble for the A and natural report-window benchmarks."""
import json,math,sys,time,os
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
PARENT=HERE.parent/"bhb_unified_heads_20261205"
LOCK=HERE.parent/"bhb_locked_reader_20261205"
REV=HERE.parent/"bhb_cohort_revision_20261205"
sys.path[:0]=[str(PARENT),str(LOCK)]
from data import p
from laws import cdf,invcdf,td,qgrid,gauss,coordinates,physical
from unified_fit import take
import residuals
sys.path.insert(0,str(REV))
from chemistry import transport,transform
from stages import risk_x,risk
os.umask(0o077)
def tidy(law):
    w,m,s=law
    assert ((w>=0)&(s>0)).all()
    torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]),atol=2e-6,rtol=0)
    return w/w.sum(1,keepdim=True),m,s

def pool(laws):
    return tuple(torch.cat([part[k]/len(laws) if k==0 else part[k] for part in laws],1) for k in range(3))

def geometry(member,ix):
    g=take(member["geom"],ix)
    g["w"],g["m"],g["t"]=tidy((g["w"],g["m"],g["t"]))
    return g

def marginal(g):return g["w"],g["m"],g["t"]

def posterior(g,r):
    z=coordinates(g,r)
    delta=z[:,:,None]-g["off"][:,None]
    logw=g["w"].clamp_min(1e-300).log()[:,None]-.5*delta.square().sum(-1)
    normalizer=torch.logsumexp(logw,-1)
    weight=(logw-normalizer[:,:,None]).exp()
    mu=g["m"][:,None]+(delta*g["b"][:,None]).sum(-1)
    ll=normalizer-g["L"].diagonal(dim1=-1,dim2=-2).log().sum(-1)[:,None]-1.5*math.log(2*math.pi)
    return weight,mu,g["s"],ll,delta

def conditional(gs,r,thresholds):
    comp=[];evidence=[]
    for g,v in zip(gs,thresholds):
        w,m,s,l,_=posterior(g,r)
        field=torch.special.ndtr((v[:,None,:,None]-m[:,:,None])/s[:,None,None])
        comp.append((field*w[:,:,None]).sum(-1));evidence.append(l)
    log=torch.stack(evidence,-1)
    mass=(log-log.logsumexp(-1,keepdim=True)).exp()
    torch.testing.assert_close(mass.sum(-1),torch.ones_like(mass[:,:,0]),atol=1e-10,rtol=0)
    c=sum(v*mass[:,:,i,None] for i,v in enumerate(comp))
    return c,mass

def draw_panel(g,uniform):
    select=(uniform[None,:,0,None]>g["w"].cumsum(1)[:,None]).sum(2).clamp_max(g["w"].shape[1]-1)
    def pick(t):
        if t.ndim==2:return t.gather(1,select)
        return t.gather(1,select[:,:,None].expand(-1,-1,t.shape[2]))
    normals=torch.special.ndtri(uniform[:,1:5].clamp(1e-14,1-1e-14))
    z=pick(g["off"])+normals[None,:,:3]
    y=pick(g["m"])+(normals[None,:,:3]*pick(g["b"])).sum(-1)+normals[None,:,3]*pick(g["s"])
    return physical(g,z),y

def uniform(n,dim,seed):
    return torch.quasirandom.SobolEngine(dim,scramble=True,seed=seed).draw(n,dtype=torch.float64).cuda()

def value(law,gs):
    u,w=gauss(96);lnx=(u/(1-u)).log();ww=w/(1-u).square()
    prior=cdf(law,lnx.expand(len(law[0]),-1)).clamp(1e-14,1-1e-14)
    bounds=[invcdf(marginal(g),prior) for g in gs]
    s=uniform(512,5,5839);val=[]
    for g in gs:
        panels,_=draw_panel(g,s)
        post,_=conditional(gs,panels,bounds)
        val.append(((post-prior[:,None]).square()@ww).mean(1))
    return torch.stack(val).mean(0)

def lookup(law):
    w,m,s=law
    lo=(m-12*s).amin(1);hi=(m+12*s).amax(1)
    x=lo[:,None]+(hi-lo)[:,None]*torch.linspace(0,1,8193,device=w.device,dtype=w.dtype)
    return x,cdf(law,x).contiguous()

def quantile(table,u):
    x,v=table
    i=(torch.searchsorted(v,u.contiguous())-1).clamp(0,v.shape[1]-2)
    a=v.gather(1,i);b=v.gather(1,i+1);l=x.gather(1,i);r=x.gather(1,i+1)
    return l+(r-l)*((u-a)/(b-a).clamp_min(1e-20)).clamp(0,1)

def joint_scores(law,gs,chem,gates,obs,n,seed):
    tab=lookup(law);u=uniform(n,10,seed);pairs=[[],[]];raw=[[],[]]
    for i,g in enumerate(gs):
        center,L,T=transport({"g":g},chem[i],gates[i])
        for j in range(2):
            panel,logy=draw_panel(g,u[:,5*j:5*j+5])
            rank=cdf(marginal(g),logy).clamp(1e-14,1-1e-14)
            ly=quantile(tab,rank)
            torch.testing.assert_close(ly[:,:13],invcdf(law,rank[:,:13]),atol=2e-4,rtol=1e-5)
            changed=transform(panel,g["center"],center,L,T,False)
            raw[j].append(torch.cat((panel,(ly/p.sd[1])[:,:,None]),2))
            pairs[j].append(torch.cat((changed,(ly/p.sd[1])[:,:,None]),2))
    def proper(sides):
        a,b=sides
        first=sum((s-obs[:,None]).norm(dim=2).mean(1) for s in a+b)/(2*len(a))
        second=sum((x-y).norm(dim=2).mean(1) for x in a for y in b)/(2*len(a)**2)
        return first-second
    return proper(pairs),proper(raw)

def assess(members,alaw,sp,probe,protocol):
    idx=members[0]["idx"]
    for m in members[1:]:
        for k in ("idx","q","panel"):torch.testing.assert_close(m[k],members[0][k],atol=0,rtol=0)
    with np.load(PARENT/"postfreeze_scores_PRIVATE.npz") as z:ya,yy=[td(z[sp+"_"+k]) for k in "AB"]
    xa,wa=qgrid(ya,180);prior=cdf(alaw,xa.log());a_score=((prior-(xa>=ya[:,None]).double()).square()*wa).sum(1)
    direct=sum(cdf(tidy(m["alaw"]),xa.log()) for m in members)/3
    torch.testing.assert_close(prior,direct,atol=1e-12,rtol=0)
    out={k:[] for k in ("blind","read","base_brier","brier","risk","policy","original_selector","energy","base_energy","energy_replicates")}
    size=2 if probe else len(yy)
    for start in range(0,size,6):
        ix=slice(start,min(size,start+6));y=yy[ix];batch=len(y)
        law=take(alaw,idx[ix]);gs=[geometry(m,ix) for m in members];chem=[take(m["chem"],ix) for m in members]
        dt=members[0]["dt"][ix];r=members[0]["panel"][ix]
        x,w=qgrid(y,160);lnx=torch.cat((x.log(),torch.full_like(y[:,None],math.log(3))),1)
        prior=cdf(law,lnx).clamp(1e-14,1-1e-14)
        thresholds=[invcdf(marginal(g),prior) for g in gs];u3=prior[:,-1]
        post,mass=conditional(gs,r[:,None],thresholds);post=post[:,0];mass=mass[:,0]
        ind=(x>=y[:,None]).double()
        before=((prior[:,:-1]-ind).square()*w).sum(1);read=((post[:,:-1]-ind).square()*w).sum(1)
        v=value(law,gs);selectors=[];risks=[]
        for i,(g,m) in enumerate(zip(gs,members)):
            hx=m["hx"][ix].clone();hx[:,2]=2*u3-1;base=m["base"][ix].double()
            px=torch.cat((hx[:,1:],v.clamp(0,3).tanh()[:,None],(2*base-1)[:,None]),1)
            selectors.append(residuals.evaluate(3,dict(base=base,px=px),m["selector"],m["selector_gate"]))
            cw,_,_,_,delta=posterior(g,r[:,None])
            cc=dict(x=hx,delta=(delta[:,0]@g["V"]),cw=cw[:,0],b=g["b"]@g["V"],m=g["m"],s=g["s"],t=g["t"],yb=thresholds[i][:,-1:])
            risk0=residuals.conditional(cc,m["risk0"],4)
            risk_features=risk_x(dict(dt=dt,u3=u3,panel=r),chem[i],risk0)
            risks.append(risk(risk_features,risk0,m["risk"],m["risk_gate"]))
        pr=(torch.stack(risks,1)*mass).sum(1);ev=(y>=3).double()
        target=torch.cat((r,(y.log()/p.sd[1])[:,None]),1);ngrid=512 if probe else protocol["energy_points_per_scramble"]
        reps=[joint_scores(law,gs,chem,[m["joint_gate"] for m in members],target,ngrid,seed) for seed in protocol["energy_scrambles"]]
        es=torch.stack([q[0] for q in reps],1);base_es=torch.stack([q[1] for q in reps],1).mean(1)
        row=dict(blind=before,read=read,base_brier=(1-post[:,-1]-ev).square(),brier=(pr-ev).square(),risk=pr,
                 policy=torch.stack(selectors).mean(0),original_selector=torch.stack([m["base"][ix].double() for m in members]).mean(0),
                 energy=es.mean(1),base_energy=base_es,energy_replicates=es)
        assert all(torch.isfinite(a).all() for a in row.values())
        if probe:
            same,_=conditional([gs[0]]*3,r[:,None],[thresholds[0]]*3)
            one,_=conditional([gs[0]],r[:,None],[thresholds[0]])
            torch.testing.assert_close(same,one,atol=1e-10,rtol=0)
            assert (post[:,:-1].diff(1)>=-1e-10).all()
            with torch.enable_grad():
                t=td(.5).requires_grad_();loss=(((t*prior[:,:-1]+(1-t)*post[:,:-1])-ind).square()*w).sum()
                loss.backward();assert t.grad.isfinite()
        for k in out:out[k].append(row[k])
    return dict(A=a_score,**{k:torch.cat(v) for k,v in out.items()})

@torch.no_grad()
def main():
    protocol=json.loads((HERE/"protocol.json").read_bytes());sp=sys.argv[2];probe="--probe" in sys.argv
    start=time.monotonic()
    members=[torch.load(HERE/f"{s}-{sp}-member_PRIVATE.pt",map_location="cuda",weights_only=True) for s in protocol["seeds"]]
    for m,s in zip(members,protocol["seeds"]):assert m["proof"]==protocol["weights"][str(s)]
    pooled=pool([tidy(m["alaw"]) for m in members]);result=assess(members,pooled,sp,probe,protocol)
    if probe:print("GPU probe passed",flush=True);return
    path=HERE/f"{sp}-fixed_PRIVATE.npz"
    with path.with_suffix(".part").open("wb") as f:np.savez_compressed(f,**{k:v.cpu().numpy() for k,v in result.items()})
    path.with_suffix(".part").replace(path)
    print("complete",sp,"seconds",round(time.monotonic()-start,1),"rows",len(result["read"]),flush=True)
if __name__=="__main__":main()
