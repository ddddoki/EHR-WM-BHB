"""Training-only policy definitions for the retrospective, blind BHB experiment."""
import torch,math
from pathlib import Path
import sys
import mechanistic
sys.path.insert(0,str(Path(__file__).resolve().parent.parent/'veriworld_p0_20261218_v2'/'ablate'))
from selector_ablation import grouped,frac,merge
B=(.1,.25,.5,.75)
hist='age available glu gap bc rare lnn'.split()
analytic='pt delay risk entropy med iqr disp explain spread'.split()
scen='sv MI conf ssd spos sasd srise sfall sright sleft sms smin shi slo sq50'.split()
def ridge(x,z,keys,w,y,pen):
    a,b=[torch.stack([batch[k] for k in keys],1) for batch in (x,z)]
    mu=w@a
    sd=(w@(a-mu).square()).sqrt().clamp_min(1.e-9)
    a=(a-mu)/sd
    b=(b-mu)/sd
    I=torch.eye(a.size(1),device=w.device,dtype=w.dtype)
    return w@y+b@torch.linalg.solve((a.T*w)@a+pen*I,(a.T*w)@y)
def experts(x,z,sim=True,gp=True,classic=False,raw_gp=False):
    """One score per patient-window per expert. No panel or target may enter z."""
    assert not set('A delta y panel blind read ell lag end prop bridge6'.split()).intersection(z)
    w=x['wt']/x['wt'].sum()
    d=x['delta']
    H=ridge(x,z,hist,w,d,2.)
    C=hist+analytic
    R=ridge(x,z,C,w,d,4.)
    out={'history':H,'reader':R}
    if sim:
        # Full signed mean equals the positive part less downside risk. A shared linear
        # residual fit keeps both in CRPS units. No simulated feature is in H, R or G.
        K=C+(['V','MI','conf'] if classic else scen)
        prior=lambda batch:batch['V'] if classic else batch['sup']-batch['sdown']
        out['simulation']=prior(z)+ridge(x,z,K,w,d-prior(x),4.)
    if gp:
        key='mt' if raw_gp else 'mtf'
        out['gp']=z[key]+ridge(x,z,C,w,d-x[key],4.)
    return out
def take(x,mask,train):
    return {k:v[mask] for k,v in x.items() if train or k not in ('delta','A')}
def inner_scores(train,classic=False,raw_gp=False):
    # Each inner pack's reader/GP excludes the entire pack. Fit the four
    # downstream regressions on three patient subsets *of that same pack*.
    # This prevents upstream reuse of a gate-validation patient's outcome.
    groups=[]
    for block in train:
        predictions={}
        for f in range(4):
            mask=block['subfold']==f
            a=take(block,~mask,True)
            b=take(block,mask,False)
            assert not torch.isin(a['patient'],b['patient']).any()
            val=experts(a,b,classic=classic,raw_gp=raw_gp)
            for k,v in val.items():
                if k not in predictions:predictions[k]=torch.zeros_like(block['wt'])
                predictions[k][mask]=v
        groups.append((predictions,block['wt'],block['delta']))
    return groups
def rank_scores(values,W):
    # [rows, scores, windows], with lots of ties in bootstrap samples.
    q=(values*1.e12).round()
    d=q[:,:,None]-q[:,None,:]
    pair=(d>0).double()+.5*(d==0).double()
    return (W@pair.flatten(0,1).T).view(len(W),*q.shape)
def fit_gate(groups,names,adaptive):
    """Fit a low-dimensional softmax gate to inner cross-fitted policy gains.
    The smooth threshold exactly satisfies the soft quota, with implicit derivative.
    Each fold remains a separate quota pool. A zero slope re-fits the fixed gate.
    """
    n=max(len(w) for _,w,_ in groups)
    pad=lambda x:torch.nn.functional.pad(x,(0,n-len(x)))
    wt=torch.stack([pad(w) for _,w,_ in groups])
    W=wt/wt.sum(1,keepdim=True)
    D=torch.stack([pad(d) for _,_,d in groups])
    V=[]
    for (r,w,_),weights in zip(groups,W):
        V.append(rank_scores(torch.stack([pad(r[k]) for k in names]),weights[None])[0])
    V=torch.stack(V)
    assert torch.isfinite(V).all()
    b=W.new_tensor(B)[None,:,None]
    u=(b.flatten()-.40)/.35
    wm=W[:,None]
    D=D/(wt*D.abs()).sum().clamp_min(1e-10)*wt.sum()
    targ=wt[:,None]*D[:,None]/(wt.sum()*len(B))
    def model(q):
        slope=q[1] if adaptive else q[1]*0
        return (q[0][None]+u[:,None]*slope[None]).softmax(1)
    # low dimension, fixed iteration count. Use closed-form gradient w.r.t.
    # intercept and slope, accounting for changes to the budget thresholds.
    q=W.new_zeros(2,len(names));ma=torch.zeros_like(q);va=torch.zeros_like(q)
    temp=.09
    for t in range(1,65):
        gate=model(q)
        S=gate@V
        lo,hi=torch.full_like(S[:,:,:1],-3.),torch.full_like(S[:,:,:1],4.)
        for _ in range(28):
            cut=(lo+hi)*.5
            inc=(wm*torch.sigmoid((S-cut)/temp)).sum(-1,keepdim=True)>b
            hi=torch.where(inc,hi,cut);lo=torch.where(inc,cut,lo)
        A=torch.sigmoid((S-(lo+hi)*.5)/temp)
        L=A*(1.-A)/temp
        threshold=(wm*L)/(wm*L).sum(-1,keepdim=True).clamp_min(1e-12)
        gradscore=targ*L-(targ*L).sum(-1,keepdim=True)*threshold
        gradmix=(gradscore@V.transpose(1,2)).sum(0)
        gradlogits=gate*(gradmix-(gate*gradmix).sum(1,keepdim=True))
        gradient=torch.stack([gradlogits.sum(0),(gradlogits*u[:,None]).sum(0)*int(adaptive)])
        gradient-=q*q.new_tensor([.012,.025])[:,None]
        ma=.9*ma+.1*gradient
        va=.999*va+.001*gradient.square()
        q=q+.05*(ma/(1-.9**t))/((va/(1-.999**t)).sqrt()+1e-8)
    assert ((wm*A).sum(-1,keepdim=True)-b).abs().max()<1.e-6
    result=model(q)
    assert torch.isfinite(result).all()
    return result
def calibrated(x,z,sim=True,gp=True,adaptive=True):
    """Alternative signed calibration. Regress both signs on identical bases."""
    w=x['wt']/x['wt'].sum()
    d=x['delta'];keys=hist+analytic
    if sim:keys+=scen
    def prior(t):
        zero=torch.zeros_like(t['wt'])
        # Upward and downward are expected positive/negative parts of realized gain.
        g=t['mtf'] if gp else zero
        s=t['sup'] if sim else zero
        h=t['sdown'] if sim else zero
        return torch.stack([.5*(g+s),.5*h],1)
    y=torch.stack([d.relu(),(-d).relu()],1)
    pred=prior(z)+ridge(x,z,keys,w,y-prior(x),4.)
    b=w.new_tensor(B)
    if not adaptive:b=b.mean().expand_as(b)
    up,down=pred.T
    return (up-down)[None]+(.5-b[:,None])*(up+down)[None]
def estimate(x,z,sim,gp,adapt):
    u=dict(x,mt=x['mtf']);v=dict(z,mt=z['mtf'])
    return mechanistic.score(u,v,sim,gp,adapt)
def predict(train,z):
    x=merge(train)
    methods={}; record={}
    configs={'full':(True,True,True),'no_sim':(False,True,True),'no_gp':(True,False,True),
             'neither':(False,False,True),'fixed':(True,True,False)}
    groups=inner_scores(train)
    for key,(s,g,a) in configs.items():
        out=experts(x,z,s,g)
        gate=fit_gate(groups,list(out),a)
        methods['utility_'+key]=(torch.stack(list(out.values())),gate)
        record[key]=dict(branches=list(out),weights=gate.tolist())
        methods['signed_'+key]=calibrated(x,z,s,g,a)
        methods['moments_'+key]=estimate(x,z,s,g,a)
    for key,cl,raw in [('classic_sim',True,False),('origin_gp',False,True)]:
        out=experts(x,z,classic=cl,raw_gp=raw)
        gate=fit_gate(inner_scores(train,cl,raw),list(out),True)
        methods['utility_'+key]=(torch.stack(list(out.values())),gate)
        record[key]=dict(branches=list(out),weights=gate.tolist())
    for key,v in experts(x,z).items(): methods['single_'+key]=v[None].expand(4,-1)
    methods['direct_forward_gp']=z['mtf'][None].expand(4,-1)
    methods['direct_sim']=z['V'][None].expand(4,-1)
    return methods,record

