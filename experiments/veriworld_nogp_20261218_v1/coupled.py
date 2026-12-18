"""Second exploration. Couple the displacement and signed calibration to the
effective support of positive OOF gains. Keep magnitudes in CRPS units.
"""
import torch
import gates as G
from gates import BASE,SIM,B,scaled,project
KINDS=['full','no_sim','direct','no_mag','no_direction','stage1','raw']
VARIANTS=['support','learned','stabilized','root']
CONTROLS=['no_sim','direct','no_mag','no_direction','stage1','fixed','mean','opt_fixed']
# Positive support is estimated on OOF training rows, never on the evaluation fold.
def gate(w,d):
    b=d.new_tensor(B)
    p=d.clamp_min(0)
    concentration=(w@p).square()/(w@p.square()).clamp_min(1e-12)
    switch=.25+.5*concentration
    return 4*b*(1-b)*(switch[:,None]-b)

def fit(x,z,w,mode):
    def features(a):return torch.stack([a[k] for k in BASE+SIM],1)
    f,h=scaled(w,features(x),features(z))
    d=x['delta'];A=x['A'];V=x['V']
    y=torch.stack([d,d.abs()],1)
    q=project(f,h,w,A+V,(A-V)[None,:,None]).squeeze(2).clamp(-.8,.8)
    M=z['V'][None]*(1+q)/(1-q)
    v=z['V'][None].expand_as(M)
    old=project(f,h,w,A,(y-A[:,None])[None])
    if mode=='stabilized':
        # Soft floor on the ratio denominators. Preserve the same zero-residual null.
        c=(w@A)[:,None]
        adj=project(f,h,w,A[None]+c,(y-A[:,None])[None])
        scale=lambda a:a+c
    elif mode=='root':
        # Use the norm, not squared norm, for the signed residual's scale.
        # This is a link function, not a claim E[sqrt(A)] = sqrt(E[A]).
        adj=project(f,h,w,A.sqrt(),(y-A[:,None])[None])
        scale=lambda a:a.sqrt()
    else:
        adj=old
        scale=lambda a:a
    def pred(a):
        out=a[:,:,None]+scale(a)[:,:,None]*adj
        return out[:,:,0],out[:,:,1]
    m,t=pred(M)
    out={'full':(m,t),'no_mag':pred(v),'no_direction':(M,t)}
    u=(z['sup']+z['sdown'])[None].expand_as(M)
    out['stage1']=(M,u);out['raw']=(v,u)
    direct=project(f,h,w,torch.ones_like(d),y[None])
    out['direct']=(direct[:,:,0],direct[:,:,1])
    # Simulation/real-displacement terms absent from both design and fit.
    out['no_sim']=G.fit({k:x[k] for k in BASE+['delta']},{k:z[k] for k in BASE},w,'no_sim')
    return torch.stack([torch.stack((a,torch.maximum(a.abs(),b)),0) for a,b in (out[k] for k in KINDS)],0)

def tune(x,mode,grid):
    # Leave each patient out inside a single excluded reader block.
    # Compare tilt preferences across the same four patient blocks.
    util=[]
    for g in x['group'].unique():
        a={k:v[x['group']==g] for k,v in x.items()}
        w=a['wt']/a['wt'].sum()
        W=w[None]*(a['patient'][None]!=a['patient'][:,None]).double()
        W=W/W.sum(1,keepdim=True)
        z={k:a[k] for k in BASE+SIM+['sup','sdown']}
        m,t=fit(a,z,W,mode).diagonal(dim1=-2,dim2=-1).unbind(1)
        score=m[:,None]+grid[None,:,None]*t[:,None]
        score=(score*1e12).round()
        high=(score[:,:,None,:]>score[:,:,:,None]).double()@w
        same=(score[:,:,None,:]==score[:,:,:,None]).double()@w
        b=w.new_tensor(B)[None,:,None,None]
        action=((b-high[:,None])/same[:,None]).clamp(0,1)
        assert (action@w-b.squeeze(-1)).abs().max()<1e-8
        util.append((action-b)@(w*a['delta']))
    U=torch.stack(util,0)
    fixed=grid[U.mean((0,2)).argmax(-1)]
    # Center utilities within each block, allowing for different difficulty.
    R=U-U.mean(-1,keepdim=True)
    scale=R.std(0).square().mean(-1,keepdim=True).sqrt()/len(U)**.5
    return fixed,R.mean(0)/scale.clamp_min(.005)

def repeat(score):
    return score.mean(0,keepdim=True).expand(4,-1)

@torch.no_grad()
def predict(x,z):
    assert not set('A delta patient subfold group ell end lag y panel mt mtf'.split()).intersection(z)
    w=x['wt'][None]/x['wt'].sum()
    b=w.new_tensor(B)
    grid=torch.linspace(-.5,.5,11,dtype=w.dtype,device=w.device)
    eta=gate(w,x['delta'])
    out={};slope={}
    for mode in ('support','stabilized','root'):
        fixed,gain=tune(x,mode,grid)
        m,t=fit(x,z,w,mode).squeeze(2).unbind(1)
        for model in (['support','learned'] if mode=='support' else [mode]):
            # Same prior/scale for all arms, independently tuned on training data.
            if model=='learned':
                logit=gain-.5*((grid-eta[:,:,None])/.25).square()
                shift=torch.softmax(logit,-1)@grid
            else:shift=eta.expand(len(m),-1)
            val=m[:,None]+shift[:,:,None]*t[:,None]
            slope[model]=shift[0].tolist()
            for k,p in zip(KINDS,val):out[model+('' if k=='full' else '_'+k)]=p
            out[model+'_fixed']=repeat(val[0])
            out[model+'_mean']=repeat(m[0:1])
            out[model+'_opt_fixed']=repeat((m[0]+fixed[0]*t[0])[None])
            out[model+'_neither']=repeat(val[1])
            out[model+'_linear']=m[0]+(.5-b[:,None])*t[0]
            if model=='learned':
                # Hold the learned full-model gate fixed across ablations too.
                for idx,k in enumerate(KINDS[1:],1):
                    out['learned_shared_'+k]=m[idx]+shift[0,:,None]*t[idx]
            if mode=='support':
                assert (m.abs()<=t+1e-12).all()
    return out,slope
