"""Two-stage blind value models, paired ablations and predeclared gates."""
import torch
import conditional
B=(.10,.25,.50,.75)
BASE="pt delay age available lnn glu gap bc iqr med risk entropy disp explain spread".split()
SIM=['V','MI','conf']
N=128
def training_weights(x,j):
    # Balanced treatment of each patient, keeping all windows in the cluster.
    W=x["wt"]
    groups=[]
    gen=torch.Generator(device=W.device).manual_seed(19280+j)
    for t in x['group'].unique(sorted=True):
        p=x['patient'][x['group']==t]
        number=int(p.max())+1
        ii=torch.randint(number,(N,number),device=W.device,generator=gen)
        groups.append(torch.zeros_like(ii).scatter_add_(1,ii,torch.ones_like(ii))[:,p])
    weights=torch.cat(groups,1)*W[None]
    assert torch.allclose(weights.sum(1),W.sum().expand(N))
    return weights/weights.sum(1,keepdim=True)
def scaled(w,X,Y):
    m=w@X
    sd=((w@X.square()-m.square()).clamp_min(0.)).sqrt().clamp_min(1e-8)
    def trans(x):
        Z=((x[None]-m[:,None])/sd[:,None]).clamp(-3,3)
        return torch.cat([torch.ones_like(Z[:,:,:1]),Z],2)
    return trans(X),trans(Y)
def project(F,T,w,mass,y):
    # Solve a separate regularized moment equation for each clustered resample.
    penalty=torch.eye(F.size(2),dtype=F.dtype,device=F.device)*2.
    penalty[0,0]=.1
    M=mass[None] if mass.ndim==1 else mass
    W=w*M
    G=F.transpose(1,2)@(W[:,:,None]*F)
    G=G+W.sum(1)[:,None,None].clamp_min(1.e-12)*penalty
    rhs=F.transpose(1,2)@(w[:,:,None]*y)
    return T@torch.linalg.solve(G,rhs)
def fit(x,z,w,kind):
    keys=BASE if kind=='no_sim' else BASE+SIM
    def features(a):return torch.stack([a[k] for k in keys],1)
    f,t=scaled(w,features(x),features(z))
    d=x['delta']
    y=torch.stack([d,d.abs()],1)
    if kind in ('no_sim','direct'):
        pred=project(f,t,w,torch.ones_like(d),y[None])
    else:
        A=x['A']
        v=x['V'][None]
        q=project(f,t,w,A[None]+v,(A[None]-v)[:,:,None]).squeeze(2).clamp(-.8,.8)
        M=z['V'][None]*(1+q)/(1-q)
        if kind=='no_mag':M=z['V'][None].expand_as(M)
        if kind=='residual':
            # Additive residual correction in CRPS units with no ratio.
            pred=M[:,:,None]+project(f,t,w,torch.ones_like(A),(y-A[:,None])[None])
        else:
            adj=project(f,t,w,A,(y-A[:,None])[None])
            if kind=='no_direction':adj[:,:,0]=0
            pred=M[:,:,None]*(1+adj)
        if kind in ('raw','stage1'):
            center=z['V'][None].expand_as(M) if kind=='raw' else M
            pred=torch.stack((center,(z['sup']+z['sdown'])[None].expand_as(center)),2)
    m=pred[:,:,0]
    return m,torch.maximum(m.abs(),pred[:,:,1])

def membership(s,w,b):
    # s=[draw,policy,row], b=[1,policy,1]; the threshold is fit to training rows.
    n=w.shape[1]
    train=s[:,:,:n]
    mu=(w[:,None]*train).sum(2,keepdim=True)
    sd=(w[:,None]*(train-mu).square()).sum(2,keepdim=True).sqrt().clamp_min(1e-8)
    u=(train-mu)/sd
    v=(s[:,:,n:]-mu)/sd
    lo=u.amin(2,keepdim=True)-12.
    hi=u.amax(2,keepdim=True)+12.
    for _ in range(44):
        c=(lo+hi)*.5
        mass=(w[:,None]*torch.sigmoid(5*(u-c))).sum(2,keepdim=True)
        lo,hi=torch.where(mass>b,c,lo),torch.where(mass>b,hi,c)
    assert (mass-b).abs().max()<1e-8
    return torch.sigmoid(5*(v-c)).mean(0)

def inner_fixed(x):
    # Within each excluded reader block, refit on the other three subfolds only.
    # Choose ONE common tilt on inner held-out scores averaged across budgets.
    w=x['wt']
    tilts=w.new_tensor([0.,.10,.25,-.25,.40])
    merit=torch.zeros_like(tilts)
    for g in x['group'].unique():
        keep=x['group']==g
        a={k:v[keep] for k,v in x.items()}
        for i in range(4):
            h=a['subfold']==i
            q={k:v[~h] for k,v in a.items()}
            u=q['wt'][None]/q['wt'].sum()
            z={k:a[k][h] for k in BASE+SIM}
            m,t=fit(q,z,u,'full')
            s=m+tilts[:,None]*t
            p=a['wt'][h];p=p/p.sum()
            above=(s[:,None,:]>s[:,:,None]).double()@p
            same=(s[:,None,:]==s[:,:,None]).double()@p
            b=w.new_tensor(B)[:,None,None]
            take=((b-above)/same).clamp(0,1)
            merit+=((take-b)@(p*a['delta'][h])).mean(0)
    return tilts[merit.argmax()]

def frozen(v):
    return v.mean(0,keepdim=True).expand(4,-1)

PRIMARY='joint'
CONTROLS=['no_sim','fixed','mean','inner_fixed','direct','no_mag','no_direction','stage1']
FAMILIES={'joint':CONTROLS,'balance':CONTROLS,'boundary':CONTROLS,
          'conditional':['no_sim','fixed','stage1','raw']}
@torch.no_grad()
def predict(x,z,j):
    assert not set('A delta patient subfold group ell end lag y panel mt mtf'.split()).intersection(z)
    # Shared resamples for all competing estimators.
    w=training_weights(x,j)
    u=x['wt'][None]/x['wt'].sum()
    b=w.new_tensor(B)[None,:,None]
    batch={k:torch.cat([x[k],z[k]]) for k in z}
    n=w.shape[1]
    # Shrink inner frequency of beneficial updates halfway towards equipoise.
    # Captures variation in where the gate should switch from upside to risk.
    rho=.25+.5*(w@(x['delta']>0).double())[:,None,None]
    tilt=inner_fixed(x)
    out={}
    for kind in ['full','no_sim','no_mag','no_direction','stage1','raw','direct','residual']:
        if kind=='no_sim':
            # Enforce the exclusion structurally before the fit.
            a={k:x[k] for k in BASE+['delta']}
            h={k:batch[k] for k in BASE}
        else:
            a,h=x,batch
        m,t=fit(a,h,w,kind)
        m,t=m[:,None,:],t[:,None,:]
        name='' if kind=='full' else '_'+kind
        joint=m+(rho-b)*t
        out['joint'+name]=membership(joint,w,b)
        out['balance'+name]=joint[:,:,n:].mean(0)
        # Second gate uses sample-specific uncertainty without a prevalence prior.
        out['boundary'+name]=membership(m+(.5-b)*t,w,b)
        if kind in ('full','no_sim'):
            key='no_gp' if kind=='full' else 'neither'
            m0,t0=fit(a,h,u,kind)
            out['moments_'+key]=m0[:,n:]+(.5-b[0])*t0[:,n:]
            out['admission_'+key]=membership(m,w,b)
            out['ensemble_'+key]=torch.quantile(m[:,0,n:],1.-b.flatten(),dim=0)
            out['ensemble_tilt_'+key]=m[:,0,n:].mean(0)+(.5-b[0])*t[:,0,n:].mean(0)
            for family in ['joint','balance','boundary']:
                out[family+('_fixed' if kind=='full' else '_neither')]=frozen(out[family+name])
                if kind=='full':
                    out[family+'_mean']=m[:,0,n:].mean(0,keepdim=True).expand(4,-1)
                    out[family+'_inner_fixed']=(m[:,0,n:]+tilt*t[:,0,n:]).mean(0,keepdim=True).expand(4,-1)
    for k,v in conditional.predict(x,z).items():out['conditional'+('' if k=='full' else '_'+k)]=v
    out['V_only']=z['V'][None].expand(4,-1)
    out['MI_only']=z['MI'][None].expand(4,-1)
    assert all(t.dtype==torch.float64 and t.device==w.device and t.shape==(4,len(z['wt'])) and t.isfinite().all() for t in out.values())
    return out,float(tilt)
