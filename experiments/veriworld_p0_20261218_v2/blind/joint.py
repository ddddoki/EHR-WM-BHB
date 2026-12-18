"""Three re-trained joint laws. Apply the original quantile bridge, quadrature and QMC settings.
No historical calibration weights are reused. Pool the native BHB marginals across seeds.
"""
from nested import *
from functools import lru_cache
def td(x):return torch.as_tensor(x,device="cuda",dtype=torch.float64)
def cdf(law,x):
    w,m,s=law
    return (w[:,None]*torch.special.ndtr((x[:,:,None]-m[:,None])/s[:,None])).sum(-1)

def pdf(law,x):
    w,m,s=law
    return (w[:,None]*torch.exp(-.5*((x[:,:,None]-m[:,None])/s[:,None]).square())/(math.sqrt(2*math.pi)*s[:,None])).sum(-1)

def invcdf(law,u):
    w,m,s=law
    l=(m-12*s).min(1).values[:,None].expand_as(u);h=(m+12*s).max(1).values[:,None].expand_as(u)
    for _ in range(41):
        mid=(l+h)*.5;right=cdf(law,mid)<u
        l=torch.where(right,mid,l);h=torch.where(right,h,mid)
    return (h+l)*.5


def get_geom(j):
    w,x,L,m,b,s=j; center=(w[:,:,None]*x).sum(1)
    off=torch.linalg.solve_triangular(L,(x-center[:,None]).transpose(1,2),upper=False).transpose(1,2)
    _,sv,vt=torch.linalg.svd(torch.cat((off,b),1),full_matrices=False)
    imax=vt.abs().argmax(-1,keepdim=True);vt=vt*vt.gather(-1,imax).sign()
    off=off@vt.transpose(1,2);br=b@vt.transpose(1,2)
    live=sv[:,-1]>1e-7*sv[:,0].clamp_min(1)
    t=(s.square()+br.square().sum(2)).sqrt()
    return dict(w=w,center=center,L=L,V=vt,off=off,b=br,m=m,s=s,t=t,live=live)

def coordinates(g,r):
    z=torch.linalg.solve_triangular(g["L"],(r-g["center"][:,None]).transpose(1,2),upper=False).transpose(1,2)
    return z@g["V"].transpose(1,2)

def physical(g,z):return (z@g["V"])@g["L"].transpose(1,2)+g["center"][:,None]


@lru_cache(maxsize=12)
def gauss(n):
    x,w=np.polynomial.legendre.leggauss(n)
    return td((x+1)/2),td(w/2)

def qgrid(y,n):
    u,w=gauss(n);y=y[:,None]
    return torch.cat((y*u,y+u/(1-u)),1),torch.cat((y*w,(w/(1-u).square()).expand(len(y),-1)),1)

def tidy(law):
    w,m,s=law
    assert ((w>=0)&(s>0)).all()
    torch.testing.assert_close(w.sum(1),torch.ones_like(w[:,0]),atol=2e-6,rtol=0)
    return w/w.sum(1,keepdim=True),m,s

def pool(laws):
    return tuple(torch.cat([part[k]/len(laws) if k==0 else part[k] for part in laws],1) for k in range(3))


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

def mixlog(z,w,m,s):
    return (w.clamp_min(1e-300).log()-s.log()-.5*((z[:,:,None]-m)/s).square()).logsumexp(-1)
def mi(gs,r,rank):
    # On the marginal quantile scale the unconditional outcome density is one.
    ls=[];lp=[]
    for g in gs:
        w,m,s,ll,_=posterior(g,r)
        z=invcdf(marginal(g),rank.clamp(1e-13,1-1e-13))
        native=mixlog(z,g["w"][:,None],g["m"][:,None],g["t"][:,None])
        cond=mixlog(z,w,m,s[:,None])
        ls.append(ll+cond-native);lp.append(ll)
    return (torch.stack(ls).logsumexp(0)-torch.stack(lp).logsumexp(0)).mean(1)

def scores(law,gs,r,y,n):
    x,w=qgrid(y,n);p=cdf(law,x.log()).clamp(1e-14,1-1e-14)
    b=[invcdf(marginal(g),p) for g in gs]
    q=conditional(gs,r[:,None],b)[0][:,0]; z=(x>=y[:,None]).double()
    return ((p-z).square()*w).sum(1),((q-z).square()*w).sum(1)


def full_replay(t,a):
    # Resolve the recorded panel only during scoring. Never feed the held-out response into a rank.
    from large import _load,FULL
    tasks,order,_,_=_load(FULL)
    ix=t['ix']
    panel=(td(tasks['B']['panel'][order[ix]])-t['mu'])/t['sd']
    y=td(a['y'][ix])
    z=scores(t['law'],t['gs'],panel,y,160)
    assert all(v.isfinite().all() and v.min()>=0 for v in z)
    return z
def geometry_at(p,sel):
    wt,x,L,m,b,s=(t[sel].double() for t in p)
    g=get_geom((wt/wt.sum(1,keepdim=True),x,L,m,b[:,None,:].expand(-1,4,-1),s[:,None].expand(-1,4)))
    torch.testing.assert_close(physical(g,g['off']),x,atol=1e-8,rtol=1e-8)
    return g
def create(z,mask,idx,a):
    sel=torch.as_tensor(mask,device='cuda')
    gs=[geometry_at(t['p'],sel) for t in z]
    law=pool([tidy(marginal(g)) for g in gs])
    quant=invcdf(law,td([.25,.5,.75]).expand(len(idx),-1)).exp()
    u=cdf(law,torch.full((len(idx),1),math.log(3.),device='cuda',dtype=torch.double))[:,0]
    ent=torch.stack([-(g['w']*g['w'].clamp_min(1e-60).log()).sum(1) for g in gs]).mean(0)
    v=value(law,gs)
    vals=[]
    for seed in (2909,3923,5101,6173):
        unif=uniform(1024,5,seed)
        for g in gs:
            r,ly=draw_panel(g,unif)
            vals.append(mi(gs,r,cdf(marginal(g),ly)))
    release=td(a['q'][idx,2])*12.
    x=dict(V=v,MI=torch.stack(vals).mean(0),iqr=quant[:,2]-quant[:,0],med=quant[:,1],u=u,risk=1-u,
           entropy=ent,ell=torch.zeros_like(release),ta=release,density=td(a['density'][idx]))
    assert all(t.isfinite().all() and t.is_cuda for t in x.values()) and x['V'].min()>=0
    return dict(blind_target=True,x=x,gs=gs,law=law,mu=z[0]['mu'].double(),sd=z[0]['sd'].double(),ix=idx,tr=z[0]['tr'])
def probe(z):
    sel=slice(0,2)
    gs=[geometry_at(t['p'],sel) for t in z]
    law=pool([tidy(marginal(g)) for g in gs])
    r=gs[0]['center'][:,None,:].clone().requires_grad_()
    u,ww=gauss(96)
    p=cdf(law,torch.logit(u).expand(2,-1)).clamp(1e-14,1-1e-14)
    bounds=[invcdf(marginal(g),p) for g in gs]
    post,_=conditional(gs,r,bounds)
    obj=((post[:,0]-p).square()@(ww/(1-u).square())).sum()
    obj.backward()
    assert r.grad is not None and r.grad.is_cuda and r.grad.isfinite().all() and r.grad.abs().sum()>0
    w.log('quantile_gradient_pass')
def main():
    assert torch.cuda.device_count()==1
    torch.cuda.set_per_process_memory_fraction(.10)
    dest=root/'large_PRIVATE';dest.mkdir(exist_ok=True)
    from large import FULL, _load
    assert digest(FULL)=='ebae682279c85e18e2f9ec383b85472b8918c5ffef378e1abf4967b482bd1b93'
    a=cohort()
    inputs,order,people,folds=_load(FULL)
    assert all(not np.any(v["q"][:,0]) for v in inputs.values())
    assert np.array_equal(people,a['pid']) and np.array_equal(folds,a['fold'])
    assert np.allclose(inputs['B']['q'][order],a['q']) and not np.any(a['q'][:,0])
    tasks=list(itertools.combinations(range(5),2))+[(i,) for i in range(5)]
    for i,held in enumerate(tasks):
        files=[root/'fullfit_PRIVATE'/f's{i}_{s}.pt' for s in SEEDS]
        for k in range(120):
            if all(p.exists() for p in files):break
            time.sleep(5)
        z=[read(p) for p in files]
        ix=np.flatnonzero(np.isin(a['fold'],held))
        for seed,t in zip(SEEDS,z,strict=True):
            assert t.get('blind_target') is True and t['seed']==seed
            assert np.array_equal(t['tr'],np.flatnonzero(~np.isin(a['fold'],held)))
            assert np.array_equal(t['ix'],ix) and torch.equal(t['mu'],z[0]['mu']) and torch.equal(t['sd'],z[0]['sd'])
        if i==0:probe(z)
        with torch.no_grad():
            for j in held:
                mask=a['fold'][ix]==j
                pack=create(z,mask,ix[mask],a)
                if len(held)==2:
                    outer=next(k for k in held if k!=j)
                    pack['blind'],pack['read']=full_replay(pack,a)
                    save(dest/f'i{outer}_{j}_PRIVATE.pt',pack)
                else:save(dest/f'o{j}_PRIVATE.pt',pack)
            w.log('processed',task=i,held=held,peak_MB=torch.cuda.max_memory_allocated()//2**20)
if __name__=='__main__':main()
