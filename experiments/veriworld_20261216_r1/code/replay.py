from frozen import *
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
def revision(law,gs,r,n,k,seed,doMI):
    u,w=gauss(n); ww=w/(1-u).square()
    p=cdf(law,torch.logit(u).expand(len(r),-1)).clamp(1e-14,1-1e-14)
    bounds=[invcdf(marginal(g),p) for g in gs]
    def dist(panel):
        post,_=conditional(gs,panel,bounds)
        return (post-p[:,None]).square()@ww
    d=dist(r[:,None])[:,0]
    s=uniform(k,5,seed);vs=[];ii=[]
    for g in gs:
        panel,ly=draw_panel(g,s)
        vs.append(dist(panel).mean(1))
        if doMI:ii.append(mi(gs,panel,cdf(marginal(g),ly)))
    v=torch.stack(vs).mean(0)
    return d,v,torch.stack(ii).mean(0) if doMI else torch.zeros_like(v)
def scores(law,gs,r,y,n):
    x,w=qgrid(y,n);p=cdf(law,x.log()).clamp(1e-14,1-1e-14)
    b=[invcdf(marginal(g),p) for g in gs]
    q=conditional(gs,r[:,None],b)[0][:,0]; z=(x>=y[:,None]).double()
    return ((p-z).square()*w).sum(1),((q-z).square()*w).sum(1)
@torch.no_grad()
def run(sp):
    members,laws,geoms=load(sp)
    info('loaded',split=sp)
    n=len(laws[0])
    if sp=='dev': mask=np.load(root/'bhb_sparse_routing5_20261204/inner_validation-B-meta_PRIVATE.npz')['natural'].astype(bool)
    else: mask=np.ones(n,dtype=bool)
    rows=np.flatnonzero(mask); assert len(rows)==dict(dev=38,outer=47)[sp]
    ref=np.load(F/f'{sp}-fixed_PRIVATE.npz')
    out=[]
    for a in range(0,len(rows),6):
        ix=torch.as_tensor(rows[a:a+6],device='cuda')
        law=take(laws,ix);gs=[take(g,ix) for g in geoms]
        r=members[0]['panel'][ix]
        d,v,ig=revision(law,gs,r,96,512,5839,True)
        d2,v2,_=revision(law,gs,r,192,512,5839,False)
        rep=[revision(law,gs,r,96,1024,seed,True) for seed in (2909,3923,5101,6173)]
        ens=torch.stack([x[1] for x in rep]); igs=torch.stack([x[2] for x in rep])
        q=invcdf(law,td([.25,.75]).expand(len(ix),-1)).exp()
        ent=torch.stack([-(g['w']*g['w'].clamp_min(1e-60).log()).sum(1) for g in gs]).mean(0)
        row=dict(V=v,D=d,MI=igs.mean(0),MI512=ig,V1024=ens.mean(0),V192=v2,D192=d2,iqr=q[:,1]-q[:,0],entropy=ent)
        assert all(z.isfinite().all() for z in row.values())
        out.append(row)
        info('progress',split=sp,processed=min(a+6,len(rows)),total=len(rows),peak=int(torch.cuda.max_memory_allocated()/1048576))
    data={k:torch.cat([z[k] for z in out]).cpu().numpy() for k in out[0]}
    # Verify scoring consistency after all value/MI predictions are fixed.
    ix=torch.as_tensor(rows,device='cuda')
    y=td(np.load(U/'postfreeze_scores_PRIVATE.npz')[sp+'_B'][rows])
    r=members[0]['panel'][ix]
    h,g=scores(take(laws,ix),[take(t,ix) for t in geoms],r,y,160)
    for key,z in [('blind',h),('read',g)]:
        np.testing.assert_allclose(z.cpu().numpy(),ref[key][rows],atol=1e-7,rtol=1e-7,verbose=False)
        data[key]=z.cpu().numpy()
    data.update(policy=ref['policy'][rows],times=members[0]['q'][ix].cpu().numpy(),ix=rows)
    np.savez_compressed(f'{sp}_PRIVATE.npz',**data)
    info('verified',split=sp,windows=len(rows),max_quad_V=float(np.max(np.abs(data['V']-data['V192']))),max_quad_D=float(np.max(np.abs(data['D']-data['D192']))))
if __name__=='__main__':
    torch.manual_seed(20261216)
    info('started',device=torch.cuda.get_device_name(),pid=os.getpid())
    for sp in ('outer','dev'):run(sp)
    info('finished')
