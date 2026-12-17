"""Frozen-reader V vs MI and pre-disclosure combinations. All raw inputs stay private."""
import os,time,json,csv,sys
import numpy as np,torch
from pathlib import Path
from collections import defaultdict
os.umask(0o077)
R=Path('../veriworld_20261216_r1')
C=Path('../veriworld_wm_20261217_v1')
T=Path('../veriworld_20261216_r2')
P=Path('../veriworld_p0_20261217_v1')
budgets=[10,25,50,75]
def td(x):return torch.as_tensor(x,dtype=torch.float64,device='cuda')
def ints(x):return torch.as_tensor(x,dtype=torch.long,device='cuda')
def grouped(x,w):
    """For descending score, return strictly-higher and tied mass at each window."""
    if x.ndim==1:
        g=torch.unique(-x,sorted=True,return_inverse=True)[1].expand_as(w)
    else:
        # Midrank arithmetic with fractional masses can make exact ties differ by roundoff.
        q=(x*1e12).round().to(torch.long)
        vals,order=torch.sort(q,dim=1,descending=True,stable=True)
        start=torch.ones_like(order)
        start[:,1:]=(vals[:,1:]!=vals[:,:-1]).long()
        g=torch.empty_like(order).scatter_(1,order,start.cumsum(1)-1)
    mass=torch.zeros_like(w).scatter_add_(1,g,w)
    return (mass.cumsum(1)-mass).gather(1,g),mass.gather(1,g)
def mid(z):return 1-z[0]-.5*z[1]
def frac(z,b):return ((b-z[0])/z[1].clamp_min(1.e-20)).clamp(0,1)
def rankmix(a,b,t):return t*a+(1-t)*b
def readset(name):
    if name in ('BHB','BHB_compact','BHB_QMC','BHB_lowMC','TRAIN'):
        tr=name=='TRAIN'
        z=dict(np.load(R/('train_align_PRIVATE.npz' if tr else 'outer_locked_PRIVATE.npz')))
        if tr:z['MI']=np.load('oof_MI_PRIVATE.npy')
        if name=='BHB_compact':
            a=np.load(C/'input_PRIVATE.npz')
            q=np.load(C/'VW_-1_PRIVATE.npz')
            assert np.array_equal(q['ix'],np.arange(47))
            assert np.allclose(z['w'],a['w'][:47]/30) and np.allclose(z['times'],a['q'][:47])
            p=a['pid'][:47]
            assert np.array_equal(p[:,None]==p[None,:],z['pid'][:,None]==z['pid'][None,:])
            z.update(dict(q))
        if name=='BHB_QMC': z['V']=z['V1024']
        if name=='BHB_lowMC': z['MI']=z['MI512']
        w=z['w'];pid=z['pid'].astype(int)
        y=z['blind']-z['read']
    else:
        flags,k=name.split('_');k=int(k)
        z=np.load((P if flags=='release' else T)/f'{k}_replay_PRIVATE.npz')
        y=z['delta'];pid=np.arange(len(y));w=np.ones_like(y,dtype=float)/len(y)
        assert np.allclose(y,z['hidden']-z['read'])
    n=len(set(pid))
    assert np.allclose(np.bincount(pid,weights=w),1/n) and np.all(w>0)
    assert all(np.isfinite(x).all() and x.shape==w.shape for x in [z['V'],z['MI'],y])
    return td(z['V']),td(z['MI']),td(y),td(w),ints(pid),n
def fit():
    v,m,d,w,p,n=readset('TRAIN')
    a=mid(grouped(v,w[None]))[0];b=mid(grouped(m,w[None]))[0]
    # Two nonnegative slopes, weighted least squares on OOF percentile ranks.
    # Fixed ridge penalty 0.01 for unstandardized ranks; compare both axes and origin.
    x=torch.stack((a-.5,b-.5),1); y=d-w@d
    H=x.T@(w[:,None]*x)+.01*torch.eye(2,device='cuda',dtype=w.dtype)
    r=x.T@(w*y)
    candidates=[torch.zeros_like(r),*(torch.diag((r/H.diag()).clamp_min(0)).unbind(0))]
    u=torch.linalg.solve(H,r)
    if (u>=0).all():candidates.append(u)
    beta=min(candidates,key=lambda z:float(z@H@z-2*z@r))
    t=float(beta[0]/beta.sum()) if beta.sum()>0 else .5
    # Separate policy fit: maximize mean over four train-only budgets, ties toward equal ranks.
    grid={}
    for j in range(11):
        g=grouped(rankmix(a,b,j/10)[None],w[None])
        grid[j]=np.mean([float((w*(frac(g,h/100)[0]-h/100))@d) for h in budgets])
    pick=max(grid,key=lambda j:(round(grid[j],12),-abs(5-j),j))
    result=dict(training_patients=n,training_windows=len(w),ridge_V_fraction=t,grid_V_fraction=pick/10,
                ridge_coefficients=beta.tolist(),training_objective={str(k/10):float(q) for k,q in grid.items()})
    Path('fit.json').write_text(json.dumps(result,indent=2)+'\n')
    print('Frozen training weights',t,pick/10,flush=True)
    return result
def make(v,m,w,fit):
    zv,zm=grouped(v,w),grouped(m,w)
    a=mid(zv);b=mid(zm)
    yield 'V',zv
    yield 'MI',zm
    yield 'rank50',grouped(rankmix(a,b,.5),w)
    yield 'rank75',grouped(rankmix(a,b,.75),w)
    yield 'rank25',grouped(rankmix(a,b,.25),w)
    yield 'geometric',grouped(torch.sqrt((a*b).clamp_min(0)),w)
    yield 'minrank',grouped(torch.minimum(a,b),w)
    yield 'maxrank',grouped(torch.maximum(a,b),w)
    yield 'Vtilt',grouped(v[None]*torch.exp(b-.5),w)
    if fit:
        for label,rate in [('ridge','ridge_V_fraction'),('grid','grid_V_fraction')]:
            t=fit[rate]
            yield label,zv if t==1 else zm if t==0 else grouped(rankmix(a,b,t),w)
def weights(name,w,p,n,B):
    torch.manual_seed(20261216)
    rng=np.random.default_rng(20261217+int(name.split('_')[1])) if name.startswith('release_') else None
    for start in range(0,B+1,256):
        k=min(256,B+1-start)
        if rng is None:
            samp=torch.randint(n,(k,n),device='cuda')
            mult=torch.zeros((k,n),dtype=w.dtype,device='cuda').scatter_add_(1,samp,torch.ones_like(samp,dtype=w.dtype))
        else:mult=td(rng.multinomial(n,np.full(n,1/n),size=k))
        if start==0:mult[0]=1
        yield mult[:,p]*w
def gains(v,m,d,W,fit):
    ret={};Valloc={};Vrank=None
    err=td(0.)
    for label,z in make(v,m,W,fit):
        rank=mid(z)
        # Integral of the gain over all budgets from 0 to 1, including fractional ties.
        ret[label,'auc']=((rank-.5)*W)@d
        if label=='V':Vrank=rank-.5
        norm=lambda x:(W*x.square()).sum(1).clamp_min(1.e-20).sqrt()
        ret[label,'rho']=(W*Vrank*(rank-.5)).sum(1)/(norm(Vrank)*norm(rank-.5))
        for h in budgets:
            b=h/100;a=frac(z,b)
            if label=='V':Valloc[h]=a
            ret[label,h]=(W*(a-b))@d
            ret[label,'turn'+str(h)]=.5*(W*(Valloc[h]-a).abs()).sum(1)
            err=torch.maximum(err,((W*a).sum(1)-b).abs().max())
    assert err.item()<1.e-9,err
    return ret
def check():
    # Artificial unequal weights and tied scores, with a zero-weight row on resampling.
    ww=td([[.1,.3,.4,.2],[0,.5,.25,.25]])
    vv=td([2,2,1,0]);mm=td([1,3,0,4]);dd=td([-1,1,0,3])
    z=grouped(vv,ww)
    assert torch.allclose(frac(z,.25)[0],td([.625,.625,0,0]))
    assert torch.allclose(frac(z,.5)[0],td([1,1,.25,0]))
    out=gains(vv,mm,dd,ww,None)
    assert abs(float(out['V',50][0])+.2)<1e-10
    assert torch.isfinite(torch.stack(list(out.values()))).all()
    print('CUDA tie and mass tests passed',flush=True)
def interval(x):
    assert np.isfinite(x).all()
    return [x[0],*np.quantile(x[1:],[.025,.975])]
def evaluate(name,fit,B):
    start=time.monotonic()
    v,m,d,w,p,n=readset(name)
    runfit=fit if name in ('BHB','BHB_lowMC','BHB_QMC') else None
    out=defaultdict(list)
    for W in weights(name,w,p,n,B):
        r=gains(v,m,d,W,runfit)
        for k,u in r.items():out[k].append(u)
    a={k:torch.cat(x).cpu().numpy() for k,x in out.items()}
    labels=[k for (k,h) in a if h=='auc']
    if name=='BHB':
        assert abs(a['V',50][0]-.088914672435)<1e-9 and abs(a['MI',50][0]-.08006636156)<1e-9
        if B==4000:
            assert np.allclose(interval(a['V',50])[1:],[.03423962688,.14909545034],atol=1e-8)
        ww=w[None]*(p[None]!=torch.arange(n,device='cuda')[:,None])*n/(n-1)
        lo={k:v.cpu().numpy() for k,v in gains(v,m,d,ww,runfit).items()}
    for k in labels:
        for h in budgets+['auc']:
            x=a[k,h]
            pair=x-a['V',h];pmi=x-a['MI',h]
            turn=a[k,'turn'+str(h)][0] if h!='auc' else ''
            rows.append([name,n,len(w),k,h,*interval(x),*interval(pair),*interval(pmi),turn,a[k,'rho'][0]])
            if name=='BHB':
                q=lo[k,h]-lo['V',h]
                jack.append([name,k,h,n,q.min(),q.max(),int((q>1e-10).sum()),int((q< -1e-10).sum()),int((abs(q)<=1e-10).sum())])
    print(name,n,'G50', {k:round(a[k,50][0],6) for k in labels},'sec',round(time.monotonic()-start,2),flush=True)
def save(fn,head,rows):
    with open(fn+'.csv','w',newline='') as f:
        out=csv.writer(f,lineterminator='\n');out.writerow(head.split());out.writerows(rows)
if __name__=='__main__':
    rows=[];jack=[]
    mode=sys.argv[1]
    check()
    if mode=='fit':
        fit();sys.exit(0)
    settings={'bhb':['BHB','BHB_compact','BHB_QMC','BHB_lowMC'],
              'markers':['marker_'+str(k) for k in (7,8,9,4,27,28,29,24)],
              'release':['release_7','release_8']}
    config=json.loads(Path('fit.json').read_text()) if mode=='bhb' else None
    for s in settings[mode]:evaluate(s,config,4000)
    save(mode,'setting patients windows rule budget gain lower upper vs_V V_low V_high vs_MI MI_low MI_high swap_mass_vs_V rank_corr_V',rows)
    if jack: save('leave_one_out','setting rule budget n min_vs_V max_vs_V positive negative tied',jack)
    print('OK',mode,len(rows),'peak MiB',round(torch.cuda.max_memory_allocated()/2**20,1),flush=True)
