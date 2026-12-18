"""Fold-local learning. A row maps to one score at each of four quota levels.
All feature extraction is pre-report. Only the inner OOF rows carry realized gains.
"""
from extra import *
from train import X1,X2,channels
from selector import NAMES
from direction import _positive_median

def ranks(V,w):
    """Within-batch midrank, ties to 12 decimal places. Larger is better."""
    x=V.reshape(-1,len(w))
    q=(x*1e12).round()
    delta=q[:,:,None]-q[:,None,:]
    u=((delta>0).double()+.5*(delta==0).double())@w
    return u.reshape_as(V)

def extra_hist(a,ix,x):
    # All elapsed times in hours. No recorded intermediate report or outcome is accepted.
    events=td(a['ev'][ix])
    h,pt,ta=(td(a['q'][ix])*43200.).round().T/3600.
    def last(ch,fill):
        ok=events[:,:,0]==ch
        val=events[:,:,1]
        time=torch.where(ok,events[:,:,2]*72,-100.)
        tt,id=time.max(1)
        val=val.gather(1,id[:,None])[:,0]
        return torch.where(tt>=-72.1,val,fill),torch.where(tt>=-72.1,-tt,72.),ok.sum(1).double()
    glu,ag,n1=last(1,2.3);na,an,n3=last(3,136.);cl,ac,n4=last(4,102.);bc,ab,n5=last(5,17.)
    x.update(end=h,pt=pt,delay=ta-pt,lag=h-pt,ell=h-ta,ta=ta,glu=glu,bc=bc,
             gap=(na-cl-bc),age=torch.log1p(ab),available=(n5>0).double(),
             rare=(x['density']==1).double(),lnn=torch.log1p(x['density']),stale=pt+ab.clamp_max(12.),
             freshness=(pt+.5)/(h+.5),prop=(ta+.5)/(h+.5))
    # Conditional value of the intermediate draw in a simple OU bridge.
    for tau in [2.,6.,12.]:
        r1=-torch.expm1(-2*(pt+ab.clamp_max(12.)+.5)/tau)
        r2=torch.exp(-2*(h-pt)/tau)
        x['bridge'+str(int(tau))]=r2*r1.square()/((r1+.25)*(1-r2*(1-r1)+.25))
    return x

def block(j,k,a):
    name=f'i{j}_{k}' if j!=k else f'o{j}'
    t=read(src/(name+'_PRIVATE.pt')); check(j,k,t,a)
    u=read(private/(name+'.pt'))
    for col in ('tr','ix'):assert np.array_equal(t[col],u[col])
    tr=j!=k
    x={**t['x'],**u['extra']}
    if tr:
        x['delta']=t['blind']-t['read']
    else:
        assert {'A','delta'}.isdisjoint(x) and {'blind','read'}.isdisjoint(t)
    ix=t['ix']
    x=extra_hist(dict(ev=a['ev'],q=a['q']),ix,x)
    # Mean and dispersion of state-specific update scales and three-seed uncertainty.
    g=t['gs'];mm=[];frac=[];ss=[]
    for member in g:
        W=member['w'];m=member['m'];sd=member['t']
        mm.append((W*m).sum(1))
        frac.append((W*(1-(member['s']/sd).square())).sum(1))
        ss.append((W*sd).sum(1))
    x['disp']=torch.stack(mm).std(0)
    x['explain']=torch.stack(frac).mean(0)
    x['spread']=torch.stack(ss).mean(0)
    x['conf']=x['V']/(x['V']+x['dis']+1.e-12)
    x['wt']=td(a['w'][ix]);x['fold']=ints(a['fold'][ix])
    assert all(v.shape==(len(ix),) and v.is_cuda and v.isfinite().all() for v in x.values())
    return x

def combine(rows):
    return {k:torch.cat([r[k] for r in rows]) for k in rows[0]}
def subset(x,idx):
    return {k:v[idx] for k,v in x.items() if k not in ('A','delta')}
def ridge(x,y,w,z,pen):
    c=linefit(x,y,w,pen)
    return c[0]+z@c[1:]
def base(x,z):
    w=x['wt']/x['wt'].sum()
    d=x['delta']
    tau=_positive_median(x['ell'],w)
    v0=_positive_median(x['V'],w)
    m0=_positive_median(x['MI'],w)
    def enrich(u):
        z=dict(u)
        z['v']=torch.log1p(z['V']/v0)
        z['mi']=torch.log1p(z['MI'].clamp_min(0.)/m0)
        z['h']=1/(1+z['ell']/tau)
        z['vh']=z['v']*z['h']
        z['mtlog']=torch.log(z['mt'].clamp_min(1e-12))
        z['t']=torch.log1p(z['ell'])
        z['l']=torch.log1p(z['lag'])
        z['ageint']=torch.log1p(z['stale'])*z['h']
        return z
    x,z=enrich(x),enrich(z)
    def reg(keys,pen=2.,y=None):
        return ridge(vec(x,keys),d if y is None else y,w,vec(z,keys),pen)
    def norm(v):return v/v.abs().mean().clamp_min(1e-10)
    dyn=['h','t','l','pt','lnn','ageint','freshness','v','mi','vh']
    full=dyn+['mtlog','mt','conf','disp','explain','bridge6']
    history=['age','available','glu','gap','bc','rare','delay','risk','entropy','iqr']
    vd=['v','h','vh','mi','lnn']
    simple=reg(NAMES)
    direct=reg(full)
    discount=reg(vd)
    # Symmetric clipping tempers single extreme realized gains.
    cap=(w@d.abs())*2.5
    robust=reg(full,2.,d.clamp(-cap,cap))
    prior=z['V']+reg(X1,10.,d-x['V'])
    history_score=reg(full+history,3.)
    direction_score=direction.predict(x,d,w,z)
    def rank(v):return ranks(v,z['wt']/z['wt'].sum())
    out=dict(gp=z['mt'],time=-z['ell'],value=z['V'],mi=z['MI'],prior=prior,
             signed=simple,discount=discount,direction=direction_score,ratio=z['prop'],lag=-z['lag'],
             bridge=z['bridge6'],temporal=reg(dyn),context=history_score,regression=direct,robust=robust)
    S=torch.stack(list(out.values()))
    R=rank(S)
    out['consensus']=(R[0]+R[1]+R[5]+R[6])/4
    out['drop_gp']=(R[1]+R[2]+R[5]+R[6]+R[11])/5
    out['drop_explicit_time']=reg(['v','mi','lnn','conf','explain','entropy','iqr','risk','disp'])
    out['history_only']=reg(['age','available','glu','gap','bc','rare','delay','lnn','pt'])
    out['chronology']=(R[0]+R[1])/2
    out['gp_residual']=reg(['mt','mtlog','ell','lag','pt','lnn','iqr','MI','V','risk'])
    assert torch.isfinite(torch.stack(list(out.values()))).all()
    return out

# Candidates of the shared selector. Do not pick a method by its outer score.
POOL=['gp','time','value','mi','signed','discount','direction','ratio','bridge','temporal','context','regression','robust','gp_residual']
def stack_predictions(train,test):
    # OOF partitions are used inside the outer training cohort for meta-fitting.
    inner=[];stats=[]
    for k in range(4):
        fit=combine(train[:k]+train[k+1:])
        valid=train[k]
        preds=base(fit,subset(valid,slice(None)))
        w=valid['wt']/valid['wt'].sum()
        ranks_k=ranks(torch.stack([preds[p] for p in POOL]),w)
        d=valid['delta']
        b=td(H)/100
        act=torch.stack([frac(grouped(v,w[None]),b[:,None]) for v in ranks_k])
        assert torch.allclose(act@w,b.expand(len(POOL),-1))
        U=(act-b[:,None])@(w*d)
        inner.append(ranks_k)
        stats.append(U)
    trainall=combine(train)
    scores=base(trainall,test)
    wt=test['wt']/test['wt'].sum()
    R=ranks(torch.stack([scores[p] for p in POOL]),wt)
    w=trainall['wt']/trainall['wt'].sum()
    d=trainall['delta']
    TT=torch.cat(inner,1)
    # Budget-normalized gains with fold-average shrinkage and an LCB penalty.
    stats=torch.stack(stats)
    b=td(H)/100
    Z=stats/(b*(1-b)).sqrt()
    U=Z.mean(0)-.25*Z.std(0)
    value=.6*U+.4*U.mean(1,keepdim=True)
    prior=td([3,3,1,1,2,1,1,1,1,1,1,1,1,1])
    # Smooth exponential aggregation, regularized by the training gain scale.
    temp=(w@d.abs())*.18+1.e-9
    coef=torch.softmax((value/temp)+prior.log()[:,None],0)
    scores['adaptive']=coef.T@R
    scores['static_blend']=coef.mean(1)@R
    scores['uniform']=R.mean(0)
    # Ridge stacking with an intercept is a second estimator of expected gain.
    scores['stacked']=ridge(TT.T,d,w,R.T,2.)
    return scores,coef,stats

