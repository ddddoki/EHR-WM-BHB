"""Exploratory sensitivity to search complexity and smooth-gate optimizer."""
from gatefit import *
from mechanism_replay import evaluate
def sensitivity(F,D,W,R):
    K=F.shape[1]
    if K==4:
        C=td([[i,j,k,20-i-j-k] for i in range(21) for j in range(21-i)
              for k in range(21-i-j)])/20
    else:
        h=td(np.arange(41))/40
        C=torch.stack([1-h,h],1)
    # Compare an equally weighted model and the individual experts only.
    simple=((C==1).any(1)|(C==1/K).all(1))
    assert simple.sum()==K+1
    utility=td(np.zeros((len(W),4,len(C))))
    for step,(X,d,w) in enumerate(zip(F,D,W)):
        Z=C@X
        A=grouped(Z,w.expand_as(Z))
        for i,b in enumerate(B0):
            utility[step,i]=(frac(A,b)-b)@(w*d)
    scale=(R@(W*D.abs()).sum(1)).clamp_min(1.e-10)
    scores=(utility*R[:,None,None]).sum(0)/4/scale-5.e-13*(C-1/K).square().sum(1)
    plain=C[torch.where(simple,scores.sum(0),-torch.inf).argmax()]
    fix=C[scores.sum(0).argmax()]
    # Exact DP on the grid. Squared distance divided by two gives (alpha1-alpha2)^2 for two branches.
    cost=.005*torch.cdist(C,C).square()
    cost.diagonal().zero_()
    dp=scores[0];rev=[]
    for i,db in enumerate(np.diff(B0)):
        top,ix=(dp[:,None]-cost/db).max(0)
        rev.append(ix);dp=top+scores[i+1]
    assert dp.max()>=scores.sum(0).max()-1e-10
    path=[dp.argmax()]
    for ix in rev[::-1]: path.insert(0,ix[path[0]])
    knots=C[torch.stack(path)]
    b=td(B0);z=td(budgets)/100
    i=torch.searchsorted(b,z).clamp(1,3)
    t=((z-b[i-1])/(b[i]-b[i-1]))[:,None]
    return dict(simple_fixed=constants(plain),dp_fixed=constants(fix),
                dp=(1-t)*knots[i-1]+t*knots[i])
def lock_sensitivity(a):
    m=json.loads(Path('mechanism.json').read_bytes())
    for j,z in enumerate(m['folds']):
        q,*_=get(j,a)
        F,L,D,W,R=inner_set(j,a,q)
        for family,feat in [('four',F),('two',L)]:
            mix=z[family]['mixtures']
            additions=sensitivity(feat,D,W,R)
            z[family]={'mixtures':{**{k:v for k,v in mix.items() if k in ('joint','paper','best_fixed')},
                                    **{k:v.tolist() for k,v in additions.items()}}}
    out=Path('extra_locks.json')
    out.write_text(json.dumps(m,indent=1,allow_nan=False))
    log('extra sealed',sha=digest(out))
    return m
if __name__=='__main__':
    a=init()
    m=lock_sensitivity(a)
    sets=[evaluate(j,a,m) for j in range(5)]
    out=[]
    def agg(key):return sum(n/132*data[key][0][:,:,0] for n,data in sets)
    for key in sets[0][1]:
        mode,family,name=key
        if name=='direct_V':continue
        y=agg(key)
        fixed=agg((mode,family,'dp_fixed'))
        simple=agg((mode,family,'simple_fixed'))
        adaptive=agg((mode,family,'joint' if family=='four' else 'paper'))
        for label,k in [('main',idx),('all',list(range(14)))]+[(str(h),[i]) for i,h in enumerate(budgets)]:
            out.append([*key,label,*[c for z in (y,y-fixed,y-simple,y-adaptive) for c in ci(z[:,k].mean(1))]])
    csvfile('sensitivity','mode family policy budget gain low high vs_dp_fixed fix_low fix_high vs_simple simple_low simple_high vs_adaptive adaptive_low adaptive_high',out)
    log('sensitivity verified',count=len(out))
