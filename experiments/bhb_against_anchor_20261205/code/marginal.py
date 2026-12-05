"""Patient-fold forecasts of the two archived A readout families."""
import sys
import torch


def gated(left,right,alpha):
    w,m,s=left;v,n,t=right
    return (torch.cat((alpha[:,None]*w/w.sum(1,keepdim=True),(1-alpha[:,None])*v/v.sum(1,keepdim=True)),1),
            torch.cat((m,n),1),torch.cat((s,t),1))


def set_archived_weights(law,alpha):
    # Archived M1 concatenates 8 calibrated history components then 4 raw-D4 calibrated components.
    assert law[0].shape[1]==12
    left=tuple(t[:,:8] for t in law);right=tuple(t[:,8:] for t in law)
    return gated(left,right,alpha)


def fit(p):
    sys.path.insert(0,str(p.ROOT/"bhb_sparse_readout_20261204"))
    import fit_readout as reader
    from modules import SparseCalibration
    meta=p.bundle(p.LONG/"folds_PRIVATE.npz");sets={}
    for task in "AB":
        d=p.base.arr("train-"+task)
        forecasts=p.bundle(p.ARCH/f"{p.seed}-{task}-oof_PRIVATE.npz")
        law=lambda a:tuple(forecasts[a+"_"+k].double() for k in "wms")
        features=reader.gethead().features(d["x"],d["group"],d["q"],task=="B")
        sets[task]=(d,features,law("blind"),law("read"))
    all_a=sets["A"][0];mask=meta["A_mask"].bool()
    a=p.base.take(all_a,mask);raw=p.at(sets["A"][2],mask)
    hist=p.history(a);ctx=p.context(a);w=meta["A_weights"].double();y=a["y"].double()
    fold=a["fold"]
    left=tuple(t.new_empty((len(w),8)) for t in raw)
    right=tuple(t.new_empty(t.shape) for t in raw)
    for f in range(3):
        fit=fold!=f;val=~fit
        assert set(a["person"][fit].tolist()).isdisjoint(a["person"][val].tolist())
        head=reader.gethead()
        chunks=[]
        for task,(d,ft,l,r) in sets.items():
            ix=d["fold"]!=f
            assert set(d["person"][ix].tolist()).isdisjoint(a["person"][val].tolist())
            chunks.append((task,p.at(ft,ix),p.at(l,ix),p.at(r,ix),d["y"][ix].double(),d["w"][ix].double()))
        opt=torch.optim.LBFGS(head.parameters(),max_iter=2 if p.smoke else 45,line_search_fn="strong_wolfe")
        def loss_head():
            opt.zero_grad()
            loss=0.
            for task,ft,l,r,yy,ww in chunks:
                corr=head.correction(ft,l)
                v=reader.score(head.apply_dist(l,corr),yy)
                if task=="B":v=(v+reader.score(head.apply_dist(r,corr),yy))/2
                loss=loss+.5*(ww@(v+.025*corr.shift.square()))/ww.sum()
            loss=loss+.025*head.history_coef[1:].square().sum()+.02*head.history_gate[1:].square().sum()+.025*head.low_gate[1:].square().sum()+.015*head.extra_scale[1].square()
            loss.backward()
            return loss
        opt.step(loss_head)
        with torch.no_grad():
            corr=head.correction(p.at(sets["A"][1],mask),raw)
            fixed=head.apply_dist(raw,corr)
        h=SparseCalibration().cuda()
        opt=torch.optim.LBFGS(h.parameters(),max_iter=2 if p.smoke else 65,line_search_fn="strong_wolfe")
        def loss_sparse():
            opt.zero_grad()
            loss=w[fit]@p.crps(h(p.at(fixed,fit),hist[fit]),y[fit])/(3.104*w[fit].sum())+.06*h.theta.square().sum()
            loss.backward()
            return loss
        opt.step(loss_sparse)
        r=p.MarginalCalibration().cuda()
        p.optimize(r,w[fit],lambda i:p.crps(r(p.at(raw,fit),ctx[fit]),y[fit])/3.104,160)
        with torch.no_grad():
            for dest,t in zip(left,h(p.at(fixed,val),hist[val])):dest[val]=t
            for dest,t in zip(right,r(p.at(raw,val),ctx[val])):dest[val]=t
    alpha=w.new_full((len(w),),.5)
    c0=p.crps(right,y)/3.104;c1=p.crps(left,y)/3.104
    half=p.crps(gated(left,right,alpha),y)/3.104
    curv=(2*(c0+c1)-4*half).clamp_min(0)
    sparse=hist[:,1]
    X=torch.stack((1-sparse,sparse),1)
    G=X.T@((w*curv)[:,None]*X)+.003*w.new_tensor([[2.,-1.],[-1.,2.]])
    v=X.T@(w*(c1-c0-curv))-.003
    cand=[torch.linalg.solve(G,-.5*v)]
    for j in (0,1):
        for edge in (0.,1.):
            u=w.new_zeros(2);u[j]=edge;k=1-j
            u[k]=(-.5*v[k]-G[k,j]*edge)/G[k,k]
            cand.append(u)
    grid=torch.stack(cand).clamp(0,1)
    knots=grid[((grid*(grid@G)).sum(1)+grid@v).argmin()]
    knots=.5*(knots+.5)
    return knots,dict(training_views=len(w),training_people=len(a["person"].unique()),left_richer_sparse=knots.tolist(),
                      oof_anchor_half=float(w@half*3.104),oof_reweighted=float(w@p.crps(gated(left,right,X@knots),y)))
