def crossfit(p, groups):
    import sys
    import torch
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
    fold=groups[a["person"].long()]
    left=tuple(t.new_empty((len(w),8)) for t in raw)
    right=tuple(t.new_empty(t.shape) for t in raw)
    for f in range(10):
        fit=fold!=f;val=~fit
        assert set(a["person"][fit].tolist()).isdisjoint(a["person"][val].tolist())
        head=reader.gethead()
        chunks=[]
        for task,(d,ft,l,r) in sets.items():
            ix=groups[d["person"].long()]!=f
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

    return tuple(torch.cat((l*.5,r*.5),1) if i==0 else torch.cat((l,r),1) for i,(l,r) in enumerate(zip(left,right)))
