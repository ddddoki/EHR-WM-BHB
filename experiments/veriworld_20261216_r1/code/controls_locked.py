from replay import *
rs=(root/'bhb_locked_reader_20261205/residuals.py').read_text()
exec(rs[rs.index('def selection'):rs.index('def worlds')])
exec(rs[rs.index('def fit('):])
def uncertainty(laws,geoms):
    # In each component Z=offset+epsilon, log BHB=m+b*epsilon+s*noise.
    # The squared multiple correlation quantifies how much log-BHB variance a
    # linear use of the unobserved panel can explain, conditional on history.
    fractions=[]
    for g in geoms:
        w=g["w"];w=w/w.sum(1,keepdim=True)
        m=g["m"];offset=g["off"]-(w[:,:,None]*g["off"]).sum(1,keepdim=True)
        dm=m-(w*m).sum(1,keepdim=True)
        panel_cov=torch.eye(3,device=w.device,dtype=w.dtype)+(offset*w[:,:,None]).transpose(1,2)@offset
        cross=(w[:,:,None]*(g["b"]+dm[:,:,None]*offset)).sum(1)
        var=(w*(g["t"].square()+dm.square())).sum(1)
        frac=(cross*torch.linalg.solve(panel_cov,cross[:,:,None]).squeeze(-1)).sum(1)/var
        assert (frac>=-1e-9).all() and (frac<=1+1e-9).all()
        fractions.append(frac.clamp(0,1))
    fraction=torch.stack(fractions).mean(0)
    w,m,s=(torch.cat([law[i]/(len(laws)*law[0].sum(1,keepdim=True)) if i==0 else law[i] for law in laws],1) for i in range(3))
    var=(w*(s.square()+(m-(w*m).sum(1,keepdim=True)).square())).sum(1)
    mean=(w*(m+.5*s.square()).exp()).sum(1)
    scale=(var/2).sqrt()
    proxy=2*mean*(torch.special.ndtr(-scale*(1-fraction).sqrt())-torch.special.ndtr(-scale))
    result=torch.stack((proxy,fraction),1)
    assert result.isfinite().all() and (result>=0).all()
    return result


def train_ranks(ref,weights,x):
    weights=weights/weights.sum()
    delta=x[:,None]-ref[None]
    return (weights[None,:,None]*((delta>0).double()+.5*(delta==0))).sum(1)



tr,dev,outer=[dict(np.load(sp+'_align_PRIVATE.npz')) for sp in ('train','dev','outer')]
ds=[tr,dev,outer]
w=td(tr['w'])
def rank(ref,a):
    return train_ranks(td(ref)[:,None],w,td(a)[:,None])[:,0]
def pred_fit(inputs,gain,gate=True):
    fold=td(tr['fold']);pid=td(tr['pid'])
    def train(ix):
        x,b=inputs[0]
        return fit(3,dict(px=x[ix],base=b[ix],gain=gain[ix]),w[ix],32)
    x,b=inputs[0]
    pred=x.new_empty(len(w),4)
    for f in range(10):
        ix=fold==f
        theta=train(~ix)
        for j,a in enumerate(GRID):pred[ix,j]=b[ix]+a*(selection(b[ix],x[ix],theta)-b[ix])
    a=guard(pred,3,pid,w,gain)[0] if gate else 1.
    theta=train(slice(None))
    assert theta.isfinite().all()
    return [(b+a*(selection(b,x,theta)-b)).cpu().numpy() for x,b in inputs[1:]],a
def build(m):
    law=[gpu_it for gpu_it in m['alaw']]
    return [k[m['idx']] for k in law]
def main():
    refs=np.load('reference_PRIVATE.npz')
    evals=[load(sp)[0] for sp in ['dev','outer']]
    ms=[torch.load(f'{s}-train_PRIVATE.pt',weights_only=True,map_location='cuda') for s in protocol['seeds']]
    model=[ms]+evals
    feat=[]
    for group,d in zip(model,ds):
        ix=d.get('ix',np.arange(147))
        feat.append(uncertainty([[k[ix] for k in build(m)] for m in group],[take(m['geom'],ix) for m in group]))
    ck=np.load('frozenref_PRIVATE.npz')
    for d,x in zip(ds[1:],feat[1:]):
        r=train_ranks(td(ck['x']),td(ck['w']),x)
        alpha=float(ck['alpha'])
        d['evidence']=(alpha*r[:,0]+(1-alpha)*r[:,1]).cpu().numpy()
    err=np.max(abs(refs['evidence']-outer['evidence']))
    info('evidence_reproduction',max_error=float(err))
    assert err<1e-8
    for field in ['MTGP','OracleImitator','EIG-Cost','EDDI']:outer[field]=refs[field]
    for name,cols in [('timing',['ta','ell']),('history_time',['ta','ell','density','med','iqr','u'])]:
        inp=[(torch.stack([2*rank(tr[k],d[k])-1 for k in cols],1),td(np.full(len(d['w']),.5))) for d in ds]
        pred,a=pred_fit(inp,td(tr['blind']-tr['read']),False)
        for d,y in zip(ds[1:],pred):d[name]=y
    info('controls_fitted')
    allpred=[]
    for i,m in enumerate(ms):
        inp=[]
        for d in ds:
            b=td(d['base'+str(i)])
            hx=td(d['hx'+str(i)])
            inp.append((torch.cat((hx[:,1:],2*b[:,None]-1),1),b))
        law=tidy(m['alaw'])
        old,read=scores(law,[geometry(m,slice(None))],m['panel'],m['y'],80)
        pred,a=pred_fit(inp,old-read)
        allpred.append(pred)
        info('refit_no_V',member=i,gate=a)
    for j,d in enumerate(ds[1:]):
        d['noV']=np.mean([v[j] for v in allpred],0)
        d['short_interval']=-d['ell']
        np.savez_compressed(('dev','outer')[j]+'_locked_PRIVATE.npz',**d)
    info('controls_done')
main()
