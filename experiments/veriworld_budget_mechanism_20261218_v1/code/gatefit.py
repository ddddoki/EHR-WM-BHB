"""Train-only four-expert and manuscript two-branch controls. No outcome replay here."""
from transfer import *
from train import linefit, X2
from policy import ranks
from torch.nn.functional import pad
B0=[.10,.25,.50,.75]
names=['small','broad','mtgp','calibrated']
def classic(x,z):
    wt=x['wt']/x['wt'].sum()
    v=[]
    for cols,lamb in ((X1,10.),(X2,2.)):
        c=linefit(vec(x,cols),x['delta']-x['V'],wt,lamb)
        v.append(z['V']+c[0]+vec(z,cols)@c[1:])
    return torch.stack(v)
def inner_set(j,a,q):
    blocks=[]
    for k in range(5):
        if j==k:continue
        record=read(src/f'i{j}_{k}_PRIVATE.pt')
        v=block(j,k,a)
        assert not set(a['pid'][record['ix']]).intersection(a['pid'][q['ix']])
        clean=dict(record['x'],wt=v['wt'],delta=v['delta'])
        blocks.append((v,clean,a['pid'][record['ix']]))
    W,D,F,L=[],[],[],[]
    for i,(valid,plain,ids) in enumerate(blocks):
        subs=blocks[:i]+blocks[i+1:]
        assert all(set(ids).isdisjoint(t[2]) for t in subs)
        w=valid['wt']/valid['wt'].sum()
        rawv=raw(combine([t[0] for t in subs]),subset(valid,slice(None)),td(B0))[0][0]
        f=comps(ranks(rawv,w)[None])[0]
        l=classic(combine([t[1] for t in subs]),subset(plain,slice(None)))
        W.append(valid['wt']);D.append(valid['delta']);F.append(f);L.append(l)
    tr=combine([t[0] for t in blocks])
    z=block(j,j,a)
    orig=raw(tr,z,td(budgets)/100)
    assert torch.equal(pair(orig[0][0],orig[0][0]),q['pair'])
    for s,u in zip(orig[1:],[q['m'],q['p']]):torch.testing.assert_close(s,u)
    plain=read(src/f'o{j}_PRIVATE.pt')['x']
    la=classic(combine([t[1] for t in blocks]),plain)
    torch.testing.assert_close(la,torch.stack([q['fixed'][k][0] for k in ('static_r','static_h')]),atol=1e-9,rtol=1e-9)
    length=max(map(len,W))
    def stack(arr):
        return torch.stack([pad(v,(0,length-v.shape[-1])) for v in arr])
    P=stack(W)
    R=P.sum(1);R=R/R.sum()
    return stack(F),stack(L),stack(D),P/P.sum(1,keepdim=True),R
def optimize_fixed(F,D,W,R):
    K=F.shape[1]
    if K==4:
        C=td([[i,j,k,20-i-j-k] for i in range(21) for j in range(21-i)
              for k in range(21-i-j)])/20
        assert len(C)==1771
    else:
        h=td(np.arange(101))/100
        C=torch.stack([1-h,h],1)
    U=td([0.]*len(C))
    for X,d,w,r in zip(F,D,W,R):
        Z=C@X
        A=grouped(Z,w.expand_as(Z))
        for b in B0: U+=r*((frac(A,b)-b)@(w*d))/4
    # Among exact ties choose the mixture closest to equal weights.
    ties=(U>=U.max()-1e-12)
    pos=torch.where(ties,C.square().sum(1),2.).argmin()
    return C[pos],U[pos],int(ties.sum())
def tune(F,D,W,R):
    # Fit a constant gate and a gate with linearly interpolated knots using the
    # same differentiable quota objective. Only the four training budgets enter.
    L,K,N=F.shape
    b=td(B0)
    scale=(R@(W*D.abs()).sum(1)).clamp_min(.01)
    temp=.07 if K==4 else .07*float((R@(F[:,0].square()*W).sum(1)).sqrt().clamp_min(.05))
    h=td(np.zeros((5,K))).requires_grad_(True)
    opt=torch.optim.Adam([h],lr=.065)
    for step in range(64):
        opt.zero_grad(set_to_none=True)
        coef=h.softmax(-1)
        C=torch.stack([coef[:1].expand(4,K),coef[1:]])
        S=torch.einsum('rbk,lkn->rlbn',C,F)
        with torch.no_grad():
            lo=S.amin(-1,True)-20*temp;hi=S.amax(-1,True)+20*temp
            for _ in range(23):
                t=(lo+hi)*.5
                pi=torch.sigmoid((S-t)/temp)
                above=(pi*W[None,:,None,:]).sum(-1,True)>b[None,None,:,None]
                lo=torch.where(above,t,lo);hi=torch.where(above,hi,t)
            slope=pi*(1-pi)*W[None,:,None,:]
            mult=slope/slope.sum(-1,True).clamp_min(1e-16)
        adj=t+((S-S.detach())*mult).sum(-1,True)
        prob=torch.sigmoid((S-adj)/temp)
        U=((prob-b[None,None,:,None])*(W*D)[None,:,None,:]).sum(-1)
        util=(U.mean(-1)@R)/scale
        penalty=.01*(C-1/K).square().sum(2).mean(1)
        smooth=.02*((C[:,1:]-C[:,:-1]).square().sum(2)/b.diff()).mean(1)
        loss=(-util+penalty+smooth).sum()
        loss.backward()
        if step==0:
            assert h.grad.is_cuda and torch.isfinite(h.grad).all() and h.grad.abs().sum()>0
            assert ((prob*W[None,:,None,:]).sum(-1)-b).abs().max()<1e-4
        opt.step()
    t=h.detach().softmax(1)
    assert t.isfinite().all()
    z=td(budgets)/100
    k=torch.searchsorted(b,z).clamp(1,3)
    eta=((z-b[k-1])/(b[k]-b[k-1]))[:,None]
    return t[0],t[k]*(1-eta)+t[k+1]*eta
def constants(v):
    return v[None].expand(len(budgets),-1)
def prepare(j,a):
    q,wt,p,n=get(j,a)
    F,L,D,W,R=inner_set(j,a,q)
    E,G,S=splits(q,wt[None])
    assert torch.allclose(S[0],q['fixed']['locked_joint'],atol=1e-10,rtol=0.)
    b=td(budgets)/100
    eye=torch.eye(4,device='cuda',dtype=b.dtype)
    M={nm:constants(eye[i]) for i,nm in enumerate(names)}
    v,u,k=optimize_fixed(F,D,W,R)
    f,g=tune(F,D,W,R)
    m=torch.exp(-.5*((b-.25)/.115).square())
    p=torch.sigmoid((b-.25)/.12)
    progress=(b[:,None]-.10)/.65
    M.update(joint=G,uniform=constants(eye.mean(0)),mean_gate=constants(G[idx].mean(0)),
             best_fixed=constants(v),linear=(1-progress)*G[0]+progress*G[-1],
             fixed_transition=gate(m,p),utility_fixed=constants(f),utility=g)
    cfg=json.loads((src/f'gate{j}/selector.json').read_bytes())
    alpha=td([sum(c for c,e in zip(cfg['count'],cfg['grid']) if e>h*10)/4000 for h in budgets])
    V=td([[1.,0.],[0.,1.]])
    def oldgate(a):return torch.stack([1-a,a],1)
    vo,uo,ko=optimize_fixed(L,D,W,R)
    fo,go=tune(L,D,W,R)
    O=dict(paper=oldgate(alpha),r=constants(V[0]),h=constants(V[1]),equal=constants(V.mean(0)),
           mean_gate=constants(oldgate(alpha)[idx].mean(0)),best_fixed=constants(vo),
           linear=oldgate(1-b),utility_fixed=constants(fo),utility=go)
    torch.testing.assert_close(O['paper']@torch.stack([q['fixed'][k][0] for k in ('static_r','static_h')]),
                               q['fixed']['VeriWorld'],atol=1.e-9,rtol=1e-8)
    for A in list(M.values())+list(O.values()):
        assert (A>=-1e-10).all() and (A.sum(1)-1).abs().max()<1e-10
    results={}
    for family,mixes,x,t,hcount in [('four',M,v,u,k),('two',O,vo,uo,ko)]:
        results[family]=dict(mixtures={name:y.tolist() for name,y in mixes.items()},
                             fixed_inner_mean=float(t),tied=hcount)
    log('gate locked',fold=j,n=n,ties=k,peak=torch.cuda.max_memory_allocated()//2**20)
    return results
if __name__=='__main__':
    a=init()
    folds=[prepare(j,a) for j in range(5)]
    out=Path('mechanism.json')
    out.write_text(json.dumps(dict(primary='four:joint minus best_fixed',budgets=budgets,
          fit_budgets=b0,experts=names,folds=folds),indent=1,allow_nan=False))
    log('sealed',sha=digest(out))
