"""Sensitivity to fitting patients, and a post-hoc bound for the convex two-score family."""
from train import *
from evaluate_budget import prepare
def batchfit(X,y,w,pen,Z):
    mu=w@X
    sd=(w@X.square()-mu.square()).clamp_min(1.e-18).sqrt()
    a=(X[None]-mu[:,None])/sd[:,None]
    L=(a.transpose(1,2)*w[:,None])@a+pen*torch.eye(len(X[0]),device='cuda',dtype=X.dtype)
    rhs=(a.transpose(1,2)@(w*y)[...,None])
    beta=torch.linalg.solve(L,rhs).squeeze(-1)/sd
    return beta@Z.T+((w@y)-(beta*mu).sum(1))[:,None]
def mass(p,w,n,mult):
    return mult[:,p]*w
def audit(cfg):
    gradients()
    x,w,p,n,a=data(True)
    d=td(a['blind']-a['read']);q=d.clamp_min(0.)
    z,_,_,_,_=data(False)
    Z,W,P,N,refs,paper,src=prepare(cfg,'frozen')
    # Oracle diagnostic only. Find the crossing of every pair of linear functions on [0,1].
    start=Z[:,3];slope=Z[:,4]-start
    ix,jx=torch.triu_indices(len(start),len(start),offset=1,device='cuda')
    t=(start[ix]-start[jx])/(slope[jx]-slope[ix])
    cuts=torch.unique(torch.cat([td([0.,1.]),t[(t>0)&(t<1)]]),sorted=True)
    test=torch.cat([cuts,(cuts[1:]+cuts[:-1])*.5])
    cand=start[None]+test[:,None]*slope[None]
    g=grouped(cand,W[None].expand(len(test),-1))
    Y=td(src['blind']-src['read'])
    spec=cfg['policies'][0];B=td(H)/100
    estimate=gates(spec,B)
    paper_keys=['MTGP','IQR','V','IQR']
    refrows=[]; diag=[]
    for i,h in enumerate(H):
        gg=gain(g,Y,W[None].expand(len(test),-1),h*.01)
        rr=refs[paper_keys[i]]
        base=gain(grouped(rr,W[None]),Y,W[None],h/100)[0]
        fused=start+estimate[i]*slope
        full=gain(grouped(fused,W[None]),Y,W[None],h/100)[0]
        refrows.append(float(full-base))
        prior=td([.07617885131992563,.1148213452356296,.11905334862477743,.06953013144020115])[i]
        assert gg.max()+1e-10>=full
        diag.append([h,float(estimate[i]),len(test),float(gg.max()),float(full),float(prior),float(gg.max()-prior)])
    write('ceiling','budget history_weight scores_checked diagnostic_max adaptive previous_max max_minus_previous',diag)
    print('Diagnostic',diag)
    # Match the previous validation resamples. Independent new bootstrap for training.
    ww=list(weights('BHB',W,P,N,4000))
    gen=torch.Generator(device='cuda').manual_seed(20261218)
    u=td(np.zeros((n,2)))
    u[:,0].scatter_add_(0,p,n*w*q);u[:,1].scatter_add_(0,p,n*w*q.square())
    assert torch.allclose(u.mean(0),torch.stack((w@q,w@q.square())))
    margins=[];alphas=[];means=[];controls=[]
    for i,ww0 in enumerate(ww):
        m=len(ww0)
        chosen=torch.randint(n,(m,n),generator=gen,device='cuda')
        count=td(torch.zeros_like(chosen)).scatter_add_(1,chosen,td(torch.ones_like(chosen)))
        trainw=mass(p,w,n,count)
        assert torch.allclose(trainw.sum(1),td(torch.ones(m)))
        # Inner resampling on training patient clusters, never on validation outcomes.
        # Re-estimate P(positive gain support > budget) with 512 inner samples per refit.
        k=512
        ss=torch.randint(n,(m,k,n),generator=gen,device='cuda')
        sample=chosen.gather(1,ss.flatten(1)).reshape(m,k,n)
        moments=u[sample].mean(2)
        supp=moments[:,:,0].square()/moments[:,:,1].clamp_min(1e-18)
        alpha=((supp*1000).round()[:,:,None]>(B*1000).round()).double().mean(1)
        r=Z[:,0]+batchfit(vec(x,X1),d-x['V'],trainw,10.,vec(z,X1))
        hsc=Z[:,0]+batchfit(vec(x,X2),d-x['V'],trainw,2.,vec(z,X2))
        if i==0:
            r[0]=Z[:,3];hsc[0]=Z[:,4];alpha[0]=estimate
        gain_rows=[];compare=[];ctrl=[]
        for j,b in enumerate(B):
            score=r+alpha[:,j,None]*(hsc-r)
            raw=gain(grouped(score,ww0),Y,ww0,b)
            base=gain(grouped(refs[paper_keys[j]],ww0),Y,ww0,b)
            raw_v=gain(grouped(refs['V'],ww0),Y,ww0,b)
            gain_rows.append(raw)
            compare.append(raw-base)
            ctrl.append(raw-raw_v)
        means.append(torch.stack(gain_rows,1))
        margins.append(torch.stack(compare,1));alphas.append(alpha);controls.append(torch.stack(ctrl,1))
    M,A,G,U=[torch.cat(t).cpu().numpy() for t in [margins,alphas,means,controls]]
    assert np.max(np.abs(M[0]-np.array(refrows)))<1e-8
    rows=[[h,*interval(A[:,i]),*interval(G[:,i]),*interval(M[:,i]),*interval(U[:,i])] for i,h in enumerate(H)]
    write('refit','budget weight weight_lo weight_hi gain gain_lo gain_hi vs_paper paper_lo paper_hi vs_V V_lo V_hi',rows)
    joint=[['average_vs_paper',*interval(M.mean(1))],['worst_vs_paper',*interval(M.min(1))],
           ['average_vs_V',*interval(U.mean(1))],['average_gain',*interval(G.mean(1))]]
    write('joint','metric estimate lower upper',joint)
    print('refit',np.round(rows,5),'aggregate',joint,'peak MiB',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':
    b=Path('support.json').read_bytes()
    assert hashlib.sha256(b).hexdigest()==sys.argv[1]
    audit(json.loads(b))
