"""Train-only budget-aware correction to IQR plus VeriWorld. Paired replay is separate."""
from quarter import *
# Ranks live on the training reference CDF, including on held-out rows.
KEYS=['V','iqr','MI','risk','entropy','med','density','ta']
# Two nested feature sets. The first four features in X use only V, spread and MI.
def features(x,w,z):
    def rank(key):
        dif=z[key][None]-x[key][:,None]
        return w@((dif>0).double()+.5*(dif==0).double())
    v,u,m,r,h,l,n,t=map(rank,KEYS)
    prior=.9*u+.1*v
    A=torch.stack([u,v,m,u*v,r,h,l,n,t,u*r,r*(1-r)*4,u*m],1)
    return prior,2*A-1
def train(x,w,y):
    # Simultaneous fits on GPU. Smooth budget threshold via implicit gradient, full batch.
    base,X=features(x,w,x)
    mask=(torch.arange(len(X[0]),device='cuda')[None]<ints([4,4,4,12,12,12])[:,None]).double()
    pen=td([.02,.10,.50]*2)
    beta=torch.zeros_like(mask,requires_grad=True)
    budget=td([.20,.25,.30])
    opt=torch.optim.Adam([beta],lr=.012)
    temp=.065
    w=w[None,None]
    for step in range(90):
        score=(base+(beta*mask)@X.T)[:,None,:].expand(-1,3,-1)
        with torch.no_grad():
            l=score.min(2).values-2.
            h=score.max(2).values+2.
            for it in range(25):
                t=(l+h)*.5
                high=((torch.sigmoid((score-t[:,:,None])/temp)*w).sum(2)>budget)
                l=torch.where(high,t,l);h=torch.where(high,h,t)
            a=torch.sigmoid((score-t[:,:,None])/temp)
            assert ((w*a).sum(2)-budget).abs().max()<2e-6
            g=w*a*(1.-a)/temp
            correction=(g*y).sum(2,keepdim=True)/g.sum(2,keepdim=True)
            grad=g*(y-correction)/3
        loss=-(grad*score).sum()+(pen*beta.square().sum(1)).sum()
        opt.zero_grad();loss.backward()
        if step==0:
            assert beta.grad.is_cuda and beta.grad.isfinite().all() and beta.grad.norm()>0
            assert grad.sum(2).abs().max()<1.e-9
        opt.step()
    assert beta.isfinite().all()
    return (beta.detach()*mask)
def cols(z,ii):return {k:t[ii] for k,t in z.items()}
def score(x,w,z,beta):
    b,U=features(x,w,z)
    return torch.cat((b[None],b+beta@U.T),0)
def fit_model():
    x,w,p,n,a=data(True)
    d=td(a['blind']-a['read'])
    f=ints(a['fold'])
    oof=torch.empty((7,len(w)),device='cuda',dtype=w.dtype)
    for i in range(10):
        te=f==i;tr=~te
        assert not torch.isin(p[tr],p[te]).any()
        wt=w[tr]/w[tr].sum()
        xx=cols(x,tr)
        oof[:,te]=score(xx,wt,cols(x,te),train(xx,wt,d[tr]))
    labels=['prior','core02','core10','core50','full02','full10','full50']
    block=[]
    for W in weights('TRAIN',w,p,n,4000):
        scores=[]
        for s in oof:
            g=grouped(s,W)
            scores.append(torch.stack([gain(g,d,W,b) for b in (.20,.25,.30)],1))
        block.append(torch.stack(scores))
    perf=torch.cat(block,1).cpu().numpy()
    obj=perf[:,1:].mean(2)
    crit=obj.mean(1)-.5*obj.std(1,ddof=1)
    j=int(crit[1:].argmax())+1
    beta=train(x,w,d)
    cfg=dict(names=labels,slopes=beta.tolist(),chosen=labels[j],overall=labels[int(crit.argmax())],
             training=[[k,*row.tolist(),float(q)] for k,row,q in zip(labels,perf[:,0],crit)])
    file=Path('budget_fit.json')
    file.write_text(json.dumps(cfg,indent=2)+'\n')
    print('training OOF',np.round(perf[:,0],6),'robust',np.round(crit,5))
    print('locked',cfg['chosen'],cfg['overall'],hashlib.sha256(file.read_bytes()).hexdigest())
def evaluate():
    raw=Path('budget_fit.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    cfg=json.loads(raw)
    x,w,p,n,a=data(True)
    z,W,P,N,A=data(False)
    values=score(x,w,z,td(cfg['slopes']))
    rules=dict(zip(cfg['names'],values))
    rules.update(V=z['V'],IQR=z['iqr'])
    d=td(A['blind']-A['read'])
    results=defaultdict(list)
    def calc(mass):
        g={}
        for k,s in rules.items():
            cut=grouped(s,mass)
            for h in B:g[k,h]=gain(cut,d,mass,h/100)
            g[k,'mean20_25_30']=sum(g[k,h] for h in [20,25,30])/3
        return g
    for b in weights('BHB',W,P,N,4000):
        for k,v in calc(b).items():results[k].append(v)
    arr={k:torch.cat(t).cpu().numpy() for k,t in results.items()}
    loo=calc(W[None]*(P[None]!=torch.arange(N,device='cuda')[:,None])*N/(N-1))
    rows=[]
    for (k,h),q in arr.items():
        pair=loo[k,h]-loo['IQR',h]
        row=[k,int(k==cfg['chosen']),h,*interval(q),*interval(q-arr['IQR',h]),*interval(q-arr['V',h]),
             int((pair>1e-10).sum()),int((pair< -1e-10).sum()),int((pair.abs()<=1e-10).sum())]
        if h==25:print(k,np.round(row[3:],6))
        rows.append(row)
    save('budget_aware','rule chosen_fit budget gain lower upper vs_IQR IQR_low IQR_high vs_V V_low V_high loo_pos loo_neg loo_tie',rows)
if __name__=='__main__':
    gradients()
    if sys.argv[1]=='fit':fit_model()
    else:evaluate()
