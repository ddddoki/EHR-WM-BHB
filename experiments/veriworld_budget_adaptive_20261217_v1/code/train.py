"""Learn one budget-dependent report ranking across all four operating points."""
import csv,hashlib,json,os,sys,time
from pathlib import Path
from collections import defaultdict
import torch,numpy as np
Q=Path('../veriworld_quarter_20261217_v1')
R3=Path('../veriworld_20261216_r3')
sys.path.insert(0,str(Q))
from quarter import data,gradients,td,ints,grouped,mid,frac,weights,interval,gain,extra,C,F
os.umask(0o077)
torch.set_num_threads(1)
torch.set_float32_matmul_precision('highest')
H=[10,25,50,75]
KEYS=['V','MI','IQR','residual','history','aligned']
X1=['V','iqr','ell','ta','density','entropy','u']
X2=['iqr','V','MI','risk','entropy','med','density','ta']
def write(name,head,rows):
    with open(name+'.csv','w',newline='') as f:
        cp=csv.writer(f,lineterminator='\n');cp.writerow(head.split());cp.writerows(rows)
def vec(x,keys):return torch.stack([x[k] for k in keys],-1)
def linefit(X,Y,w,pen):
    mu=w@X; sd=(w@(X-mu).square()).sqrt().clamp_min(1e-9)
    T=(X-mu)/sd
    beta=torch.linalg.solve((T.T*w)@T+pen*torch.eye(X.shape[1],device='cuda',dtype=w.dtype),T.T@(w*Y))/sd
    return torch.cat([(w@Y-mu@beta).view(1),beta])
def makefit(x,w,d,D):
    v=x['V'];X=vec(x,X2)
    # Penalties fixed from R3 and the quarter-budget study on training folds.
    r=linefit(vec(x,X1),d-v,w,10.)
    h=linefit(X,d-v,w,2.)
    s=2*linefit(X,.5*(d+D)-v,w,2.)-linefit(X,D-v,w,1e6)
    return [r,h,s]
def channels(x,pars):
    v=x['V']
    z=[v,x['MI'],x['iqr']]
    for a,keys in zip(pars,[X1,X2,X2]):z.append(v+a[0]+vec(x,keys)@a[1:])
    return torch.stack(z,1)
def ranks(Z,W):
    return torch.stack([mid(grouped(v,W)) for v in Z.T],-1)
def basis(t):return torch.stack([torch.ones_like(t),2*t-1,4*t*(1-t)-.5],1)
def skipfraction(spec,b):
    f=td(spec['skip_freq'])
    return ((td(spec['skip_grid'])[None] > ((1.-b)*1000).round()[:,None]).double()@f)/f.sum()
def gates(spec,b):
    if spec['type'] in ('support','two_tail'):
        frac=td(spec['frequency'])
        return ((td(spec['grid'])[None,:] > (b*1000).round()[:,None]).double()@frac)/frac.sum()
    if spec['type']=='shrink':
        # One continuous interpolation between rich and strongly regularized residuals.
        return (1-b)**spec['decay']
    beta=td(spec['logits'])
    val=basis(b)@beta
    mask=ints(spec['mask']).bool()
    return torch.softmax(val.masked_fill(~mask[None],-1e9),-1)
def score(spec,Z,r,b,W=None):
    a=gates(spec,b)
    if spec['type']=='two_tail':
        s=Z[:,3][None,:]+a[:,None]*(Z[:,4]-Z[:,3])[None,:]
        p=skipfraction(spec,b)
        t=spec['V_share']
        skip=t*r[:,:,0]+(1.-t)*r[:,:,1]
        return torch.stack([(1-u)*mid(grouped(v,W))+u*skip for u,v in zip(p,s)],1)
    if spec['type'] in ('shrink','support'):
        s=Z[:,3][None,:]+a[:,None]*(Z[:,4]-Z[:,3])[None,:]
        return s[None].expand(len(r),-1,-1)
    return torch.einsum('bj,wnj->wbn',a,r)
def unsqueeze_fold(x,w,p,d,D,f):
    # Fit all channels with the gate-evaluation fold removed. For gate training the
    # evaluated row's original training fold is removed from the channel fit too.
    params={}
    for i in range(-1,10):
        for j in range(i,10):
            it=(f!=i)&(f!=j)
            params[i,j]=makefit({k:t[it] for k,t in x.items()},w[it]/w[it].sum(),d[it],D[it])
    Z=[];W=[];O=[]
    for i in range(-1,10):
        hold=(f==i); train=~hold
        assert not torch.isin(p[train],p[hold]).any()
        z=torch.zeros((len(w),6),device='cuda',dtype=w.dtype)
        for j in range(10):
            idx=f==j
            if i==j:pars=params[-1,i]
            else:pars=params[min(i,j),max(i,j)]
            z[idx]=channels({k:t[idx] for k,t in x.items()},pars)
        Z.append(z)
        W.append(w*train/(w*train).sum())
        if i>=0:O.append(w*hold/(w*hold).sum())
    return torch.stack(Z),torch.stack(W),torch.stack(O),params[-1,-1]
def weighted_ranks(Z,W):
    return torch.stack([ranks(z,w[None])[0] for z,w in zip(Z,W)])
def models():
    out=[]
    for name,mask in [('tri',[1,1,1,0,0,0]),('full',[1]*6),('calibrated',[0,0,0,1,1,1])]:
        for mode in ['static','conditional']:
            for pen in [.0003,.003,.03]:
                out.append(dict(type=mode,family=name,mask=mask,penalty=pen,name=f'{name}_{mode}_{pen:g}'))
    return out
def learn(Z,W,d):
    # [model,train fold,budget,window]. Exact gradients through a smoothed budget constraint.
    specs=models();M=len(specs);L=len(Z)
    X=weighted_ranks(Z,W)
    mask=ints([s['mask'] for s in specs]).bool()
    active=td([[1,1,1] if s['type']=='conditional' else [1,0,0] for s in specs])
    penalty=td([s['penalty'] for s in specs])
    b=td(H)/100
    phi=basis(b)
    coef=td(np.zeros((M,L,3,6))).requires_grad_()
    w=W[None,:,None,:]
    opt=torch.optim.Adam([coef],lr=.055)
    T=.045
    for step in range(125):
        z=coef*active[:,None,:,None]
        logits=torch.einsum('hj,mljk->mlhk',phi,z).masked_fill(~mask[:,None,None,:],-1e9)
        mix=logits.softmax(-1)
        s=torch.einsum('mlhk,lnk->mlhn',mix,X)
        with torch.no_grad():
            lo=torch.full_like(s[...,0],-1.);hi=lo+3
            for _ in range(26):
                tau=(lo+hi)*.5
                high=(w*torch.sigmoid((s-tau[...,None])/T)).sum(-1)>b
                lo=torch.where(high,tau,lo);hi=torch.where(high,hi,tau)
            a=torch.sigmoid((s-tau[...,None])/T)
            assert ((w*a).sum(-1)-b).abs().max()<1.e-6
            deriv=w*a*(1-a)/T
            cen=(deriv*d).sum(-1)/deriv.sum(-1).clamp_min(1e-14)
            # Equal nominal budget weights; normalize the opportunity b*(1-b).
            grad=deriv*(d-cen[...,None])*(.25/(b*(1-b)))[None,None,:,None]/len(b)
        obj=-(s*grad).sum()+(penalty[:,None]*coef.square().sum((2,3))).sum()
        opt.zero_grad();obj.backward()
        if step==0:
            assert coef.grad.is_cuda and coef.grad.isfinite().all() and coef.grad.norm()>0
            assert grad.sum(-1).abs().max()<1e-10
            print('Gate gradient and constrained mass checks passed',flush=True)
        opt.step()
    assert coef.isfinite().all()
    return specs,coef.detach()*active[:,None,:,None]
def fit():
    gradients()
    x,w,p,n,a=data(True)
    r=torch.load(R3/'train_PRIVATE.pt',map_location='cuda',weights_only=True)
    assert torch.allclose(r['X'],vec(x,X1))
    d=td(a['blind']-a['read']);D=r['D'];f=ints(a['fold'])
    assert torch.allclose(d,r['blind']-r['read']) and torch.allclose(w,r['w'])
    assert all(torch.unique(f[p==j]).numel()==1 for j in range(n))
    Z,W,O,params=unsqueeze_fold(x,w,p,d,D,f)
    specs,coef=learn(Z,W,d)
    for k in (1,2,4,8,16):
        specs.append(dict(name=f'shrink_{k}',type='shrink',decay=k,family='residual'))
    b=td(H)/100
    loss=td(np.zeros((len(specs),10,4)))
    nc=td([len(p[f==j].unique())/n for j in range(10)])
    for j,(z,ow) in enumerate(zip(Z[1:],O)):
        rr=ranks(z,ow[None])
        for i,spec in enumerate(specs):
            sub=spec if spec['type']=='shrink' else dict(spec,logits=coef[i,j+1].tolist())
            raw=score(sub,z,rr,b)
            for h,bb in enumerate(b):
                loss[i,j,h]=gain(grouped(raw[:,h,:],ow[None]),d,ow[None],bb)[0]
    pts=(loss*nc[None,:,None]).sum(1)
    # Maximize lower-tail performance across operating points instead of picking one model per budget.
    utility=pts*(.25/(b*(1-b)))
    gap=utility.max(0).values[None]-utility
    cost=.5*gap.amax(1)+.5*gap.mean(1)
    def best(group):
        return min([i for i,t in enumerate(specs) if group(t)],key=lambda i:float(cost[i]))
    winners={'primary':best(lambda t:t['type']!='static'),
             'static':best(lambda t:t['type']=='static'),
             'three_channel':best(lambda t:t['family']=='tri' and t['type']=='conditional'),
             'gate':best(lambda t:t['type']=='conditional'),
             'shrink':best(lambda t:t['type']=='shrink')}
    for i in range(len(coef)):specs[i]['logits']=coef[i,0].tolist()
    rows=[[s['name'],*pts[i].tolist(),float(cost[i])] for i,s in enumerate(specs)]
    write('selection','candidate train10 train25 train50 train75 criterion',rows)
    cfg=dict(training_patients=n,training_windows=len(w),budgets=H,keys=KEYS,params=[a.tolist() for a in params],
             chosen={k:specs[v]['name'] for k,v in winners.items()},policies=specs)
    file=Path('model.json');file.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    print('Locked',hashlib.sha256(file.read_bytes()).hexdigest(),cfg['chosen'])
    for i in sorted(set(winners.values())):print(rows[i],np.round(gates(specs[i],b).cpu().numpy(),3))
    print('peak MiB',torch.cuda.max_memory_allocated()//1048576)
if __name__=='__main__':fit()
