from world import *
from collections import defaultdict
from pathlib import Path
R=Path('../veriworld_20261216_r1')
def td(x):return torch.as_tensor(x,device='cuda',dtype=torch.double)
def data(f):return {k:td(v) for k,v in np.load(f).items()}
def weighted_fit(tr,z):
    w=tr['w'];y=tr['blind']-tr['read'];v=tr['V']
    pred={'V':z['V'],'mean':torch.ones_like(z['V'])*(w@y),'scale':z['V']*(w@y)/(w@v)}
    def fit(keys,name,penalty):
        X=torch.stack([tr[k] for k in keys],1);Z=torch.stack([z[k] for k in keys],1)
        mu=w@X;sd=(w@(X-mu).square()).sqrt().clamp_min(1e-8)
        X=(X-mu)/sd;Z=(Z-mu)/sd
        b=torch.linalg.solve(X.T@(w[:,None]*X)+penalty*torch.eye(len(keys),device='cuda'),X.T@(w*y))
        pred[name]=w@y+Z@b
    fit(['V'],'linear',0.)
    fit(['V','iqr','entropy','ell','ta','density','u'],'ridge',.5)
    fit(['iqr','entropy','ell','ta','density','u'],'ridge_noV',.5)
    fit(['V','ell'],'timed_V',.5)
    # Weighted PAVA on training forecasts, extended by nearest constant block.
    order=v.argsort();groups=[]
    for i in order.cpu().tolist():
        groups.append([float(v[i]),float(v[i]),float(w[i]),float(w[i]*y[i])])
        while len(groups)>1 and groups[-2][3]/groups[-2][2]>=groups[-1][3]/groups[-1][2]:
            b=groups.pop();a=groups.pop();groups.append([a[0],b[1],a[2]+b[2],a[3]+b[3]])
    cuts=td([(a[1]+b[0])/2 for a,b in zip(groups,groups[1:])])
    pred['isotonic']=td([a[3]/a[2] for a in groups])[torch.bucketize(z['V'],cuts)]
    return pred
def ci(t):
    a=t.cpu().numpy()
    assert np.isfinite(a).all()
    return [float(a[0]),*np.quantile(a[1:],[.025,.975]).tolist()]
def summary(task):
    torch.manual_seed(20261216)
    old=isinstance(task,str)
    if old:
        z=data(R/(task+'_locked_PRIVATE.npz'));z['delta']=z['blind']-z['read'];z['hidden']=z['blind'];z['SD']=z['iqr'];z['short']=-z['ell']
        tr=data(R/'train_align_PRIVATE.npz')
        cal=weighted_fit(tr,z)
        rankings={k:v for k,v in cal.items() if k not in ('mean','linear','scale')}
        rankings['policy']=z['policy']
    else:
        z=data(f'{task}_replay_PRIVATE.npz');cal={'V':z['V']};rankings={'V':z['V'],'V256':z['V256']}
    rankings.update({k:z[k] for k in ['MI','SD','short']})
    y=z['delta'];v=z['V'];D=z['D'];n=len(y)
    pid=z['pid'].long() if old else torch.arange(n,device='cuda')
    N=int(pid.max())+1
    w=z['w'] if old else torch.ones_like(y)/N
    ixrank={k:torch.unique(-s,sorted=True,return_inverse=True)[1] for k,s in rankings.items()}
    def alloc(s,W,rev=False):
        idx=ixrank[s].expand_as(W)
        mass=torch.zeros_like(W).scatter_add_(1,idx,W)
        gt=(mass.cumsum(1)-mass).gather(1,idx);eq=mass.gather(1,idx)
        if rev:
            r=1-gt-.5*eq;gate=.5*(1-(r-.5).abs()/.15).clamp_min(0)
            score=torch.where(gate>0,(r+gate*(z['evidence']-r)).clamp(.35+1e-10,.65-1e-10),r)
            g=score[:,:,None]-score[:,None,:]
            gt=((g<0)*W[:,None,:]).sum(2);eq=((g==0)*W[:,None,:]).sum(2)
        return gt,eq.clamp_min(1e-20)
    batch=256
    rows=defaultdict(list)
    for i in range(0,4001,batch):
        m=min(batch,4001-i)
        samp=torch.randint(N,(m,N),device='cuda')
        mult=td(torch.zeros_like(samp)).scatter_add_(1,samp,td(torch.ones_like(samp)))
        if i==0:mult[0]=1
        W=mult[:,pid]*w
        result=dict(delta=W@y,hidden=W@z['hidden'],read=W@z['read'],pct=100*(W@y)/(W@z['hidden']),V=W@v,D=W@D,A=W@(v-D),B=W@(D-y),gap=W@(v-y))
        for k in ['reweight','shift']:
            if k in z:result[k]=W@z[k];result['full_minus_'+k]=W@(y-z[k])
        for a in [.25,.5,.75]:
            h=a*y+a*(1-a)*D
            result[f'temper_{a}']=W@h
            result[f'temper_vs_full_{a}']=W@(h-y)
        for k,val in cal.items():
            result['bias_'+k]=W@(val-y)
            result['mse_'+k]=W@(val-y).square()
            result['mse_diff_'+k]=W@((val-y).square()-(v-y).square())
        gtlist=list(rankings)+(['full'] if old else [])
        for name in gtlist:
            gt,eq=alloc('policy' if name=='full' else name,W,name=='full')
            for b in [.1,.25,.5,.75]:
                a=W*((b-gt)/eq).clamp(0,1)
                if i==0:assert (a.sum(1)-b).abs().max()<1.e-9
                g=(a-b*W)
                result[f'G{b}_{name}']=g@y
                if b==.5:
                    result['Vhat_'+name]=g@v
                    result['covA_'+name]=g@(v-D)
                    result['covB_'+name]=g@(D-y)
                    result['Gnorm_'+name]=100*(g@y)/(W@z['hidden'])
        for name in gtlist:
            result['Vminus_'+name]=result['G0.5_V']-result['G0.5_'+name]
        for k,a in result.items():rows[k].append(a)
    stats={k:ci(torch.cat(a)) for k,a in rows.items()}
    if task=='outer':assert abs(stats['G0.5_full'][0]-.08392799889684585)<1e-7
    for k in gtlist:assert abs(stats['Vhat_'+k][0]-stats['G0.5_'+k][0]-stats['covA_'+k][0]-stats['covB_'+k][0])<1e-9
    info=dict(task=task,n=N,stats=stats)
    Path(f'summary_{task}.json').write_text(json.dumps(info,indent=1))
    log('done',task=task,n=N,read=stats['pct'],selection=stats['G0.5_V'])
if __name__=='__main__':
    fit(8,True)
    for k in sys.argv[1:]:summary(int(k) if k.isdigit() else k)
    log('finished')
