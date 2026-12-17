"""Outer-only BHB refit. No outer measurements are opened until score vectors have been saved."""
import os,sys,time,json,itertools
from types import SimpleNamespace
from pathlib import Path
import torch,numpy as np
os.umask(0o077)
torch.set_num_threads(1)
import isolated as legacy, circfit
from circuit_law import CircuitLaw,uniforms
from src.circuits.circuits import CircuITS
def load(stage):
    d=dict(np.load(stage+'_PRIVATE.npz'))
    rows=[]
    for i,(seq,q,keys) in enumerate(zip(d['seq'],d['query'],d['ordinals'],strict=True)):
        h=tuple((float(t),tuple(None if np.isnan(v) else float(v) for v in values)) for t,*values in seq if np.isfinite(t))
        r=dict(zip(['pid','win','target'],keys))
        r.update(seq=h,ps=float(q[0]),c=float(q[1]),t=float(q[2]))
        if stage=='train':r.update(y=float(d['y'][i]),px=tuple(d['px'][i]))
        rows.append(r)
    return d,rows
def reveal(r,px):
    return dict(r,seq=r['seq']+((r['c'],(None,None,*px)),))
def probe(name,rows,mu,sd):
    torch.manual_seed(101)
    if name=='CircuITS':
        net=CircuITS(5,32,2,dict(context_dim=32,mlp_layers=2,mlp_dim=32,flow_layers=1,flow_hid_dim=8),device='cuda',components=2).cuda()
        net.activate_copula()
        batch=circfit.batch(circfit.encode(rows[:3],mu,sd,'B'),range(3),'cuda')
        assert all(x.is_cuda for x in batch)
        loss=net.jnll(*batch).mean()
    else:
        net=legacy.make(name).cuda()
        batch=[x.cuda() for x in legacy.raw_batch(rows[:3],mu,sd)]
        m,s,reg=net(*batch,rows[:3])
        loss=(m.square()+s.square()).mean()+reg
    assert loss.is_cuda and loss.isfinite()
    loss.backward()
    grads=[p.grad for p in net.parameters() if p.grad is not None]
    assert grads and all(g.is_cuda and g.isfinite().all() for g in grads)
    assert sum(g.abs().sum() for g in grads)>0
    print(name,'GPU_GRADIENT_PASS',torch.cuda.get_device_name(),flush=True)
@torch.no_grad()
def circuits_laws(net,mu,sd,outer):
    data=circfit.encode([dict(r,y=1.,px=(0.,0.,0.)) for r in outer],mu,sd,'B')
    for a in range(0,len(data),32):
        ids=range(a,min(a+32,len(data)))
        x,m,q,mq,_=circfit.batch(data,ids,'cuda')
        ctx,sw,fw=net.encoder(x,m,q,mq)
        ctx=torch.stack(ctx.chunk(2,dim=-1),2)
        params=net.DSF.marginal_conditioner(ctx).cpu().numpy()
        comp=[]
        for state in itertools.product(range(2),repeat=q.shape[1]):
            leaf=torch.zeros(len(ids),2,5,device='cuda')
            for j,c in enumerate(state):leaf[:,1-c,j+1]=-1e6
            comp.append(net.circuit(leaf,sw,fw))
        weights=torch.stack(comp,-1).exp().cpu().numpy()
        assert abs(weights.sum(-1)-1).max()<1e-5
        for v,w in zip(params,weights,strict=True):yield CircuitLaw(v,w,mu,sd)
def run(name):
    start=time.monotonic()
    dat,tr=load('train');ext,outer=load('outer')
    mu,sd=dat['mu'],dat['sd']
    assert len(tr)==279 and len(outer)==47
    probe(name,tr,mu,sd)
    if name=='CircuITS':
        vals=[];laws=[];last=[]
        for seed in [1204,4921,7351]:
            args=SimpleNamespace(source=Path('.'),cases=(tr,[],mu,sd),task='B',device='cuda',seed=seed,out=Path('.'))
            net,m,s,log=circfit.train(args)
            ls=list(circuits_laws(net,m,s,outer));laws.append(ls);last.append(float(log[-1]))
            u=uniforms(seed)
            vals.append([law.joint(None,None,None,u)['value'] for law in ls])
            print('Scored',seed,'elapsed',round(time.monotonic()-start,2),flush=True)
        values=np.mean(vals,axis=0)
        assert values.shape==(47,) and np.isfinite(values).all() and np.min(values)>=0
        np.savez_compressed(name+'_values_PRIVATE.npz',values=values,byseed=vals)
    else:
        pairs=[r1 for r in tr for r1 in (r,reveal(r,r['px']))]
        net=legacy.fit(name,'B',pairs,mu,sd,'cuda','all')
        if name=='MTGP':
            gp=legacy.gp_joint(torch.load(name+'-B.pt',weights_only=True,map_location='cpu'))
            values=np.asarray([legacy.report_value(r,gp) for r in outer])
            assert values.shape==(47,) and np.isfinite(values).all() and np.min(values)>=-1e-12
            np.savez_compressed(name+'_values_PRIVATE.npz',values=values)
        prior=legacy.evaluate(net,outer,mu,sd,'cuda')
    # No outcomes or panel values were supplied to the scoring functions above.
    o=np.load('outcomes_PRIVATE.npz')
    if name=='CircuITS':
        a=[];b=[]
        for ls in laws:
            a.append([l.marginal(y,l.prior)['crps'] for l,y in zip(ls,o['y'],strict=True)])
            b.append([l.marginal(y,l.posterior((px-l.mu[2:])/l.sd[2:]))['crps'] for l,y,px in zip(ls,o['y'],o['px'],strict=True)])
        hidden=np.mean(a,0);read=np.mean(b,0)
    else:
        posterior=legacy.evaluate(net,[reveal(r,px) for r,px in zip(outer,o['px'],strict=True)],mu,sd,'cuda')
        def crps(p):
            ys=[dict(y=v) for v in o['y']]
            legacy.scores(p,ys,None)
            return np.array([r['crps'] for r in ys])
        hidden,read=crps(prior),crps(posterior)
    assert all(len(x)==47 and np.isfinite(x).all() for x in [hidden,read])
    np.savez_compressed(name+'_crps_PRIVATE.npz',hidden=hidden,read=read)
    w=ext['w']
    assert abs(w.sum()-1)<1e-10
    h=w@hidden;r=w@read
    summary=dict(name=name,seed=[1204,4921,7351] if name=='CircuITS' else [1204],n_train=124,training_windows=213,training_views=279,n=30,draws=31,windows=47,
        hidden=h,read=r,gain=h-r,percent=100*(h-r)/h,seconds=round(time.monotonic()-start,3),gpu=torch.cuda.get_device_name(),torch=torch.__version__,gradient_probe=True)
    if name=='CircuITS':summary['final_losses']=last
    Path(name+'.json').write_text(json.dumps(summary,indent=2))
    print(summary,flush=True)
def combine():
    d={s:np.load(s+'_values_PRIVATE.npz')['values'] for s in ('CircuITS','MTGP')}
    assert all(x.shape==(47,) and np.isfinite(x).all() for x in d.values())
    np.savez_compressed('scores_PRIVATE.npz',**d)
if __name__=='__main__':
    for name in sys.argv[1:]:
        if name=='combine':combine()
        else:run(name)
