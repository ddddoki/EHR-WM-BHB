from replay import *
import pickle,gzip
from collections import Counter
def metadata(sp,ix,q):
    if sp=='outer':
        d=np.load(root/'bhb_fixed_risk_five_20261204/outer-B-input_PRIVATE.npz')
        x=d['x'];draw=d['draw']
        ref=np.load('reference_PRIVATE.npz')
        pid,w=ref['pid'],ref['w']
    else:
        key='train' if sp=='train' else 'inner_validation'
        d=np.load(root/f'bhb_large_pretrain_20261204/{key}-B.npz')
        meta=np.load(root/f'bhb_sparse_routing5_20261204/{key}-B-meta_PRIVATE.npz')
        ix=np.flatnonzero(meta['natural'])
        x=d['x'][ix];draw=meta['draw'][ix]
        with gzip.open(root/'bhb_five_20261204/cases_PRIVATE.pgz','rb') as f:raw=pickle.load(f)[int(sp=='dev')]
        rr=[r for r in raw if r['task']=='B' and r['arm']=='blind' and r['mode']=='natural']
        np.testing.assert_allclose([r['y'] for r in rr],d['y'][ix],rtol=2e-6,verbose=False)
        pid=np.unique([r['pid'] for r in rr],return_inverse=True)[1]
        key=list(zip(pid,[r['target'] for r in rr]))
        counts=Counter(key); targets=Counter(p for p,t in counts)
        w=np.array([1/(len(targets)*targets[p]*counts[p,t]) for p,t in key])
        assert len(counts)==(104 if sp=='train' else 28)
    assert np.allclose(q,d['q'][ix])
    density=np.array([len(np.unique(di[xi[:,1]>0])) for di,xi in zip(draw,x)])
    h,ps,ta=q.T*12.
    assert (ta<h).all() and (ps<=ta+1e-6).all()
    assert np.allclose(np.bincount(pid,weights=w),1/len(set(pid)))
    return dict(w=w,pid=pid,density=density,h=h,ta=ta,ell=h-ta)
def inputs(sp):
    if sp=='train':
        ms=[torch.load(f'{s}-train_PRIVATE.pt',weights_only=True,map_location='cuda') for s in protocol['seeds']]
        for m in ms[1:]:
            for k in ('q','panel','fold','person','weight','y'):assert torch.equal(m[k],ms[0][k])
        law=pool([tidy(m['alaw']) for m in ms])
        gs=[geometry(m,slice(None)) for m in ms];ix=np.arange(147)
        q=ms[0]['q'].cpu().numpy()
        panel=ms[0]['panel']
        v=torch.cat([value(take(law,slice(a,a+12)),[take(g,slice(a,a+12)) for g in gs]) for a in range(0,147,12)])
        blind,read=scores(law,gs,panel,ms[0]['y'],160)
        data=dict(V=v.cpu().numpy(),blind=blind.cpu().numpy(),read=read.cpu().numpy(),fold=ms[0]['fold'].cpu().numpy())
    else:
        data=dict(np.load(sp+'_PRIVATE.npz'))
        ms,law,gs=load(sp)
        ix=data['ix'];q=data['times']
        law=take(law,ix);gs=[take(g,ix) for g in gs]
        v=td(data['V'])
        if sp=='outer':
            assert np.allclose(data['policy'],np.load('reference_PRIVATE.npz')['M3'])
    data.update(metadata(sp,ix,q))
    if sp=='train':assert np.allclose(data['w'],ms[0]['weight'].cpu().numpy())
    data['entropy']=torch.stack([-(g['w']*g['w'].clamp_min(1e-60).log()).sum(1) for g in gs]).mean(0).cpu().numpy()
    u=cdf(law,torch.full((len(ix),1),math.log(3.),device='cuda',dtype=torch.double))[:,0]
    quant=invcdf(law,td([.25,.5,.75]).expand(len(ix),-1)).exp()
    data['iqr']=(quant[:,2]-quant[:,0]).cpu().numpy();data['med']=quant[:,1].cpu().numpy();data['u']=u.cpu().numpy()
    for i,m in enumerate(ms):
        hx=m['hx'][ix].clone();hx[:,2]=2*u-1
        base=m['base'][ix].double()
        data['base'+str(i)]=base.cpu().numpy()
        data['hx'+str(i)]=hx.cpu().numpy()
    np.savez_compressed(f'{sp}_align_PRIVATE.npz',**data)
    info('ready',split=sp,people=len(set(data['pid'])),windows=len(data['w']),mean_delta=float(data['w']@(data['blind']-data['read'])))
for sp in ['dev','outer','train']: inputs(sp)
