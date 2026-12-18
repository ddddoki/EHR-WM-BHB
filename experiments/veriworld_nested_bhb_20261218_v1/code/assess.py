"""Fold-specific refit of the locked two-residual policy, followed by patient-paired replay."""
from nested import *
import csv
prior=root.parent/'veriworld_budget_adaptive_20261217_v1'
sys.path.insert(0,str(prior))
from train import linefit, vec, X1, X2, channels, gates, score, weights, td, ints, frac, grouped, gradients, H
import selector
def check(outer,inner,t,a):
    ix=t['ix']
    assert np.array_equal(ix,np.flatnonzero(a['fold']==inner))
    ok=~np.isin(a['fold'],[outer,inner])
    assert np.array_equal(np.flatnonzero(ok),t['tr'])
    assert set(a['pid'][ok]).isdisjoint(a['pid'][~ok])
    assert set(t['x'])==set(selector.NAMES+['u'])
def wp(a,idx):
    n,p=np.unique(a['pid'][idx],return_inverse=True)
    n=len(n)
    wt=a['w'][idx]/n
    assert np.allclose(np.bincount(p,weights=wt),1/n)
    return td(wt),ints(p),n
def fit(j,a):
    z=[]
    for k in range(5):
        if k==j:continue
        t=read(dest/f'i{j}_{k}_PRIVATE.pt')
        check(j,k,t,a)
        z.append(t)
    ix=np.concatenate([t['ix'] for t in z])
    order=np.argsort(ix)
    assert np.array_equal(ix[order],np.flatnonzero(a['fold']!=j))
    x={k:torch.cat([t['x'][k] for t in z])[ints(order)] for k in sorted(z[0]['x'])}
    d=torch.cat([t['blind']-t['read'] for t in z])[ints(order)]
    wgt,p,n=wp(a,ix[order])
    params=[linefit(vec(x,keys),d-x['V'],wgt,penalty).tolist() for keys,penalty in [(X1,10.),(X2,2.)]]
    direct=linefit(vec(x,selector.NAMES),d,wgt,2.)
    h=[];dp=d.clamp_min(0.)
    for W in weights('TRAIN',wgt,p,n,4000):
        h.append((W@dp).square()/(W@dp.square()).clamp_min(1e-30))
    h=torch.cat(h)
    assert h.isfinite().all() and len(h)==4001
    nz,freq=torch.unique((h[1:]*1000).round().long(),return_counts=True)
    spec=dict(name='support',type='support',grid=nz.tolist(),frequency=freq.tolist(),effective_mass=h[0].item())
    return dict(params=params,policies=[spec],n_fit=n),direct
def lock(j,a):
    cfg,direct=fit(j,a)
    folder=dest/f'gate{j}';folder.mkdir(exist_ok=True)
    (folder/'support.json').write_text(json.dumps(cfg,allow_nan=False))
    selector.export(folder)
    test=read(dest/f'o{j}_PRIVATE.pt')
    check(j,j,test,a)
    ix=test['ix'];x=test['x']
    Z=channels(x,[td(p) for p in cfg['params']])
    b=td(H)/100
    rule=cfg['policies'][0]
    output=score(rule,Z,Z[None],b)[0]
    portable={n:v.cpu().numpy() for n,v in x.items()}
    for h,v in zip(H,output):
        vs=selector.score(portable,h/100,folder/'selector.json')
        assert np.allclose(v.cpu().numpy(),vs,atol=1e-10,rtol=1e-9)
    values={'VeriWorld':output,'V':Z[:,0],'MI':Z[:,1],'IQR':Z[:,2],'time_float64':-x['ell'],'static_r':Z[:,3],'static_h':Z[:,4],
            'direct_delta':direct[0]+vec(x,selector.NAMES)@direct[1:]}
    # Historical control subtracted the saved float32 normalized query times.
    q32=w.gpu(a['q'][ix])
    values['time']=(q32[:,2]-q32[:,0]).double()
    sec=(a['q'][ix,2]-a['q'][ix,0])*43200
    assert np.max(np.abs(sec-np.rint(sec)))<.001
    values['time_seconds']=td(np.rint(sec))
    for k in ['EHR','Health']:
        other=np.load(base/f'{k}_{j}_PRIVATE.npz')
        assert np.array_equal(other['ix'],ix)
        values[k]=td(other['V'])
    for k,u in np.load(base/'legacy/cv_scores_PRIVATE.npz').items():values[k]=td(u[ix])
    assert all(torch.isfinite(v).all() for v in values.values())
    np.savez_compressed(folder/'rank.npz',**{key:v.cpu().numpy() for key,v in values.items()})
    info=dict(fold=j,n=len(ix),n_fit=cfg['n_fit'],rho=rule['effective_mass'],alpha=gates(rule,b).tolist(),
              sha256=digest(folder/'selector.json'),rank_sha=digest(folder/'rank.npz'))
    w.log('locked',fold=j,alpha=info['alpha'])
    return info
def boot(wgt,p,n,j):
    torch.manual_seed(20261216+j+1)
    for start in range(0,4001,256):
        m=min(256,4001-start)
        samp=torch.randint(n,(m,n),device='cuda')
        mult=td(torch.zeros_like(samp)).scatter_add_(1,samp,td(torch.ones_like(samp)))
        if start==0:mult[0]=1
        yield mult[:,p]*wgt
def evaluate(info,a):
    j=info['fold'];folder=dest/f'gate{j}'
    assert info['rank_sha']==digest(folder/'rank.npz') and info['sha256']==digest(folder/'selector.json')
    scores={k:td(v) for k,v in np.load(folder/'rank.npz').items()}
    t=read(dest/f'o{j}_PRIVATE.pt')
    ix=t['ix']
    wgt,p,n=wp(a,ix)
    if kind=='compact':
        hidden,shown=replay(t,a)
        ref=np.load(base/f'VW_{j}_PRIVATE.npz')
        assert np.array_equal(ref['ix'],ix)
        err={k:(v-td(ref[k])).abs().max().item() for k,v in dict(blind=hidden,read=shown,V=scores['V'],MI=scores['MI']).items()}
        w.log('match',fold=j,max_difference=err)
        assert max(err.values())<1e-4
    else:
        from joint import full_replay
        hidden,shown=full_replay(t,a)
    d=hidden-shown
    b=td(H)/100
    chunks=[]
    for W in boot(wgt,p,n,j):
        assert (W.sum(1)-1).abs().max()<1e-10
        parts={}
        for name,value in scores.items():
            v=value[None].expand(4,-1) if value.ndim==1 else value
            action=torch.stack([frac(grouped(x,W),budget) for x,budget in zip(v,b)],1)
            assert ((W[:,None]*action).sum(2)-b).abs().max()<1e-9
            gain=((action-b[None,:,None])*W[:,None,:])@d
            parts[name]=gain
            if name=='VeriWorld':
                harm=(d<0).double()
                select=((W[:,None]*action)@harm)/b
                skip=((W[:,None]*(1-action))@harm)/(1-b)
                vs_full=gain-(1-b)[None,:]*(W@d)[:,None]
                sel_crps=(W@hidden)[:,None]-((W[:,None]*action)@d)
                assert ((W@shown)[:,None]-sel_crps-vs_full).abs().max()<1e-10
        for name in list(parts):
            if name!='VeriWorld':parts['paired_'+name]=parts['VeriWorld']-parts[name]
        parts.update(selected_negative=select,skipped_negative=skip,gap=skip-select,vs_full=vs_full,
                     selected_crps=sel_crps,random_crps=(W@hidden)[:,None]-b*(W@d)[:,None])
        raw=dict(hidden=W@hidden,read=W@shown,delta=W@d,anticipated=W@scores['V'],bias=W@(scores['V']-d))
        chunks.append(({k:v.cpu().numpy() for k,v in parts.items()},{k:v.cpu().numpy() for k,v in raw.items()}))
    cat=lambda i:{k:np.concatenate([c[i][k] for c in chunks]) for k in chunks[0][i]}
    return n,cat(0),cat(1)
def ci(x):
    assert len(x)==4001 and np.isfinite(x).all()
    return [float(x[0]),*np.quantile(x[1:],[.025,.975]).tolist()]
def write(file,head,rows):
    with (out/file).open('w',newline='') as fp:
        writer=csv.writer(fp,lineterminator='\n')
        writer.writerow(head.split());writer.writerows(rows)
def main():
    gradients()
    a=cohort()
    meta=[lock(j,a) for j in range(5)]
    path=out/'locks.json'
    path.write_text(json.dumps(meta,indent=2))
    w.log('all_locked',digest=digest(path))
    runs=[evaluate(entry,a) for entry in meta]
    N=sum(t[0] for t in runs)
    assert N==132
    agg=lambda i:{k:sum(t[0]*t[i][k] for t in runs)/N for k in runs[0][i]}
    val,raw=agg(1),agg(2)
    raw['reduction_percent']=100*raw['delta']/raw['hidden']
    write('reader.csv','metric estimate lower upper',[[k,*ci(v)] for k,v in raw.items()])
    write('results.csv','budget metric estimate lower upper',[[h,k,*ci(v[:,i])] for i,h in enumerate(H) for k,v in val.items()])
    write('folds.csv','fold n budget metric estimate',[[j,n,h,k,v[0,i]] for j,(n,res,_) in enumerate(runs) for i,h in enumerate(H) for k,v in res.items()])
    for h,g,dif in zip(H,val['VeriWorld'].T,val['paired_V'].T):
        w.log('scored',budget=h,vs_random=ci(g),vs_V=ci(dif))
    w.log('done',all_read_percent=ci(raw['reduction_percent']))
if __name__=='__main__':
    torch.cuda.set_per_process_memory_fraction(.1)
    kind=sys.argv[1];assert kind in ('compact','large')
    dest=Path(kind+'_PRIVATE')
    out=Path(kind+'_results');out.mkdir(exist_ok=True)
    main()
