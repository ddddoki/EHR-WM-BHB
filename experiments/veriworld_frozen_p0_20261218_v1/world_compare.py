"""Keep the shared reader fixed. Compare native values and matched calibration."""
from metrics import *
import wm_fit as wm
KINDS=wm.KINDS
LABEL={'EHR':'EHR-WM','Health':'Health-WM','CircuITS':'CircuITS','VW':'CompactVW'}
def calibrate(x,z,Vtrain,Vheld):
    # Identical trainable covariates and supervision for every source of V.
    # No MI, disagreement features or GP input on either side.
    def mat(a,v):
        return torch.stack([a[k] for k in G.BASE]+[v],1)
    w=x['wt'][None]/x['wt'].sum()
    f,h=G.scaled(w,mat(x,Vtrain),mat(z,Vheld))
    a=x['A'];d=x['delta']
    ratio=G.project(f,h,w,a+Vtrain,(a-Vtrain)[None,:,None]).squeeze(2).clamp(-.8,.8)
    M=Vheld[None]*(1+ratio)/(1-ratio)
    adjust=G.project(f,h,w,a,(torch.stack((d,d.abs()),1)-a[:,None])[None])
    v=M[:,:,None]*(1+adjust)
    u,t=v[:,:,0],v[:,:,1]
    return tilt(u,torch.maximum(t,u.abs()))

def collect(a,kind):
    root=HERE/'wm_PRIVATE'/kind
    hashes=[];vec={};code=None
    for i,held in enumerate(wm.TASKS):
        p=root/f's{i}.pt'
        o=load(p)
        if code is None:code=o['code']
        assert o['held']==held and o['model']==kind and o['blind_target'] and o['seeds']==wm.SEEDS
        assert o['code']==code and o['code']['wm_fit.py']==ref.digest(HERE/'wm_fit.py')
        fn='wm_circuit.py' if kind=='CircuITS' else 'wm_adapt.py'
        assert o['code'][fn]==ref.digest(HERE/fn)
        mask=np.isin(a['fold'],held)
        ix,tr=np.flatnonzero(mask),np.flatnonzero(~mask)
        assert np.array_equal(ix,o['ix']) and np.array_equal(tr,o['tr'])
        assert set(a['pid'][ix]).isdisjoint(a['pid'][tr]) and set(a['draw'][ix]).isdisjoint(a['draw'][tr])
        assert o['V'].shape==(len(ix),) and o['V'].isfinite().all() and o['V'].min()>=-1e-8
        for k in held:
            take=np.flatnonzero(a['fold'][ix]==k)
            assert np.array_equal(ix[take],np.flatnonzero(a['fold']==k))
            vec[held,k]=o['V'][torch.as_tensor(take,device='cuda')].clamp_min(0.)
        hashes.append(ref.digest(p))
    return vec,dict(code=code,hashes=hashes)

def seal(out):
    a=ref.cohort(base)
    main=frozen()
    folder=HERE/'matched_PRIVATE';folder.mkdir(exist_ok=True)
    ranks={};manifest=dict(main=ref.digest(OUT/'freeze.json'),seeds=wm.SEEDS,models={},folds=[])
    for k in KINDS:
        ranks[k],manifest['models'][k]=collect(a,k)
    for j,state in enumerate(main):
        x,z=get_data(j)
        scores={k:state['scores'][k] for k in [MAIN,'no_sim','mean_only','V_only','MI_only','prior_iqr','random']}
        scores['V_only_calibrated']=calibrate(x,z,x['V'],z['V'])
        for key,vec in ranks.items():
            raw=vec[(j,),j]
            train=torch.cat([vec[tuple(sorted((j,k))),k] for k in range(5) if k!=j])
            assert len(raw)==len(z['V']) and len(train)==len(x['V'])
            scores[LABEL[key]+'_raw']=constant(raw)
            scores[LABEL[key]+'_calibrated']=calibrate(x,z,train,raw)
        assert all(v.shape==scores[MAIN].shape and v.isfinite().all() for v in scores.values())
        p=folder/f'{j}.pt'
        torch.save(scores,p)
        manifest['folds'].append(ref.digest(p))
    ref.write_json(out/'locks.json',manifest)
    print('ranking locks',ref.digest(out/'locks.json'))
    states=[]
    for j,sha in enumerate(manifest['folds']):
        p=folder/f'{j}.pt'
        assert ref.digest(p)==sha
        states.append(load(p))
    return states

@torch.no_grad()
def run():
    init()
    out=OUT/'world';out.mkdir(exist_ok=True)
    states=seal(out)
    a,target=outcomes()
    folds=[];deleted=[];err=0.;t=time.time()
    for j,s in enumerate(states):
        n,W=ref.samples(a,j)
        h,r=E.full_replay(load(blind/'large_PRIVATE'/f'o{j}_PRIVATE.pt'),target)
        v,c,e=E.calc(s,W,h,r)
        err=max(e,err)
        folds.append((n,v,c))
        deleted.append(delete_gain(s,delete_weights(a,j,n),h-r))
        print('world verified',j,round(time.time()-t,1))
    calibrated=[LABEL[k]+'_calibrated' for k in KINDS]
    raw=[LABEL[k]+'_raw' for k in KINDS]
    families={'main_vs_calibrated':(MAIN,calibrated),'equal_calibration':('V_only_calibrated',calibrated),
              'raw_values':('V_only',raw)}
    extra=[(key,k) for key,methods in families.values() for k in methods]+list(zip(calibrated,raw))
    checks,data=report(folds,deleted,out,families,extra)
    checks.update(locked=ref.digest(out/'locks.json'),max_quota_error=err,backbones=len(KINDS),refits=15*3*len(KINDS))
    mark(out,['freeze.py','wm_fit.py','wm_circuit.py','wm_adapt.py','metrics.py','world_compare.py'],checks)
if __name__=='__main__':run()
