"""Project-specific data assembly. Run only in a restricted work directory."""
from pathlib import Path
import gzip, pickle, sys
import numpy as np
tmp = Path(sys.argv[1])
here = Path.cwd()
def read(name):
    with gzip.open(tmp/name,'rb') as file:return pickle.load(file)
def builddata():
    # Preassembled restricted archive. Only element 0 (training) and elements 2-3 (training stats) are used.
    a,_,mu,sd=read('bhb_five/cases_PRIVATE.pgz')
    del _
    ab=[r for r in a if r['task']=='B']
    tr=ab[::2]
    fields=('pid','win','target','mode')
    def key(r):return tuple(r[k] for k in fields)
    assert len(tr)==279 and len({r['pid'] for r in tr})==124
    for u,v in zip(tr,ab[1::2],strict=True):
        assert key(u)==key(v) and u['arm']=='blind' and v['arm']=='read'
        assert u['seq']+((u['c'],(None,None,*u['px'])),)==v['seq']
    outer=read('bhb_fixed_risk_five_20261204/outer-rows_PRIVATE.gz')['B']
    keys,yy=read('bhb_equal_pool_holdout_20261204/endpoints_PRIVATE.gz')
    assert [key(r) for r in outer]==[key(r) for r in keys]
    assert len(outer)==47 and all(r['mode']=='natural' for r in outer)
    assert not {r['pid'] for r in tr}&{r['pid'] for r in outer}
    ref=np.load(tmp/'veriworld_20261216_r1/reference_PRIVATE.npz')
    hist=np.load(tmp/'bhb_m3_boundary_20261207/outer_blind_PRIVATE.npz')
    assert np.array_equal(hist['person'],ref['pid']) and np.array_equal(hist['weight'],ref['w'])
    assert np.array_equal(hist['times'],np.array([[r['ps']]*3+[r['t']] for r in outer]))
    for idx,r in enumerate(outer):
        ev=[(t,k,x) for t,vals in r['seq'] for k,x in enumerate(vals) if x is not None]
        assert len(ev)==hist['n_events'][idx]
        if ev:assert np.array_equal(hist['events'][idx,:len(ev)],np.asarray(ev))
    def pack(rr):
        # Ordinal labels for weights, relative times, and observed history only.
        codes=[]
        for name in fields[:-1]:
            codes.append(np.unique([r[name] for r in rr],return_inverse=True)[1].ravel())
        mx=max(len(r['seq']) for r in rr)
        data=np.full((len(rr),mx,6),np.nan)
        for i,r in enumerate(rr):
            for j,(t,vs) in enumerate(r['seq']):
                assert t<=0
                data[i,j,:]=[t,*vs]
        return dict(seq=data,ordinals=np.stack(codes,axis=1),query=np.array([[r['ps'],r['c'],r['t']] for r in rr]))
    trn=pack(tr);test=pack(outer)
    assert np.array_equal(test['ordinals'][:,0],ref['pid'])
    assert len(np.unique(test['ordinals'][:,2]))==31
    np.savez_compressed(here/'train_PRIVATE.npz',**trn,mu=mu,sd=sd,y=[r['y'] for r in tr],px=[r['px'] for r in tr])
    np.savez_compressed(here/'outer_PRIVATE.npz',**test,w=ref['w'])
    np.savez_compressed(here/'outcomes_PRIVATE.npz',y=yy,px=[r['px'] for r in outer])
    print('Training views, outer windows, patients, draws, R1 alignment verified:',len(tr),len(outer),30,31)

if __name__=='__main__':builddata()
