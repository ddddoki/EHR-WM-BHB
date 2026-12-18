"""Local staging for the authorized original natural BHB cohort. No forecast cache is used."""
from pathlib import Path
import sys,json,hashlib
import numpy as np
base=Path(sys.argv[1]) if len(sys.argv)>1 else Path.cwd().parent
wm=base/'veriworld_wm_20261217_v1/input_PRIVATE.npz'
a=np.load(wm)
raw=np.load(base/'bhb_large_pretrain_20261204/train-B.npz')
meta=np.load(base/'bhb_sparse_routing5_20261204/train-B-meta_PRIVATE.npz')
outer=np.load(base/'bhb_fixed_risk_five_20261204/outer-B-input_PRIVATE.npz')
ix=np.flatnonzero(meta['natural'])
den=lambda x,d:np.array([len(np.unique(di[xi[:,1]>0])) for di,xi in zip(d,x)])
density=np.r_[den(outer['x'],outer['draw']),den(raw['x'][ix],meta['draw'][ix])]
assert np.allclose(np.vstack((outer['q'],raw['q'][ix])),a['q'])
assert len(density)==194 and len(set(a['pid']))==132 and len(set(a['draw']))==135
assert np.allclose(np.bincount(a['pid'],weights=a['w']),1.)
assert np.array_equal(a['fold'],(np.random.default_rng(20261217).permutation(132)%5)[a['pid']])
np.save('density_PRIVATE.npy',density)
print('density OK',hashlib.sha256(wm.read_bytes()).hexdigest())
for subset in [raw,meta,outer,np.load(base/'bhb_large_pretrain_20261204/train-P.npz'),np.load(base/'bhb_sparse_routing5_20261204/train-P-meta_PRIVATE.npz')]:
    print({k:subset[k].shape for k in subset.files if not subset[k].dtype.hasobject})

