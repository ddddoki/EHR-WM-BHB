from pathlib import Path
import numpy as np
p=Path('tmp/bhb_m3_boundary_20261207')
z=np.load(p/'outer_blind_PRIVATE.npz')
k=np.load(p/'scores_PRIVATE.npz')
a=np.load('tmp/bhb_fixed_three_prior_20261205/outer-fixed_PRIVATE.npz')
assert np.allclose(a['policy'],k['M3'])
pid=z['person'].astype(int)
assert set(pid)==set(range(30))
assert np.allclose(np.bincount(pid,weights=z['weight']),1/30)
np.savez_compressed(Path(__file__).with_name('reference_PRIVATE.npz'),pid=pid,w=z['weight'],**{j:k[j] for j in ('M3','MTGP','evidence','EIG-Cost','EDDI','OracleImitator')})

import torch
ck=torch.load(p/'revision_PRIVATE.pt',map_location='cpu',weights_only=True)
np.savez_compressed(Path(__file__).with_name('frozenref_PRIVATE.npz'),x=ck['features'].numpy(),w=ck['weight'].numpy(),alpha=ck['alpha'].numpy())
