"""Run the pinned B-task NCDSSM and export only keyed blind moments to the private run."""
from pathlib import Path
import hashlib
import json
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
REVISION = HERE.parent / 'bhb_sparse_readout_20261204'
sys.path.insert(0, str(REVISION))
import reference_adapter
import score_five as scoring

def main():
    torch.set_num_threads(1)
    folder = Path('tmp') / HERE.name
    folder.mkdir(parents=True, exist_ok=True)
    keys, data = scoring.sc.cat('inner_validation', 'B')
    moments, checksum = reference_adapter.reference(keys)
    assert checksum == '20d722709ab7172c5b8317dc81116cedecd5b562f22fa23894615eb49f72b76e'
    assert moments.shape == (len(keys), 2) and np.isfinite(moments).all() and (moments[:,1] > 0).all()
    archived = {scoring.casekey(row):row for row in json.loads(
        Path('tmp/bhb_five/NCDSSM-NL-B-pred_PRIVATE.json').read_bytes()) if row['arm']=='blind'}
    dist = np.ones_like(moments[:,:1]), moments[:,:1], moments[:,1:]
    scores = scoring.sc.score_dist(dist, data['y'])
    error = max(abs(crps - archived[scoring.casekey(row)]['crps']) for crps,row in zip(scores['crps'],keys))
    assert error < 2e-4
    raw = scoring.sc.ROOT/'inner_validation-B.npz'
    np.savez_compressed(folder/'blind_moments_PRIVATE.npz', moments=moments)
    info = dict(rows=len(keys), checkpoint_sha256=checksum, input_sha256=hashlib.sha256(raw.read_bytes()).hexdigest(),
                blind_reference_crps_max_abs_error=error)
    (folder/'reference.json').write_text(json.dumps(info, indent=2), encoding='utf8')
    print('Frozen blind reference recomputed for',len(keys),'validation rows.',flush=True)

if __name__ == '__main__':
    main()
