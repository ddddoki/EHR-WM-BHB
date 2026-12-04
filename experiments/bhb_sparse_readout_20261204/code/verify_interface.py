"""Exercise both public forecast routes with real, matched archived batches on the training node."""
import json
import sys
from pathlib import Path
import numpy as np
import torch
from selective import SelectiveBHBForecaster
from readout import SparseBHBReadout

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / 'bhb_sparse_routing5_20261204'))
import train as backbone
from model import arms


@torch.no_grad()
def check(seed, normalizer):
    base = backbone.Model('main').cuda()
    base.load_state_dict(backbone.load(f'{seed}-main-final'))
    head = SparseBHBReadout(normalizer['norm_mu'], normalizer['norm_sd']).double().cuda()
    head.load_state_dict(torch.load(HERE / f'{seed}-readout.pt', weights_only=True))
    net = SelectiveBHBForecaster(base, head).eval()
    errors = {}
    rebatched = {}
    for task, tag in [('A', 'updated'), ('B', 'reference')]:
        data = backbone.dataset('inner_validation-' + task, -1)
        with np.load(HERE / f'{seed}-{task}-{tag}_PRIVATE.npz') as results:
            def replay(idx):
                batch = backbone.take(data, idx)
                ref = None
                if task == 'B':
                    w, m, s = (results['blind_' + k][idx] for k in 'wms')
                    w = w / w.sum(axis=1, keepdims=True)
                    mu = (w * m).sum(axis=1)
                    sd = (w * (s**2 + (m - mu[:, None])**2)).sum(axis=1)**0.5
                    ref = mu, sd
                _, corrected = net(batch, task, reference=ref)
                blind, read, _ = arms(corrected, batch['panel'].double())
                err = 0.
                for name, dist in [('blind', blind), ('read', read if task == 'B' else blind)]:
                    for k, t in zip('wms', dist):
                        err = max(err, float(np.abs(t.cpu().numpy() - results[name+'_'+k][idx]).max()))
                return err
            n = len(data['x'])
            errors[task] = max(replay(slice(i, i+48)) for i in range(0, n, 48))
            assert errors[task] < 1e-4, (seed, task, errors[task])
            rebatched[task] = replay(np.linspace(0, n-1, 8, dtype=int))
    return {'seed': seed, 'all_rows_original_batch_max_error': errors, 'eight_rows_rebatched_bfloat16_max_error': rebatched}


if __name__ == '__main__':
    torch.set_float32_matmul_precision('highest')
    torch.set_num_threads(1)
    norm = json.loads((backbone.OLD/'cohort.json').read_text())
    audits = [check(seed, norm) for seed in backbone.SEEDS]
    (HERE/'interface-checks.json').write_text(json.dumps(audits, indent=2))
    print(audits)

