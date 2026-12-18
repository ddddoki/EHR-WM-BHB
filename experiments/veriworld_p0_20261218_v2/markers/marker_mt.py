"""Aligned MTGP and pre-read features for eight non-BHB marker cohorts.

Run marker_jobs.sh on the private GPU host. The selector calls load_pair(k).
Each task has one row per patient by construction (cohorts.cpp). Three OOF
blocks use the original reader permutation and order. The final MTGP is fit
on the full training partition, without calibration or test panel/target values.
"""
import argparse
import gc
import hashlib
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
CASES = ROOT / 'veriworld_20261216_r2' / 'cases_PRIVATE.bin'
CACHE = ROOT / 'veriworld_p0_expand_20261218_v1'
WORK = HERE / 'mt_PRIVATE'
TASKS = (4, 8, 9, 24, 7, 28, 29, 27)
SEEDS = (1204, 4921, 7351)
EPOCHS = 8
# scan.cpp uses zero-based Na, Cl, HCO3, glucose, creatinine, K, urea,
# lactate, magnesium, phosphate, BHB. The binary history stores channel + 1.
# BHB subjects were screened out before these rows were formed.
N_CHANNELS = 10
READER = set('iqr med entropy u risk ta ell density V MI'.split())
EXTRA = set(('end pt delay lag glu bc gap age available rare lnn stale freshness '
             'prop bridge2 bridge6 bridge12 mt').split())


def log(event, **fields):
    print(json.dumps(dict(event=event, **fields), allow_nan=False), flush=True)


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def reader_paths(k):
    return CACHE / f'{k}_oof_PRIVATE.npz', CACHE / f'{k}_x_PRIVATE.npz'


def source(k):
    """Keep the original file memory-mapped. Access columns 5:9 only on fit rows."""
    require(k in TASKS, 'Unknown marker task')
    raw = np.memmap(CASES, dtype=np.float32, mode='r').reshape(-1, 202)
    task = raw[:, 0] == k
    tr, te = [np.flatnonzero(task & (raw[:, 1] == part)) for part in (0, 2)]
    entries = json.loads((CACHE / 'locked.json').read_bytes())['tasks']
    entry, = [v for v in entries if v['task'] == k and v['fit'] == 'oof']
    require((len(tr), len(te)) == (entry['n_fit'], entry['n']), 'Cohort size mismatch')
    return raw, tr, te


def partitions(k, tr, te):
    """Exactly the split generator and concatenation order of oof.py."""
    require(len(np.unique(np.r_[tr, te])) == len(tr) + len(te), 'Split overlap')
    fold = np.random.default_rng(20261218 + k).permutation(len(tr)) % 3
    parts = [(tr[fold != j], tr[fold == j]) for j in range(3)] + [(tr, te)]
    require(np.array_equal(np.sort(np.concatenate([p[1] for p in parts[:3]])), tr),
            'Bad OOF coverage')
    return parts


def cache_reader(k):
    out = []
    for is_train, path in zip((True, False), reader_paths(k)):
        with np.load(path, allow_pickle=False) as data:
            keys = READER | ({'blind', 'read'} if is_train else set())
            require(set(data.files) == keys, 'Unexpected reader schema')
            d = {key: np.asarray(data[key], dtype=np.float64) for key in keys}
        if is_train:
            d['delta'] = d.pop('blind') - d.pop('read')
        n = len(d['V'])
        require(all(v.shape == (n,) and np.isfinite(v).all() for v in d.values()),
                'Invalid reader inputs')
        out.append(d)
    return out


def history(raw, ids, k):
    """No labels or panel values. GP time is the release clock, in hours."""
    query = raw[ids, 2:5].astype(np.float64)
    q_min = np.rint(query * 720)
    end, pt, release = q_min.T
    require(np.all((0 < pt) & (pt <= release) & (release < end) & (end <= 720)),
            'Bad forecast chronology')
    require(np.max(np.abs(q_min - query * 720)) < 1.e-3, 'Expected minute grid')
    hist = raw[ids, 10:].reshape(-1, 48, 4)
    ch = hist[:, :, 0].astype(np.int64) - 1
    require(np.array_equal(ch + 1, hist[:, :, 0]) and ch.min() >= -1 and
            ch.max() < N_CHANNELS, 'Unexpected channel or BHB history')
    if k < 20:
        require(not (ch == k).any(), 'Visible target in strict cohort')
    observed = ch >= 0
    age = np.rint(hist[:, :, 2] * 4320)
    lag = np.rint(hist[:, :, 3] * 4320)
    require(np.all((age >= 0) & (lag >= 0) & (age + lag <= 4320)), 'Bad history chronology')
    # prepare.py counts distinct draw minutes among all retained events.
    sample_age = np.sort(np.where(observed, age + lag, -1), axis=1)
    density = ((sample_age[:, 1:] != sample_age[:, :-1]) &
               (sample_age[:, 1:] >= 0)).sum(1) + (sample_age[:, 0] >= 0)
    val = hist[:, :, 1].astype(np.float64)
    require(np.all(np.isfinite(val) & (val >= 0)), 'Invalid historical measurement')
    # Match BHB cohort.py: work in log mmol/L for glucose, log native units
    # for the forecast target, and native units for other channels. Average
    # duplicate values at identical release minute and channel AFTER transforms.
    transform = (ch == 3) | (ch == k % 20)
    observed &= ~transform | (val > 0)
    val[ch == 3] /= 18.01559
    val[transform & observed] = np.log(val[transform & observed])
    i, j = np.where(observed)
    key = (i * 4321 + (4320 - age[i, j].astype(np.int64))) * N_CHANNELS + ch[i, j]
    keys, pos, count = np.unique(key, return_inverse=True, return_counts=True)
    flat = np.bincount(pos.reshape(-1), weights=val[i, j]) / count
    row, offset = np.divmod(keys // N_CHANNELS, 4321)
    col = np.arange(len(row)) - np.repeat(np.cumsum(np.bincount(row, minlength=len(ids)))
                                         - np.bincount(row, minlength=len(ids)),
                                         np.bincount(row, minlength=len(ids)))
    mask = np.zeros_like(ch, dtype=bool)
    channel = np.zeros_like(ch)
    t, v = np.zeros((2, len(ids), 48))
    mask[row, col] = True
    channel[row, col] = keys % N_CHANNELS
    t[row, col] = (offset - 4320) / 60.
    v[row, col] = flat
    return dict(q=q_min / 60., reader_q=query * 12., density=density, time=t,
                ch=channel, obs=v, mask=mask)


def extra_hist(h, reader):
    """Time features match policy.py, preserving original reader ell/ta columns."""
    h0, _, ta0 = h['reader_q'].T
    density = h['density']
    require(np.array_equal(reader['density'], density) and
            np.allclose(reader['ta'], ta0, rtol=0., atol=1.e-10) and
            np.allclose(reader['ell'], h0 - ta0, rtol=0., atol=1.e-10),
            'Reader and reconstructed pre-report rows disagree')
    end, pt, ta = h['q'].T

    def last(c, fill):
        ok = h['mask'] & (h['ch'] == c)
        t = np.where(ok, h['time'], -100.)
        i = np.arange(len(t))
        j = t.argmax(axis=1)
        seen = ok[i, j]
        return (np.where(seen, h['obs'][i, j], fill), np.where(seen, -t[i, j], 72.),
                seen.astype(np.float64))
    glu = last(3, 2.3)[0]
    na = last(0, 136.)[0]
    cl = last(1, 102.)[0]
    bc, age, seen = last(2, 17.)
    stale = pt + np.minimum(age, 12.)
    x = dict(end=end, pt=pt, delay=ta-pt, lag=end-pt, glu=glu, bc=bc, gap=na-cl-bc,
             age=np.log1p(age), available=seen, rare=(density == 1).astype(np.float64),
             lnn=np.log1p(density), stale=stale, freshness=(pt+.5)/(end+.5), prop=(ta+.5)/(end+.5))
    for tau in (2, 6, 12):
        r1 = -np.expm1(-2 * (stale + .5) / tau)
        r2 = np.exp(-2 * (end - pt) / tau)
        x[f'bridge{tau}'] = r2*r1**2 / ((r1+.25) * (1-r2*(1-r1)+.25))
    return x


def moments(h, y, panel, target):
    """Fit-channel moments use only training histories and log training targets."""
    mu, sd = np.zeros(N_CHANNELS), np.ones(N_CHANNELS)
    active = np.zeros(N_CHANNELS, dtype=bool)
    fallback = []
    for c in range(N_CHANNELS):
        v = h['obs'][h['mask'] & (h['ch'] == c)]
        if c == target:
            v = np.r_[v, np.log(y)]
        if c < 3 and len(v) < 2:
            # The very small strict creatinine task may have no prior electrolyte.
            v = panel[:, c]
            fallback.append(c)
        if len(v) >= 2:
            active[c] = True
            mu[c], sd[c] = v.mean(), max(.1, v.std())
    require(np.all(np.isfinite(mu+sd)) and active[target] and active[:3].all(),
            'Invalid train-only moments')
    return mu, sd, active, fallback


def pack(h, mu, sd, active, device, panel=None):
    """Training: interleaved hidden and revealed. Scoring: only hidden."""
    c = h['ch']
    seen = h['mask'] & active[c]
    z = np.where(seen, (h['obs'] - mu[c]) / sd[c], 0.)
    # Compact the active history before appending the training panel.
    n = seen.sum(1)
    i, j = np.where(seen)
    p = seen.cumsum(1)[i, j] - 1
    train = panel is not None
    width = max(1, int(n.max()) + 3*train)
    tm, obs, valid = np.zeros((3, len(n), width))
    chan = np.zeros_like(tm, dtype=np.int64)
    tm[i, p], chan[i, p], obs[i, p], valid[i, p] = h['time'][i, j], c[i, j], z[i, j], 1.
    q = h['q']
    if train:
        tm, chan, obs, valid, q, n = (a.repeat(2, axis=0) for a in (tm, chan, obs, valid, q, n))
        pos = n[1::2, None] + np.arange(3)
        r = np.arange(1, len(n), 2)[:, None]
        tm[r, pos], chan[r, pos], valid[r, pos] = q[1::2, 2:3], np.arange(3), 1.
        obs[r, pos] = (panel - mu[:3]) / sd[:3]
        n[1::2] += 3
    dtype = torch.float32 if train else torch.float64
    put = lambda x: torch.as_tensor(x, dtype=dtype, device=device)
    arrays = (put(tm), torch.as_tensor(chan, dtype=torch.long, device=device),
              put(obs), put(valid), put(q[:, 0]), put(q[:, 1]))
    return arrays, n


class MarkerGP(nn.Module):
    """Exponential kernel and coregionalization of mtexpert.py, generalized to 10 labs."""
    def __init__(self, target):
        super().__init__()
        self.target = target
        self.factor = nn.Parameter(torch.eye(N_CHANNELS) + .05 * torch.ones(N_CHANNELS, N_CHANNELS))
        self.bias = nn.Parameter(torch.zeros(N_CHANNELS))
        self.raw_noise = nn.Parameter(torch.full((N_CHANNELS,), -1.))
        self.log_length = nn.Parameter(torch.tensor(2.))

    def parameters_at(self, time):
        a = self.factor.to(time)
        return (a @ a.T, self.bias.to(time), self.raw_noise.to(time).exp()+.002,
                self.log_length.to(time).clamp(-1., 5.).exp())

    @staticmethod
    def cov(B, ell, t, i, s, j):
        return B[i[:, :, None], j[:, None, :]] * (-(t[:, :, None] - s[:, None, :]).abs()/ell).exp()

    def forward(self, time, j, obs, valid, query):
        B, bias, noise, ell = self.parameters_at(time)
        k = self.target
        K = self.cov(B, ell, time, j, time, j)
        K = K * valid[:, :, None] * valid[:, None, :] + torch.diag_embed(noise[j])
        cross = B[k, j] * (-(time - query[:, None]).abs() / ell).exp() * valid
        alpha = torch.cholesky_solve(cross[:, :, None], torch.linalg.cholesky(K)).squeeze(-1)
        mean = bias[k] + (alpha * (obs - bias[j]) * valid).sum(-1)
        v = B[k, k] + noise[k] - (alpha * cross).sum(-1)
        return mean, v.clamp_min(.001).sqrt()

    @torch.no_grad()
    def value(self, hidden, mu_y, sd_y):
        # Fit the revealed copy at release; query the analytical panel at draw.
        # Only that panel's covariance is required; its values are never supplied.
        t, j, z, valid, end, pt = hidden
        B, bias, noise, ell = self.parameters_at(t)
        k = self.target
        h = j.new_tensor([0, 1, 2, k]).expand(len(t), -1)
        tt = torch.stack((pt, pt, pt, end), dim=1)
        C = self.cov(B, ell, tt, h, tt, h) + torch.diag_embed(noise[h])
        K = self.cov(B, ell, t, j, t, j)
        K = K * valid[:, :, None] * valid[:, None, :] + torch.diag_embed(noise[j])
        cross = self.cov(B, ell, t, j, tt, h) * valid[:, :, None]
        sol = torch.cholesky_solve(cross, torch.linalg.cholesky(K))
        mean = mu_y + sd_y * (bias[k] + (sol[:, :, 3] * (z-bias[j]) * valid).sum(1))
        C = C - cross.transpose(1, 2) @ sol
        v = C[:, 3, 3] * sd_y**2
        decrease = C[:, 3:4, :3] @ torch.linalg.solve(C[:, :3, :3], C[:, :3, 3:4])
        cond = v - decrease[:, 0, 0] * sd_y**2
        ndtr = torch.special.ndtr
        return 2 * (mean + .5*v).exp() * (ndtr(-(cond/2).sqrt()) - ndtr(-(v/2).sqrt()))



def gradient(net, inputs, y, lengths, ids, micro):
    for start in range(0, len(ids), micro):
        selection = ids[start:start+micro]
        ix = torch.as_tensor(selection, dtype=torch.long, device=y.device)
        n = max(1, int(lengths[selection].max()))
        mean, sd = net(*(v[ix, :n] for v in inputs[:4]), inputs[4][ix])
        # Both visibility variants have identical weight. Scale by logical
        # minibatch size even if the physical GPU batch was reduced on OOM.
        loss = (.5*((y[ix]-mean)/sd).square() + sd.log()).sum()/len(ids)
        loss.backward()


def fit(target, inputs, y, lengths, seed, batch, limit):
    net = MarkerGP(target).to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    rng = np.random.default_rng(seed)
    micro = min(limit, batch)
    steps = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(y))
        for start in range(0, len(y), batch):
            ids = order[start:start+batch]
            while True:
                opt.zero_grad(set_to_none=True)
                try:
                    gradient(net, inputs, y, lengths, ids, micro)
                    break
                except torch.cuda.OutOfMemoryError:
                    if micro <= 1:
                        raise
                    micro //= 2
                opt.zero_grad(set_to_none=True)
                gc.collect()
                torch.cuda.empty_cache()
                log('microbatch_reduced', micro=micro)
            norm = nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            if steps == 0:
                require(norm > 0 and all(p.grad is not None and p.grad.is_cuda
                                        for p in net.parameters()), 'GPU gradient probe failed')
            opt.step()
            steps += 1
    return net.eval(), micro, steps


@torch.no_grad()
def infer(net, hidden, mu, sd, width):
    result = []
    start = 0
    while start < len(hidden[0]):
        try:
            values = net.value(tuple(v[start:start+width] for v in hidden), mu, sd)
        except torch.cuda.OutOfMemoryError:
            if width <= 1:
                raise
            width //= 2
        else:
            result.append(values)
            start += len(values)
            continue
        gc.collect()
        torch.cuda.empty_cache()
    value = torch.cat(result)
    require(value.ndim == 1 and value.is_cuda and value.dtype == torch.float64 and
            torch.isfinite(value).all() and value.min() >= -1.e-12, 'Invalid MTGP scores')
    return value


def split_fit(raw, k, tr, te, reader, fold, micro):
    start = time.monotonic()
    require(not np.intersect1d(tr, te).size, 'In-sample MTGP scores requested')
    train_hist = history(raw, tr, k)
    hidden_hist = history(raw, te, k)
    out = extra_hist(hidden_hist, reader)
    panel = raw[tr, 5:8].astype(np.float64)
    y = raw[tr, 8].astype(np.float64)
    require(np.all(y > 0) and np.all(panel > 0) and np.isfinite(y).all() and
            np.isfinite(panel).all(), 'Invalid training targets')
    target = k % 20
    mu, sd, active, fallback = moments(train_hist, y, panel, target)
    inputs, lengths = pack(train_hist, mu, sd, active, 'cuda', panel)
    hidden, _ = pack(hidden_hist, mu, sd, active, 'cuda')
    y = torch.as_tensor(np.repeat((np.log(y)-mu[target])/sd[target], 2),
                        device='cuda', dtype=torch.float32)
    batch = 16 if k == 4 else 256
    log('fit_start', k=k, fold=fold, train=len(tr), scored=len(te), batch=batch)
    values = []
    total = 0
    for seed in SEEDS:
        net, micro, steps = fit(target, inputs, y, lengths, seed, batch, micro)
        values.append(infer(net, hidden, mu[target], sd[target], min(micro, 128)))
        total += steps
        log('seed_complete', k=k, fold=fold, seed=seed, steps=steps,
            seconds=round(time.monotonic()-start, 2))
    expected = EPOCHS * len(SEEDS) * math.ceil(2*len(tr)/batch)
    require(total == expected, 'Optimizer step count discrepancy')
    out['mt'] = torch.stack(values).mean(0).cpu().numpy()
    require(set(out) == EXTRA and all(v.shape == (len(te),) and np.isfinite(v).all()
                                      for v in out.values()), 'Invalid generated features')
    stats = dict(fold=fold, train=len(tr), scored=len(te), steps=total, batch=batch,
                 micro=micro, panel_fallback=fallback, active_channels=int(active.sum()),
                 seconds=round(time.monotonic()-start, 3))
    return out, stats


def artifacts(k):
    return WORK/f'{k}_mt_PRIVATE.npz', HERE/f'marker_mt_{k}.json'


def load_pair(k, device='cuda'):
    """OOF x with delta and fold, pre-read test z, shared unit patient weights.

    Merge recover.py's auxiliary outputs separately. No replay file is accessed.
    """
    path, summary = artifacts(k)
    spec = json.loads(summary.read_bytes())
    require(spec['task'] == k and spec['sha256'] == sha(path) and
            spec['reader_sha256'] == [sha(p) for p in reader_paths(k)], 'Stale MTGP or reader cache')
    x, z = cache_reader(k)
    counts = [v['scored'] for v in spec['splits']]
    require(len(counts) == 4 and sum(counts[:3]) == len(x['V']) and counts[-1] == len(z['V']),
            'Unexpected MTGP split sizes')
    with np.load(path, allow_pickle=False) as extras:
        require(set(extras.files) == EXTRA, 'Unexpected MTGP keys')
        n = len(x['V'])
        for key in EXTRA:
            a = extras[key]
            require(a.shape == (sum(counts),) and np.isfinite(a).all(), 'Bad feature')
            x[key], z[key] = a[:n], a[n:]
    x['fold'] = np.repeat(np.arange(3), counts[:3])
    for data in (x, z):
        data['wt'] = np.ones(len(data['V']))
        for key, arr in data.items():
            dtype = torch.long if key == 'fold' else torch.float64
            data[key] = torch.as_tensor(arr, dtype=dtype, device=device)
    return x, z


def run(k, micro, force=False):
    path, summary = artifacts(k)
    if not force and path.exists() and summary.exists():
        load_pair(k)
        log('existing_verified', k=k)
        return
    torch.cuda.reset_peak_memory_stats()
    start = time.monotonic()
    raw, tr, te = source(k)
    parts = partitions(k, tr, te)
    reader, test = cache_reader(k)
    require(len(reader['V']) == len(tr) and len(test['V']) == len(te), 'Reader size mismatch')
    blocks, splits = [], []
    start_ix = 0
    for j, (train, score) in enumerate(parts):
        if j == 3:
            rd = test
        else:
            rd = {key: val[start_ix:start_ix+len(score)] for key, val in reader.items()
                  if key in READER}
            start_ix += len(score)
        out, meta = split_fit(raw, k, train, score, rd, j if j < 3 else 'test', micro)
        blocks.append(out)
        splits.append(meta)
    require(start_ix == len(tr), 'Missing OOF rows')
    tmp = path.with_suffix('.part')
    with tmp.open('wb') as f:
        np.savez_compressed(f, **{key: np.concatenate([b[key] for b in blocks]) for key in EXTRA})
    tmp.replace(path)
    spec = dict(task=k, target=k % 20, splits=splits, seeds=SEEDS, epochs=EPOCHS,
                reader_sha256=[sha(p) for p in reader_paths(k)], sha256=sha(path),
                source_sha256=sha(Path(__file__)), steps=sum(d['steps'] for d in splits),
                peak_MiB=torch.cuda.max_memory_allocated()//2**20,
                seconds=round(time.monotonic()-start, 3))
    tmp = summary.with_suffix('.part')
    tmp.write_text(json.dumps(spec, indent=2, allow_nan=False))
    tmp.replace(summary)
    load_pair(k)
    log('task_complete', k=k, steps=spec['steps'], peak_MiB=spec['peak_MiB'], seconds=spec['seconds'])


if __name__ == '__main__':
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('tasks', nargs='+', type=int, choices=TASKS)
    parser.add_argument('--micro', type=int, default=256)
    parser.add_argument('--force', action='store_true')
    args = parser.parse_args()
    require(torch.cuda.is_available() and torch.cuda.device_count() == 1, 'Expose exactly one GPU')
    require(0 < args.micro <= 256, 'Use a positive microbatch no larger than 256')
    torch.cuda.set_per_process_memory_fraction(.055)
    torch.set_num_threads(1)
    torch.set_float32_matmul_precision('highest')
    WORK.mkdir(exist_ok=True, mode=0o700)
    log('start', device=torch.cuda.get_device_name(), torch=torch.__version__, tasks=args.tasks)
    for k in args.tasks:
        run(k, args.micro, args.force)
    log('complete')


