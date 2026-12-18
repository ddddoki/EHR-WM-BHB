"""Split-local MTGP expert for the 194-window BHB benchmark.

This matches the shared-pool legacy/crossfit.py protocol. The distinct 279-view,
one-seed archival fit is not its comparator. No fitted state or score cache is
loaded. A fit excludes all rows outside tr. Only histories and conditional query
times are used to score te. The requested future BHB draw time is assumed given.
The original implementation uses release time for revealed training examples
and panel draw time for the analytic value query. Both conventions are retained.
"""
from pathlib import Path
import math
import numpy as np
import torch
from torch import nn

SOURCE = Path(__file__).resolve().parent.parent / "veriworld_wm_20261217_v1" / "input_PRIVATE.npz"
SEEDS = (1204, 4921, 7351)
BATCH = 16


def _check_indices(a, tr, te):
    tr, te = np.asarray(tr), np.asarray(te)
    for ind in (tr, te):
        if (ind.ndim != 1 or ind.dtype.kind not in "iu" or len(ind) == 0
                or len(np.unique(ind)) != len(ind) or ind.min() < 0 or ind.max() >= 194):
            raise ValueError("Expected nonempty unique global integer indices in [0,194).")
    # Canonical training order provides the same seeded minibatches in either
    # direction of a held-out fold pair. Preserve caller's order in te.
    tr = np.sort(tr)
    for key in ("pid", "draw"):
        ids = a[key]
        if (len(ids) != 194 or np.intersect1d(ids[tr], ids[te]).size
                or not np.array_equal(np.flatnonzero(np.isin(ids, ids[tr])), tr)):
            raise ValueError("Training requires whole patients and disjoint patient/draw IDs.")
    return tr, te


def _history(ev, q):
    # Flatten in timestamp/channel order, as in the reference raw_batch + nonzero.
    events = sorted((float(t * 72), int(ch) - 1, float(x)) for ch, x, t in ev if ch)
    if len({(t, c) for t, c, _ in events}) != len(events):
        raise ValueError("Repeated historical channel at the same timestamp.")
    if any(j not in (0, 2, 3, 4) or not -72.072 <= t <= 0 for t, j, _ in events):
        raise ValueError("Invalid history or visible recent BHB.")
    end, ps, c = map(float, q * 12)
    if not 0 < ps <= c + 1e-8 or not c < end <= 12 + 1e-8:
        raise ValueError("Invalid query chronology.")
    return events, end, ps, c


def _pack(rows, mu, sd, device, dtype):
    shape = (len(rows), max(1, max(len(r[0]) for r in rows)))
    chan = np.zeros(shape, np.int64)
    tm, obs, valid = np.zeros((3, *shape))
    for i, (events, *_) in enumerate(rows):
        for n, (t, j, x) in enumerate(events):
            tm[i, n] = t
            chan[i, n] = j
            obs[i, n] = (x - mu[j]) / sd[j]
            valid[i, n] = 1.
    put = lambda x: torch.as_tensor(x, dtype=dtype, device=device)
    return (put(tm), torch.as_tensor(chan, dtype=torch.long, device=device),
            put(obs), put(valid), put([r[1] for r in rows]), put([r[2] for r in rows]))


def _data(a, tr, te, device):
    tr, te = _check_indices(a, tr, te)
    ev, q = a["ev"], a["q"]
    histories = [_history(ev[i], q[i]) for i in tr]
    hidden = [_history(ev[i], q[i]) for i in te]
    # Only training windows receive panel values and outcomes.
    labels, panels, w = a["y"][tr], a["panel"][tr], a["w"][tr]
    columns = [[] for _ in range(5)]
    both = []
    for row, y, panel in zip(histories, labels, panels, strict=True):
        events, end, ps, c = row
        for _, j, value in events:
            columns[j].append(value)
        columns[1].append(np.log(y))
        received = events + [(c, j, x) for j, x in enumerate(panel, start=2)]
        both.extend((row, (received, end, ps, c)))
    if min(map(len, columns)) < 2:
        raise ValueError("Insufficient calibration data.")
    mu = np.array([np.mean(v) for v in columns])
    sd = np.array([max(.1, np.std(v)) for v in columns])
    if not np.all(np.isfinite(mu + sd)):
        raise ValueError("Nonfinite training moments.")
    y = np.repeat([(math.log(x) - mu[1]) / sd[1] for x in labels], 2)
    w = np.repeat(w, 2)
    put = lambda x: torch.as_tensor(x, device=device, dtype=torch.float32)
    return (_pack(both, mu, sd, device, torch.float32), put(y), put(w / w.mean()),
            np.asarray([len(r[0]) for r in both]), _pack(hidden, mu, sd, device, torch.float64),
            float(mu[1]), float(sd[1]))


class _MTGP(nn.Module):
    def __init__(self):
        super().__init__()
        self.factor = nn.Parameter(torch.eye(5, dtype=torch.float32) + .05 * torch.ones(5, 5, dtype=torch.float32))
        self.bias = nn.Parameter(torch.zeros(5, dtype=torch.float32))
        self.raw_noise = nn.Parameter(torch.full((5,), -1., dtype=torch.float32))
        self.log_length = nn.Parameter(torch.tensor(2., dtype=torch.float32))

    def forward(self, time, j, obs, valid, query):
        B = self.factor @ self.factor.T
        ell = self.log_length.clamp(-1, 5).exp()
        K = B[j[:, :, None], j[:, None, :]] * (-(time[:, :, None] - time[:, None, :]).abs() / ell).exp()
        K = K * valid[:, :, None] * valid[:, None, :] + torch.diag_embed(self.raw_noise.exp()[j] + .002)
        cross = B[1, j] * (-(time - query[:, None]).abs() / ell).exp() * valid
        alpha = torch.cholesky_solve(cross[:, :, None], torch.linalg.cholesky(K)).squeeze(-1)
        mean = self.bias[1] + (alpha * (obs - self.bias[j]) * valid).sum(-1)
        v = B[1, 1] + self.raw_noise[1].exp() + .002 - (alpha * cross).sum(-1)
        return mean, v.clamp_min(.001).sqrt()

    @torch.no_grad()
    def value(self, hidden, mu_y, sd_y):
        # Batched double-precision version of gp_joint + report_value.
        t, j, z, valid, end, ps = hidden
        B = self.factor.double() @ self.factor.double().T
        bias = self.bias.double()
        noise = self.raw_noise.double().exp() + .002
        ell = self.log_length.double().clamp(-1, 5).exp()
        h = torch.tensor([2, 3, 4, 1], device=t.device, dtype=torch.long)
        tt = torch.stack((ps, ps, ps, end), dim=1)
        C = B[h[:, None], h[None, :]] * (-(tt[:, :, None] - tt[:, None, :]).abs() / ell).exp()
        C = C + torch.diag(noise[h])
        K = B[j[:, :, None], j[:, None, :]] * (-(t[:, :, None] - t[:, None, :]).abs() / ell).exp()
        K = K * valid[:, :, None] * valid[:, None, :] + torch.diag_embed(noise[j])
        cross = B[j[:, :, None], h] * (-(t[:, :, None] - tt[:, None, :]).abs() / ell).exp() * valid[:, :, None]
        sol = torch.cholesky_solve(cross, torch.linalg.cholesky(K))
        mean = mu_y + sd_y * (bias[1] + (sol[:, :, 3] * (z - bias[j]) * valid).sum(1))
        C = C - cross.transpose(1, 2) @ sol
        # The Schur complement is invariant to scaling the three panel channels.
        v = C[:, 3, 3] * sd_y ** 2
        decrease = C[:, 3:4, :3] @ torch.linalg.solve(C[:, :3, :3], C[:, :3, 3:4])
        cond = v - decrease[:, 0, 0] * sd_y ** 2
        ndtr = torch.special.ndtr
        return 2 * (mean + .5 * v).exp() * (ndtr(-(cond / 2).sqrt()) - ndtr(-(v / 2).sqrt()))


def _fit(data, seed, smoke=False):
    train, y, w, lengths, _, _, _ = data
    # The initialization is constant. The only random draw is the legacy NumPy
    # permutation, so this fit does not consume its caller's torch RNG state.
    net = _MTGP().to(y.device)
    opt = torch.optim.AdamW(net.parameters(), lr=.003, weight_decay=.0001)
    rng = np.random.default_rng(seed)
    for _ in range(1 if smoke else 8):
        ix = rng.permutation(len(y))
        for start in range(0, len(ix), BATCH):
            ids = ix[start:start + BATCH]
            n = max(1, int(lengths[ids].max()))
            b = torch.as_tensor(ids, device=y.device, dtype=torch.long)
            m, s = net(*(u[b, :n] for u in train[:4]), train[4][b])
            loss = ((.5 * ((y[b] - m) / s).square() + s.log()) * w[b]).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            norm = nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
            if smoke and (not torch.isfinite(loss) or not norm > 0 or
                          any(p.grad is None or p.grad.device != y.device for p in net.parameters())):
                raise RuntimeError("MTGP gradient smoke check failed.")
            opt.step()
            if smoke:
                return net.eval()
    return net.eval()


def mt_scores(tr, te, smoke=False):
    """Refit on complete patient blocks tr and return a CUDA float64 vector in te order.

    smoke=True runs a single training step on one seed solely for a pipeline check.
    Do not use smoke results as estimates. Reuse the full vector across budgets.
    """
    with np.load(SOURCE, allow_pickle=False) as a, torch.enable_grad(), torch.autocast("cuda", enabled=False):
        data = _data(a, tr, te, "cuda")
        scores = [_fit(data, seed, smoke).value(*data[4:]) for seed in (SEEDS[:1] if smoke else SEEDS)]
    value = torch.stack(scores).mean(0)
    if (not value.is_cuda or value.dtype != torch.double or value.shape != (len(te),)
            or not torch.isfinite(value).all() or value.min() < -1e-12):
        raise RuntimeError("Invalid MTGP value vector.")
    return value

