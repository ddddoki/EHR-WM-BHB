"""CPU-only, synthetic checks. No patient data, training, or CUDA required."""
import math
import numpy as np
import torch
from marker_mt import TASKS, MarkerGP, extra_hist, history, moments, pack, partitions


def reference(net, hidden, i, mu, sd):
    """Unpadded NumPy conditional Gaussian using a full joint block matrix."""
    t, j, z, mask, end, pt = [v[i].numpy() for v in hidden]
    keep = mask > 0
    times = np.r_[t[keep], pt, pt, pt, end]
    ids = np.r_[j[keep], 0, 1, 2, net.target]
    a = net.factor.detach().numpy().astype(np.float64)
    noise = np.exp(net.raw_noise.detach().numpy().astype(np.float64)) + .002
    ell = math.exp(float(net.log_length.detach()))
    bias = net.bias.detach().numpy().astype(np.float64)
    kernel = (a @ a.T)[np.ix_(ids, ids)] * np.exp(-np.abs(np.subtract.outer(times, times)) / ell)
    kernel += np.diag(noise[ids])

    def var(n):
        return sd**2*(kernel[-1, -1]-kernel[-1, :n] @
                      np.linalg.solve(kernel[:n, :n], kernel[:n, -1]))

    n = int(keep.sum())
    mean = mu + sd*(bias[net.target]+kernel[-1, :n] @
                    np.linalg.solve(kernel[:n, :n], z[keep]-bias[ids[:n]]))
    v, cond = var(n), var(n+3)
    gain = math.exp(mean+.5*v)*(math.erf(math.sqrt(v)/2)-math.erf(math.sqrt(cond)/2))
    return gain, (mean-mu)/sd, math.sqrt(v)/sd


@torch.no_grad()
def check():
    torch.set_num_threads(1)
    tr, te = np.arange(28), np.arange(28, 44)
    for k in TASKS:
        parts = partitions(k, tr, te)
        ids = np.random.default_rng(20261218+k).permutation(len(tr)) % 3
        for f, (fit, held) in enumerate(parts[:3]):
            assert np.array_equal(fit, tr[ids != f])
            assert np.array_equal(held, tr[ids == f])
        assert np.array_equal(parts[3][0], tr) and np.array_equal(parts[3][1], te)

    raw = np.zeros((6, 202), dtype=np.float32)
    raw[:, 2:5] = np.array([480, 240, 300])/720
    raw[:, 5:9] = np.nan  # deliberately unreadable hidden panel and outcome
    raw[0, 10:14] = [1, 137., .5, .1]
    raw[0, 14:18] = [1, 139., .5, .1]
    raw[0, 18:22] = [2, 101., .5, .1]
    raw[0, 22:26] = [3, 17., .5, .1]
    raw[0, 26:30] = [3, 20., .125, .125]
    raw[1, 10:14] = [3, 18., 0., 0.]
    raw[1, 14:18] = [4, 180.1559, 0., 0.]
    raw[1, 18:22] = [5, .9, 0., 0.]
    raw[2, 10:14] = [2, 105., .5, .1]
    raw[2, 14:18] = [1, 134., .5, .1]
    raw[3, 10:14] = [4, 300., .5, .1]
    raw[4, 10:14] = [8, 1.45, 1., 0.]
    raw[4, 14:18] = [10, 2.2, .3, 0.]
    rr = np.arange(len(raw))
    h = history(raw, rr, 27)
    rd = dict(density=np.array([2, 1, 1, 1, 2, 0]), ta=h['reader_q'][:, 2],
              ell=h['reader_q'][:, 0]-h['reader_q'][:, 2])
    x = extra_hist(h, rd)
    assert x['age'][0] == np.log1p(9.) and x['bc'][0] == 20. and x['gap'][0] == 17.
    assert x['available'][5] == 0 and x['bc'][5] == 17. and x['gap'][5] == 17.
    assert np.allclose(x['glu'][1], math.log(10.))
    assert np.all(x['lag'] == 4.) and np.all(x['delay'] == 1.)
    assert np.isclose(h['obs'][4, 0], np.log(1.45))
    for bad, test in ((raw, 7), (raw, 4)):
        try:
            history(bad, rr, test)
        except ValueError:
            pass
        else:
            raise AssertionError('Strict-cohort history accepted an observed target')
    try:
        extra_hist(h, dict(rd, density=rd['density'][::-1]))
    except ValueError:
        pass
    else:
        raise AssertionError('Accepted shuffled cache')

    panels = np.tile([137., 104., 19.], (len(raw), 1))
    y = np.array([.9, 1., 1.25, 1.5, 2., 2.5])
    mu, sd, active, fallback = moments(h, y, panels, 7)
    assert not fallback and np.isclose(mu[7], np.log(np.r_[y, 1.45]).mean())
    train, n = pack(h, mu, sd, active, 'cpu', panels)
    assert np.array_equal(n[1::2], n[::2]+3)
    for i in range(len(raw)):
        r = 2*i+1
        cols = slice(n[r]-3, n[r])
        assert torch.equal(train[1][r, cols], torch.arange(3))
        assert (train[0][r, cols] == 5.).all() and train[5][r] == 4.
    hidden, _ = pack(h, mu, sd, active, 'cpu')
    assert np.all(hidden[0].numpy() <= 0.)
    net = MarkerGP(7)
    net.bias.copy_(torch.linspace(-.15, .2, 10))
    net.raw_noise.copy_(torch.linspace(-.5, -1.5, 10))
    actual = net.value(hidden, mu[7], sd[7]), *net(*hidden[:5])
    ref = np.array([reference(net, hidden, i, mu[7], sd[7]) for i in rr]).T
    err = np.max(abs(torch.stack(actual).numpy() - ref))
    assert err < 1.e-12 and np.all(ref[0] > 0)
    empty = history(np.zeros_like(raw) + np.r_[0., 0., raw[0, 2:5], np.zeros(197)], rr, 4)
    mu, sd, active, fallback = moments(empty, y, panels, 4)
    assert fallback == [0, 1, 2]
    hidden, _ = pack(empty, mu, sd, active, 'cpu')
    assert hidden[0].shape == (len(raw), 1)
    assert (MarkerGP(4).value(hidden, mu[4], sd[4]) > 0).all()
    print(f'Synthetic CPU checks passed. Maximum absolute GP discrepancy {err:.3g}.')


if __name__ == '__main__':
    check()

