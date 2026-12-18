"""CPU-only synthetic invariance checks. No study files, CUDA, optimizer or fitted models."""
from io import BytesIO
from unittest.mock import patch

import numpy as np
import torch

import large
import large_model
import mtexpert
import nested


def compare(x, y):
    assert type(x) == type(y)
    if isinstance(x, dict):
        assert x.keys() == y.keys()
        for k in x:
            compare(x[k], y[k])
    elif isinstance(x, (tuple, list)):
        assert len(x) == len(y)
        for a, b in zip(x, y):
            compare(a, b)
    elif isinstance(x, torch.Tensor):
        assert torch.equal(x, y) and torch.isfinite(x).all()
    else:
        assert np.array_equal(x, y) and np.isfinite(x).all()


def synthetic_reader(q, people, folds, train, test):
    n = len(q)
    x = np.zeros((n, 5, 4), dtype=np.float32)
    x[:, :, 1] = np.arange(1, 6)
    x[:, :, 2] = np.arange(5)
    x[:, :, 0] = np.linspace(-1, 0, 5)
    ids = np.tile(np.arange(1, 6), (n, 1))
    y, panel = np.ones(n), np.ones((n, 3))
    y[test] = panel[test] = np.nan
    fields = dict(x=x, draw=ids, group=ids, person=people, fold=folds, q=q, y=y,
                  panel=panel, w=np.ones(n), natural=np.ones(n, bool), ix=np.arange(n),
                  fmask=np.ones((n, 4)), ftime=np.full((n, 4), .2), fval=np.ones((n, 4)))
    archive = BytesIO()
    np.savez(archive, **{t+"_"+k: v for t in "PAB" for k, v in fields.items()})
    archive.seek(0)
    with patch.object(large, "FULL", archive):
        data = large._data(train, test, torch.device("cpu"))
        tasks = large._load(archive)[0]
        for t in tasks.values():
            assert not t["q"][:, 0].any()
            compare(t["q"][:, 1:], q[:, 1:])
    large._load.cache_clear()
    tr, te = data[:2]
    assert "panel" not in te and "y" not in te and "q" not in tr["P"]
    assert all(not d["q"][:, 0].count_nonzero() for d in (te, tr["A"], tr["B"]))
    return data


def synthetic_gp(q, people, train, test):
    n = len(q)
    ev = np.tile(np.array([[1., 3., -.4], [3., 133., -.3], [4., 104., -.2],
                          [5., 20., -.1]]), (n, 1, 1))
    y, panel = np.linspace(1, 3, n), np.ones((n, 3))
    y[test] = panel[test] = np.nan
    source = dict(ev=ev, pid=people, draw=np.arange(n), q=q, y=y, panel=panel, w=np.ones(n))
    data = mtexpert._data(source, train, test, "cpu")
    tr, _, _, _, te, *_ = data
    assert not tr[4].count_nonzero() and not te[4].count_nonzero()
    assert torch.equal(te[5], torch.from_numpy(q[test, 1]*12))
    torch.testing.assert_close(tr[0][1::2, -1], torch.from_numpy(q[train, 2]*12).float())
    return data


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    torch.manual_seed(7)
    n = 194
    people = np.arange(n) % 132
    folds = (np.random.default_rng(20261217).permutation(132) % 5)[people]
    train, test = np.flatnonzero(folds > 1), np.flatnonzero(folds <= 1)
    q = np.stack([np.linspace(.7, 1., n), np.linspace(.01, .2, n), np.linspace(.1, .4, n)], 1)
    poisoned = q.copy()
    poisoned[:, 0] = np.resize([np.inf, np.nan, -1.e6], n)
    clean = nested.blind_query(q)
    compare(clean, nested.blind_query(poisoned))
    assert not clean[:, 0].any() and np.array_equal(clean[:, 1:], q[:, 1:])
    compare(synthetic_reader(q, people, folds, train, test),
            synthetic_reader(poisoned, people, folds, train, test))
    a = synthetic_gp(q, people, train, test)
    b = synthetic_gp(poisoned, people, train, test)
    compare(a, b)
    gp = mtexpert._MTGP().eval()
    compare(gp.value(*a[4:]), gp.value(*b[4:]))
    assert mtexpert._history([], poisoned[0])[1] == 0
    reader = large_model.Model("main").eval()
    z = torch.randn(n, 224)
    meta = torch.randn(n, 6)
    counts = torch.ones(n)
    def law(query):
        return reader.joint(z, meta, counts, torch.tensor(query, dtype=torch.float32))
    compare(law(q), law(poisoned))
    compare(law(q), law(clean))
    control = q.copy()
    control[:, 1] /= 2
    assert not torch.equal(law(q)[1], law(control)[1])
    print("PASS: synthetic reader and MTGP inputs, target masking, panel timing, predictions")


if __name__ == "__main__":
    main()
