"""Small CPU tests. No access to clinical data or private model files."""
import argparse
import ast
from pathlib import Path

import torch

import selector_ablation as model
from run_ablation import replay, rankings, sealed_digest


def block(n, blind, training):
    ev = torch.zeros(n, 7, 3)
    ev[:, :, 0] = torch.tensor([0, 1, 3, 4, 5, 1, 5])
    ev[:, :, 1:] = torch.rand(n, 7, 2)
    ev[:, :, 2] *= -1.
    ev[::2, (4, 6), 0] = 0
    query = (torch.rand(n, 3).sort(dim=1).values[:, [2, 0, 1]]*43000).floor()/43200
    w = torch.rand(n)+.1
    x = {k: torch.rand(n) for k in "V MI iqr med u risk entropy".split()}
    x["density"] = torch.randint(1, 6, (n,)).double()
    extra = {"dis": torch.rand(n), "mt": torch.rand(n)}
    gs = [dict(w=torch.rand(n, 4).softmax(1), m=torch.rand(n, 4),
               t=torch.rand(n, 4)+1, s=torch.rand(n, 4)) for _ in range(3)]
    z = model.extract(dict(x=x, gs=gs), extra, ev, query[:, 1:] if blind else query, w, blind)
    if training:
        z["delta"] = torch.randn(n)
    return z


def legacy(root):
    """Check unmodified reference functions without importing their CUDA runtimes."""
    files = {
        "veriworld_nested_upgrade_20261218_v1/cutoff.py": ["local"],
        "veriworld_nested_upgrade_20261218_v1/direction.py": ["_positive_median"],
        "veriworld_budget_adaptive_20261217_v1/train.py": ["vec"],
        "veriworld_selection_stability_20261218_v1/stabilize.py": ["raw", "pair", "tabulate"],
        "veriworld_budget_mechanism_20261218_v1/transfer.py": ["gate", "comps"],
    }
    env = dict(torch=torch, X1="V iqr ell ta density entropy u".split())
    for path, keys in files.items():
        tree = ast.parse((root/path).read_text(encoding="utf-8"))
        tree.body = [fn for fn in tree.body if isinstance(fn, ast.FunctionDef) and fn.name in keys]
        exec(compile(tree, path, "exec"), env)
    return env


def check(blind, reference):
    train = [block(11+i, blind, True) for i in range(4)]
    x = model.merge(train)
    z = block(10, blind, False)
    models = {k: model.fit(x, z, k, blind) for k in model.ABLATIONS}
    fixed, _, _ = model.tune_fixed(train, blind)
    state = dict(models=models, simple=model.controls(x, z, blind), fixed=fixed)
    assert len(sealed_digest(**state)) == 64
    assert len(models["full"].broad) == (2 if blind else 4)
    for name, (sim, gp) in model.ABLATIONS.items():
        forbidden = set()
        if not sim:
            forbidden.update(model.SIM_INPUTS)
        if not gp:
            forbidden.add("mt")
        if blind:
            forbidden.update(model.HORIZON_INPUTS)
        def poison(v):
            return dict(v, **{k: torch.full_like(v["wt"], float("nan")) for k in forbidden})
        result = model.fit(poison(x), poison(z), name, blind)
        assert torch.equal(models[name].values, result.values)
        assert torch.equal(models[name].gate, result.gate)
    for k in model.OUTCOMES:
        try:
            model.fit(x, dict(z, **{k: z["V"]}), "full", blind)
        except ValueError:
            continue
        raise AssertionError(k)

    w = z["wt"]
    W = torch.randint(0, 4, (32, len(w))).double()*w
    W[0] = w
    W = W/W.sum(1, keepdim=True)
    if reference:
        raw, m, p = reference["raw"](x, z, w.new_tensor(model.BUDGETS)/100)
        assert torch.equal(raw[0], models["full"].values)
        expected = reference["gate"](m, p)[0]
        assert torch.equal(expected, models["full"].gate)
        rr = reference["tabulate"](reference["pair"](raw[0], raw[0]), W)
        assert torch.equal(reference["comps"](rr), models["full"].ranked(W))
    h, s = torch.rand_like(w), torch.rand_like(w)
    result = replay(state, W, h, s, z["V"])
    assert result["quota_error"] < 1.e-12
    assert len(result["gains"]) == (14 if blind else 15)
    # Bootstrap scores must reflect changes in patient frequency.
    assert not torch.equal(dict(rankings(state, W))["full"][0], dict(rankings(state, W))["full"][1])
    print("Passed", "blind" if blind else "known", "reference" if reference else "synthetic")
    return state, W, h, s


def check_windows(state, hidden, shown):
    import numpy as np
    import window_sensitivity as ws
    # Five people with 3, 2, 2, 1 and 2 windows and a patient-stratified resample.
    idx = torch.tensor([0, 0, 0, 1, 1, 2, 2, 3, 4, 4])
    sampled = torch.randint(0, 5, (32, 5))
    counts = torch.zeros(32, 5).scatter_add_(1, sampled, torch.ones(32, 5))
    counts[0] = 1
    W = counts[:, idx]/torch.bincount(idx)[idx]/5
    U, total = ws.window_weights(W)
    torch.testing.assert_close(U, counts[:, idx]/counts[:, idx].sum(1, keepdims=True))
    result, error = ws.evaluate(state, W, U, hidden, shown)
    agg = {}
    ws.accumulate(agg, "mode", result, 5, total.numpy())
    for (quota, policy), a in result.items():
        base = 0 if quota == "patient" else 4
        assert np.allclose(a[:, :, base+1], [.10, .25, .5, .75])
        assert np.allclose(a[:, :, base], a[:, :, base+2])
        mixed = agg["mode", quota, policy]
        assert np.allclose(mixed[:, :, :4]/5, a[:, :, :4])
        assert np.allclose(mixed[:, :, 4:]/total.numpy()[:, None, None], a[:, :, 4:])
    print("Passed equal-window sensitivity", error)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--legacy-root", type=Path, help="Parent of the trusted historical source folders")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(1234)
    torch.set_default_dtype(torch.float64)
    for blind in (False, True):
        state, _, hidden, shown = check(blind, legacy(args.legacy_root) if args.legacy_root and not blind else None)
        check_windows(state, hidden, shown)
