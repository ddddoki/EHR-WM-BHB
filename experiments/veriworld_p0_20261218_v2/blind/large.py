"""Nested refit of the four-layer, 224-wide sparse joint reader.

The joint reader and losses in large_model.py come from the main branch of
bhb_sparse_routing5_20261204 and bhb_large_pretrain_20261204. Refit the
event transforms and random masking schedule within every training subset.
Use one stochastic view per training row by default, independent of free VRAM.
"""
import copy
from functools import lru_cache
import json
import math
import os
from pathlib import Path
import time

import numpy as np
import torch
from torch import nn
from large_model import Model, mlp, preloss, sup

from nested import blind_query, original
FULL = original / "full_PRIVATE.npz"


@lru_cache(maxsize=1)
def _load(path):
    with np.load(path, allow_pickle=False) as src:
        tasks = {t: {k[2:]: src[k] for k in src.files if k.startswith(t + "_")}
                 for t in "PAB"}
    # Mask before any task-specific operations, including auxiliary A and rehearsal.
    for task in tasks.values():
        if "q" in task:
            task["q"] = blind_query(task["q"])
    B = tasks["B"]
    ix = B["ix"]
    order = np.flatnonzero(ix >= 0)
    order = order[np.argsort(ix[order])]
    np.testing.assert_array_equal(ix[order], np.arange(194))
    people, folds = B["person"][order], B["fold"][order]
    np.testing.assert_array_equal(np.unique(people), np.arange(132))
    expected = np.random.default_rng(20261217).permutation(132) % 5
    np.testing.assert_array_equal(folds, expected[people])
    if not B["natural"][order].all():
        raise ValueError("Unexpected non-natural evaluation record")
    for t, task in tasks.items():
        pid = task["person"]
        main = pid < 132
        if np.any(pid < 0) or np.any(task["fold"][~main] != -1):
            raise ValueError("Unmapped patient in " + t)
        np.testing.assert_array_equal(task["fold"][main], expected[pid[main]])
    return tasks, order, people, folds


def _check_idx(idx, folds):
    if torch.is_tensor(idx):
        idx = idx.detach().cpu().numpy()
    ix = np.asarray(idx)
    if ix.ndim != 1 or ix.dtype.kind not in "iu" or not len(ix):
        raise ValueError("Pass a nonempty vector of global window indices")
    if np.any(ix < 0) or np.any(ix >= len(folds)):
        raise IndexError("Global window index out of range")
    wanted = np.unique(folds[ix])
    if not np.array_equal(np.sort(ix), np.flatnonzero(np.isin(folds, wanted))):
        raise ValueError("Expected whole folds without duplicates")
    return ix.astype(np.int64), wanted


def _subset(d, rows, device, keys):
    return {k: torch.as_tensor(d[k][rows], device=device,
                               dtype=torch.int16 if k in ("draw", "group") else torch.float32)
            for k in keys}


def _data(train_idx, eval_idx, device):
    tasks, order, people, folds = _load(FULL)
    tr, train_folds = _check_idx(train_idx, folds)
    ev, eval_folds = _check_idx(eval_idx, folds)
    if len(train_folds) not in (3, 4) or len(eval_folds) not in (1, 2):
        raise ValueError("Use 3 or 4 training folds and 1 or 2 evaluation folds")
    if np.intersect1d(train_folds, eval_folds).size:
        raise ValueError("Training and evaluation folds overlap")
    train = {}
    common = ("x", "group", "draw")
    for t, d in tasks.items():
        pid = d["person"]
        keep = (pid >= 132) | np.isin(pid, people[tr])
        if np.any(np.isin(pid[keep], people[ev])):
            raise ValueError("Patient overlap in task " + t)
        keys = common + ("w",) + (("fval", "ftime", "fmask") if t == "P" else ("q", "y", "panel"))
        train[t] = _subset(d, keep, device, keys)
        train[t]["w"] /= train[t]["w"].mean()
        if t == "B":
            # Cap at 1, 2, or all report groups using training data only.
            count = d["group"][keep & d["natural"]].max(axis=1)
            if not len(count):
                raise ValueError("No natural B windows for fitting the masking distribution")
            thresholds = (float(np.mean(count <= 1)), float(np.mean(count <= 2)))
    test = _subset(tasks["B"], order[ev], device, common + ("q",))
    x = train["P"]["x"]
    values = [x[:, :, 2][x[:, :, 1] == j] for j in range(1, 6)]
    if any(v.numel() == 0 for v in values):
        raise ValueError("Missing channel in P training data")
    mu = torch.stack([v.mean() for v in values])
    sd = torch.stack([v.std(unbiased=False).clamp_min(.05) for v in values])
    for d in [*train.values(), test]:
        x = d["x"]
        idx = (x[:, :, 1].long() - 1).clamp(0, 4)
        x[:, :, 2] = torch.where(x[:, :, 1] > 0, (x[:, :, 2] - mu[idx]) / sd[idx], 0)
        if "panel" in d:
            d["panel"] = (d["panel"] - mu[2:]) / sd[2:]
        if "fval" in d:
            j = [0, 2, 3, 4]
            d["fval"] = (d["fval"] - mu[j]) / sd[j]
    return train, test, mu[2:], sd[2:], thresholds


def _take(d, i):
    return {k: v[i] for k, v in d.items()}


def _run(net, tag, d, seed, epochs, bs, objective, smoke, teacher=None, extra=None,
         schedule=None, rehearse=None):
    device = d["x"].device
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    modules = [net] if extra is None else [net, extra]
    params = [p for module in modules for p in module.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=.00045, weight_decay=.01)
    n = len(d["x"])
    bs = min(bs, 6) if smoke else bs
    views = 1 if smoke else int(os.environ.get("LARGE_VIEWS", "1"))
    if views < 1:
        raise ValueError("LARGE_VIEWS must be positive")
    steps = math.ceil(n / bs) * epochs
    net.train()
    start = time.monotonic()
    for ep in ([0, 5] if tag == "B" else [0]) if smoke else range(epochs):
        if schedule is not None:
            schedule(ep)
        ids = rng.permutation(n)
        total = torch.zeros((), device=device)
        for j in range(0, 1 if smoke else n, bs):
            k = ep * math.ceil(n / bs) + j // bs
            lr = .00045 * min(1, (1 + k) / min(10, steps * .1)) * (.25 + .75 * (1 + math.cos(math.pi * k / steps)) / 2)
            for group in opt.param_groups:
                group["lr"] = lr
            ix = torch.as_tensor(ids[j:j + bs], device=device)
            b = _take(d, ix.repeat_interleave(views))
            opt.zero_grad(set_to_none=True)
            loss = (objective(b) * b["w"]).mean()
            loss.backward()
            grad = torch.nn.utils.clip_grad_norm_(params, 2., error_if_nonfinite=True)
            if smoke and not float(grad) > 0:
                raise RuntimeError("No gradient in " + tag)
            opt.step()
            total += loss.detach() * len(ix)
            if teacher is not None:
                with torch.no_grad():
                    for p, v in zip(teacher.parameters(), net.enc.parameters()):
                        p.lerp_(v, .015)
            if rehearse is not None and ep >= 5:
                rehearse(opt)
        avg = float(total) / (min(bs, n) if smoke else n)
        if not math.isfinite(avg):
            raise FloatingPointError("Non-finite objective in " + tag)
        if smoke or ep == 0 or ep + 1 == epochs:
            print(json.dumps(dict(kind="large_fit", task=tag, epoch=ep+1, seed=seed,
                                  views=views, rows=n, loss=avg, seconds=time.monotonic()-start)), flush=True)


def train_large(train_idx, eval_idx, seed, smoke=False):
    """Return ((w, xm, L, m, beta, sy), panel, mu, sd) in eval_idx order.

    w are probabilities, not logits. For each state k and iid standard
    normals z in R^3 and u in R, panel = xm[k] + L @ z, log(BHB) =
    m[k] + beta @ z + sy*u. L, beta and sy are shared within a record.
    The returned panel is None. Simulated panels use the standardized scale.
    No evaluation outcomes are copied to the training or inference device.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    seed = int(seed)
    train, test, mu, sd, thresholds = _data(train_idx, eval_idx, device)
    a, b = train["A"], train["B"]
    torch.manual_seed(seed)
    net = Model("main").to(device)
    if sum(p.numel() for p in net.parameters()) != 2505094:
        raise RuntimeError("Reader architecture mismatch")
    teacher = copy.deepcopy(net.enc).eval().requires_grad_(False)
    aux = nn.ModuleDict(dict(pred=mlp(net.d, net.d, net.d), rec=nn.Linear(net.d, 1),
                             future=mlp(net.d+5, net.d, 2))).to(device)
    _run(net, "P", train["P"], seed+11, 10, 128,
         lambda d: preloss(net, teacher, aux, d, thresholds), smoke, teacher=teacher, extra=aux)
    del teacher, aux
    enc = net.enc.state_dict()
    torch.manual_seed(seed)
    net = Model("main").to(device)
    net.enc.load_state_dict(enc)
    del enc
    for blk in net.enc.blocks[:3]:
        blk.requires_grad_(False)
    _run(net, "A", a, seed+31, 14, 96, lambda d: sup(net, d, "A"), smoke)
    anchor = copy.deepcopy(net).eval().requires_grad_(False)

    def schedule(ep):
        net.enc.requires_grad_(ep >= 5)
        for blk in net.enc.blocks[:3]:
            blk.requires_grad_(False)
        net.router.requires_grad_(ep >= 5)
        net.pop.requires_grad_(ep >= 5)

    def rehearse(opt):
        bb = _take(a, torch.randint(len(a["x"]), (6 if smoke else 96,), device=device))
        opt.zero_grad(set_to_none=True)
        loss = .25 * (sup(net, bb, "A") * bb["w"]).mean()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 2., error_if_nonfinite=True)
        opt.step()

    _run(net, "B", b, seed+71, 22, 96,
         lambda d: sup(net, d, "B", None if net.pop.requires_grad else anchor),
         smoke, schedule=schedule, rehearse=rehearse)
    net.eval()
    with torch.no_grad():
        panel = None  # Held-out panels enter only through joint.full_replay.
        z, meta, n = net.encode(test)
        p = net.joint(z[:, 0], meta, n, test["q"])
        if not all(torch.isfinite(v).all() for v in p):
            raise FloatingPointError("Non-finite held-out parameters")
    return p, panel, mu, sd

