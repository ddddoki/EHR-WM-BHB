"""BHB joint selector with family-specific feature removal before any ridge fit."""
from dataclasses import dataclass

import torch
from torch.nn.functional import pad


BUDGETS = (10, 25, 50, 75)
ABLATIONS = {
    # Each entry controls simulation and GP availability, respectively.
    "full": (True, True),
    "no_sim": (False, True),
    "no_gp": (True, False),
    "neither": (False, False),
}
HISTORY = "age available glu gap bc rare lnn"
SIM_INPUTS = {"V", "MI", "conf"}
HORIZON_INPUTS = {"ell", "lag", "prop", "freshness", "bridge6"}
OUTCOMES = {"delta", "A", "blind", "read", "panel", "y"}
BASE = "wt pt ta density delay lnn age available stale rare glu gap bc disp explain spread iqr med risk entropy u"


def extract(pack, extra, ev, query, wt, blind):
    """Only panel times enter the blind feature extractor. No targets or panels."""
    x = {k: pack["x"][k] for k in "V MI iqr med u risk entropy density".split()}
    if query.shape != (len(wt), 2 if blind else 3):
        raise ValueError("Blind feature extraction accepts exactly two panel times")
    times = (query * 43200.).round().T / 3600.
    pt, ta = times[-2:]

    def last(ch, fill):
        ok = ev[:, :, 0] == ch
        time = torch.where(ok, ev[:, :, 2] * 72, -100.)
        tt, idx = time.max(1)
        val = ev[:, :, 1].gather(1, idx[:, None])[:, 0]
        return (torch.where(tt >= -72.1, val, fill),
                torch.where(tt >= -72.1, -tt, 72.), ok.sum(1).double())

    glu, _, _ = last(1, 2.3)
    na, _, _ = last(3, 136.)
    cl, _, _ = last(4, 102.)
    bc, age, count = last(5, 17.)
    x.update(wt=wt, pt=pt, ta=ta, delay=ta-pt, glu=glu, bc=bc, gap=na-cl-bc,
             age=torch.log1p(age), available=(count > 0).double(),
             rare=(x["density"] == 1).double(), lnn=torch.log1p(x["density"]),
             stale=pt+age.clamp_max(12.))
    if not blind:
        h = times[0]
        r1 = -torch.expm1(-2*(pt+age.clamp_max(12.)+.5)/6.)
        r2 = torch.exp(-2*(h-pt)/6.)
        x.update(ell=h-ta, lag=h-pt, prop=(ta+.5)/(h+.5), freshness=(pt+.5)/(h+.5),
                 bridge6=r2*r1.square()/((r1+.25)*(1-r2*(1-r1)+.25)))
    means, explained, scales = [], [], []
    for g in pack["gs"]:
        w, m, sd = g["w"], g["m"], g["t"]
        means.append((w*m).sum(1))
        explained.append((w*(1-(g["s"]/sd).square())).sum(1))
        scales.append((w*sd).sum(1))
    x.update(disp=torch.stack(means).std(0), explain=torch.stack(explained).mean(0),
             spread=torch.stack(scales).mean(0), mt=extra["mt"],
             conf=x["V"]/(x["V"]+extra["dis"]+1.e-12))
    assert not (OUTCOMES & x.keys())
    assert not blind or not (HORIZON_INPUTS & x.keys())
    assert all(v.shape == wt.shape and v.isfinite().all() for v in x.values())
    return x


def merge(blocks):
    return {k: torch.cat([b[k] for b in blocks]) for k in blocks[0]}


def positive_median(x, w):
    use = (x > 0) & (w > 0)
    if not use.any():
        return x.new_tensor(1.)
    v, idx = x[use].sort()
    wt = w[use][idx]
    k = (wt.cumsum(0) < .5 * wt.sum()).long().sum().clamp_max(len(v)-1)
    return v[k].clamp_min(1.e-12)


def regress(x, z, names, w, y, penalty):
    # Preserve the batched arithmetic of selection_stability/stabilize.raw.
    keys = names.split()
    A, B = [torch.stack([r[k] for k in keys], -1) for r in (x, z)]
    W = w[None]
    mu = W @ A
    F = A[None] - mu[:, None]
    sd = (W[:, None, :] @ F.square()).squeeze(1).sqrt().clamp_min(1.e-9)
    T = F / sd[:, None]
    H = T.transpose(1, 2)*W[:, None, :]
    sol = torch.linalg.solve(H @ T + penalty*torch.eye(len(keys), device=w.device, dtype=w.dtype),
                             (H @ y).unsqueeze(2)).squeeze(2)/sd
    return ((W @ y)[:, None] + ((B[None]-mu[:, None])*sol[:, None]).sum(2))[0]


def family_inputs(block, sim, gp, blind):
    # Membership here controls both sides of every ridge and every residual base.
    keep = set(BASE.split())
    if not blind:
        keep.update(HORIZON_INPUTS)
    if sim:
        keep.update(SIM_INPUTS)
    if gp:
        keep.add("mt")
    return {key: block[key] for key in keep}


def transform(u, sim, gp, blind, tau, vm, mi):
    """Return the local and cross-regression covariates, filtered at their source."""
    a = dict(ps=u["pt"], sparse=u["lnn"], age=u["age"], delay=u["delay"],
             known=u["available"], var=u["disp"], spread=u["spread"], r2=u["explain"],
             iqr=u["iqr"], med=u["med"], risk=u["risk"], entropy=u["entropy"],
             glu=u["glu"], gap=u["gap"], bc=u["bc"])
    c = dict(pt=u["pt"], lnn=u["lnn"], disp=u["disp"], explain=u["explain"])
    if gp:
        raw = u["mt"].clamp_min(1.e-10)
        a.update(gp=raw, loggp=raw.log())
        c.update(mt=u["mt"], mtlog=u["mt"].clamp_min(1.e-12).log())
    if sim:
        v = u["V"].clamp_min(1.e-9)
        a.update(v=v, m=u["MI"].clamp_min(1.e-9), logv=v.log(), confidence=u["conf"])
        c.update(v=torch.log1p(u["V"]/vm), mi=torch.log1p(u["MI"].clamp_min(0)/mi),
                 conf=u["conf"])
    if not blind:
        aged = u["stale"].clamp_min(.05)
        gap, ell = u["lag"], u["ell"]
        r, q = -torch.expm1(-aged*2/6.), torch.exp(-gap*2/6.)
        a.update(tim=-ell, lag=-gap, h=-torch.log1p(ell), l=-torch.log1p(gap),
                 ratio=u["prop"], prop=u["freshness"], innovation=aged/(gap+aged),
                 novelty=r.square()*q/((.25+r)*(.25+1-q*(1-r))))
        h = 1/(1+ell/tau)
        c.update(h=h, t=torch.log1p(ell), l=torch.log1p(gap), ageint=h*torch.log1p(u["stale"]),
                 freshness=u["freshness"], bridge6=u["bridge6"])
        if sim:
            a["shrink"] = a["v"]/(ell+2)
            c["vh"] = c["v"]*h
    return a, c


@dataclass
class ExpertSet:
    values: torch.Tensor
    small: tuple
    broad: tuple
    gp: bool
    gate: torch.Tensor

    def ranked(self, W):
        # Weighted within-fold midranks are recalculated for each patient sample.
        q = (self.values * 1.e12).round()
        d = q[:, :, None] - q[:, None, :]
        pair = (d > 0).double() + .5*(d == 0).double()
        ranks = (W @ pair.flatten(0, 1).T).view(len(W), *q.shape)

        def avg(indices):
            total = ranks[:, indices[0]]
            for k in indices[1:]:
                total = total + ranks[:, k]
            return total / len(indices)

        experts = [avg(self.small), avg(self.broad)]
        if self.gp:
            experts.extend([ranks[:, -2], ranks[:, -1]])
        return torch.stack(experts, 1)


def fit(x, z, name, blind):
    if OUTCOMES & z.keys():
        raise ValueError("Forbidden evaluation input")
    sim, gp = ABLATIONS[name]
    d = x["delta"]
    x, z = [family_inputs(u, sim, gp, blind) for u in (x, z)]
    w = x["wt"]/x["wt"].sum()
    tau = positive_median(x["ell"], w) if not blind else None
    vm = positive_median(x["V"], w) if sim else None
    mi = positive_median(x["MI"], w) if sim else None
    (a, c), (t, f) = [transform(u, sim, gp, blind, tau, vm, mi) for u in (x, z)]

    def lin(u, v, names, target=d, penalty=2.):
        active = " ".join(k for k in names.split() if k in u)
        return regress(u, v, active, w, target, penalty)

    core = ("tim lag h l ps ratio prop innovation novelty gp loggp sparse age delay known "
            "v m logv shrink confidence var r2 iqr med")
    cross = "h t l pt lnn ageint freshness v mi vh mtlog mt conf disp explain bridge6"
    adjusted = "ps tim lag ratio age sparse delay iqr med confidence var r2 spread v m glu gap bc known risk entropy"
    x1 = "V iqr ell ta density entropy u"
    parts = [lin(a, t, core)]
    if sim:
        parts.append(lin(a, t, core, d-.5*x["V"])+.5*z["V"])
        parts.append(lin(x, z, x1, d-x["V"], 10.)+z["V"])
    else:
        # With no V base, offset would duplicate align. Keep one copy.
        parts.append(lin(x, z, x1, d, 10.))
    parts.append(lin(c, f, cross))
    small = tuple(range(len(parts)))
    parts.append(lin(a, t, core+" glu gap bc risk entropy"))
    broad = (len(parts)-1, len(parts)-2)
    if not blind:
        broad += (len(parts), len(parts)+1)
        parts.extend([z["prop"], -z["ell"]])
    if gp:
        parts.extend([t["gp"], t["gp"]+lin(a, t, adjusted, d-a["gp"], 4.)])

    pos = d.clamp_min(0.)
    rho = (w[None] @ pos).square()/(w[None] @ pos.square()).clamp_min(1.e-12)
    b = w.new_tensor(BUDGETS)/100
    p = torch.sigmoid((b-rho)/.12)
    if gp:
        m = torch.exp(-.5*((b-rho)/.115).square())
        gate = torch.stack([(1-m)*(1-p), (1-m)*p, m*(1-m), m.square()], 1)
    else:
        gate = torch.stack([1-p, p], 1)
    assert torch.allclose(gate.sum(1), torch.ones_like(b)) and (gate >= 0).all()
    values = torch.stack(parts)
    assert torch.isfinite(values).all()
    return ExpertSet(values, small, broad, gp, gate)


def controls(x, z, blind):
    if OUTCOMES & z.keys():
        raise ValueError("Forbidden evaluation input")
    w = x["wt"]/x["wt"].sum()
    timing = "pt ta delay" if blind else "pt ta delay ell lag prop freshness"
    scores = {"history_only": regress(x, z, HISTORY, w, x["delta"], 2.),
              "timing_only": regress(x, z, timing, w, x["delta"], 2.),
              "direct_V": z["V"], "direct_MI": z["MI"], "IQR": z["iqr"]}
    if not blind:
        scores["time_seconds"] = (-3600*z["ell"]).round()
    return scores


def grouped(x, w):
    """Strictly higher and tied mass at each window, matching fusion.grouped."""
    q = (x*1.e12).round().long()
    vals, order = torch.sort(q, dim=1, descending=True, stable=True)
    start = torch.ones_like(order)
    start[:, 1:] = (vals[:, 1:] != vals[:, :-1]).long()
    g = torch.empty_like(order).scatter_(1, order, start.cumsum(1)-1)
    mass = torch.zeros_like(w).scatter_add_(1, g, w)
    return (mass.cumsum(1)-mass).gather(1, g), mass.gather(1, g)


def frac(groups, budget):
    return ((budget-groups[0])/groups[1].clamp_min(1.e-20)).clamp(0, 1)


def tune_fixed(train, blind):
    """Best constant across all four budgets using only the four training blocks."""
    F, D, P = [], [], []
    for i, valid in enumerate(train):
        x = merge(train[:i] + train[i+1:])
        z = {k: v for k, v in valid.items() if k != "delta"}
        weights = z["wt"]
        expert = fit(x, z, "full", blind)
        F.append(expert.ranked((weights/weights.sum())[None])[0])
        D.append(valid["delta"])
        P.append(weights)
    length = max(map(len, P))

    def stack(rows):
        return torch.stack([pad(v, (0, length-v.shape[-1])) for v in rows])

    wt = stack(P)
    R = wt.sum(1)
    R = R/R.sum()
    W = wt/wt.sum(1, keepdim=True)
    C = wt.new_tensor([[i, j, k, 20-i-j-k] for i in range(21) for j in range(21-i)
                       for k in range(21-i-j)])/20
    assert len(C) == 1771
    U = wt.new_zeros(len(C))
    for X, d, w, r in zip(stack(F), stack(D), W, R):
        Z = C @ X
        A = grouped(Z, w.expand_as(Z))
        for h in BUDGETS:
            b = h/100
            U += r*((frac(A, b)-b) @ (w*d))/4
    ties = U >= U.max()-1.e-12
    pos = torch.where(ties, C.square().sum(1), 2.).argmin()
    return C[pos], float(U[pos]), int(ties.sum())
