"""Fit the two bounded read-only coefficients using patient-exclusive training predictions."""
import hashlib
import json

import numpy as np
from scipy.optimize import minimize
import torch

from branch import HERE, crps, design, mix, predict, transport
from data import OUT, SEEDS, counts, t, training, weights


def estimate(q, linear, constant, x, keys):
    w = t(weights(keys))
    lam = (8/counts(keys)["patients"])*(w @ q)
    def objective(a):
        params = t(a).requires_grad_()
        fraction = x @ params
        val = w @ (constant + linear*fraction + q*fraction.square()) + lam*(params-.5).square().sum()
        grad, = torch.autograd.grad(val,params)
        assert torch.isfinite(val) and torch.isfinite(grad).all()
        return val.item(), grad.cpu().numpy()
    result = minimize(objective,np.full(2,.5),jac=True,method="L-BFGS-B",bounds=[(0,1)]*2,
                      options={"ftol":1e-15,"gtol":1e-11,"maxiter":200})
    assert result.success,result.message
    return t(result.x)


def main():
    torch.set_num_threads(1)
    keys,y,fold,blind,read,laws = training()
    x = design(blind,read)
    pieces = []
    for prior,old in laws:
        alternative = transport(prior,blind,read)
        c0,c1 = crps(old,y),crps(alternative,y)
        half = crps(mix(old,alternative,torch.full_like(y,.5)),y)
        q = 2*(c0+c1-2*half)
        assert q.min()>-1e-9
        pieces.append(torch.stack((q,c1-c0-q,c0)))
    q,b,c = torch.stack(pieces).mean(0)
    smoke = estimate(q[:10],b[:10],c[:10],x[:10],keys[:10])
    assert torch.isfinite(smoke).all()
    a = estimate(q,b,c,x,keys)
    fitted = c+b*(x@a)+q*(x@a).square()
    direct = torch.stack([crps(predict(p,(r,blind,read),a),y) for p,r in laws]).mean(0)
    torch.testing.assert_close(fitted,direct,atol=1e-9,rtol=0)
    cross = torch.empty_like(y)
    fold_info = []
    for k in range(3):
        idx = fold!=k
        fit_keys = [r for r,ix in zip(keys,idx) if ix]
        held_keys = [r for r,ix in zip(keys,idx) if not ix]
        assert {r["pid"] for r in fit_keys}.isdisjoint(r["pid"] for r in held_keys)
        j = torch.as_tensor(idx,device="cuda")
        af = estimate(q[j],b[j],c[j],x[j],fit_keys)
        v = x[~j]@af
        cross[~j] = c[~j]+b[~j]*v+q[~j]*v.square()
        fold_info.append(dict(fold=k,held_patients=counts(held_keys)["patients"],coefficients=af.tolist()))
    w=t(weights(keys))
    audit=dict(training=counts(keys),seeds=SEEDS,coefficients=a.tolist(),folds=fold_info,
               crossfit_selective_crps=float(w@c),crossfit_candidate_crps=float(w@cross),
               protocol_sha256=hashlib.sha256((HERE/"protocol.json").read_bytes()).hexdigest(),
               gpu=torch.cuda.get_device_name(),peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20)
    OUT.mkdir(exist_ok=True,parents=True)
    (OUT/"fit.json").write_text(json.dumps(audit,indent=2),"utf8")
    print(json.dumps(audit),flush=True)

if __name__=="__main__":
    main()
