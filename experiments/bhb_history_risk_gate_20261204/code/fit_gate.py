"""Fit a shared regularized logistic gate to paired out-of-fold risks on CUDA."""
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from scipy.optimize import minimize
from scipy.special import expit
from risk_gate import FEATURES,fit_scaler,transform,dynamic_weight

HERE=Path(__file__).resolve().parent


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fit(design,ps,pn,y,w):
    device="cuda"
    z,ps,pn,y,w=(torch.as_tensor(v,dtype=torch.float64,device=device) for v in (design,ps,pn,y,w))
    def objective(value):
        beta=torch.tensor(value,dtype=torch.float64,device=device,requires_grad=True)
        a=torch.sigmoid(z@beta)
        risk=ps+(pn-ps)*a
        loss=(((risk-y).square()*w).sum(dim=1)).mean()+.0025*beta[0].square()+.005*beta[1:].square().sum()
        gradient,=torch.autograd.grad(loss,beta)
        return loss.item(),gradient.detach().cpu().numpy()
    starts=[]
    for b0 in (-1.,0.,1.):
        initial=np.zeros(z.shape[1]);initial[0]=b0
        opt=minimize(objective,initial,jac=True,method="BFGS",options={"gtol":1e-10,"maxiter":250})
        if not (np.isfinite(opt.fun) and np.max(abs(opt.jac))<1e-7):
            raise RuntimeError(str(opt.message))
        starts.append(opt)
    best=min(starts,key=lambda r:r.fun)
    assert max(v.fun-best.fun for v in starts)<1e-7
    return best.x.tolist(),dict(objective=float(best.fun),max_gradient=float(np.max(abs(best.jac))),starts=3)


def main():
    meta=json.loads((HERE/"training_inputs.json").read_bytes())
    prior=HERE.parent/"bhb_brier_pool_20261204/oof-risk_PRIVATE.npz"
    assert meta["training_sha256"]==sha(HERE/"train_PRIVATE.npz") and meta["oof_sha256"]==sha(prior)
    assert meta["protocol_sha256"]==sha(HERE/"protocol.json")
    torch.set_num_threads(1)
    with np.load(HERE/"train_PRIVATE.npz") as f:
        x,ps,pn,y,w=[f[k] for k in ("x","ps","pn","y","w")]
    assert np.isfinite(w).all() and (w>0).all() and np.isclose(w.sum(),1) and x.shape==(len(y),len(FEATURES))
    scaler=fit_scaler(x,w)
    z=transform(x,scaler)
    design=np.column_stack((np.ones(len(x)),z))
    # Each model s contributes its own Brier loss, with the same gate across s.
    beta,diag=fit(design,ps,pn,y,w)
    intercept,constant_diag=fit(design[:,:1],ps,pn,y,w)
    model=dict(features=list(FEATURES),scaler=scaler,coefficients=beta,intercept_only=intercept[0],
               constant_ncd_weight=float(expit(intercept[0])),optimizer=diag,constant_optimizer=constant_diag,
               gpu=torch.cuda.get_device_name(),training=meta)
    np.testing.assert_allclose(dynamic_weight(x,model),expit(design@beta),rtol=0,atol=2e-15)
    assert diag["objective"]<=constant_diag["objective"]+1e-10
    (HERE/"frozen_gate.json").write_text(json.dumps(model,indent=2,allow_nan=False),encoding="utf8")
    print("Frozen training-only model.",sha(HERE/"frozen_gate.json"),flush=True)

if __name__=="__main__":
    main()
