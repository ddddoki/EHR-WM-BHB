"""A patient-conditioned binary head. The continuous selective forecast is passed through."""
import numpy as np
from scipy.special import expit, ndtr

FEATURES = ("report_hco3","report_anion_gap","last_log_glucose","change_hco3",
            "log1p_history_reports","has_glucose","has_prior_hco3")
LOG_THRESHOLD = np.log(3.0)


def case_features(history, panel, received):
    """History is the signed case builder's result-time sequence, before the incoming panel."""
    sodium, chloride, bicarbonate = map(float,panel)
    if not (np.isfinite(panel).all() and received>0):
        raise ValueError("Expected a returned, complete electrolyte report")
    glucose, prior_bicarbonate = np.nan, np.nan
    previous = -np.inf
    for time,values in history:
        if not previous < time <= 0 or time >= received or values[1] is not None:
            raise ValueError("Expected a chronological, natural-gap pre-cutoff history")
        if values[0] is not None:
            glucose = float(values[0])  # the case builder uses log glucose
        if values[4] is not None:
            prior_bicarbonate = float(values[4])
        previous = time
    return [bicarbonate,sodium-chloride-bicarbonate,glucose,bicarbonate-prior_bicarbonate,
            np.log1p(len(history)),float(np.isfinite(glucose)),float(np.isfinite(prior_bicarbonate))]


def fit_scaler(x,weights):
    observed = np.isfinite(x)
    mass = (observed*weights[:,None]).sum(0)
    if (mass<=0).any():
        raise ValueError("Feature has no observed training values")
    mean = (np.where(observed,x,0)*weights[:,None]).sum(0)/mass
    variance = (np.where(observed,x-mean,0)**2*weights[:,None]).sum(0)/mass
    return dict(mean=mean.tolist(),scale=np.sqrt(variance).clip(.25).tolist())


def transform(x,scaler):
    centered = (x-np.asarray(scaler["mean"]))/np.asarray(scaler["scale"])
    return np.clip(np.where(np.isfinite(x),centered,0.),-3.,3.)


def dynamic_weight(x,model):
    z = transform(np.asarray(x,float),model["scaler"])
    beta = np.asarray(model["coefficients"])
    return expit(beta[0]+z@beta[1:])


def tail(law):
    w,m,s = law
    if not (np.isfinite(w).all() and np.isfinite(m).all() and np.isfinite(s).all()
            and np.all(w>=0) and np.all(s>0) and np.allclose(w.sum(-1),1)):
        raise ValueError("Invalid frozen distribution")
    return ((w/w.sum(-1,keepdims=True))*ndtr((m-LOG_THRESHOLD)/s)).sum(-1)


def risk_probability(ps,pn,w):
    return (1-w)*ps+w*pn


def predict(selective_law,ncd_log_moments,feature_rows,model):
    """Return unchanged BHB distribution, separate high-BHB probability and NCD weight."""
    ref=np.asarray(ncd_log_moments)
    if ref.shape!=(len(feature_rows),2) or not np.isfinite(ref).all() or np.any(ref[:,1]<=0):
        raise ValueError("Expected finite post-report NCDSSM log moments")
    ps=tail(selective_law)
    if ps.shape!=(len(feature_rows),):
        raise ValueError("Expected one source forecast per feature row")
    pn=ndtr((ref[:,0]-LOG_THRESHOLD)/ref[:,1])
    w=dynamic_weight(feature_rows,model)
    return selective_law,risk_probability(ps,pn,w),w
