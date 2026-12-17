"""Exploratory budget response from the training concentration of positive gains."""
from evaluate_budget import prepare,run
from train import *
def fit(cfg):
    x,w,p,n,a=data(True)
    d=td(a['blind']-a['read']).clamp_min(0.)
    # Fractional effective support of positive gains (weighted population moment ratio).
    # Estimate the survival probability at each budget by resampling training patients.
    hist=[]
    for W in weights('TRAIN',w,p,n,4000):
        hist.append((W@d).square()/(W@d.square()).clamp_min(1e-30))
    h=torch.cat(hist)
    assert h.isfinite().all() and (h>=0).all() and (h<=1+1e-10).all()
    # Aggregate the distribution to a 0.1-percentage-point grid.
    nz,freq=torch.unique((h[1:]*1000).round().long(),return_counts=True)
    spec=dict(name='support',type='support',grid=nz.tolist(),frequency=freq.tolist(),effective_mass=float(h[0]))
    cfg['policies']=[spec]
    cfg['initial_choice']=cfg.pop('chosen')
    cfg['chosen']=dict(primary='support',static=cfg['initial_choice']['static'])
    file=Path('support.json')
    file.write_text(json.dumps(cfg,indent=2,allow_nan=False)+'\n')
    print('Locked',hashlib.sha256(file.read_bytes()).hexdigest(),'mass',float(h[0]),'coeff',gates(spec,td(H)/100).tolist())
def test():
    raw=Path('support.json').read_bytes()
    assert hashlib.sha256(raw).hexdigest()==sys.argv[2]
    cfg=json.loads(raw)
    initial=json.loads(Path('model.json').read_bytes())
    cfg['policies'].extend([s for s in initial['policies'] if s['name'] in (cfg['chosen']['static'],cfg['initial_choice']['primary'])])
    run(cfg,sys.argv[3],prefix='support_')
if __name__=='__main__':
    gradients()
    if sys.argv[1]=='fit':
        r=Path('model.json').read_bytes()
        assert hashlib.sha256(r).hexdigest()==sys.argv[2]
        fit(json.loads(r))
    else:test()
