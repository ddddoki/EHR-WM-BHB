"""Export an inference-only affine scoring layer with one budget input. No labels or batch ranks."""
from pathlib import Path
import json, numpy as np
NAMES=['V','MI','iqr','med','risk','entropy','density','ta','ell']
def export(folder):
    folder=Path(folder)
    cfg=json.loads((folder/'support.json').read_bytes())
    model=cfg['policies'][0]
    assert model['type']=='support' and sum(model['frequency'])==4000
    def affine(coef,names):
        a=dict.fromkeys(NAMES,0.)
        a['V']=1.
        c=coef[0]
        for k,beta in zip(names,coef[1:],strict=True):
            if k=='u':c+=beta;a['risk']-=beta
            else:a[k]+=beta
        return np.array([c]+[a[k] for k in NAMES])
    r=affine(cfg['params'][0],['V','iqr','ell','ta','density','entropy','u'])
    h=affine(cfg['params'][1],['iqr','V','MI','risk','entropy','med','density','ta'])
    out=dict(features=NAMES,intercept_first=True,base=r.tolist(),change=(h-r).tolist(),
             grid=model['grid'],count=model['frequency'],training_replicates=sum(model['frequency']))
    (folder/'selector.json').write_bytes((json.dumps(out,indent=2)+'\n').encode())
def coefficients(budget,file=None):
    if not 0<=budget<=1:raise ValueError('Pass a reading fraction between 0 and 1')
    cfg=json.loads((Path(file) if file is not None else Path(__file__).with_name('selector.json')).read_bytes())
    assert cfg['features']==NAMES
    w=sum(c for j,c in zip(cfg['grid'],cfg['count'],strict=True) if j>round(1000*budget))/cfg['training_replicates']
    return np.asarray(cfg['base'])+w*np.asarray(cfg['change'])
def score(inputs,budget,file=None):
    """Rank scores in descending order. Apply the patient-weighted quota separately."""
    x=np.stack([np.asarray(inputs[k],dtype=np.float64) for k in NAMES],axis=-1)
    if not np.isfinite(x).all():raise ValueError('All pre-read features must be finite')
    coef=coefficients(budget,file)
    return coef[0]+x@coef[1:]
if __name__=='__main__':
    import sys
    export(sys.argv[1] if len(sys.argv)>1 else '.')
