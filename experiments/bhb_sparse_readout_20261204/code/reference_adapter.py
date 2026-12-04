"""Rebuild the trained blind NCDSSM at query time and transport the frozen D4 joint."""
from pathlib import Path
import gzip,pickle,hashlib,sys,json,importlib.util
import numpy as np
import torch
HERE=Path(__file__).resolve().parent;PREV=HERE.parent/'bhb_sparse_routing5_20261204'
sys.path.insert(0,str(PREV))
from selective import transport_joint
TMP=Path('tmp')/HERE.name
class FrozenBlindReference:
    """Run a trained NCDSSM on the blind arm of the existing case builder."""

    def __init__(self,checkpoint,device='cuda'):
        directory=HERE.parent/'bhb_five_20261204'
        sys.path.insert(0,str(directory))
        spec=importlib.util.spec_from_file_location('bhb_reference_train',directory/'train.py')
        baseline=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(baseline)
        ck=torch.load(checkpoint,map_location='cpu',weights_only=True)
        self.model=baseline.make('NCDSSM-NL').to(device).eval()
        self.model.load_state_dict(ck['state'])
        self.evaluate=baseline.evaluate
        self.device=device
        self.mean,self.sd=np.asarray(ck['mu']),np.asarray(ck['sd'])

    def __call__(self,blind_rows):
        if any(r.get('arm')!='blind' for r in blind_rows):
            raise ValueError('Supply rows from the blind arm of the cohort builder')
        if not blind_rows:
            return np.empty((0,2))
        rows=[{field:r[field] for field in ('seq','t','c')} for r in blind_rows]
        return self.evaluate(self.model,rows,self.mean,self.sd,self.device)

def reference(keys):
    import score_five as old
    base=Path('tmp/bhb_five');ck_file=base/'NCDSSM-NL-B.pt'
    predictor=FrozenBlindReference(ck_file)
    with gzip.open(base/'cases_PRIVATE.pgz','rb') as f:
        index={old.casekey(r):r for r in pickle.load(f)[1] if r['task']=='B' and r['arm']=='blind'}
    # Both arms know the report time c. It is also the empty-history fallback.
    output=predictor([index[old.casekey(r)] for r in keys])
    return output,hashlib.sha256(ck_file.read_bytes()).hexdigest()
def main():
    import score_five as old
    from model import arms
    torch.set_num_threads(1);keys,data=old.sc.cat('inner_validation','B')
    ref,sha=reference(keys)
    dist=(np.ones((len(keys),1)),ref[:,0:1],ref[:,1:2]);vals=old.sc.score_dist(dist,data['y'])
    arc={old.casekey(r):r for r in json.loads(Path('tmp/bhb_five/NCDSSM-NL-B-pred_PRIVATE.json').read_bytes()) if r['arm']=='blind'}
    replay=max(abs(row-arc[old.casekey(r)]['crps']) for r,row in zip(keys,vals['crps']))
    assert replay<2e-4,replay
    audits=[]
    ten=lambda x:torch.as_tensor(x,dtype=torch.float64,device='cuda')
    for seed in old.SEEDS:
        src=old.npz(old.RUN/f'{seed}-main--1-B_PRIVATE.npz')
        raw=tuple(ten(src[k]) for k in ('pi','xm','L','m','beta','sd'))
        p=transport_joint(raw,ten(ref[:,0]),ten(ref[:,1]))
        a,e,_=arms(p,ten(data['panel']))
        w,m,s=a;ww=w/w.sum(1,keepdim=True);mu=(ww*m).sum(1);sd=(ww*(s*s+(m-mu[:,None]).square())).sum(1).sqrt()
        moment_error=max(float((mu-ten(ref[:,0])).abs().max()),float((sd-ten(ref[:,1])).abs().max()))
        assert moment_error<1e-6
        ra,re,_=arms(raw,ten(data['panel']))
        assert torch.equal(p[0],raw[0]) and torch.equal(p[1],raw[1]) and torch.equal(p[2],raw[2]) and torch.equal(e[0],re[0])
        audit=dict(seed=seed,blind_reference_checkpoint_sha256=sha,reference_blind_crps_replay_max_error=replay,
                   log_moment_max_error=moment_error,prior_weight_error=0.,posterior_weight_error=0.,panel_parameters_max_error=0.)
        audits.append(audit)
        out=dict(zip(('pi','xm','L','m','beta','sd'),p))
        for key,dd in [('blind',a),('read',e)]:
            out.update({key+'_'+k:v for k,v in zip('wms',dd)})
        np.savez_compressed(TMP/f'{seed}-B-reference_PRIVATE.npz',**{k:t.cpu().numpy() for k,t in out.items()})
    (TMP/'reference-checks.json').write_text(json.dumps(audits,indent=2),encoding='utf8')
    print('Replayed blind reference; panel and route invariant across three seeds',flush=True)
if __name__=='__main__':main()

