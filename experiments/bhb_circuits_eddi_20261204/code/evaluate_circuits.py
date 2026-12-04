import argparse
import gzip
import pickle
from pathlib import Path
import numpy as np
from fit_circuits import key,cases
from circuit_law import CircuitLaw,uniforms

def main(args):
    for task in 'AB':
        tr,va,_,base_sd=cases(args.cases,task)
        for role,rows in [('val',va),('train',tr)]:
            if task=='A' and role=='train':continue
            stem=f'{args.seed}-{task}-{role}'
            z=np.load(args.out/(stem+'_PRIVATE.npz'))
            assert [tuple(k) for k in z['keys']]==list(map(key,rows))
            out=[];u=uniforms(args.seed)
            for i,r in enumerate(rows):
                law=CircuitLaw(z['params'][i],z['weights'][i],z['mu'],z['sd'])
                result={}
                if role=='val':
                    a=law.marginal(r['y'],law.prior)
                    if task=='A':result=a
                    else:
                        p=law.posterior((r['px']-z['mu'][2:])/z['sd'][2:])
                        result=law.marginal(r['y'],p)
                        for k in ('crps','mae','brier','wis','coverage90','width90'):
                            result['blind_'+k]=a[k];result['gain_'+k]=a[k]-result[k]
                        result['posterior_shift']=abs(p-law.prior)
                if task=='B':
                    result.update(law.joint(r['y'] if role=='val' else None,r['px'] if role=='val' else None,base_sd,u))
                assert all(np.isfinite(v) for v in result.values())
                out.append(result)
            with gzip.open(args.out/(stem+'-score_PRIVATE.gz'),'wb') as f:pickle.dump(dict(zip(map(key,rows),out)),f)
            print('Scored',stem,len(rows),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,required=True);p.add_argument('--cases',type=Path,required=True);p.add_argument('--seed',type=int,required=True);main(p.parse_args())
