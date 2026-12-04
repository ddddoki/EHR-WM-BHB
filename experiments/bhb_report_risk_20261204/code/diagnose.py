from pathlib import Path
import sys
import json
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'bhb_sparse_routing5_20261204'))
import score_five as old
sc=old.sc
history=Path('tmp/bhb_sparse_readout_rerun_20261204')
def main():
    kt,dt=sc.cat('train','B')
    k,d=sc.cat('inner_validation','B')
    assert not {r['pid'] for r in kt}&{r['pid'] for r in k}
    print('training',[(mode,len([r for r in kt if r['mode']==mode]),len({r['pid'] for r in kt if r['mode']==mode})) for mode in ('natural','mask','keep')])
    runs=[]
    for s in old.SEEDS:
        p=old.npz(history/f'{s}-B-reference_PRIVATE.npz')
        runs.append(sc.attach(k,old.dist(p,'read',d['y'])))
    avg=sc.trial_mean(runs,['prob','crps','brier'])
    ncd=sc.attach(k,old.externals('B',k)['NCDSSM-NL'])
    for label,rows in [('selective',avg),('NCDSSM-NL',ncd)]:
        sub=sc.selected(rows,'natural')
        w=sc.patient_weights(sub);w/=w.sum()
        for high in (False,True):
            flag=np.array([r['y']>=3 for r in sub])==high
            print(label,'>=3',high,'targets',len({r['target'] for r,sel in zip(sub,flag) if sel}),{m:round(float(np.average([r[m] for r,sel in zip(sub,flag) if sel],weights=w[flag])),5) for m in ['prob','crps','brier']})
    print('normalized q bounds',np.min(dt['q'],0),np.max(dt['q'],0))
if __name__=='__main__':main()
