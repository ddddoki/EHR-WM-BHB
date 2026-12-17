"""Secondary sensitivity to splitting. Four additional partitions, same patients."""
from pathlib import Path
import sys,os
import numpy as np
os.umask(0o077)
if __name__=='__main__':
    protocol=sys.argv[1]
    if protocol=='create':
        z=dict(np.load('input_PRIVATE.npz'))
        for seed in range(20261218,20261222):
            path=Path(str(seed));path.mkdir()
            z['fold']=(np.random.default_rng(seed).permutation(132)%5)[z['pid']]
            np.savez_compressed(path/'input_PRIVATE.npz',**z)
    elif protocol=='score':
        import compare as c
        import csv
        def get_rows(seed):
            print('evaluating partition',seed,flush=True)
            p=Path(str(seed))
            c.a=np.load(p/'input_PRIVATE.npz')
            os.chdir(p)
            c.rows.clear(); c.reader.clear(); c.foldrows.clear()
            c.eval_group('fivefold',range(5),False)
            os.chdir('..')
            return [[seed,m,n,b,v] for _,m,n,b,v,*other in c.rows]
        with open('split_sensitivity.csv','w',newline='') as f:
            writer=csv.writer(f);writer.writerow(['seed','method','patients','budget','gain'])
            for r in csv.DictReader(open('budget_runs.csv')):
                if r['setting']=='fivefold':writer.writerow([20261217,*[r[k] for k in ['method','patients','budget','gain']]])
            for s in range(20261218,20261222):writer.writerows(get_rows(s))
    else:
        import fit
        fit.learn(protocol,1204,fit.split(-1),True)
        for seed in range(20261218,20261222):
            print('fitting partition',seed,flush=True)
            os.chdir(str(seed))
            for i in range(5):fit.run(protocol,i)
            os.chdir('..')
        print('completed',protocol,flush=True)
