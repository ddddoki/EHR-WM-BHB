import json
import numpy as np
import torch
from pathlib import Path
import sys
from cohort import OUT,PRIVATE,assemble,estimate,patient_means
from models5 import Graph
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import evaluate
torch.set_num_threads(1)
_,val,mu,sd=assemble()
record={}
for task in 'AB':
    model=Graph()
    model.load_state_dict(torch.load(PRIVATE/f'GraFITi-{task}.pt',weights_only=True)['state'])
    rows=[r for r in val if r['task']==task]
    for r,m in zip(rows,evaluate(model,rows,mu,sd,'cpu')[:,0]):
        r['point_error']=abs(float(np.exp(m))-r['y'])
    for mode in ('all_mask','natural','mask','keep'):
        for arm in (['blind'] if task=='A' else ['blind','read']):
            subset=[r for r in rows if r['arm']==arm and (r['mode'] in ('natural','mask') if mode=='all_mask' else r['mode']==mode)]
            record['-'.join([task,mode,arm])]=estimate(patient_means(subset,'point_error').values())
(OUT/'GraFITi原生点预测MAE.json').write_text(json.dumps(record,indent=2))

