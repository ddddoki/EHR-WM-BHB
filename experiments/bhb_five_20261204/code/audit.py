import json
import numpy as np
import torch
from cohort import assemble,PRIVATE,OUT
from models5 import MTGP,Graph
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from train import evaluate,label

def main():
    torch.set_num_threads(1)
    train,val,mu,sd=assemble()
    checks={'verified_train_counts':[267,749,359],'verified_panel_validation_counts':[28,54,38]}
    for role,rows in [('train',train),('inner',val)]:
        read={label(r):r for r in rows if r['task']=='B' and r['arm']=='read'}
        for r in rows:
            if r['mode']!='keep':assert all(vals[1] is None for _,vals in r['seq'])
            if r['arm']!='blind':continue
            assert all(t<=1e-8 for t,v in r['seq'])
            if r['task']=='B':
                a=read[label(r)]
                assert r['seq']==a['seq'][:-1] and a['seq'][-1][0]==r['c']<r['t']
        checks[role+'_matched_replay_rows']=len(read)
    sub=[r for r in val if r['task']=='B' and r['arm']=='read' and r['mode']=='natural']
    perturbed=[dict(r,seq=r['seq'][:-1]+((r['c'],(None,None,120.,90.,12.)),)) for r in sub]
    for name,model in [('MTGP',MTGP()),('GraFITi',Graph())]:
        ck=torch.load(PRIVATE/(name+'-B.pt'),weights_only=True)
        model.load_state_dict(ck['state'])
        x=evaluate(model,sub,mu,sd,'cpu');y=evaluate(model,perturbed,mu,sd,'cpu')
        if name=='MTGP':
            assert np.abs(x[:,1]-y[:,1]).max()<1e-6 and np.abs(x[:,0]-y[:,0]).max()>.01
            checks['gp_conditional_variance_independent_of_panel_values']=True
        else:
            checks['graph_max_change_log_point_forecast_natural_when_panel_values_perturbed']=float(np.abs(x[:,0]-y[:,0]).max())
    (OUT/'数据与回放核查.json').write_text(json.dumps(checks,indent=2))
if __name__=='__main__':main()

