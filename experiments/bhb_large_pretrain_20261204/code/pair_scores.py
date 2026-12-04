"""Prespecified contrasts against fixed D4, matched compact controls and frozen baselines."""
from score_round import *
def finish(results,cache,sets):
    base_p=Path('tmp/bhb_five');external={}
    cached=read(base_p/'cases_PRIVATE.pgz')
    for task in 'AB':
        rows=[r for r in cached[1] if r['task']==task]
        for model in v2.BASELINES:
            raw=json.loads((base_p/f'{model}-{task}-pred_PRIVATE.json').read_bytes())
            if model in v2.PROB_MODELS:
                extra,err=v2.frozen_predictions(model,task,rows,raw)
                ix={v2.key(r):r for r in extra}
                for r in raw:r.update({k:ix[v2.key(r)][k] for k in ('brier','wis')})
            for arm in (('blind',) if task=='A' else ('blind','read')):
                external[model,task,arm]=[dict(r,coverage90=r['coverage'],width90=r['width']) for r in raw if r['arm']==arm]
        for g in ('S1','G4','D4'):
            old,_=v2.world_predictions(g,task,rows)
            for arm in (('blind',) if task=='A' else ('blind','read')):
                external['previous-'+g,task,arm]=[r for r in old if r['arm']==arm]
    for size,g,init in CONFIG:
        label=f'{size}-{g}-{init}'
        for task in 'AB':
            for arm in (('blind',) if task=='A' else ('blind','read')):
                our=cache[label,task,arm]
                refs={}
                if init in ('pre','pre20'):refs['no pretraining']=cache[f'{size}-{g}-scratch',task,arm]
                if init=='pre20':refs['10 epochs pretraining']=cache['large-D4-pre',task,arm]
                if g=='D4' and size=='large' and init!='pre20':
                    refs['matched compact']=cache[f'compact-D4-{init}',task,arm]
                    for geo in ('S1','G4'):refs['same-budget '+geo]=cache[f'large-{geo}-{init}',task,arm]
                for (m,t,a),rr in external.items():
                    if t==task and a==arm:refs[m]=rr
                modes=['all_mask','natural','mask','keep'] if task=='A' else ['natural','mask','keep']
                for mode in modes:
                    r=selected(our,mode)
                    for ref,rawref in refs.items():
                        other=selected(rawref,mode)
                        fields=[k for k in ('crps','mae','brier','wis') if k in other[0]]
                        comp=compare(r,other,fields,dict(model=label,task=task,arm=arm,history=mode,reference=ref,sign='reference minus model'))
                        results['配对模型差'].append(comp)
    for k,rows in results.items():save(k,rows)
    # Include all eight original models in a single same-patient comparison, preserve unavailable fields.
    board=[]
    for (m,t,a),rr in external.items():
        mode='all_mask' if t=='A' else 'natural'
        sub=selected(rr,mode)
        if t=='B' and a!='read':continue
        fields=[k for k in ('crps','mae','brier','wis','coverage90','width90') if k in sub[0]]
        board.append(aggregate(sub,fields,dict(model=m,task=t,arm=a,history=mode)))
    for label,task,arm in cache:
        if task=='B' and arm!='read':continue
        mode='all_mask' if task=='A' else 'natural'
        board.append(aggregate(selected(cache[label,task,arm],mode),['crps','mae','brier','wis','coverage90','width90'],dict(model=label,task=task,arm=arm,history=mode)))
    save('新旧模型主表',board)
if __name__=='__main__':finish(*main())

