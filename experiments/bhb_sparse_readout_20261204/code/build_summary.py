"""Build the five-benchmark table, verification summary, figure, and aggregate-only archive."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt

NAME = Path(__file__).resolve().parent.name
TMP = Path('tmp') / NAME
OUT = Path('现在的研究工作/实验结果') / NAME
OLD = OUT.parent / 'bhb_sparse_routing5_20261204'
BASELINES = ('NCDSSM-NL','compact-D4-pre','GRU-D','GraFITi','MTGP','HealthArc')

def read(path):
    with path.open(encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))

def save_table(rows):
    with (OUT/'五项评测主表.csv').open('w', encoding='utf-8-sig', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)

def summarize():
    results = read(OUT/'同人基线总表.csv')
    policy = read(OUT/'冻结规则的选报告收益.csv')
    specs = [('B1','A','all_mask','crps'),('B2','B','natural','gain_crps'),('B3','B','natural','gain_over_random'),
             ('B4','B','natural','brier'),('B5','B','natural','energy4')]
    rows = []
    def add(b,t,h,metric,model,value,lo,hi,patients,selector=''):
        rows.append(dict(bench=b,task=t,history=h,metric=metric,model=model,selector=selector,
                         value=value,lo=lo,hi=hi,patients=patients))
    for bench,task,history,metric in specs:
        if bench=='B3':
            for item in policy:
                add(bench,task,history,metric,item['forecaster'],item[metric],item['gain_lo'],
                    item['gain_hi'],item['patients'],item['model'])
            continue
        for item in results:
            if item['task']==task and item['history']==history and item.get(metric):
                add(bench,task,history,metric,item['model'],item[metric],item[metric+'_lo'],item[metric+'_hi'],item['patients'])
        for item in read(OLD/'五项评测主表.csv'):
            if item['bench'].startswith('Bench'+bench[1:]) and item['model'].startswith('s'):
                add(bench,task,history,metric,item['model'],item['value'],item['lo'],item['hi'],item['patients'])
    save_table(rows)
    return results

def figure(results):
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    models = ['original','calibrated','selective','NCDSSM-NL','compact-D4-pre']
    labels = ['Original D4','Learned readout','Selective readout','NCDSSM-NL','Compact D4']
    palette = ['#536675','#8aa0a5','#00796d','#ca753d','#b09661']
    fig,axes = plt.subplots(1,2,figsize=(9.2,3.9),layout='constrained')
    for ax,key,title,xlim in zip(axes,['crps','coverage90'],['BHB after reading the panel','90% prediction interval'],[(0.47,1.58),(.36,1.06)]):
        for i,(m,color) in enumerate(zip(models,palette)):
            row=next(v for v in results if v['task']=='B' and v['model']==m)
            x,l,h=(float(row[key+s]) for s in ('','_lo','_hi'))
            ax.errorbar(x,i,xerr=[[x-l],[h-x]],fmt='o',color=color,capsize=3,lw=1.6)
        ax.set_yticks(range(len(models)),labels if key=='crps' else ['']*len(models))
        ax.set_ylim(len(models)-.45,-.55)
        ax.set_xlim(*xlim)
        ax.set_title(title,loc='left',fontweight='bold')
        ax.grid(axis='x',alpha=.18)
        ax.set_xlabel('CRPS (lower is better)' if key=='crps' else 'Observed coverage')
        if key=='coverage90':
            ax.axvline(.9,ls='--',lw=1,color='#4d5357')
            ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1))
    fig.suptitle('Natural 72-hour BHB gaps  ·  25 validation patients',fontsize=14,fontweight='bold')
    fig.savefig(OUT/'读出层修订.png',dpi=155)
    plt.close(fig)

def package():
    audits=[json.loads((TMP/f'{s}-audit.json').read_text()) for s in (1204,4921,7351)]
    source=json.loads(Path('tmp/bhb_large_pretrain_20261204/cohort.json').read_text())
    bundle=dict(cohorts={k:source[k] for k in ('train-A','train-B','inner_validation-A','inner_validation-B')},
                readout_fits=audits,blind_reference=json.loads((TMP/'reference-checks.json').read_text()),
                interface=json.loads((TMP/'interface-checks.json').read_text()))
    (OUT/'训练与冻结验收.json').write_text(json.dumps(bundle,ensure_ascii=False,indent=2),encoding='utf8')
    files=[OUT/'实验报告.md',OUT/'读出层修订.png',OUT/'训练与冻结验收.json']+sorted(OUT.glob('*.csv'))
    assert len(files)==12
    manifest={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    m=OUT/'SHA256.json'
    m.write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    with zipfile.ZipFile(OUT/'血酮读出改进数据.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [*files,m]:z.write(p,p.name)
    with zipfile.ZipFile(OUT/'血酮读出改进数据.zip') as z:
        assert z.testzip() is None and set(z.namelist())==set(manifest)|{m.name}
        assert all(hashlib.sha256(z.read(name)).hexdigest()==val for name,val in manifest.items())

if __name__=='__main__':
    figure(summarize())
    package()

