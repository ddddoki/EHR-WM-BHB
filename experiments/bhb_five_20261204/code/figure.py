"""Render the two primary patient-level evaluation endpoints."""
import json
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
out=Path(__file__).resolve().parents[4]/'实验结果/bhb_five_20261204'
models=['GRU-D','NCDSSM-NL','GraFITi','MTGP','HealthArc']
plt.rcParams['font.sans-serif']=['Microsoft YaHei','DejaVu Sans']
plt.rcParams['axes.unicode_minus']=False
fig,axes=plt.subplots(1,2,figsize=(10.8,4.1),layout='constrained')
for ax,task,metrics,title in zip(axes,['A','B'],[('all_mask_blind','crps'),('natural_read','delta')],['遮挡既往血酮后的预测误差（69 人）','自然缺测组读取电解质的收益（25 人）']):
    for i,m in enumerate(models):
        d=json.loads((out/f'{m}-{task}.json').read_text())[metrics[0]][metrics[1]]
        l,h=d['ci95'];y=4-i;v=d['mean']
        ax.hlines(y,l,h,color='#376778',lw=2);ax.scatter(v,y,color='#06485b',s=32,zorder=3)
        ax.annotate(f'{v:.3f}',(v,y),xytext=(0,7),textcoords='offset points',ha='center',fontsize=8)
    ax.set(yticks=range(5),yticklabels=models[::-1],ylim=(-.45,4.6))
    ax.set_title(title,loc='left',fontsize=12)
    ax.grid(axis='x',alpha=.18)
    for side in ('top','right','left'):ax.spines[side].set_visible(False)
    ax.tick_params(axis='y',length=0)
    if task=='B':ax.axvline(0,color='#8c9294',ls='--',lw=1);ax.set_xlabel('盲预测 − 读后 CRPS（mmol/L），越大越好')
    else:ax.set_xlabel('CRPS（mmol/L），越小越好')
fig.savefig(out/'五个基线患者等权对照.png',dpi=175,bbox_inches='tight')

