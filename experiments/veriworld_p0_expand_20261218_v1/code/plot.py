"""Draw from aggregate results only."""
from pathlib import Path
import csv
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import ticker
import numpy as np
root=Path(__file__).resolve().parent
out=(root.parent/'results') if root.name=='code' else root
rows={(int(r['task']),r['metric'],int(r['budget'])):r for r in csv.DictReader((out/'results.csv').open()) if r['fit']=='oof'}
plt.rcParams.update({'font.size':9,'font.family':'DejaVu Sans','axes.edgecolor':'#AEB9C0','axes.linewidth':.6,'axes.spines.top':False,'axes.spines.right':False,'text.color':'#172936','axes.labelcolor':'#172936','xtick.color':'#253E4E','ytick.color':'#253E4E','svg.fonttype':'none','svg.hashsalt':'p0vw'})
fig,axes=plt.subplots(2,4,figsize=(12.1,5.95))
fig.subplots_adjust(left=.086,right=.99,top=.793,bottom=.195,hspace=.58,wspace=.37)
x=[10,25,50,75]
for j,(name,k,unit) in enumerate([('Lactate',7,'mmol/L'),('Magnesium',8,'mg/dL'),('Phosphate',9,'mg/dL'),('Creatinine',4,'mg/dL')]):
    for i in (0,1):
        ax=axes[i,j]; key=k+i*20
        n=int(rows[key,'V',10]['patients'])
        ax.set_title(f'{name}  ·  n = {n:,}',fontsize=10,pad=6,fontweight='semibold')
        ax.axhline(0,color='#82929E',lw=.85,zorder=.6)
        ax.grid(axis='y',ls=':',lw=.54,color='#C5D1D9')
        ax.set_axisbelow(True)
        for m,label,c,lt,mark in [('VeriWorld','Budget-adaptive VeriWorld','#00649F','-','o'),('V','Direct V','#C85913','--','^')]:
            d=np.array([[1000*float(rows[key,m,b][col]) for b in x] for col in ('estimate','lower','upper')])
            ax.fill_between(x,d[1],d[2],alpha=.105,color=c,lw=0)
            ax.plot(x,d[0],lw=1.35,color=c,ls=lt,marker=mark,markersize=4.2,label=label,mec='white',mew=.4)
        ax.set_xticks(x,[str(b)+'%' for b in x]);ax.set_xlim(6,79)
        ax.yaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.tick_params(length=0,pad=3,labelsize=8.5)
        if j==0:ax.set_ylabel('No result in 72 h' if i==0 else 'Prior results allowed',fontsize=9.2,fontweight='semibold',labelpad=9)
fig.text(.02,.938,'Does budget adaptation improve report selection?',fontsize=15,fontweight='bold')
fig.text(.02,.882,'CRPS gain over random reading (× 10⁻³). Higher is better. Each panel has its own vertical scale.',fontsize=10)
fig.legend(*axes[0,0].get_legend_handles_labels(),ncol=2,loc='upper right',bbox_to_anchor=(.987,.982),frameon=False)
fig.text(.53,.104,'Reading budget',ha='center',fontsize=10)
fig.text(.02,.032,'Bands show pointwise 95% patient bootstrap intervals. Units are mmol/L for lactate and mg/dL otherwise. The two rows can include the same patients.',fontsize=8.6)
fig.savefig(out/'budgets.svg',metadata={'Date':None})
fig.savefig(out/'budgets.png',dpi=160)
