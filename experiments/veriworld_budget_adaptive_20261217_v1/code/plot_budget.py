"""Plot public aggregate data from results/."""
from pathlib import Path
import csv, numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
def read(t):return list(csv.DictReader(Path(t+'.csv').open(encoding='utf8')))
def vals(rows,key,tag,q):
    z={int(r['budget']):float(r[q]) for r in rows if r[key]==tag}
    return np.array([z[int(x)] for x in budget])
ink='#192F42'
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':10.3,'pdf.fonttype':42,
   'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#9BAFBD',
   'axes.linewidth':.65,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'text.color':ink})
fig,axes=plt.subplots(ncols=2,figsize=(10.6,4.25),sharey=True)
fig.subplots_adjust(left=.088,right=.978,top=.78,bottom=.235,wspace=.115)
budget=np.array([10,25,50,75])
for j,(ax,reader) in enumerate(zip(axes,['frozen','compact'])):
    src=read('support_'+reader+'_scores')
    a=vals(src,'policy','support','gain')
    z=vals(src,'policy','V','gain')
    ref=vals(read('support_'+reader+'_tests'),'reference','paper','gain_ref')
    ax.set_title(['(a)  Original reader','(b)  Transfer to the compact reader'][j],loc='left',fontsize=12,pad=11,color=ink)
    ax.set(xlim=(6,79),ylim=(0,.151),xticks=budget,yticks=np.arange(0,.151,.03),xlabel='Reading budget')
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:f'{x:.0f}%'))
    ax.tick_params(length=0,pad=5,labelsize=9.8)
    ax.xaxis.labelpad=6
    ax.set_axisbelow(True)
    ax.grid(color='#D1DBE2',lw=.55,ls=(0,(2.1,2.1)))
    ax.plot(budget,a,lw=1.9,c='#115FAD',marker='o',ms=6.4,mec='white',mew=.6,zorder=6,label='VeriWorld with budget adaptation')
    ax.plot(budget,z,lw=1.35,ls=(0,(4,2)),c='#BB4F14',marker='D',ms=5.5,mec='white',mew=.5,label='Original VeriWorld')
    ax.scatter(budget,ref,s=90,marker='_',c='#293D50',lw=2.3,zorder=5,label='Best paper score at each budget')
    if j==0:ax.set_ylabel('CRPS gain over random (mmol/L)',labelpad=7)
    for h,v in zip(budget,a):
        dy=8 if not j else -16
        ax.annotate(f'{v:.4f}',(h,v),xytext=(0,dy),textcoords='offset points',ha='center',color='#114D86',fontsize=9.3)
fig.legend(*axes[0].get_legend_handles_labels(),loc='upper center',ncol=3,bbox_to_anchor=(.52,.99),frameon=False,columnspacing=2.35,handlelength=2.7)
fig.text(.528,.036,'Same 30 BHB validation patients in both panels. The adaptive coefficients are transferred without refitting. Higher is better.',ha='center',fontsize=9.5,color='#435C6C')
for ext in ['pdf','png','svg']:fig.savefig('budget.'+ext,dpi=300,bbox_inches='tight',pad_inches=.095,facecolor='white')
