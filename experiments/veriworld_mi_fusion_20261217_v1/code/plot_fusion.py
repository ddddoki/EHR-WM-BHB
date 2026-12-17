"""Plot the primary BHB comparison, from aggregate data only. Run in results/."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
def read(file):
    return {(r['rule'],r['budget']):r for r in csv.DictReader(Path(file+'.csv').open(encoding='utf8')) if r['setting']=='BHB'}
data=read('bhb')
near=read('neighborhood')
ink='#182E43'
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':10.2,'pdf.fonttype':42,
    'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#a6b4bf',
    'axes.linewidth':.65,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'text.color':ink})
styles=[('V','VeriWorld','#C54F06','D','-'),('MI','VeriWorld (MI)','#007C68','s',(0,(4,2))),
    ('rank50','Mean rank','#7652AE','^',(0,(1.7,1.7))),('maxrank','Max rank','#1769AC','o','-')]
fig,(ax,ab)=plt.subplots(ncols=2,figsize=(10.35,4.45),gridspec_kw={'width_ratios':[1.23,1]})
fig.subplots_adjust(left=.082,right=.98,top=.78,bottom=.225,wspace=.415)
for a in (ax,ab):
    a.tick_params(length=0,pad=5,labelsize=9.6)
    a.set_axisbelow(True)
    a.grid(axis='both' if a==ax else 'x',color='#CED8DF',lw=.6,ls=(0,(2,2.4)))
    a.axhline(0,color='#91A3B0',lw=.65) if a==ax else a.axvline(0,color='#526D82',lw=.95)
ax.set_title('(a)  Gain over random reading',loc='left',pad=11,fontsize=12.2,color=ink)
ab.set_title('(b)  Difference from VeriWorld',loc='left',pad=11,fontsize=12.2,color=ink)
ax.set(xlim=(6.5,78.5),ylim=(0,.115),xticks=[10,25,40,50,60,75],yticks=np.arange(0,.12,.02),
       xlabel='Reading budget',ylabel='CRPS gain (mmol/L)')
ax.xaxis.set_major_formatter(FuncFormatter(lambda x,_:str(round(x))+'%'))
ab.set(xlim=(-.078,.025),ylim=(-.57,2.57),yticks=[0,1,2],yticklabels=['0–100%','40–60%','50%'],
       xticks=[-.06,-.04,-.02,0,.02],xlabel='Paired gain difference (mmol/L)')
ab.xaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if abs(x)<1.e-9 else f'{x:+.2f}'.replace('-','−')))
for a in (ax,ab):a.xaxis.labelpad=7
x=[10,25,40,45,50,55,60,75]
for i,(k,label,c,m,ls) in enumerate(styles):
    yy=[float((near if 40<=b<=60 else data)[k,str(b)]['gain']) for b in x]
    ax.plot(x,yy,color=c,marker=m,ms=5.9,mec='white',mew=.6,lw=1.65,ls=ls,label=label,zorder=6-i)
    if k=='V':continue
    for j,b in enumerate(('0-100','40-60','50')):
        r=near[k,b]
        y=j+(2-i)*.225
        est,l,h=[float(r[u]) for u in ('vs_V','V_low','V_high')]
        ab.plot([l,h],[y,y],color=c,lw=1.35,solid_capstyle='round')
        ab.plot(est,y,color=c,marker=m,ms=6.4,mec='white',mew=.5)
for yy in (.5,1.5):ab.axhline(yy,color='#DCE3E9',lw=.6)
fig.legend(*ax.get_legend_handles_labels(),loc='upper center',ncol=4,frameon=False,columnspacing=2.1,
           handlelength=2.5,bbox_to_anchor=(.515,.992),fontsize=10.7)
fig.text(.526,.037,'BHB validation   •   Shared reader   •   95% CIs from 4,000 paired patient resamples   •   Ranges use continuous budget averages',
         ha='center',fontsize=9.3,color='#425E72')
for suffix in ('pdf','svg','png'):fig.savefig('fusion.'+suffix,dpi=300,bbox_inches='tight',pad_inches=.085,facecolor='white')
