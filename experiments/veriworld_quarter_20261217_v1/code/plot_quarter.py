"""Plot aggregate BHB budget results from the results folder."""
from pathlib import Path
import csv
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
def read(name):
    return {(r['rule'],r['budget']):r for r in csv.DictReader(Path(name+'.csv').open(encoding='utf8'))}
data=read('comparison')
data.update(read('alignment'))
def y(k,b,label='gain'):return float(data[k,str(b)][label])
ink='#192F42'
mpl.rcParams.update({'font.family':['Arial','DejaVu Sans'],'font.size':10.4,'pdf.fonttype':42,
   'svg.fonttype':'none','axes.spines.right':False,'axes.spines.top':False,'axes.edgecolor':'#9BAFBD',
   'axes.linewidth':.6,'xtick.color':ink,'ytick.color':ink,'axes.labelcolor':ink,'text.color':ink})
styles=[('V','VeriWorld','#C54F06','D','-'),('IQR','Prior uncertainty (IQR)','#B73977','s',(0,(4,2))),
        ('history_split','VeriWorld + alignment correction','#1166AD','o','-'),
        ('three_ranks','V + MI + IQR ranks','#07826C','^',(0,(1.8,1.4)))]
fig,(ax,ab)=plt.subplots(ncols=2,figsize=(10.15,4.45),gridspec_kw={'width_ratios':[1.34,1]})
fig.subplots_adjust(left=.08,right=.975,top=.78,bottom=.215,wspace=.34)
for a in (ax,ab):
    a.tick_params(length=0,pad=5,labelsize=9.6)
    a.set_axisbelow(True)
    a.grid(color='#D1DBE2',lw=.55,ls=(0,(2,2)))
    a.set_xlabel('Reading budget',labelpad=6)
    a.xaxis.set_major_formatter(FuncFormatter(lambda n,_:str(int(n))+'%'))
    a.axvspan(24,26,facecolor='#E7EFF6',zorder=0)
ax.set_title('(a)  Gain over random reading',loc='left',pad=10,fontsize=12.1,color=ink)
ab.set_title('(b)  Correction vs. prior uncertainty',loc='left',pad=10,fontsize=12.1,color=ink)
x=[10,20,25,30,50,75]
ax.set(xticks=x,xlim=(7,78),ylim=(.02,.134),yticks=np.arange(.02,.14,.02),ylabel='CRPS gain (mmol/L)')
for i,(k,l,c,m,ls) in enumerate(styles):
    yy=[y(k,h) for h in x]
    assert min(yy)>.02 and max(yy)<.134
    ax.plot(x,yy,marker=m,color=c,ls=ls,lw=1.45,ms=6,label=l,mew=.6,mec='white',zorder=6 if i==2 else 4)
k='history_split'
x=[20,25,30]
ys,lo,hi=([y(k,h,t) for h in x] for t in ['vs_IQR','IQR_low','IQR_high'])
ab.axhline(0,c='#687E8D',lw=1)
ab.set(xticks=x,xlim=(19.1,30.9),ylim=(-.026,.021),yticks=[-.02,-.01,0,.01,.02],ylabel='Paired gain difference (mmol/L)')
ab.yaxis.set_major_formatter(FuncFormatter(lambda x,_:'0' if abs(x)<1e-9 else f'{x:+.2f}'.replace('-','−')))
ab.fill_between(x,lo,hi,color='#1166AD',alpha=.11,lw=0)
ab.plot(x,ys,marker='o',ms=6,color='#1166AD',mew=.6,mec='white',lw=1.5)
for b,g in zip(x,ys):
    ab.annotate(f'{g:+.4f}'.replace('-','−'),(b,g),xytext=(0,8 if g>0 else -14),textcoords='offset points',
                ha='center',fontsize=9.5,color='#164F7C')
fig.legend(*ax.get_legend_handles_labels(),ncol=4,loc='upper center',frameon=False,columnspacing=1.55,
           handlelength=2.4,handletextpad=.5,bbox_to_anchor=(.515,.995),fontsize=10.2)
fig.text(.525,.031,'BHB validation   •   Shared frozen reader   •   Shading in (b) shows pointwise 95% intervals from 4,000 paired patient resamples',
         ha='center',fontsize=9.3,color='#425E72')
for ext in ['pdf','png','svg']:fig.savefig('quarter.'+ext,bbox_inches='tight',pad_inches=.09,dpi=300,facecolor='white')
