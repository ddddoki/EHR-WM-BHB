"""Forest plot of 50% budget gains with one common time-blind reader."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':14,'pdf.fonttype':42,'text.color':'#192F47','axes.labelcolor':'#192F47',
                     'xtick.color':'#455971','ytick.color':'#192F47'})
root=Path(__file__).resolve().parents[1]/'results'
with (root/'timing.csv').open() as f:
    data={(r['task'],r['comparison'],r['metric']):[1000*float(r[k]) for k in ('estimate','lower','upper')]
          for r in csv.DictReader(f) if r['budget']=='0.5'}
fig,axes=plt.subplots(1,2,figsize=(11.2,4.35))
fig.subplots_adjust(left=.215,right=.975,bottom=.22,top=.83,wspace=.16)
names=['VeriWorld (V)','Mutual information','Prior uncertainty','History + panel times','V with draw time']
for j,(ax,t,n,u) in enumerate(zip(axes,['lactate','magnesium'],['3,235','674'],['mmol/L','mg/dL'])):
    ax.set_title(f"{t.title()}  (n = {n})",loc="left",weight="bold",pad=13,fontsize=16,color='#192F47')
    ax.axvline(0,ls=(0,(3,3)),color='#6E8096',lw=1.35)
    ax.axhline(0.55,color='#BFCEDC',lw=1)
    for i,key in enumerate(['G_V','G_MI','G_SD','G_ridge','G_known_V']):
        x,l,h=data[t,'blind_reader' if i==4 else 'blind',key]
        c='#006F69' if i==0 else ('#A15516' if i==4 else '#43658A')
        ax.errorbar(x,4-i,xerr=[[x-l],[h-x]],color=c,fmt='D' if not i else 'o',capsize=4,
                    markerfacecolor='white' if i==4 else c,markersize=8 if not i else 6,lw=2.4 if not i else 1.7)
    ax.set(xlim=(-6.5,8.5) if not j else (-2.2,7.5),ylim=(-.5,4.55))
    ax.set_xticks([-6,-3,0,3,6] if not j else [-2,0,2,4,6])
    ax.set_yticks([4,3,2,1,0],names if not j else ['']*5)
    ax.tick_params(axis='y',length=0,pad=9)
    ax.set_xlabel(f'Gain over random reading (×$10^{{-3}}$ {u})',labelpad=8)
    for s in ('top','left','right'):ax.spines[s].set_visible(False)
    ax.spines['bottom'].set_color('#8393A3')
fig.savefig(root/'timing.pdf',metadata={'CreationDate':None,'ModDate':None})
fig.savefig(root/'timing.png',dpi=300)
