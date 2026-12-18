"""Recreate the budget and comparison panels from summary CSVs only."""
from pathlib import Path
import csv,numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
                     'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.75,
                     'axes.edgecolor':'#91A1AD','axes.labelcolor':'#23364a','text.color':'#182C42',
                     'xtick.color':'#394A5C','ytick.color':'#394A5C','svg.fonttype':'none','pdf.fonttype':42,
                     'svg.hashsalt':'BHB-nested-20261218'})
d=Path(__file__).resolve().parent
out=d.parent/'results' if d.name=='code' else d
a={}
for p in ['large','compact']:
    with (out/f'{p}_results/results.csv').open() as f:
        for row in csv.DictReader(f):
            a[p,int(row['budget']),row['metric']]=np.array([float(row[k]) for k in ('estimate','lower','upper')])
bud=[10,25,50,75]
cols=['#00776c','#3066b1','#bb601d','#8657ab','#758495']
fig,(ax,bx)=plt.subplots(1,2,figsize=(10.0,3.95),gridspec_kw={'width_ratios':[1,1.04]})
fig.subplots_adjust(left=.078,right=.98,top=.805,bottom=.255,wspace=.51)
fig.text(.078,.924,'A   Gain over random reading',fontsize=11.8,weight='bold')
fig.text(.078,.855,'Refit reader  ·  132 patients',fontsize=9.5,color='#506579')
pos=bx.get_position().x0
fig.text(pos-.07,.924,'B   Adaptive selector at 50% budget',fontsize=11.8,weight='bold')
fig.text(pos-.071,.855,'Paired difference in gain  ·  95% intervals',fontsize=9.5,color='#506579')
ax.axhline(0,ls='--',lw=.85,color='#768a9f')
for n,(m,name,style,mk) in enumerate([('VeriWorld','VeriWorld','-','o'),('V','Direct V','--','s'),('MI','MI',':','^'),('MTGP','MTGP','-.','D'),('time_seconds','Time to draw','--','v')]):
    ax.plot(bud,[a['large',h,m][0] for h in bud],ls=style,c=cols[n],marker=mk,ms=5.5,mec='white',mew=.7,lw=1.65,label=name)
ax.grid(axis='y',lw=.55,color='#DFE6EA')
ax.set_axisbelow(True)
ax.set_xticks(bud,[str(x)+'%' for x in bud])
ax.margins(x=.075,y=.18)
ax.set_xlabel('Reading budget')
ax.set_ylabel('CRPS reduction (mmol/L)')
ax.legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.49,-.21),fontsize=9.5,handlelength=1.6,columnspacing=1.15,handletextpad=.38)
bx.axvline(0,ls='--',lw=.85,color='#768a9f')
comparison=['VeriWorld','paired_V','paired_MI','paired_MTGP','paired_time_seconds','paired_static_r','paired_static_h']
labels=['Random','Direct V','MI','MTGP','Time to draw','Fixed R','Fixed H']
for j,m in enumerate(comparison):
    for p,dy,color,marker in [('large',.135,cols[0],'o'),('compact',-.135,'#7689AB','D')]:
        y=6-j+dy
        val,lo,hi=a[p,50,m]
        bx.hlines(y,lo,hi,lw=1.4,color=color)
        bx.plot(val,y,marker,color=color,ms=5.8 if p=='large' else 4.9,mec='white',mew=.65,label=('Refit reader' if p=='large' else 'Compact reader') if j==0 else None)
bx.set_yticks(range(6,-1,-1),labels)
bx.set_ylim(-.48,6.52)
bx.set_xlabel('Extra CRPS reduction (mmol/L)')
bx.margins(x=.085)
bx.grid(axis='x',lw=.55,color='#DFE6EA')
bx.set_axisbelow(True)
bx.legend(frameon=False,loc='upper center',bbox_to_anchor=(.46,-.21),ncol=2,fontsize=9.5,handlelength=1,columnspacing=1.5,handletextpad=.38)
for x in (ax,bx):x.tick_params(length=2.7,pad=3,labelsize=9.2)
for ext in ['svg','pdf','png']:
    fig.savefig(out/('nested.'+ext),dpi=300,bbox_inches='tight',pad_inches=.08)
if out==d:fig.savefig(d/'preview.png',dpi=115,bbox_inches='tight',pad_inches=.08)
