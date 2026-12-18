"""Make the comparison figure using aggregates only."""
import csv
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter
d=Path(__file__).resolve().parent
out=d.parent/'results' if d.name=='code' else d
def rows(name):
    with (out/'results4'/name).open() as f:return list(csv.DictReader(f))
D={(t['policy'],int(t['budget'])):float(t['gain']) for t in rows('budgets.csv')}
P={int(t['budget']):t for t in rows('hurdles.csv') if t['policy']=='adaptive'}
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
  'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'axes.edgecolor':'#A2ADBB',
  'axes.labelcolor':'#283D53','text.color':'#132B41','xtick.color':'#344B5B','ytick.color':'#344B5B',
  'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'VeriWorld-BHB-upgrade'})
fig,(a,b)=plt.subplots(1,2,figsize=(10,3.83),gridspec_kw={'width_ratios':[1.08,1]})
fig.subplots_adjust(left=.077,right=.977,top=.768,bottom=.257,wspace=.34)
for x,head,sub in [(a,'A   Gain over random reading','Same reader for all policies  ·  132 patients'),
                   (b,'B   Paired advantage of the candidate','Point estimates and 95% patient bootstrap intervals')]:
    l=x.get_position().x0
    fig.text(l,.92,head,fontsize=12,weight='bold')
    fig.text(l,.846,sub,fontsize=9.5,color='#52657A')
    x.tick_params(labelsize=9.3,length=2.5,pad=4)
    x.set_axisbelow(True)
bud=[10,25,50,75]
green='#00776D';blue='#4F72A5';orange='#BD5B14'
for i,(key,name,c,sty,mark) in enumerate([
        ('adaptive','Joint calibration',green,'-','o'),
        ('VeriWorld','Previous VeriWorld',blue,'--','s'),
        ('MTGP','MTGP','#8355A0','-.','^'),('time_seconds','Time to draw',orange,':','D'),('static_r','Fixed R','#81919D','--','v')]):
    a.plot(bud,[D[key,j] for j in bud],label=name,c=c,ls=sty,marker=mark,ms=5.7 if i==0 else 4.9,
           mec='white',mew=.65,lw=1.9 if i==0 else 1.45,zorder=10-i)
a.set_xticks(bud,[str(h)+'%' for h in bud])
a.set_ylim(0,.086);a.set_yticks(np.arange(0,.081,.02))
a.set_xlabel('Reading budget');a.set_ylabel('CRPS reduction (mmol/L)')
a.grid(axis='y',lw=.6,c='#DDE6EC')
a.legend(loc='upper center',bbox_to_anchor=(.49,-.245),ncol=3,frameon=False,fontsize=8.9,handlelength=1.65,columnspacing=1.1,handletextpad=.45)
b.grid(axis='x',lw=.5,c='#E0E8EC')
b.axvline(0,ls='--',lw=1,c='#64758B')
for j,h in enumerate(bud):
    for k,(name,u,lo,hi,c,dy,m) in enumerate([('vs. previous VeriWorld','vs_old','old_low','old_high',blue,.138,'s'),
        ('vs. strongest prior control','vs_leader','leader_low','leader_high',green,-.138,'o')]):
        t=P[h]; y=3-j+dy
        b.hlines(y,float(t[lo]),float(t[hi]),lw=1.5,color=c)
        b.plot(float(t[u]),y,marker=m,ms=6.2,mew=.7,mec='white',color=c,label=name if not j else None)
b.set_yticks(range(3,-1,-1),[str(h)+'%' for h in bud]);b.set_ylim(-.43,3.43)
b.set_xlim(-.033,.069);b.set_xticks([-.02,0,.02,.04,.06])
b.xaxis.set_major_formatter(FormatStrFormatter('%.2f'))
b.set_xlabel('Extra CRPS reduction (mmol/L)')
b.legend(loc='upper center',bbox_to_anchor=(.5,-.245),ncol=2,frameon=False,fontsize=8.9,handlelength=1.1,columnspacing=1.1,handletextpad=.4)
for ext in ['pdf','svg','png']:
    fig.savefig(out/('upgrade.'+ext),dpi=300,bbox_inches='tight',pad_inches=.08)
if out==d:fig.savefig(out/'preview.png',dpi=115,bbox_inches='tight',pad_inches=.08)

