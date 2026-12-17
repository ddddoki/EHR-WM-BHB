"""Paired 50% gains without future draw time. The last row is a retrospective reference."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.font_manager import fontManager
root=Path(__file__).resolve().parent
family=next(n for n in ('Times New Roman','STIXGeneral','DejaVu Serif') if n in fontManager.get_font_names())
ink='#152E43'
mpl.rcParams.update({'font.family':family,'font.size':9.1,'mathtext.fontset':'stix',
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#9CAAB2',
    'axes.linewidth':.55,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
with (root/'larger_tasks.csv').open() as f:
    rows={(r['marker'],r['method']):[1000*float(r[k]) for k in ('gain','lower','upper')]
          for r in csv.DictReader(f) if r['budget']=='50'}
with (root/'timing_reference.csv').open() as f:
    for r in csv.DictReader(f):
        rows[r['task'],'reference']=[1000*float(r[k]) for k in ('estimate','lower','upper')]
names=['VeriWorld','EHR-WM','Health-WM','Mutual information','Prior uncertainty','History + panel times','V with draw time']
keys=['VW','EHR','Health','MI','SD','ridge','reference']
colors=['#C54F06','#136AAB','#8053AE','#007D66','#BF4381','#526472','#526472']
fig,axes=plt.subplots(1,2,figsize=(7.02,2.67))
fig.subplots_adjust(left=.201,right=.982,bottom=.193,top=.865,wspace=.105)
for j,(ax,t,n,u) in enumerate(zip(axes,['lactate','magnesium'],['3,235','674'],['mmol/L','mg/dL'])):
    ax.set_title(f'{t.title()}  ({n} patients)',pad=5,fontsize=10.8)
    ax.axvline(0,ls=(0,(3,2)),color='#607C92',lw=.9)
    ax.axhline(.52,color='#BFCEDC',lw=.65)
    ax.grid(axis='x',ls=(0,(1.5,2)),color='#CFD9DD',lw=.4)
    ax.set_axisbelow(True)
    limits=(-7.0,10.6) if not j else (-2.4,7.25)
    for i,key in enumerate(keys):
        x,l,h=rows[t,key]
        assert limits[0]<l<=x<=h<limits[1],(t,key,l,h)
        c=colors[i]
        ax.errorbar(x,6-i,xerr=[[x-l],[h-x]],color=c,fmt='D' if i==0 else 'o',capsize=2.25,
            markerfacecolor='white' if i==6 else c,markersize=3.65,lw=1.0,mew=.7)
    ax.set(xlim=limits,ylim=(-.5,6.57))
    ax.set_xticks([-6,-3,0,3,6,9] if not j else [-2,0,2,4,6])
    ax.set_yticks(range(6,-1,-1),names if not j else ['']*7)
    ax.tick_params(axis='y',length=0,pad=5)
    ax.tick_params(axis='x',length=0,pad=3)
    ax.set_xlabel(f'Gain over random (×$10^{{-3}}$ {u})',labelpad=3)
for ext in ('pdf','png','svg'):
    fig.savefig(root/('timing-p0.'+ext),dpi=360,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
