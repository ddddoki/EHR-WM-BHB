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
    with (out/name).open() as f:return list(csv.DictReader(f))
mpl.rcParams.update({'font.family':'sans-serif','font.sans-serif':['Arial','Helvetica','DejaVu Sans'],
  'font.size':10,'axes.spines.right':False,'axes.spines.top':False,'axes.linewidth':.7,'axes.edgecolor':'#A2ADBB',
  'axes.labelcolor':'#283D53','text.color':'#132B41','xtick.color':'#344B5B','ytick.color':'#344B5B',
  'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'VeriWorld-BHB-stability'})

B={(t['policy'],int(t['budget'])):t for t in rows('risk_budgets.csv') if t['mode']=='window'}
ACC={int(t['budget']):t for t in rows('risk_accounting.csv') if t['mode']=='window' and t['policy']=='screen'}
fig,(a,b)=plt.subplots(1,2,figsize=(10.35,3.95),gridspec_kw={'width_ratios':[1.16,1]})
fig.subplots_adjust(left=.076,right=.986,top=.77,bottom=.256,wspace=.26)
green='#00796C';blue='#416CAC';orange='#C7692B';ink='#172F47'
for x,head,sub in [(a,'A   Margin over the leading control','Best of 12 controls at each budget'),
                   (b,'B   Why screening helps or hurts','Change from the previous selector at each budget')]:
    l=x.get_position().x0
    fig.text(l,.913,head,fontsize=12,weight='bold')
    fig.text(l,.844,sub,fontsize=9.5,color='#52657A')
    x.tick_params(labelsize=9.2,length=2.5,pad=4)
    x.set_axisbelow(True)
    x.grid(axis='y',color='#DFE6EC',lw=.55,ls='--')
    x.axhline(0,color='#8193A2',lw=.95,zorder=1)
    x.set_xlabel('Reading budget (%)',labelpad=5)
    x.set_ylabel('CRPS difference (×$10^{-3}$ mmol/L)')
a.set_xlim(8,77);a.set_ylim(-10.4,10.4)
a.set_xticks([10,20,25,35,45,50,60,70,75]);a.set_yticks([-8,-4,0,4,8])
h=list(range(10,76,5))
for k,label,col,sty,marker,ms in [('joint','Previous selector',blue,'-','o',5.6),('screen','Risk screening',green,'--','D',3.9)]:
    a.plot(h,[1000*float(B[k,i]['vs_best']) for i in h],color=col,ls=sty,lw=1.55,
        marker=marker,label=label,markersize=ms,mew=1.15 if k=='joint' else .6,
        mfc='white' if k=='joint' else col,mec=col if k=='joint' else 'white',zorder=3)
a.annotate('MTGP leads',xy=(35,-9.02),xytext=(46,-7.2),fontsize=9,color=ink,
           arrowprops=dict(arrowstyle='-',color='#8095A7',lw=.9,shrinkB=4))
x=np.arange(4)
b.set_xticks(x,['10','25','50','75']);b.set_yticks([-4,-2,0,2,4]);b.set_ylim(-4.25,4.25);b.set_xlim(-.47,3.47)
for k,label,col,off in [('positive_change','Positive gains',orange,-.163),('loss_avoided','Loss avoided',green,.163)]:
    vals=[1000*float(ACC[i][k]) for i in [10,25,50,75]]
    b.bar(x+off,vals,.30,color=col,label=label,zorder=2)
net=[1000*float(ACC[i]['net']) for i in [10,25,50,75]]
b.scatter(x,net,c=ink,marker='D',s=37,label='Net change',edgecolors='white',lw=.7,zorder=3)
for i,v in enumerate(net):
    b.text(i if i<2 else i-.22 if i==2 else i+.21,v+.47 if i<3 else v-.45,'0' if abs(v)<1.e-8 else f'{v:+.2f}',fontsize=9.4,color=ink,ha='center',va='center')
for ax in [a,b]:
    handles,labels=ax.get_legend_handles_labels()
    order=[1,2,0] if ax==b else [0,1]
    ax.legend([handles[j] for j in order],[labels[j] for j in order],frameon=False,loc='upper center',
        bbox_to_anchor=(.5,-.25),ncol=len(order),fontsize=9.0,columnspacing=1.35,handlelength=1.55,handletextpad=.48)
for ext in ['pdf','svg','png']:
    fig.savefig(out/('stability.'+ext),dpi=300,bbox_inches='tight',pad_inches=.09)
if out==d:fig.savefig(out/'preview.png',dpi=115,bbox_inches='tight',pad_inches=.08)
