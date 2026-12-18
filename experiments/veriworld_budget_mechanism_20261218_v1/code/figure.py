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
  'svg.fonttype':'none','pdf.fonttype':42,'svg.hashsalt':'VeriWorld-BHB-transfer'})


from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
H=list(range(10,76,5))
V={(int(r['source']),int(r['target'])):float(r['matched_minus_source'])*1000 for r in rows('transfer.csv')}
M=np.array([[V[i,j] for j in H] for i in H])
fig=plt.figure(figsize=(10.5,4.72))
a=fig.add_axes([.073,.225,.335,.594])
b=fig.add_axes([.605,.225,.366,.594])
green='#00756E';blue='#4F6AA6';orange='#C4662C'
for left,txt,sub in [(.073,'A    Cross-budget transfer','Matched gate minus transferred gate'),
                     (.51,'B    What does budget adaptation add?','Adaptive minus comparison policy   ·   95% paired intervals')]:
    fig.text(left,.93,txt,weight='bold',fontsize=12)
    fig.text(left,.867,sub,color='#52657A',fontsize=9.8)
palette=LinearSegmentedColormap.from_list('dif',[(0,'#BD5124'),(.28,'#FAFAF9'),(.59,'#8ACCC0'),(1,'#006359')],N=501)
im=a.imshow(M,cmap=palette,vmin=-7,vmax=18,interpolation='none',aspect='auto')
for i in range(14):
    a.add_patch(Rectangle((i-.5,i-.5),1,1,edgecolor='#6E7D8F',facecolor='none',lw=.7))
a.set_xticks(range(14),H,fontsize=8.1);a.set_yticks(range(14),H,fontsize=8.2)
a.set_xlabel('Reading budget (%)');a.set_ylabel('Budget used to set weights (%)')
a.tick_params(length=0,pad=3)
for lab,v in zip(a.get_xticklabels(),H):
    if v in [10,25,50,75]:lab.set_weight('bold')
c=fig.colorbar(im,cax=fig.add_axes([.073,.091,.335,.025]),orientation='horizontal',ticks=[-6,0,6,12,18])
c.outline.set_visible(False);c.ax.tick_params(length=2,labelsize=8.4,pad=2)
fig.text(.24,.009,'Extra CRPS reduction (×$10^{-3}$ mmol/L)',ha='center',fontsize=9.3)
data={(r['policy'],r['grid']):r for r in rows('summary.csv') if r['family']=='four' and r['mode']=='window'}
methods=['best_fixed','uniform','mean_gate','linear','fixed_transition','utility']
labels=['Tuned fixed','Equal weights','Mean weights','Linear gate','Fixed transition','Utility gate']
b.set_xlim(-9,16);b.set_ylim(-.57,5.57)
b.set_yticks(range(5,-1,-1),labels,fontsize=9.6)
b.set_xticks([-8,-4,0,4,8,12,16])
b.axvline(0,lw=1,c='#8795A3')
b.set_axisbelow(True);b.grid(axis='x',color='#DFE6EC',ls='--',lw=.6)
for grid,name,off,col,sym in [('main','4 primary budgets',.148,green,'o'),('all','14 budgets',-.148,blue,'D')]:
    p=np.asarray([[-float(data[k,grid][field])*1000 for field in ['vs_adaptive','adaptive_high','adaptive_low']] for k in methods])
    b.errorbar(p[:,0],np.arange(5,-1,-1)+off,xerr=[p[:,0]-p[:,1],p[:,2]-p[:,0]],fmt=sym,
        color=col,lw=1.3,capsize=2.45,markersize=4.4,label=name,markeredgewidth=.8)
b.tick_params(axis='y',length=0,pad=8);b.tick_params(axis='x',length=2.8,labelsize=9)
b.set_xlabel('Extra CRPS reduction (×$10^{-3}$ mmol/L)',fontsize=9.6)
b.legend(loc='upper center',bbox_to_anchor=(.49,-.188),frameon=False,ncol=2,handletextpad=.3,fontsize=9.4)
for ext in ['svg','pdf','png']:
    fig.savefig(out/('mechanism.'+ext),bbox_inches='tight',pad_inches=.1,dpi=300)
if d==out:fig.savefig(out/'preview.png',bbox_inches='tight',pad_inches=.1,dpi=120)
