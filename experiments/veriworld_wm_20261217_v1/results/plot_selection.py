"""BHB report selection. Generate PDF/SVG/PNG beside budgets.csv."""
import csv
from pathlib import Path
import matplotlib as mpl
mpl.use('Agg')
from matplotlib import pyplot as plt
from matplotlib.ticker import FuncFormatter
from matplotlib.font_manager import fontManager
root=Path(__file__).resolve().parent
with (root/'budgets.csv').open(encoding='utf-8-sig',newline='') as f:
    rows={(r['setting'],r['method'],int(r['budget'])):tuple(float(r[k]) for k in ('gain','lower','upper')) for r in csv.DictReader(f)}
x=[10,25,50,75]
titles={'outer':'(a)  Outer validation','fivefold':'(b)  Five-fold cross-validation'}
styles=[
    ('V','VeriWorld','#C54F06','D','-'),
    ('EHR','EHR-WM','#136AAB','o','-'),
    ('Health','Health-WM','#8053AE','^','-'),
    ('MI','Mutual information','#007D66','s',(0,(4.0,2.3))),
    ('SD','Prior uncertainty','#BF4381','P',(0,(1.4,1.6))),
    ('short','Time to draw','#526472','v',(0,(5,1.7,1.4,1.7)))]
assert set(rows)=={(s,k,b) for s in titles for k,*_ in styles for b in x}
assert all(l<=v<=h for v,l,h in rows.values())
family=next(n for n in ('Times New Roman','STIXGeneral','DejaVu Serif') if n in fontManager.get_font_names())
ink='#152E43'
mpl.rcParams.update({'font.family':family,'font.size':9.2,'mathtext.fontset':'stix',
    'text.color':ink,'axes.labelcolor':ink,'xtick.color':ink,'ytick.color':ink,
    'axes.spines.top':False,'axes.spines.right':False,'axes.edgecolor':'#9CAAB2',
    'axes.linewidth':.55,'pdf.fonttype':42,'svg.fonttype':'none','axes.unicode_minus':True})
fig,axes=plt.subplots(1,2,sharey=True,figsize=(7.02,2.81))
fig.subplots_adjust(left=.094,right=.984,bottom=.265,top=.88,wspace=.090)
limits=(-.052,.161)
for ax,(co,title) in zip(axes,titles.items()):
    ax.set_title(title,fontsize=10.7,pad=5.5)
    ax.set(xlim=(6.5,78.5),ylim=limits,xticks=x,yticks=[-.05,0,.05,.10,.15])
    ax.tick_params(length=0,pad=3.3,labelsize=8.8)
    ax.set_axisbelow(True)
    ax.grid(color='#BFCAD1',lw=.43,ls=(0,(1.7,1.85)))
    ax.axhline(0,color='#7A8C99',lw=.74,zorder=1.5)
    ax.set_xticklabels([f'{b}%' for b in x])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda y,_: '0' if y==0 else f'{y:.2f}'.replace('-','−')))
    for j,(key,legend,color,marker,style) in enumerate(styles):
        g,lo,hi=zip(*(rows[co,key,b] for b in x))
        if key=='V':
            assert limits[0]<min(lo) and max(hi)<limits[1]
            ax.fill_between(x,lo,hi,color=color,alpha=.085,edgecolor='none',lw=0,zorder=.9)
        ax.plot(x,g,color=color,marker=marker,markersize=3.65,mew=.37,mec='white',mfc=color,
                lw=1.1,ls=style,label=legend,zorder=8-j,solid_capstyle='round')
        assert min(g)>limits[0] and max(g)<limits[1]
axes[0].set_ylabel('CRPS gain over random (mmol/L)',labelpad=4,fontsize=9.4)
fig.text(.54,.118,'Reading budget',ha='center',va='center',fontsize=9.5)
leg=fig.legend(*axes[0].get_legend_handles_labels(),ncol=6,loc='lower center',frameon=False,
           bbox_to_anchor=(.5,-.012),handlelength=1.8,handletextpad=.38,columnspacing=1.05,fontsize=8.6)
fig.canvas.draw()
assert all(fig.bbox.contains(*pt) for pt in leg.get_window_extent().get_points())
for ext in ('pdf','svg','png'):
    fig.savefig(root/('selection.'+ext),dpi=360,metadata={'CreationDate':None,'ModDate':None} if ext=='pdf' else None)
