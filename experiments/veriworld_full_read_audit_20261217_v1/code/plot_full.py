"""Run from the experiment results folder. Only the paired aggregates are needed."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
with Path('paired.csv').open(encoding='utf8') as f:
    rows={(int(r['budget']),r['metric']):np.array([float(r[k]) for k in ['estimate','lower','upper']]) for r in csv.DictReader(f)}
ink='#182F42';teal='#007869';blue='#2C64A1';orange='#BD521A'
mpl.rcParams.update({'text.color':ink,'font.family':'DejaVu Sans','font.size':9,
    'axes.labelcolor':ink,'axes.edgecolor':'#99ADBB','axes.linewidth':.6,'xtick.color':ink,'ytick.color':ink,
    'axes.spines.top':False,'axes.spines.left':False,'axes.spines.right':False})
fig,ax=plt.subplots(1,2,figsize=(9,3.22),gridspec_kw={'width_ratios':[1.18,1]})
fig.subplots_adjust(left=.075,right=.96,bottom=.24,top=.75,wspace=.44)
for a in ax:
    a.tick_params(length=0,pad=4)
    a.grid(axis='x',color='#DEE5EB',lw=.65)
    a.set_axisbelow(True)
    a.set_ylim(-.55,3.55)
def point(a,y,vals,c):
    v,l,u=vals
    a.errorbar(v,y,xerr=[[v-l],[u-v]],fmt='o',color=c,ms=6.7,mec='white',mew=.9,elinewidth=1.6,capsize=3,zorder=4)
a=ax[0]
a.set_title('A   CRPS gain over reading all reports',loc='left',fontsize=10.1,fontweight='bold',pad=11)
a.axvline(0,lw=1,color='#677887',ls='--')
for j,b in enumerate([10,25,50,75]):
    t=rows[b,'vs_full']
    point(a,3-j,t,teal if b==50 else blue)
    a.text(.062,3-j,f'{t[0]:+.4f}'.replace('-','−'),ha='left',va='center',fontweight='bold' if b==50 else None,fontsize=8.8)
a.set_xlim(-.28,.15);a.set_xticks([-.2,-.1,0,.05]);a.set_yticks([3,2,1,0],['10%','25%','50%','75%'])
a.set_xlabel('Full minus selective CRPS (mmol/L)',labelpad=8)
a=ax[1]
a.set_title('B   Forecasts worsened by reading',loc='left',fontsize=10.1,fontweight='bold',pad=11)
a.set_yticks([2.7,1.5,.3],['Selected','Skipped','Difference'])
for j,k in enumerate(['selected_harm_share','skipped_harm_share','harm_share_gap']):
    t=100*rows[50,k]
    point(a,2.7-1.2*j,t,[teal,orange,ink][j])
    a.text(78,2.7-1.2*j,f'{t[0]:.1f}'+('%' if j!=2 else ' pp'),ha='left',va='center',fontsize=8.8)
a.axhline(.90,lw=.7,color='#C2CFD8')
a.set_xlim(-3,104);a.set_xticks([0,20,40,60]);a.set_xlabel('Patient-weighted share at 50% budget',labelpad=8)
fig.text(.022,.941,'VeriWorld  /  BHB prediction',fontsize=11.6,fontweight='bold')
fig.text(.962,.942,'30 patients   ·   31 target draws   ·   47 windows',fontsize=9,ha='right')
fig.text(.022,.034,'Points show estimates with 95% patient bootstrap intervals. Difference in B is skipped minus selected, in percentage points.',fontsize=8.4,color='#455F72')
fig.savefig('selective_vs_full.png',dpi=180,facecolor='white')
