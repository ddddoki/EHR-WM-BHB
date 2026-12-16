"""Rebuild Figure 3. Optional arguments: figure1_outer_b3.csv outer_b3.csv."""
import csv
from pathlib import Path
import sys
import matplotlib as mpl
mpl.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D

here = Path(__file__).resolve().parent.parent / 'results' / 'figure3'
data = here / "selection.csv"
def read(path):
    with open(path, encoding="utf-8-sig", newline="") as f:
        return {row["selector"]: row for row in csv.DictReader(f)}

if len(sys.argv) == 3:
    original, extra = map(read, sys.argv[1:])
    names = {"M3-revised": "VeriWorld", "M3": "VeriWorld (orig.)",
             "EDDI": "EDDI", "MTGP": "MTGP", "CircuITS": "CircuITS",
             "OracleImitator": "OracleImitator", "EIG-Cost": "EIG-Cost (max)"}
    rows = [(name, *(original[key][k] for k in ("gain_vs_random","gain_lo","gain_hi")))
            for key, name in names.items()]
    for key,name in [("ACTMED (local surrogate)", "ACTMED proxy"),
                     ("EIG-Cost (joint panel)", "EIG-Cost (joint)")]:
        rows.append((name, *(extra[key][k] for k in ("b3","lower","upper"))))
    rows.sort(key=lambda r: -float(r[1]))
    with data.open('w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(["selector","estimate","lo","hi"])
        w.writerows(rows)
elif len(sys.argv)!=1:
    raise SystemExit(__doc__)

rows = [(name,*[float(r[k]) for k in ("estimate","lo","hi")])
        for name,r in read(data).items()]
assert len(rows)==9 and rows[0][0]=="VeriWorld"
assert all(-.12 <= l <= x <= h <= .15 for _,x,l,h in rows)
mpl.rcParams.update({"pdf.fonttype":42,"svg.fonttype":"none",
                     "font.family":["Arial","DejaVu Sans"],
                     "axes.unicode_minus":True})
# Layout in print points at the ACM column width.
W,H=240,155
fig=plt.figure(figsize=(W/72,H/72), facecolor='white')
ax=fig.add_axes([0,0,1,1], xlim=(0,W), ylim=(H,0))
ax.set_axis_off()
def label(x,y,s,size=7.65,color="#192739",bold=False,align='left'):
    return ax.text(x,y,s,va='center', ha=align,fontsize=size,color=color,
                   weight='bold' if bold else 'normal',zorder=6)
def line(x0,x1,y0,y1,color,width=.5,z=1,ls='-'):
    ax.add_line(Line2D([x0,x1],[y0,y1],linewidth=width,color=color,
                       linestyle=ls,solid_capstyle='butt',zorder=z))
def rect(x,y,w,h,c):
    ax.add_patch(Rectangle((x,y),w,h,facecolor=c,edgecolor='none',zorder=0))
def fmt(x):
    return f"{x:+.3f}".replace("-","−")
ink="#182B3B"
teal="#006E64"
left,right=68,194
def pos(v):return left+(v+.12)*(right-left)/.27
pitch=14.1
top=14.4
bottom=top+9*pitch
rect(0,top,W,pitch,'#E2F4F0')
line(0,W,top,top,ink,.65)
line(0,W,bottom,bottom,ink,.65)
label(3.5,6.8,"Selection rule",7.6,ink,True)
label((left+right)/2,6.8,"CRPS gain (95% CI)",7.6,ink,True,'center')
label(W-3,6.8,"Estimate",7.45,ink,True,'right')
for v in [-.1,-.05,0,.05,.1,.15]:
    x=pos(v)
    if v==0:line(x,x,top,bottom,"#475969",.65,1)
    else:line(x,x,top,bottom,"#DFE5E9",.32,.25)
    line(x,x,bottom,bottom+2.1,ink,.5)
    label(x,bottom+8.6, f"{v:.2f}".replace('-','−') if v else '0',6.8,ink,False,'center')
for i,(name,v,lo,hi) in enumerate(rows):
    y=top+pitch*(i+.5)
    primary=i==0
    col=teal if primary else "#A84525" if v<0 else "#355A7B"
    label(3.5,y,name,7.55,teal if primary else ink,primary)
    label(W-3,y,fmt(v),7.7,col,primary,'right')
    x=pos(v)
    fill='#70C9B6' if primary else '#F1BBA4' if v<0 else '#BBD2E8'
    ax.add_patch(Rectangle((pos(0),y-3.8),x-pos(0),7.6,facecolor=fill,edgecolor='none',zorder=.5))
    line(pos(lo),pos(hi),y,y,col,1.12 if primary else .86,3)
    for end in [pos(lo),pos(hi)]:line(end,end,y-2.15,y+2.15,col,.8,3)
    ax.plot(x,y,marker='D' if primary else 'o',markersize=5.35 if primary else 5.0,
            markerfacecolor=col,markeredgecolor='white',markeredgewidth=.55,zorder=4)
for ext in ('pdf','png','svg'):
    fig.savefig(here/('selection.'+ext),dpi=450,facecolor='white')
plt.close(fig)
