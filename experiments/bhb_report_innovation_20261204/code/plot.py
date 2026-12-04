import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

OUT=Path("现在的研究工作/实验结果/bhb_report_innovation_20261204")
with (OUT/"paired.csv").open(encoding="utf-8-sig") as f:
    values={(r["split"],r["control"],r["metric"]):r for r in csv.DictReader(f)}
available={f.name for f in font_manager.fontManager.ttflist}
for name in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
    if name in available:
        plt.rcParams["font.family"]=name
        break
plt.rcParams["axes.unicode_minus"]=False
fig,axes=plt.subplots(1,2,figsize=(10.3,4.1),sharex=True,sharey=True)
for ax,split,title,color in zip(axes,("dev","outer"),("开发组 · 25 人","已用外层 · 30 人"),("#116f6b","#3665a0")):
    ax.axvline(0,color="#536573",lw=1,ls="--")
    for i,(metric,control) in enumerate((("B2","selective"),("read_crps","selective"),("B2","NCDSSM-NL"),("read_crps","NCDSSM-NL"))):
        row=values[split,control,metric]
        point,lo,hi=map(float,(row["point"],row["lo"],row["hi"]))
        ax.errorbar(point,3-i,xerr=[[point-lo],[hi-point]],fmt="o",color=color,capsize=4,lw=2)
        ax.annotate(f"{point:+.4f}",(point,3-i),xytext=(0,8),textcoords="offset points",ha="center",fontsize=9,color=color)
    ax.set_title(title,fontsize=12)
    ax.set_ylim(-.45,3.6)
    ax.set_xlim(-.055,.10)
    ax.grid(axis="x",alpha=.17)
    ax.spines[["top","right","left"]].set_visible(False)
    ax.tick_params(axis="y",length=0)
axes[0].set_yticks([3,2,1,0],["B2 · 对 selective","读后 CRPS · 对 selective","B2 · 对 NCDSSM-NL","读后 CRPS · 对 NCDSSM-NL"])
fig.suptitle("新报告分支相对两个对照的患者配对改善",fontsize=15)
fig.supxlabel("改善值（正值有利于新分支），线段为 95% 患者配对区间",fontsize=10)
fig.tight_layout(rect=(0,.04,1,.94))
fig.savefig(OUT/"paired.png",dpi=180,bbox_inches="tight")
