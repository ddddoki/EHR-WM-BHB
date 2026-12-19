"""Rebuild the summary from public policy aggregates only."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
root = Path(__file__).resolve().parent / "results"
with (root / "gains.csv").open(encoding="utf-8-sig") as f:
    rows = {(r["policy"], r["budget"]): r for r in csv.DictReader(f)}
names = {"VeriWorld":"VeriWorld", "no_sim":"No simulation", "V_only":"Raw V",
         "MI_only":"Mutual information", "prior_iqr":"Prior IQR", "random":"Random",
         "EHR-WM_raw":"EHR-WM", "Health-WM_raw":"Health-WM", "CircuITS_raw":"CircuITS",
         "Ridge":"Ridge", "kNN":"k-NN", "RBF-KRR":"RBF-KRR"}
order = sorted(names, key=lambda p: -float(rows[p, "mean"]["gain"]))
navy, teal, slate = "#172f45", "#007568", "#50677d"
fig = plt.figure(figsize=(10.5, 6.3), facecolor="white")
fig.text(.035,.925, "BHB forecasting under a reading budget",fontsize=18,color=navy,weight="bold")
fig.text(.035,.87, "132 patients    /    194 forecast windows    /    Same reader, future draw time withheld",fontsize=11,color=slate)
grid = fig.add_axes([.035,.105,.535,.655])
gain = fig.add_axes([.60,.105,.36,.655])
for ax in [grid, gain]:
    ax.set_ylim(11.55, -.55)
    ax.set_yticks([])
    ax.tick_params(length=0,labelsize=9,colors=slate)
    for spine in ax.spines.values(): spine.set_visible(False)
    for i in range(12):
        if i==0 or i%2==0: ax.axhspan(i-.48,i+.48,facecolor="#dff3ef" if i==0 else "#f3f6f9",zorder=0)
grid.set_xlim(0,1)
grid.set_xticks([])
xs=[.41,.56,.71,.86]
budgets=["10","25","50","75"]
grid.text(.006,1.105,"Selection rule",fontsize=11,weight="bold",transform=grid.transAxes,color=navy)
grid.text(xs[0]-.05,1.105,"Full-reading gain retained (%)",fontsize=11,weight="bold",transform=grid.transAxes,color=navy)
for x,b in zip(xs,budgets):
    grid.text(x,1.027,b+"%",ha="center",fontsize=10,transform=grid.transAxes,color=slate)
gain.text(0,1.105,"Mean gain over random",fontsize=11,weight="bold",transform=gain.transAxes,color=navy)
gain.text(0,1.027,"CRPS reduction  (10⁻³ mmol/L)",fontsize=10,transform=gain.transAxes,color=slate)
gain.set_xlim(-2.5,70)
gain.xaxis.set_major_locator(FixedLocator([0,20,40,60]))
gain.axvline(0,color="#667889",lw=.8)
for i,p in enumerate(order):
    main=p=="VeriWorld"
    col=teal if main else navy
    grid.text(.006,i,names[p],color=col,fontsize=10,va="center",weight="bold" if main else "normal")
    for x,b in zip(xs,budgets):
        value=float(rows[p,b]["retained_pct"])
        best=value==max(float(rows[q,b]["retained_pct"]) for q in order)
        grid.text(x,i,f"{value:.1f}",va="center",ha="center",fontsize=10,color=col,weight="bold" if best else "normal")
    v=1000*float(rows[p,"mean"]["gain"])
    gain.barh(i,v,height=.40,color=teal if main else "#8096ab" if v>=0 else "#be512c")
    gain.text(max(0,v)+1.5,i,f"{v:.2f}",fontsize=10,color=col,va="center",weight="bold" if main else "normal")
fig.text(.035,.024,"Bold budget entries mark the largest point estimates. Retention can exceed 100% when skipped reports have negative mean gain.",color=slate,fontsize=9)
fig.savefig(root/"comparison.png",dpi=180)
