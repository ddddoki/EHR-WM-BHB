import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

NAME="bhb_innovation_five_20261204"
OUT=Path("现在的研究工作/实验结果")/NAME
NEW="retained report branch"
METRICS={"B1":"读前 CRPS ↓","B2":"读报告 CRPS 降幅 ↑","B3":"事前选报告相对随机收益 ↑",
         "B4":"高血酮 Brier ↓","B5":"四维联合能量分数 ↓"}
ORIGINAL={"GRU-D","MTGP","GraFITi","HealthArc","NCDSSM-NL"}
EXPANDED=ORIGINAL|{"CircuITS","EDDI"}
GROUPS={"dev":"开发组","outer":"已用外层"}


def load(name):
    with (OUT/name).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def save(name,records):
    with (OUT/name).open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=records[0].keys())
        w.writeheader();w.writerows(records)


def plot(comparisons):
    fonts={f.name for f in font_manager.fontManager.ttflist}
    for font in ("Microsoft YaHei","Noto Sans CJK SC","SimHei"):
        if font in fonts:
            plt.rcParams["font.family"]=font
            break
    plt.rcParams["axes.unicode_minus"]=False
    fig,axes=plt.subplots(1,5,figsize=(14,3.4))
    colors={"dev":"#157873","outer":"#425f9e"}
    for ax,(metric,label) in zip(axes,METRICS.items()):
        ax.axvline(0,ls="--",c="#75818a",lw=1)
        for i,(split,group) in enumerate(GROUPS.items()):
            r=next(v for v in comparisons if v["split"]==split and v["metric"]==metric and v["family"]=="扩展外部")
            x,lo,hi=r["improvement"],r["lo"],r["hi"]
            ax.errorbar(x,1-i,xerr=[[x-lo],[hi-x]],fmt="o",color=colors[split],capsize=4)
            ax.annotate(f'{r["control"]}\n{x:+.4f}',(x,1-i),xytext=(0,8),textcoords="offset points",ha="center",fontsize=8)
        ax.set_title(metric+" · "+label.replace("事前选报告相对随机收益","选报告收益"),fontsize=10,pad=12)
        ax.set_ylim(-.45,1.7)
        ax.set_yticks([0,1],["已用外层","开发组"] if ax==axes[0] else ["",""])
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y",length=0)
        ax.locator_params(axis="x",nbins=4)
    fig.suptitle("保留的报告分支与各项最佳外部对照的配对比较",fontsize=15)
    fig.supxlabel("点为改善值，正值表示保留模型领先。线段为 95% 患者配对区间。",fontsize=10)
    fig.tight_layout(rect=(0,.07,1,.94))
    fig.savefig(OUT/"five.png",dpi=180,bbox_inches="tight")
    plt.close(fig)


def main():
    scores={(r["split"],r["metric"],r["model"]):float(r["score"]) for r in load("scores.csv")}
    pairs={(r["split"],r["metric"],r["control"]):tuple(float(r[k]) for k in ("score","lo","hi")) for r in load("paired.csv")}
    audit=json.loads((OUT/"replay.json").read_bytes())
    comparisons=[]
    lines=["# 保留的电解质报告分支：五项同患者复评","",
           "按冻结的两个训练系数和三个原种子回放。B1 评估全遮挡或自然无历史血酮窗口的盲读分布。B2 至 B5 限过去 72 小时自然无血酮、面板先于未来血酮回报的窗口。B4 主评分使用新读后混合分布给出的 P(BHB ≥ 3 mmol/L)。此前独立风险头另列作对照。","",
           "开发组 B1 有 69 人、105 个终点，B2 至 B5 有 25 人、28 个终点，其中 5 个高值。已用外层 B1 有 84 人、111 个终点，B2 至 B5 有 30 人、31 个终点，其中 7 个高值。外层属于此前已经评价的同院患者。",""]
    for split,group in GROUPS.items():
        lines+=["## "+group,"","| 评测 | 保留模型 | 原 selective | NCDSSM-NL | 扩展外部最佳 | 保留模型相对最佳改善 [95% 区间] |",
                "|---|---:|---:|---:|---|---|"]
        for metric,label in METRICS.items():
            direction=1 if metric in ("B2","B3") else -1
            for family,options in (("专用",{f"s{metric[1:]}"}),("原五个外部",ORIGINAL),("扩展外部",EXPANDED)):
                choices=[(scores[split,metric,m],m) for m in sorted(options) if (split,metric,m) in scores]
                val,model=max(choices,key=lambda v:direction*v[0])
                d,lo,hi=pairs[split,metric,model]
                comparisons.append(dict(split=split,metric=metric,family=family,control=model,
                                        model_score=scores[split,metric,NEW],control_score=val,
                                        improvement=d,lo=lo,hi=hi,ahead=int(d>1e-8)))
            ncd=scores.get((split,metric,"NCDSSM-NL"))
            ncd_label="无事前规则" if ncd is None else f"{ncd:.5f}"
            lines.append(f"| {metric} {label} | {scores[split,metric,NEW]:.5f} | {scores[split,metric,'selective']:.5f} | {ncd_label} | {model} {val:.5f} | {d:+.5f} [{lo:+.5f}, {hi:+.5f}] |")
        lines+=["",f"同人读后 CRPS 为 {scores[split,'read_crps',NEW]:.5f}，原 selective 为 {scores[split,'read_crps','selective']:.5f}，直接 NCDSSM-NL 为 {scores[split,'read_crps','NCDSSM-NL']:.5f}。独立固定风险头的 Brier 为 {scores[split,'B4','archived fixed risk head']:.5f}。",""]
        for family in ("专用","原五个外部","扩展外部"):
            lead=sum(r["ahead"] for r in comparisons if r["split"]==split and r["family"]==family)
            lines.append(f"- 对{family}对照的各项最佳点估计，保留模型领先 {lead}/5。")
        lines+=[""]
    lines+=["## 与原 selective 的变化","",
            "两组患者的 B2 和 B4 点估计都改善，B3 点估计都下降。B3 比较所选报告与相同读取率的随机报告，衡量的是事前规则能否找出收益较大的报告。B2 衡量读取全部报告的平均收益。","",
            "| 指标（正值表示保留模型改善） | 开发组配对差 [95% 区间] | 已用外层配对差 [95% 区间] |",
            "|---|---|---|"]
    for metric in ("B2","B3","B4","read_crps"):
        cells=[]
        for split in GROUPS:
            d,lo,hi=pairs[split,metric,"selective"]
            cells.append(f"{d:+.5f} [{lo:+.5f}, {hi:+.5f}]")
        lines.append("| "+" | ".join([METRICS.get(metric,"读后 CRPS ↓"),*cells])+" |")
    lines+=["","## 评分口径","",
            "B3 使用原先的事前选择规则，阈值由训练患者的读前评分中位数决定。各参评选择器都接同一新读后分布，与相同读取率的随机规则作差。原 selective 列展示其原规则配原读后分布的历史组合。NCDSSM-NL 缺少此处定义的独立事前选报规则。","",
            "B1 复用 selective 的读前边缘分布。B5 对其读前的钠、氯、碳酸氢盐、未来对数血酮四维联合分布重新计算能量分数。新增模块定义了报告回报后的血酮读出，B5 仍只评价先前的联合输出。","",
            "患者等权，同患者内先对同一终点的重复窗口取均值，再对终点取均值。三个种子分别打分，最后取平均。区间来自 4,000 次患者配对重抽。各项最佳按可参评方法的点估计确定，区间未校正多重比较和基线选择。","",
            f"本轮从归档的冻结预测重放，在 {audit['gpu']} 上执行报告读出。复核 {audit['control_rows_replayed']} 条归档对照及旧版本评分，最大绝对差 {audit['max_control_score_error']:.2g}。上轮新分支的 B2 与读后 CRPS 最大复现偏差 {audit['max_previous_new_score_error']:.2g}。","",
            "![各项患者配对差](five.png)","",
            "[模型与基线评分](scores.csv) · [全部患者配对区间](paired.csv) · [逐种子评分](seed_scores.csv) · [队列](cohorts.csv) · [对照组别及排名](comparisons.csv) · [事前读取率](read_rates.csv) · [核验记录](replay.json)","",
            "复现使用原研究工作区的 operations 目录布局及授权私有缓存。从工作区根目录运行 score.py，再运行 report.py。冻结读出依赖 bhb_report_innovation_20261204，评测依赖 bhb_fixed_risk_five_20261204。"]
    save("comparisons.csv",comparisons)
    plot(comparisons)
    (OUT/"实验报告.md").write_text("\n".join(lines)+"\n","utf8")

if __name__=="__main__":
    main()
