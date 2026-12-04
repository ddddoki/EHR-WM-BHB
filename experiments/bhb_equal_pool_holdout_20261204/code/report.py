"""Build the public aggregate report and forest plot from the locked comparisons."""
from pathlib import Path
import csv
import hashlib
import json
import zipfile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager,ticker

HERE = Path(__file__).resolve().parent
OUT = Path("现在的研究工作/实验结果")/HERE.name

def read(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))

def main():
    scores,pairs=read("模型评分"),read("配对差值")
    counts=json.loads((OUT/"队列与复现核验.json").read_bytes())
    label={"equal_pool":"固定 50:50 融合","selective":"原 selective","NCDSSM-NL":"NCDSSM-NL"}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"]=next((f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC") if f in fonts),"DejaVu Sans")
    fig,axes=plt.subplots(1,2,figsize=(8.6,2.6),layout="constrained")
    for ax,metric in zip(axes,("crps","brier")):
        ax.axvline(0,color="#555",linestyle="--",lw=1)
        for i,name in enumerate(("NCDSSM-NL","selective")):
            row=next(r for r in pairs if r["reference"]==name and r["metric"]==metric)
            v,lo,hi=[float(row[k]) for k in ("improvement","ci_low","ci_high")]
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt="o",color="#225975",capsize=4,lw=2)
        ax.set_ylim(-.65,1.65)
        ax.set_yticks([0,1],["NCDSSM-NL","selective"])
        ax.xaxis.set_major_locator(ticker.MaxNLocator(5))
        ax.tick_params(length=0,pad=5)
        ax.spines[["right","top","left"]].set_visible(False)
        ax.set_title("CRPS (mmol/L)" if metric=="crps" else "Brier")
        ax.set_xlabel("对照分数 − 融合分数")
    fig.suptitle("患者配对差与 95% 区间    ·    正值表示融合误差较低",fontsize=13)
    fig.savefig(OUT/"患者配对差.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    text=["# 固定 50:50 血酮预测融合的外层留出评价","",
          "等权融合保留了相对直接 NCDSSM-NL 的读后 CRPS 点估计优势。原 selective 的 CRPS 最低，直接 NCDSSM-NL 的 Brier 最低。四个患者配对差的 95% 区间都跨过零。","",
          "## 患者与评测口径","",
          f"使用 MIMIC-IV 3.1 原第 0 折的 {counts['inputs']['outer_fold_patients']} 名外层患者，与本轮预训练和训练的 590 人及内层开发的 148 人均无重叠。原外层的 1,940 个窗口中，84 人有未来血酮检测。限定过去 72 小时自然无血酮、完整钠／氯／碳酸氢盐报告已回报、12 小时内另一次采血有确切血酮后，纳入 {counts['patients']} 人、{counts['windows']} 个窗口、{counts['endpoints']} 个不同血酮终点。{counts['high_patients']} 人的 {counts['high_endpoints']} 个终点达到 BHB ≥ 3 mmol/L。","",
          "每个模型在相同窗口预测同一实测采血时点的 BHB，使用当时可见的病史、已回报的电解质以及同一预测时距。该任务衡量指定时距的读后预测误差。该外层是本轮模型的同院患者留出，早期其他建模实验曾评价这个外层。","",
          "冻结原 selective 三套权重和同一个 NCDSSM-NL 检查点。逐种子把两个读后预测分布各取 0.5 权重，再由完整混合分布计算原量纲 CRPS 与 BHB ≥ 3 的标准 Brier。逐窗口先平均三个种子的评分，再依次在同一检测终点、同一患者内平均，最后各患者等权。","",
          "## 读后评分","", "| 模型 | CRPS ↓ | Brier ↓ |","|---|---:|---:|"]
    for r in scores:
        text.append(f"| {label[r['model']]} | {float(r['crps']):.5f} | {float(r['brier']):.5f} |")
    text+=["","## 融合相对两个对照的配对差","",
           "正值表示融合误差降低。以患者为单位进行 4,000 次配对 bootstrap，给出各比较的边际 95% 百分位区间。","",
           "| 对照 | 指标 | 对照减融合 | 95% 区间 |","|---|---|---:|---:|"]
    for r in pairs:
        v,lo,hi=[float(r[k]) for k in ("improvement","ci_low","ci_high")]
        text.append(f"| {label[r['reference']]} | {r['metric'].upper() if r['metric']=='crps' else 'Brier'} | {v:+.5f} | [{lo:+.5f}, {hi:+.5f}] |")
    text+=["","开发组的等权融合 CRPS 为 0.87460，当时低于两个对照。在外层它仍低于 NCDSSM-NL，但原 selective 领先融合。Brier 的三模型点估计排序在两组一致。高血酮终点仅 7 个，现有数据不足以确定真实排序。","",
           "![患者配对差](患者配对差.png)","","## 复现记录","",
           "固定方案见 code/protocol.json。restore_outer.py 重建原外层并检查患者分配和规范化病历记录流的 SHA-256。prepare.py 用原训练统计量生成模型输入，核对全部 38 个自然缺测开发窗口。predict.py 在 L20 上加载冻结权重，以开发组原批次核对三个种子输出，最大绝对误差均为零。score_holdout.py 重放 NCDSSM-NL 开发分数并计算留出集配对差，report.py 生成本报告与汇总包。三个种子共享同一 NCDSSM-NL 基线。",""]
    (OUT/"实验报告.md").write_text("\n".join(text),encoding="utf8")
    files=["模型评分.csv","配对差值.csv","种子评分.csv","队列与复现核验.json","患者配对差.png","实验报告.md"]
    dig={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in files}
    (OUT/"SHA256.json").write_text(json.dumps(dig,ensure_ascii=False,indent=2),encoding="utf8")
    with zipfile.ZipFile(OUT/"留出集汇总数据.zip","w",compression=zipfile.ZIP_DEFLATED) as z:
        for n in files+["SHA256.json"]:
            z.write(OUT/n,n)

if __name__=="__main__":
    main()
