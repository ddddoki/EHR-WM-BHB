"""Package aggregate results, fitted standardized equation and paired uncertainty."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE=Path(__file__).resolve().parent
OUT=Path("现在的研究工作/实验结果")/HERE.name
TMP=Path("tmp")/HERE.name


def read(name):
    with (OUT/(name+".csv")).open(encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def main():
    scores=read("风险评分")
    pairs=read("患者配对差")
    supplemental=read("补充配对诊断")
    model=json.loads((TMP/"frozen_gate.json").read_bytes())
    formula={k:model[k] for k in ("features","scaler","coefficients","constant_ncd_weight")}
    (OUT/"门控公式.json").write_text(json.dumps(formula,indent=2),encoding="utf8")
    methods=["dynamic","global_fit","fixed_0","fixed_25","fixed_50","fixed_75","fixed_100"]
    names=["化验动态权重","训练集拟合的全局权重","固定 0%","固定 25%","固定 50%","固定 75%","固定 100%"]
    titles=["开发组（25 人）","已用外层（30 人）"]
    splits=["development","outer_reused"]
    s={(r["split"],r["method"]):r for r in scores}
    fonts={f.name for f in font_manager.fontManager.ttflist}
    plt.rcParams["font.family"]=next((f for f in ("Microsoft YaHei","SimHei","Noto Sans CJK SC") if f in fonts),"DejaVu Sans")
    fig,axes=plt.subplots(1,2,figsize=(8.2,3.1),layout="constrained")
    for ax,split,title in zip(axes,splits,titles):
        r=[s[split,"fixed_"+str(i)] for i in (0,25,50,75,100)]
        ax.plot([0,25,50,75,100],[float(z["brier"]) for z in r],"-o",color="#285775",lw=1.6,ms=5,label="五个固定权重")
        for method,color,marker,label in (("dynamic","#aa4331","D","动态权重"),("global_fit","#367357","s","训练集拟合的全局权重")):
            z=s[split,method]
            ax.scatter(100*float(z["mean_ncd_weight"]),float(z["brier"]),marker=marker,s=41,color=color,zorder=4,label=label)
        ax.set_title(title)
        ax.set_xlabel("NCDSSM-NL 的概率权重（%）")
        ax.set_xticks([0,25,50,75,100])
        ax.grid(axis="y",alpha=.22);ax.spines[["top","right"]].set_visible(False)
        ax.ticklabel_format(style="plain",useOffset=False,axis="y")
    axes[0].set_ylabel("Brier（越低越好）")
    axes[1].legend(fontsize=8,frameon=False,loc="upper right")
    fig.savefig(OUT/"动态与固定权重.png",dpi=180,bbox_inches="tight")
    plt.close(fig)
    doc=["# 从患者化验学习高血酮概率权重","",
         "动态分支的外层 Brier 优于只用 selective 概率，但落后于固定等权、直接 NCDSSM-NL 和固定 75% NCDSSM-NL。后者在五档固定权重中取得最低外层点估计。开发组的最低点估计为直接 NCDSSM-NL。","",
         "## 两个输出","",
         "连续血酮预测直接返回冻结 selective 读完电解质报告后的四分支分布。独立分类头计算 BHB ≥ 3 mmol/L 的概率，供 Brier 评价。该概率可以与连续分布的阈值尾概率不同。各配置在开发组与外层的逐窗口 CRPS 差均为零，患者等权 CRPS 分别为 0.87762 和 1.10769。","",
         "设 pS 和 pN 是两个模型读同一份报告后给出的高血酮概率。分类头输出 (1−w)pS + w pN，w 是 NCDSSM-NL 的权重。各窗口的 w 只依赖预测时可见的化验，并在三个 selective 种子间共享。","",
         "## 患者与拟合","",
         "训练采用自然缺测组 102 名患者的 147 个窗口、104 个不同终点（32 个高值）。两个源模型均提供按患者划分的三折折外概率。门控在 L20 GPU 上使用标准 Brier 损失训练，截距和斜率的平方惩罚系数分别为 0.0025 与 0.005。固定对照的 NCDSSM-NL 权重为 0%、25%、50%、75%、100%。额外的全局权重使用相同训练数据与截距惩罚。训练方案、特征和五档权重先固定，再对现成队列评分。","",
         "开发组 25 人、38 个窗口、28 个终点，其中 5 个高值。外层 30 人、47 个窗口、31 个终点，其中 7 个高值。这两个队列与 590 名基础模型训练及预训练患者均无重叠。本轮设计已经知晓外层之前的汇总结果，外层比较属于复评。预测目标是过去 72 小时自然无 BHB，电解质报告已回报后指定采血时点的确切 BHB。","",
         "每个种子先逐窗口算标准 Brier，再平均种子、同终点窗口、患者内终点，最后患者等权。区间用 4,000 次患者配对 bootstrap，固定检查点，仅反映患者抽样变异。","",
         "## 风险分支的 Brier","",
         "| 方案（固定百分比均指 NCDSSM-NL） | 开发组 | 已用外层 |","|---|---:|---:|"]
    for n,m in zip(names,methods):
        doc.append(f"| {n} | {float(s[splits[0],m]['brier']):.5f} | {float(s[splits[1],m]['brier']):.5f} |")
    doc+=["","![动态与固定权重](动态与固定权重.png)","","图中动态分支的横坐标为该组患者等权的平均权重。","","## 概率权重的公式","",
          "按训练患者权重计算特征中心与标准差，标准差下限 0.25。缺失量标准化后填 0，各 z 截断到 [−3,3]。历史报告数取不同回报时刻数，末次血糖取历史中最近回报的 log 血糖。","",
          "| 标准化变量 | 系数 |","|---|---:|"]
    feature_names=["截距","本次碳酸氢盐","本次阴离子间隙（Na−Cl−HCO₃）","末次历史 log 血糖","碳酸氢盐相对末次历史值的变化","log(1+历史报告数)","有历史血糖","有历史碳酸氢盐"]
    for label,coef in zip(feature_names,model["coefficients"]):
        doc.append(f"| {label} | {coef:+.5f} |")
    outer=s["outer_reused","dynamic"]
    doc+=["",
          f"w = sigmoid(截距 + 各标准化特征与系数乘积之和)。外层 NCDSSM-NL 的平均权重为 {float(outer['mean_ncd_weight']):.1%}，患者等权的窗口权重第 10 至第 90 百分位为 {float(outer['ncd_weight_q10']):.1%} 至 {float(outer['ncd_weight_q90']):.1%}。阴离子间隙的斜率绝对值最大，其他特征相同时，该值越高，模型给 selective 概率的权重越大。仅拟合截距时，NCDSSM-NL 权重为 {model['constant_ncd_weight']:.2%}。","",
          "## 患者配对差","",
          "| 外层对照 | 对照 Brier 减动态 Brier | 95% 区间 |","|---|---:|---:|"]
    for r in pairs:
        if r["split"]=="outer_reused":
            doc.append(f"| {names[methods.index(r['reference'])]} | {float(r['control_minus_dynamic_brier']):+.5f} | [{float(r['ci_low']):+.5f}, {float(r['ci_high']):+.5f}] |")
    doc+=["","正值表示动态权重误差较低。上表各区间均跨过零。","",
          "补充描述性诊断将动态权重冻结为每组自己的平均权重，再比较相同平均配比下的 Brier。这里的均值只用了该组化验，区间按该均值固定计算。"]
    for r in supplemental:
        if r["candidate"]=="dynamic":
            group=titles[splits.index(r["split"])]
            doc.append(f"{group}中，固定为组均值的 Brier 减动态 Brier 为 {float(r['control_minus_candidate']):+.5f}，95% 区间 [{float(r['ci_low']):+.5f}, {float(r['ci_high']):+.5f}]。")
        elif r["split"]=="outer_reused" and r["candidate"]=="fixed_75":
            doc.append(f"外层固定 75% 相对直接 NCDSSM-NL 的 Brier 改善为 {float(r['control_minus_candidate']):+.5f}，95% 区间 [{float(r['ci_low']):+.5f}, {float(r['ci_high']):+.5f}]。")
    doc+=["","## 复现","",
         "prepare_train.py 对齐历史化验、病例键与源模型折外概率。将 train_PRIVATE.npz、training_inputs.json、protocol.json 与 fit_gate.py、risk_gate.py 放在原共享盘本轮目录后运行 fit_gate.py。把生成的 frozen_gate.json 放回本地临时实验目录，运行 evaluate_gate.py 和 report.py。风险分支入口为 risk_gate.predict，门控公式文件包含完整系数和标准化参数。",""]
    (OUT/"实验报告.md").write_text("\n".join(doc),encoding="utf8")
    files=["风险评分.csv","患者配对差.csv","逐种子评分.csv","高低血酮分层.csv","补充配对诊断.csv","复现核验.json","门控公式.json","动态与固定权重.png","实验报告.md"]
    sums={name:hashlib.sha256((OUT/name).read_bytes()).hexdigest() for name in files}
    (OUT/"SHA256.json").write_text(json.dumps(sums,indent=2,ensure_ascii=False),encoding="utf8")
    with zipfile.ZipFile(OUT/"风险分支汇总数据.zip","w",compression=zipfile.ZIP_DEFLATED) as zipf:
        for name in files+["SHA256.json"]:
            zipf.write(OUT/name,name)

if __name__=="__main__":
    main()
