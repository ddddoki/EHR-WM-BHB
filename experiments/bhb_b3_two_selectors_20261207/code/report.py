"""Write the aggregate outer report from the paired bootstrap score table."""
from pathlib import Path
import csv
import json

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[4]/"现在的研究工作"/"实验结果"/HERE.name


def main():
    with (OUT/"outer_b3_paired.csv").open(encoding="utf-8-sig") as f:
        scores={(r["method"],r["comparator"]):{k:float(v) for k,v in r.items() if k not in ("method","comparator")} for r in csv.DictReader(f)}
    diag=json.loads((OUT/"selection_diagnosis.json").read_bytes())
    def interval(r):return f'{r["difference"]:+.5f} [{r["lower"]:+.5f}, {r["upper"]:+.5f}]'
    lines=["# 自然缺测外层的选报策略比较","",
           "固定第 0 折已用外层共 184 人，其中 30 人满足过去 72 小时自然无血酮、面板完整回报后另行采血测得血酮的条件。47 个合格窗口对应 31 个不同血酮终点。模型沿用冻结的三成员融合 M1 和 M2；各规则只改变读哪些报告。该外层此前用于模型设计，本次属于同院回顾性复评。","",
           "B3 等于所选报告实际带来的患者等权 CRPS 降幅减去同预算随机读取的期望降幅。正数表示选报优于随机，单位为 mmol/L。先对同一终点的窗口等权，再对患者内的终点等权，最后患者等权。按权重精确读取一半，边界并列时按同一比例分配。4,000 次按患者配对重抽中，各方法在每次重抽内重新执行同一预算。区间为配对差的百分位数区间。","",
           "| 选择规则 | B3 | 相对随机的差 [95% 区间] | M3 减该规则 [95% 区间] |",
           "|---|---:|---:|---:|"]
    names={"M3":"M3","MTGP":"MTGP","OracleImitator":"OracleImitator（CRPS 适配）","EIG-Cost":"EIG-Cost（面板适配）","EDDI":"EDDI","Random":"随机读取"}
    for k,label in names.items():
        r=scores[k,"Random"]
        lines.append(f'| {label} | {r["score"]:.5f} | {interval(r) if k!="Random" else "参照"} | {interval(scores["M3",k]) if k!="M3" else "参照"} |')
    lines+=["","[六种策略的所有配对差](outer_b3_paired.csv) · [外层 B3 与配对区间图](outer_b3.png)","",
            "## M3 与 MTGP 的分差","",
            "两种策略共同分配了全体报告权重的 45%，即半数预算中的 90%。表中独有部分包括只被一方额外分配到的边界权重。","",
            "| 实际分配 | 占全体报告权重 | 涉及窗口 | 该部分的平均实际 CRPS 降幅 | 对总体降幅的贡献 |","|---|---:|---:|---:|---:|"]
    for k,name in (("both","共同分配"),("m3_extra","M3 额外分配"),("mtgp_extra","MTGP 额外分配")):
        q=diag[k];lines.append(f'| {name} | {q["mass"]:.1%} | {q["windows"]} | {q["mean_gain"]:.5f} | {q["contribution"]:.5f} |')
    v=diag["posthoc_without_explicit_time_term"]
    left,right=diag["m3_extra"],diag["mtgp_extra"]
    lines+=["",f'MTGP 根据读报前的血酮分布，以及观察同标本三项电解质后可预计消除的方差来排序。这一计算只用历史和采血安排。对 M3 与 MTGP 各自多分配的权重，MTGP 自己预估的平均读报 CRPS 降幅分别为 {left["mtgp_predicted_report_value"]:.5f} 和 {right["mtgp_predicted_report_value"]:.5f}。这两组回报至血酮采血的加权平均间隔分别为 {left["mean_report_to_target_hours"]:.2f} 小时和 {right["mean_report_to_target_hours"]:.2f} 小时。以上比较只描述外层出现分歧的几个窗口。']
    lines+=["",f'有 {diag["patients_reallocated"]} 名患者的预算分配不同。每次剔除一人并重新分配预算，M3 减 MTGP 的点差范围为 {diag["loo_min"]:+.5f} 至 {diag["loo_max"]:+.5f}，其中 {diag["loo_reverse"]} 次 M3 领先。三个种子的 M3 残差门控系数分别为 1、0.5、0。原外层全样本上，M3 和默认选择器选中了相同的报告权重。',
            "",f'默认选择器把训练分位排名按预期收益 40%、较短回报至采血间隔 40%、学习到的收益 20% 合并，M3 在此基础上修正。事后固定其余分数，单独扣除显式时间项后，B3 为 {v["score"]:.5f}，相对原 M3 的差为 {v["change"]:+.5f} [{v["lower"]:+.5f}, {v["upper"]:+.5f}]，重新分配了全体权重的 {v["moved_mass"]:.1%}。这个敏感性分析沿用旧模型和旧外层，单独列在正式方法对照之外。',"",
            "## 两种新选择器的训练","",
            "两种适配均使用原训练分区内的 102 名自然缺测报告患者、147 个窗口和 104 个血酮终点。三套种子为 1204、4921、7351，先平均盲选分数再执行预算。历史输入与既有 EDDI 一致，包括五项化验的可见计数、末值、均值、距最近回报的时间，以及当时可知的查询时间。标准化只用训练数据。模型推理前移除真实面板和血酮终点，外层结局只用于评分。","",
            "**OracleImitator。** 将原方法的多个候选动作改为读或跳过。训练患者按原始三折生成折外预报，分别重拟合三个成员的读前与条件校准；按最终 M1+M2 的等权先验、分位映射和面板似然加权合并，再计算每个窗口读前减读后的 CRPS。训练教师的面板校准每个 Sobol 网格用 4,096 个点。学生用温度 0.5 的软标签学习读报动作，保留权重 0.5 的血酮分层分类辅助损失，宽 256、四层、训练 50 轮。外层只用学生的盲选分数。[原论文](https://arxiv.org/html/2611.26598v1)","",
            "**EIG-Cost。** 按作者实现将有掩码的分类器和条件变分自编码器移植到 PyTorch，分别训练 50 和 30 轮。分类目标为 BHB <1、1 至 <3、≥3 mmol/L。对 300 次模拟完备值计算各电解质的预期熵降，按原实现取最有信息的项目代表可读面板，统一扣除 0.005 的读报成本。选中后由共同 M2 读取整份报告。固定 50% 预算取代原来的自主停止规则。[原论文](https://www.medrxiv.org/content/10.64898/2026.08.30.26361745v1.full) · [所用作者代码版本](https://github.com/JosephBingham/EIG_Cost/tree/da1d0ce86832a764ab7a5479f278839b9fd26f12)","",
            "两种适配均通过 CUDA 小样本梯度和盲选推理检查。既有 M3、MTGP、EDDI 的重算 B3 均与固定组合的原表相符。"]
    (OUT/"实验报告.md").write_text("\n".join(lines)+"\n",encoding="utf8")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    order=["MTGP","M3","EIG-Cost","OracleImitator","Random","EDDI"]
    fig,ax=plt.subplots(figsize=(7.5,3.6),layout="constrained")
    ax.axvline(0,color="0.6",lw=.9)
    for i,k in enumerate(order):
        s=scores[k,"Random"]
        ax.plot([s["lower"],s["upper"]],[i,i],lw=2,color="#42708c")
        ax.scatter(s["score"],i,color="#8c3a24" if k=="M3" else "#214e66",zorder=2)
    ax.set_yticks(range(len(order)),order);ax.invert_yaxis()
    ax.set_title("Report selection on the reused outer cohort (30 patients)",loc="left")
    ax.set_xlabel("Additional reduction in CRPS vs random at 50% budget (mmol/L), 95% CI")
    for spine in ("top","right"):ax.spines[spine].set_visible(False)
    fig.savefig(OUT/"outer_b3.png",dpi=180);plt.close(fig)


if __name__=="__main__":main()
