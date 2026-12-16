from pathlib import Path
import csv,json
p=Path(__file__).resolve().parent.parent/'results'
data={k:json.loads((p/(k+'_summary.json')).read_text(encoding='utf-8')) for k in ['outer','dev']}
def fmt(v):
    if v[0] is None:return 'NA'
    return f'{v[0]:.4f} [{v[1]:.4f}, {v[2]:.4f}]'
def table(keys,base):
    return '\n'.join('| '+k+' | '+' | '.join(fmt(base(d)[k]) if k in base(d) else '—' for d in data.values())+' |' for k in keys)
def policy(d):
    return {k:r['G'] for k,r in d['budgets']['0.5'].items() if isinstance(r,dict)}
def writecsv(name,rows):
    with (p/name).open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.writer(f);w.writerows(rows)
rows=[['cohort','budget','selector','metric','point','lower95','upper95','valid_bootstraps']]
strata=[['cohort','feature','group','patients','windows','weight','metric','point','lower95','upper95','valid_bootstraps']]
for sp,d in data.items():
    for budget,result in d['budgets'].items():
        for k,x in result.items():
            if isinstance(x,dict):
                for metric,a in x.items():rows.append([sp,budget,k,metric,*a])
            else: rows.append([sp,budget,k,'paired_difference',*x])
    for key in ['overall','V_strata','ell_strata','density_strata','entropy_strata','h_strata']:
        for i,g in enumerate([d[key]] if key=='overall' else d[key]):
            for field,a in g.items():
                if isinstance(a,list):strata.append([sp,key,i+1,g['people'],g['windows'],g['mass'],field,*a])
writecsv('selection.csv',rows);writecsv('calibration.csv',strata)
doc=f"""# VeriWorld 读报价值复评 · 2026-12-16

这是对既有 MIMIC-IV 血酮任务的探索性复评。两组均参与过早期模型修改，外层队列还影响过边界修正的设计。两组均不能作为独立验证。本次没有重训 Transformer，也没有新增患者或其他标志物。

## 主要结果

在外层队列，完整策略在 50% 预算下优于随机读取。开发队列未复现这一优势。单独按 V 排序的外层点估计略高于完整策略，两者配对差异区间跨零。删除选择器中显式 V 特征并重新拟合，保留历史打分和边界修正，两组半预算收益均未变化。这个消融不能排除其他输入携带相同信息。

外层平均预估收益 0.0343，实际收益 0.2279，差值 V−Δ 的区间完全低于零。V 在外层能区分高低收益，但明显低估绝对幅度。开发队列的高低组收益差异方向相反，区间较宽。当前结果不足以宣称价值已校准，或显式 V 对完整策略具有独立增益。

## 预测与校准

训练集为 102 人、104 次目标采血、147 个窗口。外层 30 人、31 次采血、47 个窗口。开发组 25 人、28 次采血、38 个窗口。先对同一次采血的窗口平均，再对每名患者的采血平均，最后对患者等权平均。表中为点估计及 4,000 次患者配对 bootstrap 的 95% 百分位区间。CRPS 与绝对收益单位均为 mmol/L。

| 指标 | 外层 | 开发 |
|---|---|---|
{table(['hidden','read','pct','V','D','delta','A','B','total_gap','slope','intercept'],lambda d:d['overall'])}

pct 为读取全部报告后的相对 CRPS 降幅（%）。V 为读前模拟的期望收益，D 为读取真实报告后两条预测 CDF 的平方差积分，delta 为同一后续血样上的实际 CRPS 下降量。A = V−D，B = D−delta。线性校准模型为 delta = intercept + slope × V。截距和斜率的理想值分别为 0 和 1。

## 50% 加权读取预算

每个数为相对随机读取的额外 CRPS 收益 G。所有策略共享冻结读报器。每次重采样时重新排序、按权重分配并对边界同分项按比例拆分。

| 选择策略 | 外层 | 开发 |
|---|---|---|
{table(['full','policy','V','MI','iqr','timing','history_time','noV_revised','noV','MTGP','EDDI','EIG-Cost','OracleImitator'],policy)}

full 为原始 policy 加已存档的边界修正。noV 和 noV_revised 分别对应删除显式 V、删除后再应用相同边界修正。两者均保留旧版增益预测器。MI 使用相同联合模型的连续条件互信息。timing 用报告可用时间和剩余间隔，history_time 增加检验密度、读前中位数、四分位距及 3 mmol/L 阈值概率。两项对照均在训练集折外预测上拟合。破折号表示本轮未计算。

| 50% 预算配对差 | 外层 | 开发 |
|---|---|---|
{table(['full − MTGP','full − V','full − noV_revised','V − MI'],lambda d:dict({'full − '+k:r['full_minus'] for k,r in d['budgets']['0.5'].items() if isinstance(r,dict)},**{'V − MI':d['budgets']['0.5']['V_minus_MI']}))}

区间以患者为重采样单位，未校正多重比较或早期模型选择。高、低组用训练折外加权三分位数确定。剩余间隔对比按共同支持的预测跨度分层，外层仅 2,410 次、开发仅 2,428 次重采样保留全部所需单元，该对比只作探索。

## 计算与复核

- GPU 服务器 的 L20 上完成三个种子（1204、4921、7351）的回放与折外输入重建。首次回放 10.1 秒，5、6、7 号卡并行重建各用约 113、117、109 秒。GPU 采样记录只覆盖运行的一部分。
- 使用冻结三成员模型。两组全部 85 个窗口的读前和读后分数均通过原存档数值校验。V 主估计使用每成员 512 个 Sobol 点与 96 点积分，另用四组 1,024 点模拟及 192 点积分复核。MI 汇总四组高分辨率模拟。
- 读报模型十折训练输出用于设定分层阈值。边界修正沿用原有三折训练参考表和冻结混合系数。两者不互换。外层辅助排序分数与原存档逐项一致，完整策略及 MTGP 收益复现。开发组的修正策略为本轮追加复评。
- selection.csv 给出 10%、25%、50%、75% 的 G、预估 G、两个协方差项、完整策略减各对照及 V 减 MI。calibration.csv 给出分层汇总。两个 summary.json 还包含训练切点与组间对比。数值数组依次为点估计、95% 区间上下限、有效重采样次数。
- 后续需要未用于调参的患者及跨标志物验证。以上结果不能代替这两项实验。
"""
(p/'实验报告.md').write_text(doc,encoding='utf-8')
for sp,d in data.items():
    for res in d['budgets'].values():
        for v in res.values():
            if isinstance(v,dict): assert abs(v['predicted'][0]-v['G'][0]-v['covA'][0]-v['covB'][0])<1e-10
print('checks ok',len(rows),len(strata))
