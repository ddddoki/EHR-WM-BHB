from pathlib import Path
import json,csv
p=Path(__file__).resolve().parent.parent/'results'
a=json.loads((p/'logs/aggregate.json').read_text(encoding='utf-8'))
b=json.loads((p/'logs/sensitivity.json').read_text(encoding='utf-8'))
labels={'outer':'原 BHB 外层','dev':'原 BHB 开发','7':'乳酸','8':'镁','9':'磷','4':'肌酐','27':'乳酸','28':'镁','29':'磷','24':'肌酐'}
ct={r[1]:[int(r[i]) for i in [3,5,7]] for r in [x.split() for x in (p/'logs/cohorts.log').read_text(encoding='utf-8').splitlines() if x.startswith('task')]}
def title(k):
    return labels[k]+('（允许既往）' if k.isdigit() and int(k)>20 else '')
def f(t,d=5):
    return f'{t[0]:.{d}f} [{t[1]:.{d}f}, {t[2]:.{d}f}]'
def val(t,d=5):return f'{t[0]:.{d}f}'
def table(rows):
    return '\n'.join('| '+' | '.join(map(str,row))+' |' for row in rows)
keys=list(labels); ks=keys[2:]
S={k:a[k]['stats'] for k in keys};E={k:a[k]['extra'] for k in keys};R={k:b[k]['stats'] for k in ks}
assert all(ct[k][-1]==a[k]['n'] for k in ks)
assert all(abs(S[k]['G0.5_V'][0]-E[k]['G_V'][0])<1e-7 for k in keys)
assert all(abs(S[k]['delta'][0]-S[k]['hidden'][0]+S[k]['read'][0])<1e-7 for k in keys)
def save(name,rows):
    with (p/name).open('w',encoding='utf-8-sig',newline='') as o:csv.writer(o).writerows(rows)
data=[['task','marker','n','analysis','metric','point','lower95','upper95']]
for k in keys:
    for block,d in [('main',S[k]),('calibration_ablation',E[k]),('sensitivity',R.get(k,{}))]:
        for name,r in d.items():data.append([k,title(k),a[k]['n'],block,name,*r])
save('all_metrics.csv',data)
save('policy.csv',[['task','marker','n','budget','policy','gain','lower95','upper95']]+[[k,title(k),a[k]['n'],q,pol,*r]for k in keys for q in [.1,.25,.5,.75] for pol in ['V','MI','SD','short','ridge','ridge_noV','isotonic','timed_V','full'] if (r:=S[k].get(f'G{q}_{pol}')) is not None])
save('replication.csv',[['task','marker','train','validation','test','read_pct','read_low','read_high','G','G_low','G_high','G4096','G4096_low','G4096_high','alpha_dev','tempered_read_pct','temp_low','temp_high']]+[[k,title(k),*ct[k],*S[k]['pct'],*S[k]['G0.5_V'],*R[k]['G_V'],b[k]['alpha'],*R[k]['temp_pct']] for k in ks])
doc=f"""# VeriWorld 实验复评与跨标志物探索

2026-12-16 · MIMIC-IV v3.1 · GPU 服务器 · 探索性复评

## 主要判断

**镁是最值得优先验证的新任务。** 在过去 72 小时无目标结果和允许既往结果两种设置下，读全部报告及只按预估价值 V 选一半的收益区间都高于零。两个设置可能包含同一患者，不能当成两次独立复现。允许既往结果时，乳酸、磷也出现正收益，肌酐出现负收益。不能据此断言放宽历史条件造成改善，两种设置分别训练，入组患者和预测窗口也会改变。

**原 BHB 外层队列有排序信号，绝对价值校准和跨队列表现仍不稳定。** 单调回归在外层减少了预估价值与实际收益的均方误差，在开发组却提高了误差。512 与 4,096 次模拟下，均没有一项新任务能明确显示 V 优于同模型互信息。当前证据支持报告级读前估值和配对检验的可行性，尚不足以宣称一种排序策略普遍最优。

## 1　跨标志物实验

同一行内，全部读取收益为 100 × 平均 Δ / 平均隐藏 CRPS。G 为 50% 预算按 V 排序相对随机读取的额外 CRPS 下降量，归一化 G 为 100 × G / 平均隐藏 CRPS。括号为患者配对重采样的 95% 百分位区间。乳酸以 mmol/L 计，镁、磷、肌酐以 mg/dL 计，绝对 G 不跨任务相加。

| 任务 | 训练 / 验证 / 测试人数 | 全读降幅 % | 半预算 G | 归一化 G % |
|---|---:|---:|---:|---:|
{table([[title(k),' / '.join(map(str,ct[k])),f(S[k]['pct'],2),f(S[k]['G0.5_V']),f(S[k]['Gnorm_V'],2)] for k in ks])}

前四行仅纳入预测起点前 72 小时内无已报告目标结果的窗口。后四行取消该限制。严格肌酐仅 16 名测试患者、9 名验证患者，解释以样本稀少为前提。入组标准使用纳入数据中可用的数值记录，未建模删失检测。

## 2　原模型的价值校准和排序

沿用 102 名训练患者的折外预测来拟合校准器。原外层 30 人、47 个窗口，开发组 25 人、38 个窗口，两组都曾参与模型修订。原模型从存档读取，点估计已对照 r1。本文区间采用新重采样种子，与上一轮有小幅差异。

| 队列 | 平均 V | 平均 Δ | 全读降幅 % | 只用 V 的 G | 原修正策略的 G |
|---|---:|---:|---:|---:|---:|
{table([[title(k),val(S[k]['V']),val(S[k]['delta']),f(S[k]['pct'],2),f(S[k]['G0.5_V']),f(S[k]['G0.5_full'])] for k in keys[:2]])}

| 预估方法 | 外层 MSE | 开发 MSE | 外层相对原始 V 的 MSE 差 | 开发 MSE 差 |
|---|---:|---:|---:|---:|
{table([[name,val(E['outer']['mse_'+m]),val(E['dev']['mse_'+m]),f(E['outer']['mse_diff_'+m]),f(E['dev']['mse_diff_'+m])]for m,name in [('V','原始 V'),('mean','训练平均'),('scale','比例校准'),('linear','线性校准'),('isotonic','单调回归'),('timed_V','V 与剩余时间'),('ridge','多变量岭回归'),('ridge_noV','岭回归去除 V')]])}

MSE 以逐窗口实际收益 Δ 为参照，包含结果噪声。它不等于纯校准误差。单调回归的外层 MSE 下降约 {100*(1-E['outer']['mse_isotonic'][0]/E['outer']['mse_V'][0]):.1f}%，开发组上升约 {100*(E['dev']['mse_isotonic'][0]/E['dev']['mse_V'][0]-1):.1f}%。BHB 多变量模型使用 V、四分位距、状态熵、剩余时间、报告可用时间、历史密度及阈值概率。岭惩罚系数 0.5。加入 V 相对去掉 V 的配对 G 差为外层 {f(E['outer']['ridge_diff'])}、开发 {f(E['dev']['ridge_diff'])}。

## 3　更新机制和读取预算

仅重加权保留读前分量的均值与尺度，仅分量更新使用面板残差更新均值和条件尺度、保留先验权重。消融均在同一已训练模型上进行。下表前三项为全部报告的平均配对收益，末四项为按 V 排序的额外收益。

| 任务 | 完整 | 仅重加权 | 仅分量更新 | 10% | 25% | 50% | 75% |
|---|---:|---:|---:|---:|---:|---:|---:|
{table([[title(k),*[val(E[k][m]) for m in ['full','reweight','shift']],*[val(S[k][f'G{q}_V']) for q in [.1,.25,.5,.75]]] for k in keys])}

在 BHB 外层，仅重加权减完整更新为 {f(E['outer']['reweight_minus_full'])}，仅分量更新减完整更新为 {f(E['outer']['shift_minus_full'])}。开发组相应区间均包含零。对肌酐的负结果，保守更新可减轻损失，但不能据此删除不利任务。

## 4　同模型对照与稳定性

| 任务 | 512 次 V 减 MI | 512 次 V 减读前不确定性 | 4096 次 V 的 G | 4096 次 V 减 MI |
|---|---:|---:|---:|---:|
{table([[title(k),f(S[k]['Vminus_MI']),f(S[k]['Vminus_SD']),f(R[k]['G_V']),f(R[k]['Vminus_MI'])] for k in ks])}

| 任务 | 三种子各自排序的 G（共用集成读报器） | 开发集所选 α | 混合更新后全读降幅 % | 岭回归加入 V 的 G 差 |
|---|---:|---:|---:|---:|
{table([[title(k),' / '.join(val(R[k]['G_seed'+str(i)]) for i in range(3)),round(b[k]['alpha'],3),f(R[k]['temp_pct'],2),f(E[k]['ridge_diff'])] for k in ks])}

新任务使用验证集拟合附加校准器。岭回归以读前标准差、时间、历史计数和可选的 V 为预测量。混合更新采用 Fα = (1−α)F0 + αF1。D 为两条 CDF 的平方距离积分，实际收益为 αΔ + α(1−α)D。验证集最大化该二次式的均值并限定 α 在 [0,1]。附加比较在初步回放后提出，均为探索性，不能作为预注册证据。

## 5　复现实验设置

- 候选人来自 MIMIC-IV v3.1，筛去全部 1,819 名带有 BHB 项目记录的患者，确认其中包含原 922 名患者。按患者哈希分 70% 训练、10% 验证和 20% 测试，每项设置每人只保留首个合格窗口。任务之间允许重叠，测试人数不可简单相加。
- 成人住院记录，按正式入院时间每 6 小时定义起点。历史限于起点前 72 小时内采集且已报告的数值检验，最多 48 个事件。采用同标本钠、氯、碳酸氢盐，面板完整可用时间早于后续独立目标采血，目标在起点后 12 小时内。要求采血在住院时段内、有明确住院关联。可用时间与未来目标时间作为回放查询条件，不能据此声称在线临床分诊效益。
- 新任务采用精简复现。两层事件 Transformer、四个有序分量、条件高斯面板及对数目标分布，预估价值和实测值共享条件更新。各任务独立训练，使用种子 1204、4921、7351，每个模型 16 轮，以验证损失选检查点。三成员等权组成 12 分量联合模型。无原 BHB 预训练、分位桥或 M3 边界修正。该实验检验方法在新任务上的表现，不是原模型权重迁移。
- 使用对数正态混合的解析 CRPS。以两组各 256 个 Sobol 样本估计 V 和同一模型的连续互信息，再以独立的 4,096 点序列核对。目标时间、面板采集与可用时间均为回放已给定的条件。分数越小越好。所有 G 以随机读取为零线；分数并列按剩余权重拆分。
- 4,000 次患者配对 bootstrap，种子 20261216，重算预算分配。原 BHB 先按采血和患者等权，新任务每人一个窗口。区间条件于已拟合模型，未包含训练随机性及模型选择偏差，未校正多重比较。不做跨任务显著性汇总。

## 6　数据隔离记录

额外 BHB 筛查先于旧隔离清单核对。922 人之外的两个新窗口设置已分别回放 39 和 45 人，存在重叠，且可能涉及 2026-11-28 清单中的 190 名隔离患者。已接触汇总结果，不得将相关样本再标作未经查看的独立验证。两组未用于拟合或选择参数，结果不进入上述表格和汇总文件。其余四项新任务明确排除了所有 BHB 患者。原模型尚无已确认独立的外部 BHB 验证。

## 文件

- replication.csv 为跨标志物主表，policy.csv 为四档预算表，all_metrics.csv 包含全部纳入的配对区间。区间列为 lower95 和 upper95。
- logs/aggregate.json、logs/sensitivity.json 为本地复算来源。旧模型 SD 字段表示读前四分位距，新模型表示标准差。short 按报告至目标的剩余时间从短到长排序。Vminus 为 V 减对照。covA 和 covB 将预估与实际策略收益的差分解为选择与 V−D、D−Δ 的协方差。
"""
(p/'实验报告.md').write_text(doc.replace('；','，'),encoding='utf8')
print('report ready',len(data)-1)
