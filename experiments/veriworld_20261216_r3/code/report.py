"""Rebuild aggregate tables and verify all matched baselines. Run from a checkout containing rounds 2 and 3."""
import csv,json
from pathlib import Path
from math import isfinite
base=Path(__file__).resolve().parent.parent/'results'
logs=base/'logs'
old=base.parent.parent/'veriworld_20261216_r2'/'results'
def read(name):
    with open(old/name,encoding='utf-8-sig') as f:return list(csv.DictReader(f))
ref={(r['task'],r['metric']):float(r['point']) for r in read('all_metrics.csv') if r['analysis']=='main'}
fix={r['task']:float(r['tempered_read_pct']) for r in read('replication.csv')}
keys=['outer','dev','7','8','9','4','27','28','29','24']
names=['BHB 外层','BHB 开发','乳酸','镁','磷','肌酐','乳酸†','镁†','磷†','肌酐†']
diag={r['task']:r['metrics'] for s in (logs/'diagnostic.log').read_text(encoding='utf-8').splitlines() if s.startswith('{') for r in [json.loads(s)]}
def load(p):return json.loads((logs/p).read_text(encoding='utf-8'))
def write(name,lines):
    with open(base/name,'w',encoding='utf-8-sig',newline='') as f:csv.writer(f).writerows(lines)
full=[['task','marker','nfit','ntest','metric','estimate','lower95','upper95']]
pen=[['task','marker','direct','residual','A','B','affine','sigmoid','sd_affine','sd_sigmoid','additivity_error']]
out={}
def md(names,places=5):
    a=[]
    for key,name in zip(keys,labels):
        n,q=out[key]
        a.append('| '+name+' | '+str(n)+' | '+' | '.join(f'{q[k][0]:.{places}f}' for k in names)+' |')
    return '\n'.join(a)
def ci(s,k,pr=5):
    est,l,u=out[s][1][k]
    return f'{est:.{pr}f} [{l:.{pr}f}, {u:.{pr}f}]'
labels=names
errors=[]
for key,name in zip(keys,names):
    x=load('result_'+key+'.json');ck=load('check_'+key+'.json')
    m=x['metrics'];q={**m,**ck['metrics'],**diag[key]}
    assert ck['task']==key==x['task'] and ck['additivity']<1e-8
    for k in m.keys()&ck['metrics'].keys():assert abs(m[k][0]-ck['metrics'][k][0])<1e-8
    for s,t in [('G0.5_V','G50_raw'),('G0.5_MI','G50_MI'),('pct','percent_full'),('D','D'),('V','V')]:
        errors.append(abs(m[t][0]-ref[key,s]))
    if key in fix:errors.append(abs(m['percent_fixed'][0]-fix[key]))
    for alg in ['adaptive','bounded']:
        assert abs(q['percent_'+alg+'_vs_fixed'][0]-q[alg+'_personalization'][0]-q[alg+'_constant_shift'][0])<1e-9
    for a,b in q.items():
        assert len(b)==3 and all(map(isfinite,b)) and b[1]<=b[2]
        full.append([key,name,x['nfit'],x['n'],a,*b])
    pen.append([key,name,*x['penalties'],ck['penalty'],ck['sd_affine'],ck['sd_bound'],ck['additivity']])
    out[key]=x['n'],q
assert max(errors)<1e-8
write('metrics.csv',full);write('parameters.csv',pen)
print('matched',len(errors),'max error',max(errors),'metrics',len(full)-1)
report=f"""# VeriWorld 第三轮实验 · 价值纠偏与自适应更新

2026-12-16 · GPU 服务器 · MIMIC-IV v3.1 · 探索性复评

## 主要判断

1. 价值分解适合诊断误差。分解纠偏在 BHB 外层、乳酸（严格历史）、磷和肌酐（允许既往结果）降低了逐窗口收益预测 MSE，严格历史的磷反而变差。50% 预算下，10 个设置均未显示分解排序对原始 V 的明确优势。
2. 自适应线性更新未稳定超过验证集拟合的固定强度。非线性补充分析在肌酐上减轻了损失，但均值对照显示主要收益来自整体缩小更新幅度。允许既往结果的磷出现较小的个体化信号，值得单独复核。
3. 建议保留理论分解、共享读取器和配对验证为三项贡献，把两种改进作为探索性分析。尚无依据宣称它们普遍提高性能。

## 一、价值纠偏

使用患者级五折交叉验证，以拟合集上的折外 MSE 选择每个岭回归头的正则系数。所有头使用相同读前特征。直接模型拟合 Δ，单残差模型拟合 V−Δ 后从 V 扣除，分解模型分别拟合 A=V−D 与 B=D−Δ 后从 V 扣除。V 是预测收益，D 是真实报告引起的预测 CDF 平方距离积分，Δ 是同一结局上读前减读后的 CRPS。拟合目标含结局，测试排序输入不含报告值、D 和结局。

下表是 50% 预算、冻结原读报器、以随机读取为零点的额外 CRPS 收益 G。正值更好。BHB、乳酸为 mmol/L，其余为 mg/dL，不跨任务合并。† 允许既往目标结果；其余任务要求前 72 小时无目标报告。BHB 两行共用训练来源。

| 测试设置 | 人数 | 原始 V | 直接 Δ | 单残差 | 分解 | 同模型 MI | 分解减 V |
|---|---:|---:|---:|---:|---:|---:|---:|
{md(['G50_raw','G50_direct','G50_residual','G50_decomp','G50_MI','G50_decomp_vs_raw'])}

### 估值误差与排序

| 测试设置 | 人数 | 原始 MSE | 直接 MSE | 单残差 MSE | 分解 MSE | 分解减 V |
|---|---:|---:|---:|---:|---:|---:|
{md(['mse_raw','mse_direct','mse_residual','mse_decomp','mse_decomp_vs_raw'],6)}

- BHB 外层的分解 MSE 比原始 V 低 {ci('outer','mse_decomp_vs_raw',6)}（带符号差，下同），但相对单残差为 {ci('outer','mse_decomp_vs_residual',6)}。分解模型两个头都高度收缩，近似只校正均值，排序收益没有变化。MSE 包含真实结局波动，不能直接等同于纯校准误差。
- 严格历史乳酸上，分解相对 V 的 G 差为 {ci('7','G50_decomp_vs_raw',6)}，直接 Δ 相对 V 为 {ci('7','G50_direct_vs_raw',6)}。后者的正信号需要谨慎解释，交叉验证为直接模型选了极高正则，预测幅度很小，排序仍可能保留方向。固定正则 0.5 的复核为 {ci('7','G50_ridge05_vs_raw',6)}。
- **分解的可识别增益。** 同特征、同权重、同正则的线性岭回归对目标是线性算子，分开预测 A 与 B 后相加，等于直接预测 A+B。本轮逐任务逐系数验证，最大绝对偏差 {max(x[-1] for x in pen[1:]):.2g}。两头独立选正则才可能产生差异。仅把总误差拆成两项不会自动提升排序。

## 二、自适应证据更新

读后使用 Fλ=(1−λ)F₀+λF₁。相对隐藏报告的 CRPS 收益精确等于 λΔ+λ(1−λ)D。固定强度使用拟合集上最优常数 λ=clip((平均 Δ+平均 D)/(2 平均 D),0,1)。主实验用带截距的正则化线性函数最大化上述二次目标，再将输出限制在 [0,1]。正则由五折验证实际截断后收益选择。读后特征额外含 D、log(D+1e−8) 和三项报告值。用测试结局计算评分，更新强度已提前冻结。

表中给出读取全部报告时，相对隐藏报告基线的平均 CRPS 降幅（%）。正值为改善。最后一列为线性自适应减固定的百分点差。非线性为看到主结果后追加的敏感性实验。

| 测试设置 | 人数 | 完整更新 | 固定 | 线性自适应 | 非线性 | 线性减固定 |
|---|---:|---:|---:|---:|---:|---:|
{md(['percent_full','percent_fixed','percent_adaptive','percent_bounded','percent_adaptive_vs_fixed'],4)}

### 个体化是否必要

补充的 Sigmoid 门控用相同特征，Adam 优化 100 步，步长 0.05，正则取 0.01、0.1、1、10，允许交叉验证选择固定策略。10 个设置中 {sum(x[7]=='fixed' for x in pen[1:])} 个直接选择固定策略。另做同均值诊断，将每人的更新权重换成该测试批次的加权均值，逐次重采样重算均值。该对照仅解释收益来源，不是部署策略，也不使用真实结局设置均值。

- 允许既往结果的肌酐上，非线性相对固定改善 {ci('24','percent_bounded_vs_fixed',4)} 个百分点。固定权重 0.767 降至非线性平均 0.695。将权重统一换成新均值的贡献为 {ci('24','bounded_constant_shift',4)}，个体化贡献为 {ci('24','bounded_personalization',4)} 个百分点。非线性相对隐藏基线的降幅为 {ci('24','percent_bounded',4)}%，仍未显示正收益。
- 允许既往结果的磷上，线性更新相对同均值对照为 {ci('29','adaptive_personalization',4)} 个百分点，但相对原固定策略为 {ci('29','percent_adaptive_vs_fixed',4)}，后者区间含零。非线性相对原固定策略为 {ci('29','percent_bounded_vs_fixed',5)}，绝对量很小。

## 三、两个模块合并

在 50% 预算下改用分解排序并只更新被选中的报告，未选者保留原预测。表内为对隐藏基线的平均绝对 CRPS 收益，不是相对于随机读取的 G。最后一列为合并方案减原策略。原策略在这里指直接 V 排序搭配完整更新。

| 测试设置 | 人数 | 原策略 | 仅换排序 | 仅换线性更新 | 合并 | 合并减原策略 |
|---|---:|---:|---:|---:|---:|---:|
{md(['joint_raw_full','joint_decomp_full','joint_raw_adaptive','joint_decomp_adaptive','joint_decomp_adaptive_vs_raw_full'])}

严格历史乳酸的配对差为 {ci('7','joint_decomp_adaptive_vs_raw_full',6)}。允许既往结果的肌酐为 {ci('24','joint_decomp_adaptive_vs_raw_full',6)}，但前后均为负收益。该组合分析与单独模块的评价目标不同。

## 四、复核与限制

- BHB 使用 102 名训练患者的 147 个折外窗口拟合，原开发和外层都曾影响模型修订。三种子冻结更新重新计算了训练 D，复核训练两次评分和两个评价组的 D。四项额外指标复用各自的原验证集拟合，原测试集评价。拟合人数详见 metrics.csv。不得把已查看的测试结果当作独立确认，允许既往结果与严格设置之间的差别也不能归因于单个历史变量。
- BHB 使用 V、先验四分位距、报告至目标间隔、报告可用时间、历史密度、状态熵与阈值概率。其他任务使用 V、先验标准差、时间间隔、报告可用时间和历史事件数。依原方案已知后续采血时间，仅属离线回放。严格肌酐仅 9 名拟合、16 名测试患者。
- 编码器和原条件读取器保持冻结。BHB 先按窗口、采血和患者分层加权，其余任务每人一个窗口。患者级配对 bootstrap 4,000 次，重算预算分配，分界并列按比例读取。方括号为未校正的 95% 百分位区间，不包含再训练或模型选择的不确定性。任务间可能有患者重叠。
- 已校验 {len(errors)} 项历史点估计，最大绝对偏差 {max(errors):.3g}。包括原始 V 和 MI 的半预算收益、全读降幅、V、D，以及 8 个新任务的固定更新降幅。全量区间和四档预算见 metrics.csv，正则系数和权重标准差见 parameters.csv。复现脚本及说明见 [code](../code)，计算依据见 [logs](logs)。归档不含患者级文件。
"""
(base/'实验报告.md').write_text(report,encoding='utf-8')
