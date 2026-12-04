"""Write a report and a digest-verified patient-aggregate release from the actual scorecards."""
import csv
import hashlib
import json
from pathlib import Path
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent
OUT=Path('现在的研究工作/实验结果')/HERE.name
def read(stem):
    with (OUT/(stem+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def weighted_table():
    return {r['model']:r for r in read('血酮预测与基线') if r['history']=='natural'}
NAMES={'selective':'归档修订版','anchored':'锁定读前分布的报告修正','candidate':'三状态等权混合','NCDSSM-NL':'NCDSSM-NL','original':'原患者路由 D4','compact-D4-pre':'紧凑 D4','HealthArc':'HealthArc','GRU-D':'GRU-D','GraFITi':'GraFITi','MTGP':'MTGP'}
def pairtext(r,k):
    return f"{float(r[k+'_gain']):+.5f} [{float(r[k+'_gain_lo']):+.5f}, {float(r[k+'_gain_hi']):+.5f}]"
def make_report():
    table=weighted_table()
    ref=table['NCDSSM-NL'];best=table['anchored'];prev=table['selective']
    passed=all(float(best[k])<min(float(ref[k]),float(prev[k])) for k in ('crps','brier'))
    header='锁定读前分布的修正在两个主指标上均取得较低点估计。' if passed else '锁定读前分布的修正尚未同时达到两项主指标的改进目标。'
    lines=['# 稀疏 EHR 血酮预测的两项报告读出实验','',header,
           '', '主比较在前次相同的自然缺测开发患者上进行，共 25 人、38 窗口、28 个独立终点，其中 5 个 BHB ≥ 3 mmol/L。指标按患者等权，重叠终点沿用原嵌套权重。三个 D4 种子各自评分后取均值，区间通过 4,000 次患者整群重抽得到。','',
           '| 模型 | 读前 CRPS | 读后 CRPS ↓ | 高血酮 Brier ↓ | 读后 MAE | 90% 覆盖率 | 90% 宽度 | WIS ↓ |',
           '|---|---:|---:|---:|---:|---:|---:|---:|']
    for m in ['original','selective','candidate','anchored','NCDSSM-NL','compact-D4-pre','GRU-D','MTGP','HealthArc','GraFITi']:
        r=table[m]
        lines.append('| '+NAMES[m]+' | '+' | '.join([f"{float(r[k]):.5f}" for k in ('blind_crps','crps','brier','mae')]+[f"{float(r['coverage90']):.1%}",f"{float(r['width90']):.3f}",f"{float(r['wis']):.5f}"])+' |')
    lines+=['','## 与原先两项对照的患者配对差','','下表为对照误差减去候选误差。正值表示候选的误差较低。方括号内为患者配对的 95% 区间。','',
            '| 候选 | 对照 | CRPS 差 | Brier 差 |','|---|---|---:|---:|']
    for m,file in [('candidate','患者配对差'),('anchored','保持读前分布的患者配对差')]:
        for r in read(file):
            if r['reference'] in ('selective','NCDSSM-NL'):
                lines.append(f"| {NAMES[m]} | {NAMES[r['reference']]} | {pairtext(r,'crps')} | {pairtext(r,'brier')} |")
    lines+=['','## 改动与误差来源','',
            '第一种修正增加 21 个参数，使用有序 probit 模型将患者历史和实际电解质映射为低、中、高状态概率，各状态给出一个连续的对数正态分布。新模型与旧版各占一半。它改善了高值终点的风险分数，同时增加了低值终点的风险高估，整体目标未达到。','',
            '看到第一种修正的开发集结果后，追加第二种结构。它锁定归档版的每个读前血酮分布、面板分布、四分支后验权重和报告选择规则。两个可学习系数仅调整血酮与报告阴离子间隙、碳酸氢根的条件关联。通过重新分配回归部分和残差部分的方差，血酮的读前分布在任意系数下都与旧版相同。','',
            '以训练患者的三折折外 D4 和 NCDSSM-NL 预测拟合两个系数。三个训练折的 NCDSSM 按原八轮训练配置分别重训，每一折的归一化和权重拟合均排除该折的所有患者。两个候选均使用 B 训练集的 124 人、213 窗口、279 个可见性视图，盲读与已读使用相同患者和终点。A 任务继续调用归档版本。与 NCDSSM 的比较包含共享的盲读参照。','',
            '| 模型 | 实测低于 3 的预测高值概率 | 对应 Brier | 实测至少为 3 的预测高值概率 | 对应 Brier |',
            '|---|---:|---:|---:|---:|']
    strata=read('实测高低值分层')
    for m in ['selective','candidate','anchored','NCDSSM-NL']:
        pair=[next(r for r in strata if r['model']==m and r['at_least_3']==str(v)) for v in (False,True)]
        lines.append('| '+NAMES[m]+' | '+' | '.join(x for r in pair for x in (f"{float(r['prob']):.1%}",f"{float(r['brier']):.5f}"))+' |')
    lines+=['','## 五项评测','','| 评测 | 归档修订版 | 三状态混合 | 锁定读前分布 |','|---|---:|---:|---:|']
    bench=read('五项评测')
    labels=['全遮挡读前 CRPS ↓','读报告 CRPS 降幅 ↑','对同读取率随机规则的收益 ↑','高血酮 Brier ↓','四维联合能量分数 ↓']
    for k,label in enumerate(labels,1):
        vals=[next(r for r in bench if r['model']==m and r['bench']=='B'+str(k)) for m in ('selective','candidate','anchored')]
        lines.append('| '+label+' | '+' | '.join(f"{float(r['value']):.5f}" for r in vals)+' |')
    ni=read('联合分数积分验收')
    err=max(float(r['control_abs_error']) for r in ni)
    lines+=['',f'三状态混合的四维分数用配对 Sobol 积分估算。八次扰动、每次 16,384 对抽样，对照确定性积分的最大绝对偏差为 {err:.6f}。锁定读前分布模型与旧版直接使用原联合高斯混合的确定性积分。三种模型的三维电解质边缘一致。','',
            '本轮延续同一个开发集。第二个候选的设计受第一个候选在该开发集上的表现启发。模型系数均由训练患者拟合，外层留出集仍封存。少数高值终点会显著影响 Brier，点估计领先幅度须与配对区间一起解释。','',
            '[患者配对区间](保持读前分布的患者配对差.csv) · [完整五项评测](五项评测.csv) · [三折训练与检查点校验](保持读前分布的训练验收.json) · [方案与公式](实验配置.md)']
    audit=json.loads((OUT/'保持读前分布的训练验收.json').read_text('utf8'))
    rates=read('保持读前分布的训练折外诊断')
    check=next(r for r in rates if r['history']=='natural')
    details=['','## 训练折外检查与系数','',
             '三个 NCDSSM 训练折的留出患者人数依次为 '+ '、'.join(str(r['held_patients']) for r in audit['reference_folds'])+'。训练自然缺测组共有 '+check['patients']+' 人。用训练折外基模型预测做二阶段交叉拟合诊断时，旧版与新修正的读后 CRPS 分别为 '+f"{float(check['old_crps']):.5f}、{float(check['crps']):.5f}"+'，Brier 分别为 '+f"{float(check['old_brier']):.5f}、{float(check['brier']):.5f}"+'。这项诊断复用了基模型折外预测，正式模型比较采用独立于训练患者的开发组。','',
             '| D4 种子 | 阴离子间隙系数 | 碳酸氢根降低系数 | 读前分布最大数值差 |','|---:|---:|---:|---:|']
    for r in audit['readouts']:
        a,b=r['params']
        details.append(f"| {r['seed']} | {a:.4f} | {b:.4f} | {r['blind_error']:.2g} |")
    lines[-1:-1]=details+['']
    (OUT/'实验报告.md').write_text('\n'.join(lines)+'\n','utf8')
    return table
def plot(table):
    colors=['#7b8991','#c07b48','#087c72','#685987'];models=['selective','candidate','anchored','NCDSSM-NL']
    fig,axes=plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
    for ax,key,caption in zip(axes,('crps','brier'),('Read CRPS','High-BHB Brier score')):
        for i,(m,c) in enumerate(zip(models,colors)):
            r=table[m];v,lo,hi=(float(r[key+s]) for s in ('','_lo','_hi'))
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,color=c)
        ax.set_yticks(range(4),['Archived selective','Three states','Fixed blind marginal','NCDSSM-NL'] if key=='crps' else ['']*4)
        ax.set_ylim(3.5,-.5);ax.set_xlabel(caption+' (lower is better)');ax.grid(axis='x',alpha=.18)
        ax.spines[['top','right']].set_visible(False)
    fig.suptitle('After reading the electrolyte panel  ·  25 validation patients',fontweight='bold')
    fig.savefig(OUT/'读后误差对照.png',dpi=150);plt.close(fig)
def package():
    names=[p.name for p in sorted(OUT.glob('*.csv'))]
    (OUT/'实验配置.md').write_bytes((HERE/'实验配置.md').read_bytes())
    names+=['实验报告.md','实验配置.md','读后误差对照.png','训练与检查点.json','保持读前分布的训练验收.json']
    src=Path('tmp')/HERE.name
    if all((src/f'{s}-live.json').is_file() for s in (1204,4921,7351)):
        live={s:json.loads((src/f'{s}-live.json').read_text()) for s in (1204,4921,7351)}
        (OUT/'端到端推理验收.json').write_text(json.dumps(live,indent=2),'utf8')
        names.append('端到端推理验收.json')
    assert all('PRIVATE' not in n for n in names)
    hashes={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names}
    (OUT/'SHA256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),'utf8')
    with zipfile.ZipFile(OUT/'报告读出实验聚合数据.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in names+['SHA256.json']:z.write(OUT/n,n)
    with zipfile.ZipFile(OUT/'报告读出实验聚合数据.zip') as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==s for n,s in hashes.items())
if __name__=='__main__':
    plot(make_report())
    package()
