"""Generate a patient-aggregate report, comparison figure and verified portable archive."""
from pathlib import Path
import csv
import hashlib
import json
import shutil
import zipfile
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
HERE=Path(__file__).resolve().parent
OUT=Path('现在的研究工作/实验结果')/HERE.name
def rows(file):
    with (OUT/(file+'.csv')).open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def plot(data):
    names=('selective','NCDSSM-NL','equal_pool','brier_pool','beta')
    labels=('Archived selective','Direct NCDSSM','Equal pool','Fitted risk pool','Beta calibration')
    colors=('#627888','#b86a37','#949393','#087b6b','#796391')
    fig,ax=plt.subplots(figsize=(7.7,3.9),layout='constrained')
    for i,(m,c) in enumerate(zip(names,colors)):
        r=data[m];v,l,h=[float(r['brier'+s]) for s in ('','_lo','_hi')]
        ax.errorbar(v,i,xerr=[[v-l],[h-v]],color=c,fmt='o',capsize=3)
    ax.set_yticks(range(len(labels)),labels);ax.set_ylim(len(labels)-.5,-.5)
    ax.set_title('High-BHB risk after the electrolyte report',loc='left',fontweight='bold')
    ax.set_xlabel('Brier score (lower is better)  ·  95% patient-bootstrap interval')
    ax.xaxis.set_major_locator(MaxNLocator(6));ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='x',alpha=.18);fig.savefig(OUT/'高血酮概率评分.png',dpi=150);plt.close(fig)
def report():
    data={r['model']:r for r in rows('同人评分') if r['history']=='natural'}
    val=data['brier_pool'];old=data['selective'];ncd=data['NCDSSM-NL']
    audit=json.loads((OUT/'训练与推理核验.json').read_text('utf8'));cfg=audit['fit'];w=cfg['ncd_weight']
    bp=float(val['brier'])<min(float(old['brier']),float(ncd['brier']))
    cp=float(val['crps'])<min(float(old['crps']),float(ncd['crps']))
    conclusion=('开发组上，风险池的 Brier 和读后 CRPS 均优于两个源模型的点估计。' if bp and cp else
                '开发组上，风险池的点估计没有同时超过两个源模型的 Brier 与 CRPS。')
    lines=['# 稀疏 EHR 的高血酮风险读出实验','',conclusion,
           f"从训练患者的折外预测学到 q = {1-w:.5f} × p_selective + {w:.5f} × p_NCD。两个概率均针对同一份已回报电解质报告后的 BHB ≥ 3 mmol/L，NCDSSM-NL 同样读取了该报告。评价使用标准 Brier，没有把训练的正则项带入评分。",'',
           '训练基模型使用 124 名患者的 213 个窗口。专用风险头使用其中自然缺测的 '+str(cfg['natural_patients'])+' 人、'+str(cfg['natural_windows'])+' 个窗口、'+str(cfg['distinct_targets'])+' 个独立终点，其中 '+str(cfg['high_targets'])+' 个高值。三个 D4 种子共享同一组校准参数。验证组为相同的 25 人、38 窗口、28 个终点，5 个高值。先对每个种子评分，按患者等权汇总，用 4,000 次患者整群重抽计算区间。','',
           '| 模型 | Brier ↓ | 读后 CRPS ↓ | 平均高值概率 | MAE（mmol/L） | 90% 覆盖率 |',
           '|---|---:|---:|---:|---:|---:|']
    names={'selective':'归档 selective','NCDSSM-NL':'直接 NCDSSM-NL','equal_pool':'固定等权池','brier_pool':'折外拟合风险池','beta':'归档风险的 Beta 校准'}
    for m,name in names.items():
        r=data[m]
        def fmt(k,f):return format(float(r[k]),f) if r.get(k) else '—'
        lines+=['| '+name+' | '+' | '.join([fmt('brier','.5f'),fmt('crps','.5f'),fmt('prob','.2%'),fmt('mae','.4f'),fmt('coverage90','.1%')])+' |']
    lines+=['','验证组患者等权的高值实测比例为 '+f"{float(val['event']):.2%}。"+'固定等权池和拟合风险池的 CRPS 均从各自完整读后分布重新计算。Beta 仅修改事件概率。','',
           '| 拟合风险池的对照 | Brier 改善与配对 95% 区间 | CRPS 改善与配对 95% 区间 |','|---|---:|---:|']
    def delta(r,k):
        return f"{float(r[k+'_gain']):+.5f} [{float(r[k+'_gain_lo']):+.5f}, {float(r[k+'_gain_hi']):+.5f}]"
    for r in rows('患者配对差'):
        if r['candidate']!='brier_pool':continue
        lines.append(f"| {names[r['reference']]} | {delta(r,'brier')} | {delta(r,'crps')} |")
    lines+=['','正值表示相对对照的误差降低。固定等权和 Beta 对照也在评测前确定，没有用验证分数选取权重。','',
            '| 固定等权池的对照 | Brier 改善与配对 95% 区间 | CRPS 改善与配对 95% 区间 |','|---|---:|---:|']
    for r in rows('患者配对差'):
        if r['candidate']=='equal_pool':
            lines.append(f"| {names[r['reference']]} | {delta(r,'brier')} | {delta(r,'crps')} |")
    train={r['model']:r for r in rows('训练折外诊断')}
    lines+=['','训练侧与开发侧的风险水平不同。自然缺测训练组患者等权的实测高值比例为 '+f"{float(train['selective']['event']):.1%}"+'，归档模型平均估计为 '+f"{float(train['selective']['prob']):.1%}"+'。开发组实测比例为 '+f"{float(old['event']):.1%}"+'，同一模型平均估计为 '+f"{float(old['prob']):.1%}"+'。这两组的平均校准误差方向相反。开发组只有五个高值终点，现有差异不足以判定长期人群分布发生变化。','',
            '## 稀疏度和高值诊断','',
            '| 模型 | 历史回报时点数 | 患者数 | 平均预测风险 | 实测比例 | Brier |','|---|---|---:|---:|---:|---:|']
    for r in rows('按历史报告数'):
        if r['model'] not in ('selective','brier_pool','NCDSSM-NL'):continue
        level='至多一次' if r['history_reports']=='at_most_one' else '至少两次'
        lines.append(f"| {names[r['model']]} | {level} | {r['patients']} | {float(r['prob']):.1%} | {float(r['event']):.1%} | {float(r['brier']):.5f} |")
    lines+=['','不同窗口的同一患者可以出现在两个历史稀疏度分层。分层只用于定位偏差。','',
            '| 模型 | 非高值终点上的高值概率 | 高值终点上的高值概率 |','|---|---:|---:|']
    strata=rows('风险高低分层')
    for m in names:
        a,b=[next(r for r in strata if r['model']==m and r['high']==str(v)) for v in (False,True)]
        lines.append(f"| {names[m]} | {float(a['prob']):.2%} | {float(b['prob']):.2%} |")
    lines+=['','## 解释与复现','',
           '风险池需要两个现有模型在报告已读时输出预测。它在风险头上新增一个全局权重，保留两者预测分布的混合。标准 Brier 由实测事件与新概率直接计算，混合分布给出的高值尾概率也已逐例核对。','',
           'Beta 对照只用归档模型的概率，通过单调映射调整低端与高端。拟合得到 a = '+f"{cfg['beta_a']:.4f}，b = {cfg['beta_b']:.4f}，c = {cfg['beta_c']:.4f}。"+' 归档的 selective 仍保留为参照。小开发组经过之前实验多次查看，外层留出集封存，结果须按患者配对区间解读。','',
           '[模型方案与原始论文](实验方案.md) · [按患者配对的全部差值](患者配对差.csv) · [训练折外预测诊断](训练折外诊断.csv) · [训练与推理核验](训练与推理核验.json)']
    (OUT/'实验报告.md').write_text('\n'.join(lines)+'\n','utf8')
    plot(data)
def main():
    report()
    shutil.copyfile(HERE/'实验方案.md',OUT/'实验方案.md')
    names=['同人评分.csv','患者配对差.csv','风险高低分层.csv','按历史报告数.csv','种子评分.csv','逐人剔除敏感性.csv',
           'Brier差异分解.csv','训练折外诊断.csv','训练与推理核验.json','实验报告.md','实验方案.md','高血酮概率评分.png']
    hashes={n:hashlib.sha256((OUT/n).read_bytes()).hexdigest() for n in names}
    (OUT/'SHA256.json').write_text(json.dumps(hashes,ensure_ascii=False,indent=2),'utf8')
    with zipfile.ZipFile(OUT/'高血酮风险池聚合数据.zip','w',zipfile.ZIP_DEFLATED) as z:
        for n in [*names,'SHA256.json']:z.write(OUT/n,n)
    with zipfile.ZipFile(OUT/'高血酮风险池聚合数据.zip') as z:
        assert z.testzip() is None and all(hashlib.sha256(z.read(n)).hexdigest()==v for n,v in hashes.items())
if __name__=='__main__':main()
