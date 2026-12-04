"""Render aggregate-only tables, figures and measured compute usage."""
from pathlib import Path
import csv,hashlib,json,math,shutil
from datetime import datetime,timezone,timedelta
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from network import Net
HERE=Path(__file__).resolve().parent;ROOT=Path('tmp')/HERE.name;OUT=Path('现在的研究工作/实验结果')/HERE.name
def read(f):return list(csv.DictReader((OUT/(f+'.csv')).open(encoding='utf-8-sig')))
def find(f,**tag):return next(r for r in read(f) if all(r[k]==str(v) for k,v in tag.items()))
def write(f,rr):
    cols=list(dict.fromkeys(k for r in rr for k in r))
    with (OUT/(f+'.csv')).open('w',newline='',encoding='utf-8-sig') as h:
        w=csv.DictWriter(h,cols);w.writeheader();w.writerows(rr)
def logrows(path):return [json.loads(r) for r in path.read_text(encoding='utf8').splitlines() if r.startswith('{')]
def f(x):return format(float(x),'.3f')
def pct(x):return format(float(x),'.1%')
def interval(r,k):return f"{float(r[k]):+.3f} [{float(r[k+'_lo']):+.3f}, {float(r[k+'_hi']):+.3f}]"
def modelrow(m,t):return find('新旧模型主表',model=m,task=t)
def supplement_baselines():
    folder=OUT.parent/'bhb_five_supp_20261204'
    board=read('新旧模型主表')
    for metric,table in [('wis','区间与点预测'),('brier','高血酮事件')]:
        with (folder/(table+'.csv')).open(encoding='utf-8-sig') as file:
            sources={(r['model'],r['task'],r['arm'],r['history']):r for r in csv.DictReader(file)}
        for row in board:
            if row['model'] not in ('HealthArc','GraFITi'):continue
            original=sources[tuple(row[k] for k in ('model','task','arm','history'))]
            assert all(row[k]==original[k] for k in ('patients','distinct_targets','paired_windows_targets'))
            for suffix in ('','_lo','_hi'):
                key=metric+suffix
                row[key]=original[key]
    write('新旧模型主表',board)
def contrast(m,ref,t,metric):
    r=find('配对模型差',model=m,reference=ref,task=t,arm='read' if t=='B' else 'blind',history='natural' if t=='B' else 'all_mask')
    return interval(r,metric+'_gain')
def gpu():
    rr=[];prof=[];stamps=[]
    for path in sorted(ROOT.glob('progress-*.jsonl')):
        for row in logrows(path):
            stamps.append(row['time'])
            if row['kind']=='epoch':
                rr.append({k:v for k,v in row.items() if k not in ('kind','time')})
            elif row['kind']=='profile':
                for c in row['candidates']:prof.append(dict(seed=path.stem.split('-')[1],size=row['size'],task=row['task'],selected=c['views']==row['selected']['views'],device_total_GiB=row['total_GiB'],**c))
    write('训练逐轮损失与显存',rr);write('吞吐与视图批量实测',prof)
    eve=[]
    for p in [*ROOT.glob('post-*.log'),*ROOT.glob('extended-gpu*.log')]:
        for row in logrows(p):
            if 'peak_GiB' in row:eve.append(row)
    write('联合评测运行时间与显存',eve)
    params={}
    for name,d,depth in [('large',192,4),('compact',32,1)]:
        m=Net(d,depth);count=lambda p:sum(z.numel() for z in p)
        full=count(m.parameters());params[name]=dict(width=d,blocks=depth,total=full,supervised=full-count(m.rec.parameters())-count(m.future.parameters()),pretraining=full-count(m.head.parameters()))
    audit=json.loads((ROOT/'cohort.json').read_text())
    utc8=timezone(timedelta(hours=8));stamp=lambda x:datetime.fromtimestamp(x,utc8).isoformat(timespec='seconds')
    meta=dict(data=audit,parameter_counts=params,pretraining_epochs=[0,10,20],seeds=[1204,4921,7351],main_peak_GiB=max(z['peak_GiB'] for z in rr if 'pre20' not in z['name']),
              extended_peak_GiB=max(z['peak_GiB'] for z in rr if 'pre20' in z['name']),eval_peak_GiB=max(z['peak_GiB'] for z in eve),
              first_logged_time_Beijing=stamp(min(stamps)),last_training_epoch_Beijing=stamp(max(stamps)),logged_training_wall_minutes=(max(stamps)-min(stamps))/60,
              numerics=json.loads((ROOT/'analytic_check.json').read_text()))
    (OUT/'实验配置与数值验收.json').write_text(json.dumps(meta,ensure_ascii=False,indent=2),encoding='utf8')
    shutil.copyfile(ROOT/'provenance.json',OUT/'环境与检查点校验值.json')
    shutil.copyfile(ROOT/'geometry.json',OUT/'geometry.json')
    return meta
def figure():
    ms=['previous-D4','compact-D4-scratch','compact-D4-pre','large-D4-scratch','large-D4-pre','large-D4-pre20','NCDSSM-NL']
    labs=['上一轮 D4','紧凑 · 0 轮','紧凑 · 10 轮','大模型 · 0 轮','大模型 · 10 轮','大模型 · 20 轮','NCDSSM-NL']
    plt.rcParams.update({'font.family':'Microsoft YaHei','axes.spines.top':False,'axes.spines.right':False,'axes.unicode_minus':False,'font.size':10})
    fig,axs=plt.subplots(1,3,figsize=(12,4.2),layout='constrained')
    for ax,k,title,scale in zip(axs,['crps','mae','coverage90'],['读后 CRPS（mmol/L）','读后 MAE（mmol/L）','90% 区间实际覆盖（%）'],[1,1,100]):
        for i,m in enumerate(ms):
            r=modelrow(m,'B');lo,v,hi=[float(r[k+s])*scale for s in ('_lo','','_hi')]
            ax.errorbar(v,i,xerr=[[v-lo],[hi-v]],fmt='o',capsize=3,color='#087e78' if m.startswith('large') else '#324f69')
        ax.set(yticks=range(len(ms)),yticklabels=labs if ax is axs[0] else [],xlabel=title);ax.invert_yaxis();ax.grid(axis='x',alpha=.17)
        if k=='coverage90':ax.axvline(90,linestyle='--',color='#9b642f');ax.set_xlim(0,102)
    fig.savefig(OUT/'模型容量与预训练剂量.png',dpi=175,bbox_inches='tight');plt.close(fig)
def main():
    supplement_baselines()
    meta=gpu();figure();primary='large-D4-pre';extended='large-D4-pre20'
    title={'previous-D4':'上一轮 D4','compact-D4-scratch':'紧凑 D4 · 0 轮','compact-D4-pre':'紧凑 D4 · 10 轮','large-D4-scratch':'大 D4 · 0 轮','large-D4-pre':'大 D4 · 10 轮','large-D4-pre20':'大 D4 · 20 轮','NCDSSM-NL':'NCDSSM-NL','HealthArc':'HealthArc','GraFITi':'GraFITi'}
    lines=['# 扩大神经网络和化验预训练后的血酮预测实验','',
           '2026-12-04 · MIMIC-IV v3.1，固定第 0 折内层开发验证。主对照为紧凑与大型事件 Transformer、从头训练与面板及历史化验预训练。沿用前轮固定的 BHB–残差方向。附加的 20 轮组检验继续预训练的影响，所有组均报告。','',
           '## 主表','',
           'A 为 69 名患者、224 个窗口、105 个独立血酮终点的全部遮挡预测。B 为过去 72 小时自然无 BHB、读取同一标本三项电解质后再预测独立 BHB，含 25 人、38 个窗口、28 个终点，其中 5 个高值终点来自 5 人。MAE、CRPS、区间宽度及 WIS 单位为 mmol/L。表内覆盖率为名义 90% 区间的患者等权实测覆盖率。','',
           '| 模型 | A MAE | A CRPS | B 读后 MAE | B 读后 CRPS | B 高值 Brier | B 覆盖率 | B 区间宽度 | B WIS |',
           '|---|---:|---:|---:|---:|---:|---:|---:|---:|']
    for m,n in title.items():
        a,b=modelrow(m,'A'),modelrow(m,'B')
        lines.append('| '+' | '.join([n,f(a['mae']),f(a['crps']),f(b['mae']),f(b['crps']),f(b['brier']) if b['brier'] else '—',pct(b['coverage90']),f(b['width90']),f(b['wis']) if b['wis'] else '—'])+' |')
    lines+=['','![容量与预训练剂量](模型容量与预训练剂量.png)','','## 归因对照','',
            '下表取参照减实验组，正差表示实验组误差更低。每名患者先平均同一实测终点的重叠窗口和三个训练种子的得分，再平均患者内独立终点。95% 区间对患者整群重抽 4,000 次。每个种子单独的结果也随表提供。','',
            '| 实验组与参照 | A MAE 改善 [95% 区间] | B 读后 MAE 改善 [95% 区间] | B 读后 CRPS 改善 [95% 区间] |','|---|---:|---:|---:|']
    for m,ref,n in [(primary,'previous-D4','大 D4 10 轮相对上一轮 D4'),(primary,'matched compact','同为 10 轮，大模型相对紧凑模型'),(primary,'no pretraining','大 D4 的 10 轮相对 0 轮'),(extended,'10 epochs pretraining','大 D4 的 20 轮相对 10 轮'),(primary,'same-budget G4','相同大模型上，固定 D4 相对 G4'),('compact-D4-pre','NCDSSM-NL','紧凑 D4 10 轮相对 NCDSSM-NL')]:
        lines.append(f"| {n} | {contrast(m,ref,'A','mae')} | {contrast(m,ref,'B','mae')} | {contrast(m,ref,'B','crps')} |")
    lines+=['','扩大容量和延长预训练应依据同结构、同数据的配对行解释。与上一轮 D4 的差异还包含历史编码、报告读出和条件化方法的变化。五个外部模型沿用此前同分折的预测。GraFITi 和 HealthArc 的 Brier、WIS 取自同患者、同终点的训练折三折校准补评，其余主表指标沿用原始归档。GraFITi 的 A 任务重新校准后有小幅逐例复现偏差，详见[五基线补评与校验](https://github.com/ddddoki/EHR-WM-BHB/tree/b6240450b371ebf4fd328e2a4e4917f49203e741/experiments/bhb_five_supp_20261204/results)。','',
            '## 九项 Bench','',
            '| Bench | 大 D4、预训练 10 轮的读数 |','|---|---|']
    a,b=modelrow(primary,'A'),modelrow(primary,'B');gain=find('B_读报告收益',model=primary,history='natural');c=find('C_事前报告价值',model=primary,history='natural',rule='V')
    d=find('D_高血酮风险',model=primary,task='B',arm='read',history='natural');e=find('E_区间校准',model=primary,task='B',arm='read',history='natural')
    F=find('F_遮挡代价',model=primary,task='B',arm='read');g=find('G_双终点变化',model=primary,history='all_mask')
    h=find('H_电解质面板',model=primary,history='natural');i=[r for r in read('I_数值稳定性') if r['model']==primary and r['history']=='natural' and r['paths']=='1048576']
    lines+=[f"| A 数值预测 | 全部遮挡 MAE {f(a['mae'])}，CRPS {f(a['crps'])}；另表给出 RMSE、偏差与三个时距段。 |",
            f"| B 报告收益 | 盲减读后 MAE 为 {interval(gain,'mae_gain')}，CRPS 为 {interval(gain,'crps_gain')}。 |",
            f"| C 事前估值 | 模型预计 V 为 {f(c['V'])}，真实平均 Δ 为 {f(c['actual'])}；相对同读取比例随机规则的收益 {interval(c,'gain_over_random')}。分组界值只由训练患者确定。 |",
            f"| D 高血酮风险 | BHB ≥ 3.0 的 Brier 为 {f(d['brier'])}，训练事件率参照为 {f(d['ref_brier'])}；AUROC {f(d['auroc'])}，AP {f(d['average_precision'])}。 |",
            f"| E 区间校准 | 90% 区间覆盖率 {pct(e['coverage90'])}，宽度 {f(e['width90'])}，WIS {f(e['wis'])}。50% 和 80% 区间及两侧漏覆盖见明细。 |",
            f"| F 历史缺测 | 可配对隐藏与保留的 6 人中，隐藏后读后 MAE 变化 {interval(F,'mae_gain')}。同人隐藏后报告收益的交互差另表给出。 |",
            f"| G 病程变化 | 9 人、14 个独立终点对；变化量 MAE {f(g['change_mae'])}，零变化参照 {f(g['persistence_mae'])}。 |",
            f"| H 面板生成 | 三通道能量分数 {f(h['energy'])}，训练折经验面板参照 {f(h['panel_reference'])}，改善 {interval(h,'energy_gain')}。HCO₃⁻ 偏差 {f(h['HCO3_bias'])} mmol/L。 |",
            f"| I 数值与几何 | 百万轨迹相对解析解，三个训练种子的 8 次模拟平均收益绝对偏差最大为 {max(float(r['abs_error']) for r in i):.5f} mmol/L。D4 混合压缩、同预算 G4/S1 比较另表提供。 |",'',
            '## 数据、模型与训练','',
            '- 预训练读取锁定训练折全部 590 人、6,090 个窗口。历史中有 92,892 次化验出现，窗口重叠时会重复；训练时随机遮住约 30% 的已回报数值。辅助任务预测查询时刻第一条未来血糖、钠、氯和碳酸氢根，共 24,003 个窗口–通道标签。后续 BHB 只用于 A、B 监督。预训练的掩码副本不增加患者数。',
            '- A 单独微调使用全部 267 人、749 窗、359 个独立终点、841 个窗口–终点配对。B 单独微调使用 124 人、213 窗、138 个终点，两份任务权重从同一初始化各自训练。历史事件按实际回报时间进入模型，保留采样到回报的延迟。人工遮挡时移除历史 BHB 事件。各实验共用原训练折归一化和原内层查询时距。',
            '- 大模型为四层 192 维事件 Transformer，共 1,567,122 个参数。紧凑模型为一层 32 维，共 14,290 个参数。可见历史经通道、数值、回报时间及延迟编码；同一编码器通过带查询时距的混合高斯头生成标准化面板与后续 log BHB。固定 D4 分支坐标沿用原生理方向，G4 使用通用方向，S1 使用零偏移。分支坐标输入新读出层；上一轮的连续时间 SDE 传播在本轮改为直接的查询时刻联合预测。因此此次比较不能单独归因于加宽原 SDE。',
            '- 每个分支将三项面板写成 μₓ + Lz，将后续 log BHB 写成 μᵧ + βᵀz + σε。对真实面板，分支权重由该报告的三维高斯密度更新，分支内条件分布和混合 CRPS 可以解析计算。本轮正式指标使用解析分布及数值求逆得到的分位数。Bench C 的期望报告价值用独立随机化 Sobol 积分，比较 256 和 4,096 个场景；每场景计算读前与读后 CDF 的积分平方差。',
            '- 预训练损失为遮挡历史和未来辅助读数的异方差高斯负对数似然。A 使用 BHB CRPS/3.104 + 0.08 倍 log BHB 负对数似然。B 在盲和揭示两臂等权平均这个损失，并加上 0.15 倍标准化面板联合负对数似然。两规模主对照共用种子 1204、4921、7351、监督轮数、学习率和同种子增强视图数。预训练 10 轮、A 微调 14 轮、B 微调 22 轮；逻辑批量依次为 192、128、128。额外小模型学习率 0.001 的运行作为工程试跑，正式紧凑对照和大模型均使用峰值 0.00045。',
            '- 20 轮补充组从各自的第 10 轮预训练检查点继续训练，额外 10 轮使用新遮挡序列、每窗 80 个增强视图及重置的 AdamW（峰值 0.00023）；随后重新进行同预算 A/B 监督。该组评估延长预训练的整套配置，包含额外训练步、增强量和学习率变化。它在读取 10 轮开发结果后追加，结果单列。',
            '- Bench I 保留 1,024、65,536、1,048,576 三档及 8 次独立重复，共用配对随机创新。分支内可直接从读后条件分布抽样。本轮 ESS 表示分支间重加权对分层抽样的影响；前轮 ESS 还包含连续潜变量的重要性权重，二者的数值机制不同。另将 D4 联合混合头按总均值及总协方差压为单高斯再重算，检验保留混合形状的贡献。',
            '- 线性高斯验收的 V 解析值 0.31635，数值估值 0.31565；无信息报告得到零。GPU 与 CPU 的 lognormal CRPS 和已知条件分位数均通过核对。每份真实回放的 CPU 解析 CRPS 与 GPU 独立实现逐例核验。','',
            '## 用时与交付','',
            f"训练始于北京时间 {meta['first_logged_time_Beijing']}，最后一轮训练记录于 {meta['last_training_epoch_Beijing']}，跨卡墙钟 {meta['logged_training_wall_minutes']:.1f} 分钟（不含本地汇总、上传）。node2 L20 的 PyTorch 可用总量为 47.37 GiB。大模型 10 轮预训练实测活跃张量峰值 {meta['main_peak_GiB']:.2f} GiB，延长预训练为 {meta['extended_peak_GiB']:.2f} GiB，成批百万轨迹评测为 {meta['eval_peak_GiB']:.2f} GiB。详细批量、吞吐、耗时及训练损失可复核。",
            '','全部结果基于单一已用于开发的内层分折。三个训练种子的重复用于衡量训练敏感性；同患者重抽样区间仍受 25 人自然缺测主样本、6 人遮挡亚组和 9 人双终点亚组的限制。独立隔离患者保持封存。逐例数据及训练权重保存在授权环境，归档提供聚合指标与检查点哈希。','',
            '[九项评测定义](https://github.com/ddddoki/EHR-WM-BHB/blob/1c52c72c024fc37c2cc3b27224a2a37dc0d1dca2/experiments/bhb_multibench_v2_20261204/results/评测方案.md)']
    short,long,compact=(modelrow(m,'B') for m in (primary,extended,'compact-D4-pre'))
    lines[4:4]=[f"在过去 72 小时自然无 BHB 的 25 人中，紧凑 D4 预训练 10 轮的读后 CRPS 为 {f(compact['crps'])}，大 D4 同剂量为 {f(short['crps'])}。大 D4 追加到 20 轮后 CRPS 为 {f(long['crps'])}，90% 区间的覆盖率由 {pct(short['coverage90'])} 降至 {pct(long['coverage90'])}。紧凑 D4 是本轮新配置中读后 CRPS 最低的模型，既有 NCDSSM-NL 的同人读后 CRPS 为 {f(modelrow('NCDSSM-NL','B')['crps'])}。", ""]
    (OUT/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
if __name__=='__main__':main()

