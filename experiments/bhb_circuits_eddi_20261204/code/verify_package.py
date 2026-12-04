"""Verify re-scoring, save aggregate provenance, and pack the aggregate results."""
import csv
import gzip
import hashlib
import json
from pathlib import Path
import pickle
from zipfile import ZipFile,ZIP_DEFLATED
import numpy as np
from scipy.stats import qmc
from fit_circuits import cases,SEEDS
from circuit_law import CircuitLaw

HERE=Path(__file__).resolve().parent
OUT=Path('现在的研究工作/实验结果')/HERE.name
TMP=Path('tmp')/HERE.name
ROOT=TMP/'products'
FROZEN=OUT.parent/'bhb_sparse_readout_rerun_20261204'

def table(p):
    with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
def exactly(rows,**criteria):
    matches=[r for r in rows if all(r[k]==v for k,v in criteria.items())]
    assert len(matches)==1,criteria
    return matches[0]
def interval(r,k,decimals=4):
    return f"{float(r[k]):+.{decimals}f} [{float(r[k+'_lo']):+.{decimals}f}, {float(r[k+'_hi']):+.{decimals}f}]"
def checksum(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    tr,va,_,_=cases('tmp/bhb_five/cases_PRIVATE.pgz','B')
    checks=[];fits=[]
    for seed in SEEDS:
        for task in 'AB':
            _,v,*_=cases('tmp/bhb_five/cases_PRIVATE.pgz',task)
            z=np.load(ROOT/f'{seed}-{task}-val_PRIVATE.npz')
            diff=[];cond=[]
            uq=qmc.Sobol(1+z['params'].shape[1]*2,scramble=True,seed=9901).random_base2(15)
            for i in np.linspace(0,len(v)-1,7,dtype=int):
                law=CircuitLaw(z['params'][i],z['weights'][i],z['mu'],z['sd']);y=v[i]['y']
                prob=law.prior
                for arm in (('blind',) if task=='A' else ('blind','read')):
                    if arm=='read':
                        prob=law.posterior((v[i]['px']-law.mu[2:])/law.sd[2:])
                        # Draw directly from the two BHB flow leaves at the exact posterior weights.
                    leaf=(uq[:,0]<prob).astype(int);w=law.w[0][leaf]
                    c=(uq[:,1,None]>w.cumsum(-1)).sum(-1).clip(max=w.shape[-1]-1)
                    x=(np.log(uq[:,2]/(1-uq[:,2]))-law.b[0,leaf,c])/law.a[0,leaf,c]
                    samples=np.sort(np.logaddexp(0,law.mu[1]+law.sd[1]*x));n=len(samples)
                    mc=np.mean(abs(samples-y)-samples*((2*np.arange(n)+1)/n-1))
                    (diff if arm=='blind' else cond).append(abs(mc-law.marginal(y,prob)['crps']))
            checks.append(dict(seed=seed,task=task,rows_checked=7,samples=32768,
                        max_blind_mc_crps_error=max(diff),max_read_mc_crps_error=max(cond) if cond else None,
                        max_export_upstream_loglik_error=float(z['error'])))
            assert max(diff+cond)<.006 and z['error']<1e-4
            fits.append(json.loads((ROOT/f'{seed}-{task}-fit.json').read_text()))
        fits.append(dict(model='EDDI',**json.loads((ROOT/f'{seed}-EDDI-fit.json').read_text())))
    with (OUT/'读出数值校验.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(checks[0]));w.writeheader();w.writerows(checks)
    b3=table(OUT/'Bench3_事前选择报告.csv')
    original=exactly(b3,forecaster='冻结修订版',model='原主选择器',protocol='训练中位数')
    prev=exactly(table(FROZEN/'冻结规则的选报告收益.csv'),model='main',forecaster='selective')
    for a,b in [('read_rate','read_rate'),('gain_over_random_mean','gain_over_random'),('gain_over_random_lo','gain_lo'),('gain_over_random_hi','gain_hi')]:
        assert abs(float(original[a])-float(prev[b]))<1e-9
    for r in b3:
        if r['protocol']=='同预算50%':assert abs(float(r['read_rate'])-.5)<1e-10
    metrics=table(OUT/'预测与概率区间.csv')
    for r in metrics:
        for level in (50,80,90):
            assert abs(sum(float(r[t+str(level)]) for t in ('below','coverage','above'))-1)<1e-9
        assert float(r['width50'])<=float(r['width80'])<=float(r['width90'])
    score_a=exactly(metrics,task='A',history='all_mask');score_b=exactly(metrics,task='B',history='natural')
    gain=exactly(table(OUT/'Bench2_读报告.csv'),history='natural')
    joint=exactly(table(OUT/'Bench5_联合分布.csv'),history='natural')
    paired=exactly(table(OUT/'与修订版配对差.csv'),task='B',history='natural')
    assert (int(score_a['patients']),int(score_a['distinct_targets']),int(score_b['patients']),int(score_b['distinct_targets']))==(69,105,25,28)
    comparison=table(FROZEN/'同人基线总表.csv')
    for mode in ('all_mask','natural'):
        r=exactly(metrics,task='A',history=mode)
        comparison.append(dict(r,model='CircuITS'))
    comparison.append(dict(score_b,**{k:v for k,v in gain.items() if k.startswith('gain_crps')},
                           **{k:v for k,v in joint.items() if k.startswith(('panel_energy3','energy4'))}))
    with (OUT/'共同队列模型对照.csv').open('w',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,list(dict.fromkeys(k for r in comparison for k in r)));w.writeheader();w.writerows(comparison)
    fits_meta=dict(circuits_source='https://github.com/kloetergensc/CircuITS-for-IMTS',
        circuits_commit='1cc6af4a29c47d9d7fe1627152405d771d33df53',eddi_reference='https://github.com/microsoft/EDDI',
        eddi_reference_commit='835f39e13371a9727b8946e6fa5dcb21eaf28e14',seeds=list(SEEDS),
        per_seed_fits=fits,private_artifact_checksums={p.name:checksum(p) for p in sorted(ROOT.glob('*PRIVATE.*'))},
        source_checksums={p.name:checksum(p) for p in sorted(HERE.glob('*.py'))})
    (OUT/'配置与训练记录.json').write_text(json.dumps(fits_meta,ensure_ascii=False,indent=2),encoding='utf8')
    report=['# CircuITS 与 EDDI 面板级适配实验','',
        'MIMIC-IV v3.1 固定 fold 0 内层开发验证。A 训练 267 人、749 窗口，B 训练 124 人、213 窗口。三个固定训练种子分别为 1204、4921、7351。按同一实测终点合并重叠窗口，再按患者等权汇总。区间使用 4,000 次患者整群重抽，三个种子各自评分再平均。','',
        '| 评测 | CircuITS | 已归档修订版 |','|---|---:|---:|',
        f"| B1 全遮挡读前 CRPS ↓（69 人、105 个终点） | {float(score_a['crps']):.4f} | 1.0453 |",
        f"| B2 自然缺测组读后 CRPS ↓（25 人、28 个终点） | {float(score_b['crps']):.4f} | 0.8776 |",
        f"| B2 同人读前减读后 CRPS ↑ | {interval(gain,'gain_crps',5)} | +0.0197 |",
        f"| B4 高血酮 Brier ↓（阳性 5 人） | {float(score_b['brier']):.4f} | 0.1399 |",
        f"| B4 90% 实际覆盖 / 宽度 | {float(score_b['coverage90']):.1%} / {float(score_b['width90']):.3f} | 88.0% / 6.05 |",
        f"| B5 面板与未来血酮四维联合能量分数 ↓ | {float(joint['energy4']):.4f} | 1.0860 |",'',
        f"修订版减 CircuITS 的读后 CRPS 为 {interval(paired,'crps_gain')}，四维能量分数差为 {interval(paired,'energy4_gain')}。两项配对区间都包含零。读报告后 CircuITS 的 MAE 为 {float(score_b['mae']):.3f} mmol/L，WIS 为 {float(score_b['wis']):.3f} mmol/L。",'',
        '## B3 事前选报告','',
        '所有规则的实际收益均用同一个冻结修订版的盲预测减读后 CRPS 打分。EDDI 的分数估计信息增益，单位为 nat；CircuITS 的事前价值估计 CRPS 改善。只比较这些分数产生的选择决策。','',
        '| 规则 | 预算口径 | 读取率 | 相对同读取率随机的收益 [95% 区间] | 与原主选择器的收益差 [95% 区间] |','|---|---|---:|---:|---:|']
    for protocol in ('训练中位数','同预算50%'):
        for model in ('EDDI','原主选择器','CircuITS','MTGP','S3','短时距'):
            r=exactly(b3,forecaster='冻结修订版',model=model,protocol=protocol)
            def ci(prefix):
                return f"{float(r[prefix+'_mean']):+.4f} [{float(r[prefix+'_lo']):+.4f}, {float(r[prefix+'_hi']):+.4f}]"
            report.append(f"| {model} | {protocol} | {float(r['read_rate']):.1%} | {ci('gain_over_random')} | {ci('gain_minus_main')} |")
    report+=['','训练中位数规则只用训练患者设定阈值，验证时各规则自然产生不同读取率。固定 50% 是额外的回顾性预算对照，只按验证批次的盲评分排名，每个患者等权；边界并列按随机抽取的期望分摊。每次患者重抽均重算 50% 预算。两种口径都报告给定人群每个合格预测的收益，单位为 mmol/L。EDDI 在本轮担任选报告策略，其单独的终点预测和联合轨迹分数记作不适用。另表含用 CircuITS 自身预测评估其规则的结果。','',
        '## 实验实现','',
        '- CircuITS 调用作者代码的默认连续时间编码器、两分量和积网络、DSF 边缘流和 Gaussian copula。时间按 12 小时缩放，历史按回报时点输入。A 只查询未来 BHB。B 在盲历史下联合查询面板和 BHB 的实际采样时刻；当整批面板回报时，用三个实测值条件化同一个联合分布。每个通道只有一个未来查询点，同通道 copula 在本任务中为一维。联合电路的跨通道依赖来自混合权重。',
        '- 小队列配置采用宽 32、两注意力头、一层 8 单元 DSF，按患者等权拟合联合负对数似然。固定训练 24 轮、批量 32、AdamW 学习率 0.001。BHB 用逆 softplus 映射到实数后按训练折标准化，读出时映回正的 mmol/L，使 sigmoid 分布尾部具有有限的一阶矩。各轮均使用全部监督训练患者。该任务适配沿用作者架构，未针对本次验证成绩选轮次。',
        '- EDDI 是对作者 Partial VAE 和链式 KL 差奖励的 PyTorch 面板级适配。历史特征为五通道各自的计数、末值、均值、距末次测量时间，另有面板采样时距、回报延迟、回报到目标的已知时距。连续特征用训练患者统计量标准化。PointNet 求和编码，8 维对角高斯潜变量，异方差高斯解码器，隐藏三项面板时整体遮挡。固定训练 90 轮，Adam 学习率 0.001。用 1,024 个扰动 Sobol 情景补全盲历史后的三项报告和未来血酮，并以两项高斯后验 KL 差估计联合报告对目标的信息增益；另列 512 情景的规则敏感性。评分函数只接收盲历史，真实报告与终点仅参与训练目标及回放评估。',
        '- CircuITS 的边缘 CRPS 用 BHB 原尺度 CDF 积分，区间来自数值求根。事前价值使用全期望下的条件 CDF 方差积分，四维能量分数用两组联合样本的 Sobol 配对估算，每组 8,192 个情景，另报 4,096 情景复核。四维使用原评分的训练尺度，前三维为电解质、第四维为 log BHB。代码核验了展开后的混合密度与上游联合似然一致，并在每个种子的盲读和揭示样本上用独立分位抽样复核 CRPS。',
        '- 使用冻结的患者分折和既有修订版预测，新增模型没有查阅外层留出患者。结果反映同一开发折；患者区间未包含重新取训练队列产生的变异。补充表给出同人遮挡代价、双终点变化、种子分数、区间和数值误差。','',
        '[CircuITS 原论文](https://arxiv.org/abs/2604.27814) · [作者代码](https://github.com/kloetergensc/CircuITS-for-IMTS) · [EDDI 原论文](https://proceedings.mlr.press/v97/ma19c.html) · [作者代码](https://github.com/microsoft/EDDI)']
    (OUT/'实验报告.md').write_text('\n'.join(report)+'\n',encoding='utf8')
    files=sorted(OUT.glob('*.csv'))+[OUT/'实验报告.md',OUT/'配置与训练记录.json']
    src=sorted(HERE.glob('*.py'))
    manifest={p.name:checksum(p) for p in files}|{'code/'+p.name:checksum(p) for p in src}
    (OUT/'SHA256.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2),encoding='utf8')
    dest=OUT/'两基线评测数据.zip'
    with ZipFile(dest,'w',ZIP_DEFLATED) as z:
        for p in files+[OUT/'SHA256.json']:z.write(p,p.name)
        for p in src:z.write(p,'code/'+p.name)
    with ZipFile(dest) as z:
        assert not z.testzip() and all(hashlib.sha256(z.read(k)).hexdigest()==v for k,v in manifest.items())
    print('Verified',len(files),'aggregate files and',len(src),'source files.')

if __name__=='__main__':main()
