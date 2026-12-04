"""Aggregate-only report; compare models on identical persons, targets, and visibility."""
import json
import numpy as np
from cohort import OUT,PRIVATE,HERE,ROOT,patient_means,estimate
from replay import read_inputs,build_cases,rows_for,score_split,DecayJoint
MODELS=['GRU-D','NCDSSM-NL','GraFITi','MTGP','HealthArc']
def read(p):return json.loads(p.read_text(encoding='utf8'))
def table(cols,rows):
    return '\n'.join('|'+'|'.join(map(str,row))+'|' for row in [cols,['---']*len(cols),*rows])
def f(x):return f"{x:.3f}"
def ci(x):return f"{x['mean']:+.3f} [{x['ci95'][0]:+.3f}, {x['ci95'][1]:+.3f}]"
def patient_diff(a,b):
    assert a.keys()==b.keys()
    return estimate(a[p]-b[p] for p in sorted(a))
def locked_direct():
    path=ROOT/'tmp/bhb_replay_20261202/verified_fold'
    rows=[list(rows_for(build_cases(*read_inputs(path,r))[0])) for r in ('train','inner_validation')]
    scored=score_split(*rows,'cpu',DecayJoint)
    return patient_means([r for r in scored if r['mode']=='natural'],'direct')
def main():
    results={m:{t:read(OUT/(m+'-'+t+'.json')) for t in 'AB'} for m in MODELS}
    records={m:{t:read(PRIVATE/(m+'-'+t+'-pred_PRIVATE.json')) for t in 'AB'} for m in MODELS}
    for t in 'AB':
        keys=lambda rows:{(r['pid'],r['win'],r['target'],r['mode'],r['arm']) for r in rows}
        for model in MODELS:assert keys(records[model][t])==keys(records[MODELS[0]][t])
    direct=locked_direct()
    lines=['# 五个现有模型的血酮预测和电解质回放对照','MIMIC-IV v3.1 · 固定 fold 0 · 内层开发验证。每个模型分别拟合 A（截止时刻预测）和 B（中间报告回放）。两项任务使用各自的训练患者和独立终点。','## A　过去 72 小时历史预测未来 12 小时内实测 BHB','训练 267 人 / 749 窗 / 359 个独立终点，共 841 个窗口–终点配对。验证 69 人 / 224 窗 / 105 个独立终点。下表主指标 CRPS 单位 mmol/L，越小越好。覆盖率对应名义 90% 预测区间。']
    aa=[]
    for m in MODELS:
        a=results[m]['A'];top=a['all_mask_blind']
        aa.append([m,*[f(a[k+'_blind']['crps']['mean']) for k in ('all_mask','natural','mask','keep')],f(top['mae']['mean']),f(top['coverage']['mean']),f(top['width']['mean'])])
    lines.append(table(['模型','全部遮挡 69人','自然缺测 67人','人工遮挡 17人','同段保留 17人','全部遮挡 MAE','覆盖率','区间宽度'],aa))
    lines+=['## B　同一报告、同一患者、同一未来终点','训练 124 人 / 213 窗 / 138 终点。验证 28 人 / 54 窗 / 38 终点。其中 25 人自然缺测，6 人可成对隐藏已有 BHB，患者在不同起点可以跨组。Δ = 盲 CRPS − 读后 CRPS，正值表示读后预测改善。']
    pairs={}
    for mode,title in [('natural','自然缺测'),('mask','人工遮挡'),('keep','同段保留')]:
        bb=[]
        for m in MODELS:
            b=results[m]['B'];br=b[mode+'_blind'];rr=b[mode+'_read']
            bb.append([m,f(br['crps']['mean']),f(rr['crps']['mean']),ci(rr['delta']),f(rr['mae']['mean']),f(rr['coverage']['mean']),f(rr['width']['mean'])])
        lines+=['### '+title,table(['模型','盲 CRPS','读后 CRPS','配对 Δ [95% CI]','读后 MAE','读后覆盖率','读后宽度'],bb)]
    lines+=['## 患者配对比较','同批患者上复算旧直接条件回归，自然缺测读后 CRPS 为 '+f(np.mean(list(direct.values())))+'。下表第一列的正差表示外部模型读后更准。第二列是同一批 6 人的交互效应，正差表示隐藏既往 BHB 后，读取报告的收益增加。']
    rows=[]
    for m in MODELS:
        sub=[r for r in records[m]['B'] if r['mode']=='natural' and r['arm']=='read']
        pairs[m]=patient_diff(direct,patient_means(sub,'crps'))
        rows.append([m,ci(pairs[m]),ci(results[m]['B']['mask_minus_keep'])])
    lines.append(table(['模型','直接回归 − 模型读后 CRPS [95% CI]','Δ遮挡 − Δ保留 [95% CI]'],rows))
    lines+=['## C　报告回报前的价值估计','多任务 GP 用训练患者拟合时间核、任务协方差和噪声。在真实报告数值揭示前，用只含面板时间与指标名的查询计算条件方差，再按对数正态 CRPS 的期望差得到 V。训练患者等权中位数锁定高低组，按患者整群重抽，两组可包含同一人。']
    data=[r for r in records['MTGP']['B'] if r['arm']=='read'];rows=[];contrasts={}
    for mode in ('natural','mask','keep'):
        group=[r for r in data if r['mode']==mode]
        hi,lo=[patient_means([r for r in group if r['high']==high],'delta') for high in (True,False)]
        p=sorted(set(hi)|set(lo));rng=np.random.default_rng(20261202);idx=rng.integers(len(p),size=(4000,len(p)))
        h=np.array([hi.get(k,np.nan) for k in p])[idx];l=np.array([lo.get(k,np.nan) for k in p])[idx]
        ok=np.isfinite(h).any(1)&np.isfinite(l).any(1)
        diff=np.nanmean(h[ok],1)-np.nanmean(l[ok],1) if ok.any() else []
        interval=np.quantile(diff,[.025,.975]).tolist() if len(diff) and min(len(hi),len(lo))>=2 else None
        contrast=dict(mean=np.mean(list(hi.values()))-np.mean(list(lo.values())) if hi and lo else None,ci95=interval)
        contrasts[mode]=contrast
        r=results['MTGP']['B'][mode+'_read']
        rows.append([mode,f(r['V']['mean']),ci(r['delta']),str(len(hi))+'/'+str(len(lo)),ci(contrast) if interval else '人数不足'])
    lines.append(table(['条件','平均 V','实际 Δ','高组 / 低组人数','高减低实际 Δ [95% CI]'],rows))
    lines+=['## 模型与复现口径',
    '- GRU-D 复用既有 B1 的衰减、GRUCell 与时距读出，并按批处理；NCDSSM-NL 调用既有 B2 官方非线性滤波及传播核心，训练增加历史 ELBO 项。两者在 log BHB 尺度形成高斯读出。',
    '- GraFITi 使用作者源码版本 698060bb0e9385d79eaf41b7981a05390725a1e5 的稀疏二部图网络，两层、宽 32、四头，只查询终点 BHB。无既往 BHB 时，单独的未来 BHB 查询边与历史电解质图没有共同时间或通道节点，这会限制面板信息传到查询边。模型产生点预测，概率预测使用训练患者三折交叉拟合残差的加权经验分布。',
    '- 多任务 GP 用可学习的五通道协方差、指数时间核和各通道独立测量噪声。各患者独立条件化，核参数在训练患者间共享；以 BHB 条件高斯负对数似然拟合。它是本轮五组中预设输出事前 V 的模型。',
    '- HealthArc 按 Zhou 等 arXiv:2611.39583v1 的时间戳版本复现。载入并核验 Qwen3-Embedding-4B 原始分片，在每层 Q/K/V/O 投影上训练秩 8 LoRA；仅序列化已可见的化验名称、数值和单位。使用 256 维状态、带符号门控的嵌入残差、最长 1 小时步长的 RK4、变分截止偏移以及末次 BHB 锚定的预测头。',
    '- HealthArc 的任务适配包括五种化验输入、零干预、共享静态上下文、以首条可见记录初始化、log BHB 的 Huber 监督、历史嵌入损失、截止 KL 和动力学正则。动力学正则在终点估算；使用训练患者三折交叉拟合残差校准剂量尺度上的血酮分布。未使用论文原队列训练权重和死亡任务。论文原始生理误差不能直接与本报告 CRPS 比较。',
    '- 每个训练患者等权，在其窗口、窗口内不同终点及各可见性版本上均分。评分先合并同一终点的重复窗口，再按终点和患者平均。95% 区间对患者配对重抽 4,000 次。NCDSSM 的辅助历史项单列按批取均值。公开报告仅含汇总。',
    '- 所有模型按回报时刻获得可见化验，截止后其他记录均遮住。回放臂共享报告时点和终点，模型按各自机制使用时距。前四组固定 8 轮，HealthArc 按论文固定 1 轮；所有模型每次拟合遍历完整对应训练集。训练种子 1204，主表未经内层挑选。表间患者或任务不同，绝对分数只在同一列比较。单分折、单训练种子与病例很少的人工遮挡亚组均限制外推。',
    '### 来源与复跑','[HealthArc 原文](https://arxiv.org/html/2611.39583v1) · [GraFITi 作者实现](https://github.com/yalavarthivk/GraFITi) · [NCDSSM](https://proceedings.mlr.press/v202/ansari23a.html) · [GRU-D](https://www.nature.com/articles/s41598-018-24271-9) · [多任务 GP](https://papers.neurips.cc/paper_files/paper/2007/hash/66368270ffd51418ec58bd793f2d9b1b-Abstract.html)。本次脚本位于 DKA血酮预测/研究文档/operations/bhb_five_20261204，训练入口 train.py 接受模型名和任务 A 或 B。HealthArc 主机的受限目录保留模型、日志和预测；本地同名实验结果目录中的 JSON 含各亚组的完整汇总。']
    # Rank descriptive endpoints separately and quantify paired differences.
    a_metric=lambda m:results[m]['A']['all_mask_blind']['crps']['mean']
    b_metric=lambda m:results[m]['B']['natural_read']['crps']['mean']
    winner_a=min(MODELS,key=a_metric);winner_b=min(MODELS,key=b_metric)
    gain=max(MODELS,key=lambda m:results[m]['B']['natural_read']['delta']['mean'])
    def patient_scores(model,task):
        rs=records[model][task]
        if task=='A':rs=[r for r in rs if r['mode'] in ('natural','mask')]
        else:rs=[r for r in rs if r['mode']=='natural' and r['arm']=='read']
        return patient_means(rs,'crps')
    rows=[]
    for m in MODELS:
        rows.append([m,*[ci(patient_diff(patient_scores(m,task),patient_scores('NCDSSM-NL',task))) for task in 'AB']])
    lines+=['## 与 NCDSSM-NL 的同人配对差','下表为模型减 NCDSSM-NL 的 CRPS。负值表示该模型误差较低；区间未作多重比较调整。',table(['模型','A 全部遮挡差 [95% CI]','B 自然缺测读后差 [95% CI]'],rows)]
    point=read(OUT/'GraFITi原生点预测MAE.json')
    lines+=['GraFITi 原生点预测在 A 全部遮挡、B 自然缺测读后的 MAE 分别为 '+f(point['A-all_mask-blind']['mean'])+'、'+f(point['B-natural-read']['mean'])+' mmol/L。主表中的 MAE 使用各概率分布的中位数。']
    lines[2:2]=['## 主要结果',f'全部遮挡历史 BHB 时，{winner_a} 的 CRPS 数值最低（{a_metric(winner_a):.3f}）。自然缺测患者读取电解质后，{winner_b} 的绝对 CRPS 最低（{b_metric(winner_b):.3f}）；其相对于直接回归的配对改善为 {ci(pairs[winner_b])}。{gain} 的同模型读前到读后改善最大，为 {ci(results[gain]["B"]["natural_read"]["delta"])}。这些数值对应同一内层开发分折。','![预测误差与报告收益](五个基线患者等权对照.png)']
    lines=[s.replace('剂量尺度','原始 mmol/L 尺度') for s in lines]
    (OUT/'五个基线对照实验报告.md').write_text('\n\n'.join(lines)+'\n',encoding='utf8')
    (OUT/'患者配对比较.json').write_text(json.dumps(dict(direct_minus_model=pairs,high_minus_low=contrasts),indent=2),encoding='utf8')
if __name__=='__main__':main()

