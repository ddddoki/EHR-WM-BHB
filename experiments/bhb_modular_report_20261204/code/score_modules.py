"""Run all nine prespecified benches and paired references using the verified previous scorer."""
from pathlib import Path
import csv,hashlib,json,os,sys,zipfile,shutil
import numpy as np
HERE=Path(__file__).resolve().parent; NAME=HERE.name
PREV='bhb_large_pretrain_20261204'
sys.path.insert(0,str(HERE.parent/PREV))
import score_round as scoring
import secondary
ROOT=Path('tmp')/NAME; OUT=Path('现在的研究工作/实验结果')/NAME
OLD=ROOT.parent/PREV
MODES=['prior-S1-off','free-S1-update','gated-S1-update','gated-G4-update','gated-D4-update']
PRIMARY=MODES[-1]
def csvrows(f):
    with f.open(encoding='utf-8-sig') as file:return list(csv.DictReader(file))
def install():
    cfg=[tuple(m.split('-')) for m in MODES]
    for mod in (scoring,secondary):
        mod.CONFIG=cfg;mod.ROOT=ROOT;mod.OUT=OUT
    OUT.mkdir(exist_ok=True,parents=True)
    for name in ['cohort.json']+[t for task in 'AB' for role in ('train','inner_validation') for t in (f'{role}-{task}.npz',f'{role}-{task}-keys_PRIVATE.gz')]:
        if not (ROOT/name).exists():shutil.copyfile(OLD/name,ROOT/name)
def old_scores(keys,data,model,task,arm):
    ds=[]
    for seed in scoring.SEEDS:
        p=scoring.load_np(OLD/f'{seed}-{model}-{task}-inner_validation-pred_PRIVATE.npz')
        d=scoring.condition(p,data['panel'])[int(arm=='read')]
        ds.append(scoring.attach(keys,scoring.score_dist(d,data['y'])))
    return scoring.trial_mean(ds,['crps','mae','brier','wis','coverage90','width90'])
def report():
    install()
    results,cache,sets=scoring.main()
    secondary.main()
    oldboard=csvrows(OUT.parent/PREV/'新旧模型主表.csv')
    board=[r for r in oldboard if r['model'] in ('compact-D4-pre','large-D4-pre','previous-D4','GRU-D','GraFITi','HealthArc','MTGP','NCDSSM-NL')]
    pairs=[]
    for task in 'AB':
        keys,data=sets['inner_validation',task]
        for arm in (['blind'] if task=='A' else ['blind','read']):
            refs={name:old_scores(keys,data,name,task,arm) for name in ('compact-D4-pre','large-D4-pre')}
            for base in ('GRU-D','GraFITi','HealthArc','MTGP','NCDSSM-NL'):
                rows=json.loads((Path('tmp/bhb_five')/f'{base}-{task}-pred_PRIVATE.json').read_bytes())
                refs[base]=[r for r in rows if r['arm']==arm]
            for mode in MODES:
                rows=cache[mode,task,arm]
                hist='all_mask' if task=='A' else 'natural'
                sub=scoring.selected(rows,hist)
                if task=='A' or arm=='read':
                    board.append(scoring.aggregate(sub,['crps','mae','brier','wis','coverage90','width90'],dict(model=mode,task=task,arm=arm,history=hist)))
                if mode==PRIMARY:
                    refs.update({m:cache[m,task,arm] for m in MODES[:-1]})
                for label,raw in refs.items():
                    if label==mode:continue
                    for h in (['all_mask','natural','mask','keep'] if task=='A' else ['natural','mask','keep']):
                        a,b=(scoring.selected(z,h) for z in (rows,raw))
                        metrics=[k for k in ('crps','mae','brier','wis') if k in b[0]]
                        pairs.append(scoring.compare(a,b,metrics,dict(model=mode,reference=label,task=task,history=h,arm=arm,sign='reference minus model')))
    for label,rr in results.items():scoring.save(label,rr)
    scoring.save('新旧模型主表',board);scoring.save('配对模型差',pairs)
    # Nine bench tables and all three independent training seeds must be present.
    assert len(results['三训练种子独立评分'])==150 and len(results['I_数值稳定性'])==135
    assert max(abs(r['crps_gain']) for r in results['B_读报告收益'] if r['model']==MODES[0])<1e-8
    assert max(abs(r['V']) for r in results['C_事前报告价值'] if r['model']==MODES[0])<1e-8
    assert len(board)==26 and all(int(r['patients'])=={'A':69,'B':25}[r['task']] for r in board)
    for r in board: assert np.isfinite(float(r['crps'])) and np.isfinite(float(r['mae']))
    for label in ('B_读报告收益','C_事前报告价值','D_高血酮风险','E_区间校准','F_遮挡代价','G_双终点变化','H_电解质面板','I_数值稳定性'):
        assert results[label]
    logs=[]
    for seed in scoring.SEEDS:
        for line in (ROOT/f'job-{seed}.log').read_text(encoding='utf8').splitlines():
            if line.startswith('{'):logs.append(dict(json.loads(line),seed=seed))
    scoring.save('训练与计算日志',logs)
    assert len([r for r in logs if r['event']=='panel_epoch'])==66
    assert len([r for r in logs if r['event']=='diagnosed'])==30
    def match(rows,**fields):return next(r for r in rows if all(r[k]==v for k,v in fields.items()))
    def ci(r,k):return f"{float(r[k]):+.3f} [{float(r[k+'_lo']):+.3f}, {float(r[k+'_hi']):+.3f}]"
    b=match(board,model=PRIMARY,task='B')
    lines=['# 电解质报告更新模块的对照实验','',
           '固定第 0 折内层验证。主结果为 25 位过去 72 小时自然缺测 BHB 的患者，38 窗、28 个独立终点。患者等权，三个训练种子的评分取平均，患者整群 bootstrap 4,000 次。保留既有 A 模型，因此 A 的新配置分数相同。','',
           '| 模型 | 读后 MAE | 读后 CRPS | Brier | 90% 覆盖率 | 90% 宽度 | WIS |','|---|---:|---:|---:|---:|---:|---:|']
    for r in board:
        if r['task']=='B':
            lines.append('| '+r['model']+' | '+' | '.join(f"{float(r[k]):.3f}" if k!='coverage90' else f"{float(r[k]):.1%}" for k in ('mae','crps','brier','coverage90','width90','wis'))+' |')
    lines+=['','主模型与参照的读后 CRPS 配对改善量为参照减主模型，正值代表改善。','']
    for label in ('compact-D4-pre','large-D4-pre','NCDSSM-NL',*MODES[:-1]):
        r=match(pairs,model=PRIMARY,reference=label,task='B',arm='read',history='natural')
        lines.append(f"- 相对 {label} 为 {ci(r,'crps_gain')} mmol/L。")
    g=match(results['B_读报告收益'],model=PRIMARY,history='natural');c=match(results['C_事前报告价值'],model=PRIMARY,history='natural',rule='V')
    a=match(board,model=PRIMARY,task='A');f=match(results['F_遮挡代价'],model=PRIMARY,task='B',arm='read')
    g2=match(results['G_双终点变化'],model=PRIMARY,history='all_mask');h=match(results['H_电解质面板'],model=PRIMARY,history='natural')
    dig=match(results['D_高血酮风险'],model=PRIMARY,task='B',arm='read',history='natural')
    samples=[r for r in results['I_数值稳定性'] if r['model']==PRIMARY and r['history']=='natural' and r['paths']==1048576]
    lines+=['','## 九项评测','', '| 项目 | 主模型结果 |','|---|---|',
            f"| A 历史血酮遮挡 | 固定原紧凑模型，MAE {a['mae']:.3f}。 |",
            f"| B 同人读报告收益 | CRPS 改善 {ci(g,'crps_gain')}。 |",
            f"| C 事前估值 | 预计 {c['V']:.3f}，实际 {c['actual']:.3f}，超过随机同读取率策略的收益 {ci(c,'gain_over_random')}。 |",
            f"| D 高血酮风险 | Brier {b['brier']:.3f}，AUROC {dig['auroc']:.3f}，AP {dig['average_precision']:.3f}。 |",
            f"| E 区间校准 | 90% 覆盖 {b['coverage90']:.1%}，WIS {b['wis']:.3f}。 |",
            f"| F 缺测遮挡 | 隐藏减保留的读后 MAE {ci(f,'mae_gain')}。 |",
            f"| G 变化量 | 变化 MAE {g2['change_mae']:.3f}，持续不变参照 {g2['persistence_mae']:.3f}。 |",
            f"| H 面板预测 | 联合能量分数 {h['energy']:.3f}，相对经验参照改善 {ci(h,'energy_gain')}。 |",
            f"| I 数值稳定性 | 百万轨迹、八次模拟与解析收益之差的绝对值，三个种子中最大 {max(r['abs_error'] for r in samples):.5f}。 |",'',
            '九项评测的明细与积分预算复核见本目录 CSV。训练数据、固定的比较顺序与损失见实验方案。此为已多次使用的开发验证折，无法据此确定跨队列泛化效果。','',
            f"独立面板训练单卡活跃显存峰值 {max(r['active_GiB'] for r in logs if r['event']=='panel_epoch'):.2f} GiB。"]
    (OUT/'实验报告.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    rs=[r for r in board if r['task']=='B' and r['model'] in (*MODES,'compact-D4-pre','large-D4-pre','NCDSSM-NL')]
    fig,ax=plt.subplots(figsize=(7.3,4.4),layout='constrained')
    for i,r in enumerate(rs):
        m=float(r['crps'])
        ax.errorbar(m,i,xerr=[[m-float(r['crps_lo'])],[float(r['crps_hi'])-m]],fmt='o',capsize=3,color='#067970' if r['model']==PRIMARY else '#47647f')
    ax.set(yticks=range(len(rs)),yticklabels=[r['model'] for r in rs],xlabel='Post-report CRPS (mmol/L), patient bootstrap 95% CI')
    ax.invert_yaxis();ax.grid(axis='x',alpha=.22);fig.savefig(OUT/'读后血酮预测.png',dpi=150);plt.close(fig)
    shutil.copyfile(HERE/'实验方案.md',OUT/'实验方案.md')
    files=sorted([*OUT.glob('*.csv'),*OUT.glob('*.md'),*OUT.glob('*.png')])
    for p in OUT.glob('*.csv'):
        assert not set(csvrows(p)[0])&{'pid','subject_id','hadm_id','win','target','specimen_id'}
    manifest=OUT/'SHA256.json';manifest.write_text(json.dumps({p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},ensure_ascii=False,indent=2),encoding='utf8')
    with zipfile.ZipFile(OUT/'模块改进九项评测.zip','w',zipfile.ZIP_DEFLATED) as z:
        for p in [*files,manifest]:z.write(p,p.name)
    with zipfile.ZipFile(OUT/'模块改进九项评测.zip') as z:assert z.testzip() is None
if __name__=='__main__':report()

