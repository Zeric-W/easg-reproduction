import os
import csv
import hashlib
import json
import shutil
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
from matplotlib import pyplot as plt
from matplotlib import font_manager

def json_file(path):
    return json.loads(path.read_text())

def build(root, original):
    models=original.parent.parent
    evidence=root/'history'; evidence.mkdir(exist_ok=True)
    common_time=103.5
    evidence_list=[]
    def preserve(src, name):
        dest=evidence/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copyfile(src,dest)
        evidence_list.append({'source':str(src.relative_to(models)), 'file':name, 'sha256':hashlib.sha256(dest.read_bytes()).hexdigest()})
        return 'history/'+name
    colors={'TCP · 0.8B':'#087665','surogate · 9B':'#a04b27','ykarout · 9B':'#455f94'}
    trajectories={};baseline=original.parent/'baseline_comparison_20261204/experiments.json'
    preserve(baseline,'base-08b.json')
    base=json_file(baseline)
    configs=next(v for v in base.values() if isinstance(v,dict) and 'off_1024' in v)
    assert len(configs)==4 and all(c['num_trials']==8 and c['num_success']==0 for c in configs.values())
    trial_base=original/'tcp/easg_native/close_drawer'
    result=json_file(trial_base/'result.json');timing=json_file(trial_base/'trial_timing.json')
    assert result['success']
    def trace(model,folder,prefix):
        telemetry=json_file(folder/'telemetry.json')
        preserve(folder/'telemetry.json',prefix+'/drawer_telemetry.json')
        start=telemetry[0]['time']
        trajectories[model]=[(z['time']-start,z['drawer_opening_m']*100) for z in telemetry]
        point=[opening for time,opening in trajectories[model] if abs(time-common_time)<1e-6]
        assert len(point)==1
        return point[0]
    cut=trace('TCP · 0.8B',trial_base,'tcp')
    crossing=next(t for t,opening in trajectories['TCP · 0.8B'] if abs(opening)<=.5)
    measured=[('TCP · 0.8B',cut,timing['elapsed_sim_s'],result['final_opening_m']*100,'成功','data/tcp/easg_native/close_drawer/result.json')]
    records=[]
    for name in ['surogate','ykarout']:
        model=name+' · 9B'
        path=models/(name+'@Qwen3.5-9B-NVFP4')
        preserve(path/'articulated_results.json',name+'/articulated_results.json')
        records9=json_file(path/'articulated_results.json')['finished_trials']
        assert {v['task'] for v in records9}=={'close_drawer','close_laptop'} and len(records9)==2
        for rec in records9:
            task=rec['task']
            trial=models.parent.parent/rec['run']
            res=json_file(trial/'result.json');tm=json_file(trial/'trial_timing.json')
            assert res['success']==rec['success']==False
            assert tm['max_sim_seconds']==common_time
            assert tm['termination_reason']==rec['stop']
            for src in ['result.json','run_config.json','trial_timing.json']:
                preserve(trial/src,f'{name}/{task}/{src}')
            if task=='close_drawer':
                opening=trace(model,trial,name)
                assert abs(rec['end']-opening)<1e-3
                measured.append((model,opening,tm['elapsed_sim_seconds'],rec['end'],'失败',f'history/{name}/{task}/result.json'))
            records.append({'model':name+'/Qwen3.5-9B-NVFP4','task':task,'success':res['success'],'stop':rec['stop'],'wall_s':rec['wall_s'],'sim_s':rec['simulation_s'],'initial':rec['start'],'end':rec['end'],'unit':rec['units'],'contact':rec['contact']})
    with (evidence/'historical_9b_trials.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.DictWriter(f,fieldnames=list(records[0]));wr.writeheader();wr.writerows(records)
    with (evidence/'drawer_traces.csv').open('w',newline='',encoding='utf-8-sig') as f:
        wr=csv.writer(f);wr.writerow(['model','elapsed_sim_s','drawer_opening_cm'])
        for model,points in trajectories.items():
            wr.writerows((model,round(t,6),round(o,7)) for t,o in points)
    (evidence/'sources.json').write_text(json.dumps(evidence_list,ensure_ascii=False,indent=2)+'\n')
    font=Path(os.environ['EASG_CJK_FONT'])
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':11,'axes.unicode_minus':False})
    fig,ax=plt.subplots(figsize=(9.4,3.5),layout='constrained')
    ax.axhspan(-.5,.5, color='#d5ece3')
    ax.axvline(common_time,color='#526067',lw=1,ls='--')
    lines=['-','--','-.']
    for (name,pts),style in zip(trajectories.items(),lines):
        xs,ys=zip(*pts)
        ax.plot(xs,ys,style,label=name.replace('TCP · 0.8B','论文动作复现 · 0.8B'),color=colors[name],lw=1.8,alpha=.96)
        ax.scatter(xs[-1],ys[-1],s=24,color=colors[name],zorder=5)
    ax.set_xlim(0,115);ax.set_ylim(-.65,max(14,max(y for pts in trajectories.values() for _,y in pts)+.8))
    ax.set_xlabel('从任务开始计的仿真时间（秒）');ax.set_ylabel('抽屉开度（cm）')
    ax.annotate('9B 截止 103.5 秒',xy=(common_time,1),xycoords=('data','axes fraction'),xytext=(-4,-5),textcoords='offset points',ha='right',va='top',color='#344a51')
    ax.grid(axis='y',alpha=.2);ax.spines[['top','right']].set_visible(False)
    ax.legend(loc='upper center',bbox_to_anchor=(.5,1.2),ncol=3,frameon=False)
    fig.savefig(root/'assets/drawer-transfer.png',dpi=170);plt.close(fig)
    body='''<p>LIBERO-Spatial 的 500 段训练演示以“把黑碗放到盘中”为目标。迁移时，模型需要在 Isaac Sim 中操控另一套场景，面对遮挡、夹持抬升、按条件换目标和推动关节等要求。关抽屉由物理引擎计分，要求出现接触、开度进入 0.5 cm 以内、速度低于 1 cm/s，并连续稳定至少 1 秒。</p>'''
    body+='''<p>此前用 Qwen3.5-9B 测过其中 <strong>2/8 项</strong>：关抽屉、关笔记本。surogate 和 ykarout 两种 NVFP4 Thinking 版本各完成两局，四局均未通过成功判据。四种香蕉设置、抓黄瓜、抓方块在 9B 上均无本地实测结果。BF16 另有两项启动记录，其中包括执行中断；该部分没有完整的双任务或八任务成绩。</p>'''
    body+='''<figure class="history-chart"><img src="assets/drawer-transfer.png" alt="三条实测抽屉开度轨迹，虚线处为两次 9B 试验的终点"><figcaption>同一仿真时刻对齐。纵轴越接近零，抽屉越接近闭合；浅绿色区域表示关闭开度容差。</figcaption></figure>'''
    body+='<div class="scroll"><table><thead><tr><th>关抽屉 · 初始开度 12 cm</th><th>103.5 仿真秒时开度</th><th>终止时仿真秒数</th><th>最终开度</th><th>物理结果</th></tr></thead><tbody>'
    for model,opening,duration,end,ok,link in measured:
        body+=f'<tr><th>{model}</th><td>{opening:.2f} cm</td><td>{duration:.1f}</td><td>{abs(end):.2f} cm</td><td><a href="{link}">{ok}</a></td></tr>'
    body+='</tbody></table></div>'
    body+=f'<p>0.8B TCP 在第 {crossing:.1f} 仿真秒首次进入 0.5 cm 容差，最终稳定关闭 {result["closed_stable_seconds"]:.2f} 秒。到旧版 9B 的 {common_time} 秒截止时，三者均未达标。9B 使用三图、Thinking 与仿真时间上限，本次成功回合使用训练双图、关闭思考与 480 秒实际时间上限。每种设置只有一局，现有结果支持这个迁移成功案例，不能据此推断两个参数规模的成功率排名。</p>'
    notebooks={r['model'].split('/')[0]:r for r in records if r['task']=='close_laptop'}
    ns,ny=notebooks['surogate'],notebooks['ykarout']
    body+=f'<p>关笔记本提供了另一种失败样例。surogate 最终角度为 {ns["end"]:.2f}°，以模型未返回最终动作结束。ykarout 最终角度接近 0°，但接触记录为零，且手未撤离，评测器判为失败。<a href="history/surogate/close_laptop/result.json">surogate 终态</a> · <a href="history/ykarout/close_laptop/result.json">ykarout 终态</a></p>'
    body+='''<p>同一 0.8B 基座微调前，原始三图接口的非思考与三种思考预算各跑过全部八项，四组都是 0/8。本次 TCP 在原始三图上为 0/8，在训练双图上为 1/8。输入、提示和解码设置也发生了变化，无法把这次成功单独归因于微调。</p>'''
    body+='''<p class="history-links"><a href="history/historical_9b_trials.csv" download>9B 四局明细</a> · <a href="history/drawer_traces.csv" download>三条开度轨迹</a> · <a href="history/base-08b.json">0.8B 微调前记录</a> · <a href="history/sources.json">证据文件清单</a></p>'''
    home=(root/'index.html').read_text()
    stats_start=home.index('<section class="stats"')
    stats_end=home.index('</section>',stats_start)+len('</section>')
    stats=home[stats_start:stats_end]
    context='<section class="stats transfer-stats" aria-label="迁移评测规模">'
    for title,number,unit,caption in [('Isaac 迁移场景','8','项','4 种香蕉设置、2 项关节操作、2 项抓取'),('物理闭环试验','48','次','3 套权重 × 2 种接口 × 8 项任务'),('通过物理判据','1','次','TCP 训练双图 · 从 12 cm 打开的抽屉推至闭合')]:
        context+=f'<div class="stat"><div class="model">{title}</div><div class="big">{number}<small> {unit}</small></div><div class="units">{caption}</div></div>'
    context+='</section>'
    home=home.replace(stats,context,1)
    ls=home.index('<section class="section" id="libero">');ins=home.index('<section class="section" id="isaac">');fs=home.index('<section class="section" id="files">')
    libero=home[ls:ins].replace('<div class="segment"',stats+'<div class="segment"',1)
    isaac=home[ins:fs].replace('<div class="trialtitle">','<section id="history" class="history"><h3>关抽屉的 9B 历史对照</h3>'+body+'</section><div class="trialtitle">',1)
    home=home[:ls]+isaac+libero+home[fs:]
    home=home.replace('TCP 与 Frame<br>闭环评测','从 LIBERO 取碗<br>到 Isaac 关抽屉')
    home=home.replace('在相同的 136,220 次训练更新下，对照两种动作表示与官方权重的真实仿真结果。','用 LIBERO-Spatial 的取碗演示训练 136,220 步后，将 TCP、Frame 与官方权重放进 Isaac Sim 的八个场景，检验模型能否完成新的物理任务。')
    home=home.replace('<a class="primary" href="report.html">阅读完整报告</a>','<a class="primary" href="#history">查看 9B 历史对照</a> <a class="hero-report" href="report.html">完整报告</a>')
    (root/'index.html').write_text(home)
    page=(root/'report.html').read_text()
    insert='<h3 id="historical-transfer">Isaac 迁移的历史对照</h3>'+body
    assert page.count('<h2 id="sec-4">')==1
    (root/'report.html').write_text(page.replace('<h2 id="sec-4">',insert+'<h2 id="sec-4">'))
    with (root/'使用说明.txt').open('a') as out:out.write('history 文件夹保存两种 9B 历史试验的物理结果、计时、三条抽屉开度轨迹和微调前 0.8B 基线。首页与完整报告均包含对照说明。\n')
