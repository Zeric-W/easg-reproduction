"""Pair identical LIBERO initial states and summarize physical EASG results."""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
prior = run.parent / "libero_spatial_lora_step15600_20261204"
def read(path):
    return json.loads(path.read_text())
def indexed(rows):
    return {r["case"]:r for r in rows}
def table(path, rows):
    with path.open("w",encoding="utf-8-sig",newline="") as f:
        w=csv.DictWriter(f,fieldnames=rows[0].keys())
        w.writeheader();w.writerows(rows)
def episodes(path):
    with path.open(encoding="utf-8-sig") as f:
        return {(int(r["task_id"]),int(r["init_state"])):r for r in csv.DictReader(f)}
def pct(s,n):
    return f"{100*s/n:.3f}".rstrip("0").rstrip(".")+"%"
def isaac_evidence(row):
    k=row["case"]
    if k=="close_laptop":
        return f"盖角 {row['initial_deg']:.1f}° → {row['final_deg']:.1f}°，{'有' if row['contact'] else '无'}接触"
    if k=="close_drawer":
        return f"开度 {row['initial_cm']:.1f} → {row['final_cm']:.1f} cm，{'有' if row['contact'] else '无'}接触"
    if "banana" in k:
        lift=row['max_lift_cm']
        if 'switch_book' in k:
            trigger=f"第 {row['switch_step']} 步切换" if row["switch_step"] else "未切换"
            return f"香蕉最高上移 {lift:.3f} cm，{trigger}"
        return f"香蕉最高上移 {lift:.3f} cm，盘内顶点 {row['plate_percent']:.1f}%"
    return f"最高抬升 {row['max_lift_cm']:.3f} cm，有效抓持最长 {row['longest_hold_s']:.2f} s"

tcp = run.parent / "libero_spatial_tcp_step79300_20261207"
paths = {"frame15600": prior, "tcp79300": tcp, "frame136220": run}
titles = {"frame15600": "Frame 15,600", "tcp79300":"TCP 79,300", "frame136220":"Frame 136,220"}
locations = ["盘与小烤碗之间","小烤碗旁","桌子中央","饼干盒上","木柜上层内","小烤碗上","饼干盒旁","炉灶上","盘子旁","木柜上"]
labels = {"easg": "EASG 原三图接口","easg_native":"训练双图接口"}
lib = {k:read(p/'libero_spatial/summary.json') for k,p in paths.items()}
eps = {k:episodes(p/'libero_spatial/episodes.csv') for k,p in paths.items()}
new = eps['frame136220']
assert len(new)==160 and all(x.keys()==new.keys() for x in eps.values())
paired=[]
changed={k:Counter() for k in ('frame15600','tcp79300')}
for (tid,init),n in sorted(new.items()):
    row=dict(task_id=tid,init_state=init)
    for k in paths:
        x=eps[k][tid,init]
        row[k+'_success']=x['success']=='True'
        row[k+'_stop']=x['reason']
        row[k+'_wall_s']=float(x['elapsed_s'])
    for k,counts in changed.items():
        before=row[k+'_success'];now=row['frame136220_success']
        category=('both_success' if before else 'gained') if now else ('lost' if before else 'both_failed')
        counts[category]+=1
        row['change_vs_'+k]=category
    row['new_steps_log']=n['log']
    paired.append(row)
table(run/'libero_spatial/paired_states.csv',paired)
task_rows=[]
for i,name in enumerate(locations):
    row=dict(task_id=i,location=name,episodes=16)
    for k in paths:
        t=lib[k]['task_results'][i];assert t['task_id']==i and t['episodes']==16
        row[k]=t['success']
    for k in changed:row['delta_pp_vs_'+k]=100*(row['frame136220']-row[k])/16
    task_rows.append(row)
table(run/'libero_spatial/checkpoint_comparison.csv',task_rows)
data={(k,m):indexed(read(p/m/'summary.json')['trials']) for k,p in paths.items() for m in labels}
summary={}
fields=('success','stop','elapsed_wall_s','startup_s','simulation_s','parsed_actions','completed_replies','completed_control_targets','execution_errors','partly_or_fully_close_commands','tcp_max_displacement_cm','max_lift_cm','longest_hold_s','plate_percent','crossed_banana_lift_gate','switch_step','book_side_hint_prompts','initial_cm','final_cm','closest_cm','initial_deg','final_deg','closest_deg','contact')
cases=list(data['frame136220','easg'])
rows=[]
for case in cases:
    row=dict(case=case,task=data['frame136220','easg'][case]['task'])
    for (k,m),ds in data.items():
        val=ds[case];prefix=f'{k}_{m}_'
        for f in fields:
            v=val.get(f)
            row[prefix+f]=json.dumps(v,ensure_ascii=False) if isinstance(v,dict) else v
        row[prefix+'evidence']=isaac_evidence(val)
    rows.append(row)
table(run/'easg_checkpoint_comparison.csv',rows)
for (k,m),ds in data.items():
    info={f:sum(x[f] for x in ds.values()) for f in ('success','parsed_actions','completed_replies','completed_control_targets')}
    counts=Counter()
    for v in ds.values():counts.update(v['execution_errors'])
    info.update(wall_median_s=statistics.median(z['elapsed_wall_s'] for z in ds.values()),
                stop_reasons=Counter(z['stop'] for z in ds.values()),execution_errors=counts)
    summary[f'{k}_{m}']=info
metrics={'libero_success_counts':{k:v['successful'] for k,v in lib.items()},'libero_paired_vs':changed,'easg':summary}
(run/'comparison.json').write_text(json.dumps(metrics,ensure_ascii=False,indent=2)+'\n')

current=lib['frame136220'];wins=current['successful'];old=lib['frame15600']['successful'];tcp_wins=lib['tcp79300']['successful']
lines=[]
def paragraph(s):
    lines.extend([s,''])
def outcome(v):
    return ('成功，' if v['success'] else '失败，')+isaac_evidence(v)
def wall(success_filter=None):
    vals=[float(v['elapsed_s']) for v in new.values() if success_filter is None or (v['success']=='True')==success_filter]
    return f"{statistics.median(vals):.1f}" if vals else '—'
paragraph('# Qwen3.5-0.8B · Base Frame 最终检查点评测')
paragraph(f"Base Frame `checkpoint-136220` 在同一组 LIBERO-Spatial 初态中成功 {wins}/160（{pct(wins,160)}）。同分支 `checkpoint-15600` 成功 {old}/160，TCP 分支 `checkpoint-79300` 成功 {tcp_wins}/160。本次 EASG 原接口成功 {summary['frame136220_easg']['success']}/8，训练接口成功 {summary['frame136220_easg_native']['success']}/8。")
paragraph('## LIBERO-Spatial')
lines.extend(['| 黑碗初始位置 | Frame 15,600 | TCP 79,300 | Frame 136,220 |','|---|---:|---:|---:|'])
for v in task_rows:lines.append('| '+v['location']+' | '+' | '.join(f"{v[k]}/16" for k in paths)+' |')
lines.extend([f"| **全部** | **{old}/160** | **{tcp_wins}/160** | **{wins}/160** |",''])
for k,c in changed.items():
    diff=100*(wins-lib[k]['successful'])/160
    paragraph(f"逐初态与 {titles[k]} 配对，净变化 {diff:+.3f} 个百分点。其中新增成功 {c['gained']} 局、由成功转为失败 {c['lost']} 局、两者均成功 {c['both_success']} 局、均失败 {c['both_failed']} 局。")
reasons='、'.join(f"`{k}` {v} 局" for k,v in current['stop_reasons'].items())
paragraph(f"每项取相同的 16 个初始状态（0–15），每局预热 5 步，最多 600 个控制步，由环境谓词判定成功。终止原因为 {reasons}。本次共生成 {current['steps']:,} 次动作，执行 {current['executed_steps']:,} 步，解析错误 {current['parse_errors']} 次。单局墙钟中位数 {wall()} 秒，成功局中位数 {wall(True)} 秒。计时从预热完成起至该局控制循环结束。")
paragraph('[分项对比](libero_spatial/checkpoint_comparison.csv) · [逐初态对照](libero_spatial/paired_states.csv) · [逐局时间和日志索引](libero_spatial/episodes.csv)')
paragraph('## EASG')
paragraph('每个场景、每种接口各运行一局，按环境物理状态计分。每局 480 秒墙钟包括 Isaac 启动、有效相机帧就绪、模型推理和物理执行。不同运行共享 GPU，给定墙钟内能执行的控制步数也会随负载变化。')
lines.extend(['| 检查点 | 接口 | 任务成功 | 完整执行的控制目标 | 通过解析与幅度检查 / 完成回复 | 实际时间中位数 |','|---|---|---:|---:|---:|---:|'])
for m,label in labels.items():
    for k in paths:
        v=summary[f'{k}_{m}']
        lines.append(f"| {titles[k]} | {label} | {v['success']}/8 | {v['completed_control_targets']} | {v['parsed_actions']}/{v['completed_replies']} | {v['wall_median_s']:.1f} s |")
lines.extend(['','| 本次任务 | 原三图接口的物理结果 | 训练双图接口的物理结果 |','|---|---|---|'])
for k in cases:
    a,b=data['frame136220','easg'][k],data['frame136220','easg_native'][k]
    lines.append(f"| {a['task']} | {outcome(a)} | {outcome(b)} |")
lines.append('')
for m,label in labels.items():
    errors=summary['frame136220_'+m]['execution_errors']
    if errors:
        common='、'.join(f"`{k}` {v} 次" for k,v in Counter(errors).most_common(3))
        paragraph(f"本次{label}最常见的控制错误为 {common}。")
for c in read(run/'verification/switches.json'):
    if c['mode']!='easg_native':continue
    label='有侧抓提示设置' if 'side_hint' in c['case'] else '无提示设置'
    paragraph(f"双图{label}的香蕉最高上移 {c['max_height_gain_cm']:.2f} cm。高于 6 cm 的 {c['samples_above_6cm']} 个采样点中，{c['samples_above_6cm_with_both_fingers']} 个同时满足两侧指尖受力均大于 0.1 N。实际发出抓书指令 {c['book_prompts']} 次、侧抓提示 {c['side_hint_prompts']} 次。")
paragraph('[EASG 八项三检查点对照](easg_checkpoint_comparison.csv) · [换目标触发核验](verification/switches.json) · [原接口轨迹及录像](easg) · [训练接口轨迹及录像](easg_native)')
paragraph('## 权重、接口和存档')
cp=read(run/'checkpoint.json');mer=read(run/'merge_verified.json')
paragraph(f"Base Frame 最终检查点与最终导出的适配器 SHA-256 一致，训练完成 {cp['epoch']:.0f} 个 epoch，权重指纹为 `{cp['sha256']}`。本地 vLLM 0.34.0，以 BF16、非思考模式运行。合并 {mer['merged_lora_modules']} 个 LoRA 模块，其中 {mer['vision_modules']} 个属于视觉部分，抽查的语言层权重与 PEFT 参考合并值逐元素一致。")
paragraph('原接口沿用 EASG 三图提示和 TCP 指令。Frame 训练接口使用外部和原始腕部两张 128 × 128 图、末端位姿和夹爪开度，按七字段语法贪心生成世界系动作。EASG 用机器人位姿把平移及旋转转入 TCP 坐标，再由物理仿真判定结果。TCP 模型来自独立训练分支，两者的训练步数和动作表示均不同。')
if (run/'verification/reference_prediction.json').is_file():
    ref=read(run/'verification/reference_prediction.json')
    comparison='一致' if ref['same_text'] else '存在数值差异'
    paragraph(f"以 Transformers 加载原始 PEFT 适配器，对一条归档双图输入离线复算，动作文本与 vLLM {comparison}。评测表中的闭环成功数来自 vLLM。[后端复算记录](verification/reference_prediction.json)")
if (run/'infrastructure').exists():
    paragraph(f"另保留 {len(list((run/'infrastructure').iterdir()))} 次未取得可用终态的运行记录，对应场景均重新从头运行。[中断记录](infrastructure)")
paragraph('[固定检查点](checkpoint.json) · [运行配置](evaluation_protocol.json) · [16 段录像和首帧核验](verification/artifacts.json) · [原提示配置对照](verification/direct_settings_vs_previous.json) · [代码与权重哈希](verification/provenance.json)')
(run/'README.md').write_text('\n'.join(lines)+'\n')
