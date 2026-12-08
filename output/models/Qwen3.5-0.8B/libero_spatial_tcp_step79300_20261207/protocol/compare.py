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

lib=read(run/'libero_spatial/summary.json')
oldlib=read(prior/'libero_spatial/summary.json')
new=episodes(run/'libero_spatial/episodes.csv')
old=episodes(prior/'libero_spatial/episodes.csv')
assert new.keys()==old.keys() and len(new)==160
pairs=[]
for k,n in sorted(new.items()):
    o=old[k];a=o["success"]=="True";b=n["success"]=="True"
    group=('both_success' if a else 'gained') if b else ('lost' if a else 'both_failed')
    pairs.append(dict(task_id=k[0],init_state=k[1],base15600_success=a,tcp79300_success=b,change=group,
                      base15600_stop=o['reason'],tcp79300_stop=n['reason'],tcp79300_actions_executed=n['executed_steps'],log=n['log']))
table(run/'libero_spatial/paired_states.csv',pairs)
groups=Counter(p['change'] for p in pairs)
labels=["盘与小烤碗之间","小烤碗旁","桌子中央","饼干盒上","木柜上层内","小烤碗上","饼干盒旁","炉灶上","盘子旁","木柜上"]
tasks=[]
for o,n in zip(oldlib['task_results'],lib['task_results']):
    i=n['task_id'];assert o['task_id']==i
    tasks.append(dict(task_id=i,location=labels[i],episodes=n['episodes'],base15600=o['success'],tcp79300=n['success'],
                      change_pp=100*(n['rate']-o['rate']),parse_errors=n['parse_errors']))
table(run/'libero_spatial/checkpoint_comparison.csv',tasks)
modes=[('base15600_direct',prior/'easg'),('tcp79300_direct',run/'easg'),
       ('base15600_native',prior/'easg_native'),('tcp79300_native',run/'easg_native')]
data={name:indexed(read(path/'summary.json')['trials']) for name,path in modes}
rows=[]
keys=('success','stop','elapsed_wall_s','startup_s','simulation_s','completed_replies','parsed_actions',
      'completed_control_targets','partly_or_fully_close_commands','tcp_max_displacement_cm','max_lift_cm',
      'longest_hold_s','plate_percent','crossed_banana_lift_gate','switch_step','book_side_hint_prompts','initial_cm','final_cm',
      'closest_cm','initial_deg','final_deg','closest_deg','contact')
for k,v in data['tcp79300_direct'].items():
    rec={'case':k,'task':v['task']}
    for name,_ in modes:
        t=data[name][k]
        for key in keys:rec[name+'_'+key]=t.get(key)
        rec[name+'_physical']=isaac_evidence(t)
    rows.append(rec)
table(run/'easg_checkpoint_comparison.csv',rows)

summary={}
for name,_ in modes:
    ds=data[name].values()
    summary[name]={k:sum(x[k] for x in ds) for k in ('success','parsed_actions','completed_replies','completed_control_targets')}
    summary[name]['wall_median_s']=statistics.median(x['elapsed_wall_s'] for x in ds)
totals=dict(easg=summary,paired_libero=groups)
(run/'comparison.json').write_text(json.dumps(totals,indent=2)+'\n')
def cell(t):
    return ('成功' if t['success'] else '失败')+'，'+isaac_evidence(t)
def nval(k):
    return groups.get(k,0)
def record(p,s):
    p.extend([s,""])
lines=[]
record(lines,"# Qwen3.5-0.8B · TCP checkpoint-79300 闭环评测")
record(lines,f"2026-12-07 01:09 UTC 固定 EASG TCP 分支当时最新的完整检查点，训练 {read(run/'checkpoint.json')['epoch']:.2f} 个 epoch，SHA-256 为 `{read(run/'checkpoint.json')['sha256']}`。两条分支都从同一基座独立训练。上次评测的是 Base Frame 第 15,600 步，其分支最后完成了第 136,220 步。本次测试按快照写入时间选择 TCP 第 79,300 步。")
record(lines,"## LIBERO-Spatial")
record(lines,f"环境判定成功 {lib['successful']}/160（{pct(lib['successful'],160)}），上次为 {oldlib['successful']}/160（{pct(oldlib['successful'],160)}）。对应完全相同的任务和初态，两次均成功 {nval('both_success')} 局，本次新增成功 {nval('gained')} 局，上次成功而本次失败 {nval('lost')} 局，两次均失败 {nval('both_failed')} 局。")
lines.extend(["| 黑碗的初始位置 | 上次 Base Frame | 本次 TCP | 变化（百分点） |","|---|---:|---:|---:|"])
for t in tasks:
    lines.append(f"| {t['location']} | {t['base15600']}/16 | {t['tcp79300']}/16 | {t['change_pp']:+.2f} |")
lines.append('')
reasons='、'.join(f"`{k}` {v} 局" for k,v in lib['stop_reasons'].items())
record(lines,f"以同一任务套件的状态 0–15 评测，随机种子 7 + 初态编号，5 步预热，最多 600 个控制步。实际完成 {lib['steps']:,} 次推理，仿真执行 {lib['executed_steps']:,} 次动作。终止原因为 {reasons}。仓库默认遇到不合法动作即结束该局并计为失败。所有回合墙钟中位数 {statistics.median(float(x['elapsed_s']) for x in new.values()):.1f} 秒。")
if (run/'verification/libero_parse_errors.json').exists():
    errors=read(run/'verification/libero_parse_errors.json')
    negative=sum(float(e['action'].split('|')[1].split(',')[-1])<0 for e in errors)
    zero_direction=sum(all(float(x)==0 for x in e['action'].split('|')[1].split(',')[:3]) and float(e['action'].split('|')[1].split(',')[-1])>0 for e in errors)
    record(lines,f"在 {len(errors)} 个非法动作中，{negative} 个平移距离为负，{zero_direction} 个给出正距离但方向向量为零。[原始动作与所在步](verification/libero_parse_errors.json)")
record(lines,"[逐局对照](libero_spatial/paired_states.csv) · [时间及轨迹索引](libero_spatial/episodes.csv) · [分项对照](libero_spatial/checkpoint_comparison.csv)")
record(lines,"## EASG")
record(lines,"每个设置、每种接口各一个新场景。480 秒墙钟含 Isaac 启动、相机就绪、推理及动作执行。仿真以物理终态判定成功。推理、渲染与其他工作负载共享 GPU，墙钟预算内可执行的控制步数也受当时负载影响。")
lines.extend(["| 测试 | 成功 | 通过解析与幅度检查 / 完成回复 | 控制器完整执行的目标 | 墙钟中位数 |","|---|---:|---:|---:|---:|"])
for (name,_),label in zip(modes,["Base 15600 原接口","TCP 79300 原接口","Base 15600 训练接口","TCP 79300 训练接口"]):
    v=summary[name];lines.append(f"| {label} | {v['success']}/8 | {v['parsed_actions']}/{v['completed_replies']} | {v['completed_control_targets']} | {v['wall_median_s']:.1f} s |")
lines.extend(["","| 本次任务 | EASG 原接口 | TCP 训练接口 |","|---|---|---|"])
for k in data['tcp79300_direct']:
    a,b=data['tcp79300_direct'][k],data['tcp79300_native'][k]
    lines.append(f"| {a['task']} | {cell(a)} | {cell(b)} |")
lines.append('')
record(lines,"原接口沿用三图、原始提示、采样参数和 TCP 控制器。训练接口使用 128 × 128 外部相机与原始腕部相机、末端位姿、夹爪开度和分支训练提示，按训练分支四字段语法贪心解码。在两个仿真器中，TCP 的 +X 为夹爪开合方向，+Z 朝向指尖。新模型输出的局部平移和转动可直接送给 EASG。切换任务要先夹持香蕉并抬升超过 6 cm，当时两侧指尖接触力均需超过 0.1 N，之后才发出抓书指令及对应侧抓提示。物体单独达到该高度不会触发换目标。")
if (run/'verification/switches.json').exists():
    checks=[c for c in read(run/'verification/switches.json') if c['mode']=='easg_native']
    for c in checks:
        label='有侧抓提示的设置' if 'side_hint' in c['case'] else '无提示设置'
        record(lines,f"双图{label}中，香蕉高于 6 cm 的遥测采样有 {c['samples_above_6cm']} 个，同时满足双侧指尖受力的有 {c['samples_above_6cm_with_both_fingers']} 个。实际发送的抓书指令 {c['book_prompts']} 次，侧抓提示 {c['side_hint_prompts']} 次。[触发记录](verification/switches.json)")
record(lines,"[EASG 八项明细](easg_checkpoint_comparison.csv) · [原接口逐步日志及视频](easg) · [训练接口逐步日志及视频](easg_native)")
record(lines,"## 复核与存档")
record(lines,"两个本地 vLLM 0.34.0 BF16 服务加载同一份合并权重，关闭思考。128 个 LoRA 模块参与合并，含 50 个视觉模块，抽查语言层与 PEFT 参考合并值逐元素相等。LIBERO 采用 TCP 分支仓库的 run_episode、控制转换与环境判定。[固定快照](checkpoint.json) · [合并检查](merge_verified.json) · [运行配置](evaluation_protocol.json) · [版本与哈希](verification/provenance.json)")
if (run/'verification/reference_prediction.json').exists():
    ref=read(run/'verification/reference_prediction.json')
    record(lines,"另以原始 PEFT + Transformers 对一条已存双图观测离线复算。两种后端的动作文本"+("相同。" if ref['same_text'] else "数值存在差异。")+"本页闭环分数均来自 vLLM。[逐字段输出](verification/reference_prediction.json)")
if (run/'infrastructure').exists():
    record(lines,f"另存 {len(list((run/'infrastructure').iterdir()))} 次没有可用终态的启动或运行记录，对应回合从头运行。[中断记录](infrastructure)")
if (run/'verification/video_recovery.json').exists():
    record(lines,"录像封装修复记录已与原始片段一同保留。[视频恢复记录](verification/video_recovery.json)")
record(lines,"[16 段录像及首帧 RGB-D 核验](verification/artifacts.json) · [评测脚本](protocol)")
(run/'README.md').write_text('\n'.join(lines))
