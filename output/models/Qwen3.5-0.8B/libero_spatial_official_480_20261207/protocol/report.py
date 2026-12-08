"""Check every physical rollout against its step log and aggregate by seed and task."""
import csv
import hashlib
import itertools
import json
import statistics
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
r = Path(__file__).resolve().parents[1]
reference = r / 'verification/official_hf_seed7_task0_state0'
baseline = Path('/data/wjy/EASG/output/models/Qwen3.5-0.8B/libero_spatial_frame_step136220_20261207/libero_spatial')
seeds = [7, 107, 207]
cn = ['盘子与烤盅之间', '烤盅旁', '桌面中央', '饼干盒上', '木柜上层抽屉内', '烤盅上', '饼干盒旁', '炉灶上', '盘子旁', '木柜上']
def read(path):
    return json.loads(path.read_text())
def save(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
def table(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def check(path, seed, task, idx):
    s = read(path)
    log = path.with_name('steps.jsonl')
    count = done_count = errors = tokens = 0
    last = None
    action_hash = hashlib.sha256()
    for line in log.open():
        a = json.loads(line)
        assert a['step'] == count and (last is None or not last.get('success', False)), log
        assert len(a['prompt']) > 0 and len(a['model']['prediction']) > 0
        action_hash.update((a['model']['prediction']+'\n').encode())
        tokens += a['model']['output_tokens']
        errors += int(a['parse_error'] is not None)
        if a.get('action_conversion'):
            assert len(a['action_conversion']['normalized_action']) == 7
            done_count += 1
        count += 1
        last = a
    assert 0 <= count <= 600 and (s['episode_index'],s['init_state_index']) == (idx,idx)
    reason = s['stop_reason']
    if reason == 'environment_success':
        assert last['success'] is True and s['success'] is True
    elif reason == 'max_steps':
        assert count == 600 and not s['success'] and not last['success']
    elif reason == 'initial_success':
        assert count == 0 and s['success']
    elif reason == 'environment_done':
        assert last['done'] and not s['success']
    elif reason == 'parse_error':
        assert last['parse_error'] and not s['success']
    else:
        raise ValueError(reason)
    assert errors == s['parse_errors']
    return dict(seed=seed, task_id=task, init_state=idx, success=s['success'], reason=reason,
                steps=count, executed=done_count, parse_errors=errors, output_tokens=tokens, wall_s=s['elapsed_s'],
                actions_sha256=action_hash.hexdigest(), log=str(log.relative_to(r)))
def describe(rows):
    return dict(episodes=len(rows), success=sum(a['success'] for a in rows),
                pct=sum(a['success'] for a in rows)*100/len(rows), stop_reasons=dict(Counter(a['reason'] for a in rows)),
                steps=sum(a['steps'] for a in rows), executed=sum(a['executed'] for a in rows),
                output_tokens=sum(a['output_tokens'] for a in rows), parse_errors=sum(a['parse_errors'] for a in rows),
                median_episode_wall_s=statistics.median(a['wall_s'] for a in rows))
rows = []
by_seed = {}
names = {}
for seed in seeds:
    folder = r/f'seeds/seed_{seed}/libero_spatial'
    files = sorted(folder.glob('task_*/rollout_*/summary.json'))
    assert len(files) == 160
    for path in files:
        task = int(path.parent.parent.name[5:7])
        idx = int(path.parent.name.split('_')[1])
        names[task] = read(path.parent.parent/'task.json')['instruction']
        rows.append(check(path, seed, task, idx))
    one = [a for a in rows if a['seed']==seed]
    by_seed[seed] = describe(one)
    save(folder/'summary.json', by_seed[seed])
index = {(a['seed'],a['task_id'],a['init_state']):a for a in rows}
assert set(index)==set(itertools.product(seeds,range(10),range(16))) and len(rows)==480
base = {}
for f in baseline.glob('task_*/rollout_*/summary.json'):
    b=read(f)
    base[(int(f.parent.parent.name[5:7]), b['init_state_index'])] = b['success']
assert len(base) == 160 and sum(base.values()) == 132
paired = []
for (task,idx),old in sorted(base.items()):
    a=index[7,task,idx]
    pair=('both' if old else 'official_only') if a['success'] else ('frame_only' if old else 'neither')
    paired.append(dict(task_id=task,init_state=idx,official=a['success'],frame=old,outcome=pair))
tasks=[]
for task in range(10):
    per = {f'seed_{s}':sum(index[s,task,i]['success'] for i in range(16)) for s in seeds}
    tasks.append(dict(task_id=task, bowl_start=cn[task], instruction=names[task], **per, total=sum(per.values()), episodes=48,
                      frame_seed_7=sum(base[task,i] for i in range(16))))
stats=describe(rows)
agreement = sum(len({index[s,t,i]['success'] for s in seeds})==1 for t,i in base)
identical_sequences = sum(len({index[s,t,i]['actions_sha256'] for s in seeds})==1 for t,i in base)
table(r/'episodes.csv',rows);table(r/'tasks.csv',tasks);table(r/'paired_frame_seed7.csv',paired)
ends=[(r/a['log']).with_name('summary.json').stat().st_mtime for a in rows]
starts=[end-a['wall_s'] for end,a in zip(ends,rows)]
start,end=min(starts),max(ends)
stats.update(per_seed=by_seed,sd_sample_pp=statistics.stdev(a['pct'] for a in by_seed.values()),
             diff_from_paper_pp=stats['pct']-92.5,
             paired_seed7=dict(Counter(a['outcome'] for a in paired)),
             matched_seed7_delta_pp=by_seed[7]['pct']-82.5, all_three_agree=agreement,
             all_three_actions_identical=identical_sequences, same_initial_states_n=160,
             first_rollout_utc=datetime.fromtimestamp(start,timezone.utc).isoformat(),last_rollout_utc=datetime.fromtimestamp(end,timezone.utc).isoformat(),
             closed_loop_wall_s=end-start, per_task=tasks)
save(r/'summary.json',stats)
if '--main-only' in sys.argv:
    print(f"{stats['success']}/480, {stats['pct']:.3f}%")
    sys.exit(0)
refpath=next(reference.glob('task_*/rollout_*/summary.json'))
ref=check(refpath,7,0,0)
acc=index[7,0,0]
first_hf=json.loads((r/ref['log']).open().readline())
first_vllm=json.loads((r/acc['log']).open().readline())
input_sha={}
for name in ['agent.png','wrist.png','first_prompt.txt']:
    left=(r/'verification'/name).read_bytes()
    right=(reference/name).read_bytes()
    assert left == right
    input_sha[name]=hashlib.sha256(left).hexdigest()
first_matches=first_hf['model']['prediction']==first_vllm['model']['prediction']
def first_difference(left,right,extract):
    for i,(a,b) in enumerate(itertools.zip_longest(left,right)):
        if a is None or b is None or extract(a)!=extract(b): return i
    return None
with (r/ref['log']).open() as fa, (r/acc['log']).open() as fb:
    hf_steps=[json.loads(l) for l in fa]; vllm_steps=[json.loads(l) for l in fb]
text_diff=first_difference(hf_steps,vllm_steps,lambda x:x['model']['prediction'])
action_diff=first_difference(hf_steps,vllm_steps,lambda x:x['action_conversion']['normalized_action'])
paired_ref=dict(task=0,init_state=0,seed=7,inputs_sha256=input_sha,first_action_equal=first_matches,
                first_text_difference_zero_based=text_diff, first_executed_action_difference_zero_based=action_diff,
                first_hf=first_hf['model']['prediction'],first_vllm=first_vllm['model']['prediction'],official_transformers=ref,vllm=acc)
save(r/'verification/backend_comparison.json',paired_ref)
text=f"""# EASG 官方 Qwen3.5-0.8B Spatial LoRA 实测

LIBERO-Spatial 共 {stats['success']}/480 局成功，成功率 **{stats['pct']:.2f}%**。三个基础种子的成功率样本标准差为 {stats['sd_sample_pp']:.2f} 个百分点。论文表 5 为 92.5 ± 2.08%，此次均值与论文均值相差 {stats['diff_from_paper_pp']:+.2f} 个百分点。[论文表 5](https://arxiv.org/html/2610.12832v1#S4.T5)

| 基础种子 | 成功局数 | 成功率 |
|---:|---:|---:|
"""
for s,b in by_seed.items():
    text+=f"| {s} | {b['success']}/160 | {b['pct']:.2f}% |\n"
text+="\n## 分任务结果\n\n十项任务都是把指定位置的黑碗放到盘子上。前三个种子列各有 16 局，最后一列是本地 Frame checkpoint-136220 的既有结果。\n\n| 黑碗起始位置 | 7 | 107 | 207 | 官方合计（48 局） | 本地 Frame（种子 7，16 局） |\n|---|---:|---:|---:|---:|---:|\n"
for t in tasks:
    text+=f"| {t['bowl_start']} | {t['seed_7']} | {t['seed_107']} | {t['seed_207']} | {t['total']}/48 | {t['frame_seed_7']}/16 |\n"
pc=Counter(a['outcome'] for a in paired)
def result(a): return '成功' if a['success'] else '失败'
text+=f"""
种子 7 与本地 Frame 的 160 个任务及初态逐一配对。两者都成功 {pc['both']} 局，仅官方成功 {pc['official_only']} 局，仅 Frame 成功 {pc['frame_only']} 局，两者都失败 {pc['neither']} 局。官方成功率与 Frame 的 82.50% 相差 {stats['matched_seed7_delta_pp']:+.2f} 个百分点。[逐局配对](paired_frame_seed7.csv)

## 如何评测

采用官方仓库提交 `ca10d8f9` 随库发布的 Spatial LoRA 和指定版本 Qwen3.5-0.8B 基座。适配器 SHA-256 为 `f402efcd747fd9d8926eb0d26cabd939587b3692a9e88cf5e319d6c2194e322b`。原始适配器与官方 Git 对象逐字节匹配。[官方发布](https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1/libero-finetune/checkpoints/spatial/checkpoint) · [本地版本与配置](protocol.json)

10 项任务，每项每个种子 16 局，均按官方默认选择初态索引 0–15。每局环境种子为基础种子加局序号。论文公布三组实验的规模，具体种子编号由本次选定。480 局涉及 160 个不同的任务/初态组合，其中 {agreement}/160 个组合在三组中的成败一致，{identical_sequences}/160 个组合的三条完整模型动作文本序列一致。

使用官方原版 `run_episode`、官方提示词、指定的 LIBERO 版本、128×128 双 RGB 视图、5 步预热、最多 600 次策略动作以及环境 `check_success()`。模型自报完成不会结束任务。主评测沿用本地 Frame 对照的 vLLM 0.34.0、BF16 合并权重、贪心非思考解码和七字段动作语法。{stats['executed']:,} 个动作实际送入环境，动作解析错误 {stats['parse_errors']} 次。停止原因见 [统计 JSON](summary.json)。

从首个闭环开始到最后一个主评测闭环结束约 {(end-start)/60:.1f} 分钟（三组并行，含仿真、排队与推理）。单局控制循环墙钟中位数 {stats['median_episode_wall_s']:.1f} 秒。

## 官方推理代码单局核对

预先指定种子 7、任务 0、初态 0，用官方原版 Transformers 5.14.1 + PEFT 0.19.1、未合并 LoRA、贪心 BF16/SDPA 独立完成一局。两路第一步的两张输入图和提示词逐字节相同，首个动作文本{'一致' if first_matches else '有差异'}。两条轨迹的实际控制动作{'始终相同' if action_diff is None else f'从第 {action_diff+1} 步起出现差异'}。这局官方原版{result(ref)}（{ref['steps']} 步），vLLM {result(acc)}（{acc['steps']} 步）。这一次核对单列，480 局主评测全部使用 vLLM。参考局环境的 PyTorch 为 2.9.1+cu128，官方安装说明指定 2.11.0+cu129。[首步动作与两条轨迹](verification/backend_comparison.json)

[完整逐局统计](episodes.csv) · [逐任务表](tasks.csv) · [原始动作日志](seeds) · [原版脚本](protocol/official/evaluate.py)
"""
(r/'README.md').write_text(text)
print(f"{stats['success']}/480, {stats['pct']:.3f}%")
