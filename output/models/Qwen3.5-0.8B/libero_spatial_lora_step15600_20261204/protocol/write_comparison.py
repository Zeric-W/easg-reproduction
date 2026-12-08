"""Write the checkpoint comparison from archived physical evaluation records."""
import csv
import json
import statistics
import sys
from collections import Counter
from pathlib import Path

run = Path(sys.argv[1])
baseline = run.parent / "baseline_comparison_20261204"
def read(p):
    return json.loads(p.read_text())
def rows_for(path):
    return {r["case"]:r for r in read(path)["trials"]}
def rate(n, d):
    return f"{n}/{d}（{100*n/d:.2f}%）"
def valid(r):
    return f"{r['completed_control_targets']} / {r['parsed_actions']} / {r['completed_replies']}"
def marked(r):
    return "成功" if r["success"] else "失败"
def evidence(r):
    case = r["case"]
    if case == "close_drawer":
        return f"开度 {r['initial_cm']:.1f} → {r['final_cm']:.1f} cm，最近 {r['closest_cm']:.1f} cm"
    if case == "close_laptop":
        return f"盖角 {r['initial_deg']:.1f} → {r['final_deg']:.1f}°，最近 {r['closest_deg']:.1f}°"
    lift = max(0.0, r["max_lift_cm"])
    if "switch_book" in case:
        switch = f"第 {r['switch_step']} 步切换" if r["switch_step"] else "未切换"
        return f"香蕉最高抬升 {lift:.2f} cm，{switch}"
    if "banana" in case:
        return f"香蕉最高抬升 {lift:.2f} cm，终态 {r['plate_percent']:.1f}% 顶点在盘内"
    return f"最高抬升 {lift:.2f} cm，最长有效抓持 {r['longest_hold_s']:.2f} s"
st = read(baseline/"experiments.json")
oldroot = (baseline/st["runs"]["off_1024"]["relative_path"]).resolve()
base = rows_for(oldroot/"summary.json")
direct = rows_for(run/"easg/summary.json")
native = rows_for(run/"easg_native/summary.json")
lib = read(run/"libero_spatial/summary.json")
protocol = read(run/"evaluation_protocol.json")
ref = read(run/"verification/reference_prediction.json")
snapshot = read(run/"merge_verified.json")
assert list(base) == list(direct) == list(native)
tr = [("微调前原接口", base),("微调后原接口", direct),("微调后双图接口", native)]
cols = []
for case in direct:
    row = {"case":case,"task":direct[case]["task"]}
    for prefix,data in zip(["base","direct","native"],[base,direct,native]):
        d = data[case]
        for field in ["success","elapsed_wall_s","startup_s","simulation_s","completed_replies","parsed_actions",
                      "nonzero_arm_commands","completed_control_targets","partly_or_fully_close_commands","tcp_max_displacement_cm",
                      "max_lift_cm","finger_contact_while_lifted","plate_percent","crossed_banana_lift_gate","switch_step",
                      "book_task_prompts","book_side_hint_prompts","longest_hold_s","contact","initial_cm","final_cm","closest_cm",
                      "initial_deg","final_deg","closest_deg","peak_force_N","stop"]:
            row[f"{prefix}_{field}"] = d.get(field)
        row[f"{prefix}_evidence"] = evidence(d)
    cols.append(row)
with (run/"eight_tasks.csv").open("w",encoding="utf-8-sig",newline="") as f:
    w = csv.DictWriter(f,fieldnames=list(cols[0]));w.writeheader();w.writerows(cols)
out = [
    "# Qwen3.5-0.8B · LIBERO-Spatial 微调第 15,600 步",
    f"2026-12-04 09:33 UTC 固定本次开始时最新的完整 Base Frame LoRA，训练进度为 {protocol['checkpoint']['epoch']:.2f} 个 epoch。适配器 SHA-256 为 `{snapshot['adapter_sha256']}`。[检查点快照]({snapshot['adapter']})",
    "## 闭环成功率",
    "| 测试 | 环境判定成功 | 通过解析与检查 / 完成回复 | 每局墙钟中位数 |",
    "|---|---:|---:|---:|",
]
for name,data in tr:
    ds=list(data.values());n=sum(x['parsed_actions'] for x in ds);d=sum(x['completed_replies'] for x in ds)
    out.append(f"| EASG {name} | {sum(x['success'] for x in ds)}/8 | {n}/{d} | {statistics.median(x['elapsed_wall_s'] for x in ds):.1f} s |")
with (run/"libero_spatial/episodes.csv").open(encoding="utf-8-sig") as f:
    eps=list(csv.DictReader(f))
out.append(f"| LIBERO-Spatial 微调后双图接口 | {rate(lib['successful'],lib['episodes'])} | {lib['steps']-lib['parse_errors']}/{lib['steps']} | {statistics.median(float(x['elapsed_s']) for x in eps):.1f} s |")
out.append("")
out.append("EASG 三组完整执行的控制目标数依次为 " + "、".join(str(sum(t["completed_control_targets"] for t in data.values())) for _,data in tr) + "。原接口的常见错误包括角度非零但旋转轴为零、数值缺少规定的正负号，以及旋转超过单步上限。")
out.extend(["", "## EASG 八个任务",
    "每个设置、每种接口各运行一次，从全新场景开始。480 秒墙钟含 Isaac 启动和每次模型推理，到时冻结物理状态再录像封装。仿真步进仅在有效动作实际执行时推进。各单元格依次列出完整执行的控制目标数、通过解析及幅度检查的动作数、收到的回复数。中途执行失败的动作可能已产生部分位移，实际位移、接触和成功由 Isaac 单独记录。",
    "| 任务 | 微调前原接口 | 微调后原接口 | 微调后双图接口 | 原接口物理结果 | 双图接口物理结果 |",
    "|---|---|---|---|---|---|"])
for k in direct:
    ds=[base[k],direct[k],native[k]]
    out.append("| "+" | ".join([direct[k]['task'],*[f"{marked(d)} · {valid(d)}" for d in ds],evidence(ds[1]),evidence(ds[2])])+" |")
out.extend(["",
    "原接口沿用 EASG 的场景、三张图、历史设置、TCP 动作语法和解码参数，关闭思考，每次最多生成 1,024 token。双图接口使用外部与腕部原始 RGB 各 128 × 128，加上夹爪开度与末端位姿，按训练时的七字段格式贪心解码。适配层仅用机器人自身位姿将世界系增量旋转至 TCP 局部坐标，两组都由仿真物理判定成功。推理及渲染有并发，实际每局可执行的步数会受负载影响。",
    "切换规则要求夹持并把香蕉抬高超过 6 cm，触发后才发出原地放下香蕉并改抓书的新指令。侧抓提示随新指令发送。具体触发步、提示次数、动作数、夹爪指令、位移与时间记录在 [八任务明细](eight_tasks.csv)。原接口的微调前后原始配置检查见 [对照表](easg_before_after.csv)。",
    "## LIBERO-Spatial 十个任务",
    "各任务均要求将指定位置的黑色 Akita 碗放到盘上。每个任务运行初态 0 至 15，每局预热 5 步，最多执行 600 个控制步，以环境成功谓词为准。本次测量的是在用于微调的同一套任务上的闭环成功率。没有另行验证评测初态与示范初态是否重合。",
    "| ID | 碗的起始位置 | 成功 / 局数 | 成功率 | 控制步数中位数 |",
    "|---:|---|---:|---:|---:|"])
labels=["盘与小烤碗之间","小烤碗旁","桌子中央","饼干盒上","木柜上层内","小烤碗上","饼干盒旁","炉灶上","盘子旁","木柜上"]
for t in lib["task_results"]:
    out.append(f"| {t['task_id']} | {labels[t['task_id']]} | {t['success']}/{t['episodes']} | {100*t['rate']:.2f}% | {t['median_steps']:g} |")
out.extend(["",
    f"160 局共记录 {lib['steps']:,} 个控制步，动作解析错误 {lib['parse_errors']} 次。终止原因与局数为 " + "、".join(f"`{k}` {v}" for k,v in lib['stop_reasons'].items())+"。[逐局初态、结果与日志索引](libero_spatial/episodes.csv) · [分任务汇总](libero_spatial/tasks.csv)",
    "## 实验复核",
    f"本地 vLLM 0.34.0，BF16，关闭思考。共合并 128 个含 LoRA 的模块，其中 50 个来自视觉部分。已抽查一个语言层合并后的权重与 PEFT 参考值逐元素一致。单个未计分的方块首帧同时送入仓库的 Transformers + 未合并 PEFT 参考后端和 vLLM。两者分别读到 {ref['reference']['prompt_tokens']} 和 {ref['vllm']['prompt_tokens']} 个输入 token，分别生成 {ref['reference']['output_tokens']} 和 {ref['vllm']['output_tokens']} 个 token。" + ("动作文本相同。" if ref['same_text'] else "动作格式相同，部分平移与旋转数值不同。本次成功率归属于实际运行的 vLLM 后端。") + " [参考输出](verification/reference_prediction.json) · [权重合并验证](merge_verified.json)",
    f"另保留 {len(list((run/'infrastructure').iterdir()))} 次缺少可核验终态的 Isaac 启动或运行记录。首次冷启动中有三次在取得第一帧 RGB-D 前退出，另有回合在墙钟中断后未能写出终态，或因两次推理间隔超过本地连接保活时间而中断。双图接口改为每次推理新建本地连接。对应场景均从头重跑。相机就绪等待计入每次 480 秒限额。完整记录可在 [启动与中断日志](infrastructure) 和 [视频、首帧及深度校验](verification/artifacts.json) 中复核。",
    "[原提示每步记录与录像](easg) · [双图每步记录与录像](easg_native) · [LIBERO 每步记录](libero_spatial) · [运行配置](evaluation_protocol.json) · [评测脚本](protocol)"
])
if (run/"verification/video_recovery.json").exists():
    recovery = read(run/"verification/video_recovery.json")
    out.append(f"双图普通香蕉局的录像未写入 MP4 尾部索引，已从原始码流恢复 {recovery['recovered_intact_frames']} 帧，并保留原文件。尾部不完整的数据未纳入恢复视频。该局的逐步动作、物理终态和计时均已独立落盘。[录像修复记录](verification/video_recovery.json)")
# Keep paragraphs and tables distinct under CommonMark.
lines=[]
for i,s in enumerate(out):
    if lines and s and lines[-1] and not (s.startswith('|') and lines[-1].startswith('|')):
        lines.append('')
    lines.append(s)
(run/"README.md").write_text('\n'.join(lines)+'\n')
