"""Render a concise human-readable index of the paired tables and raw rollouts."""
import csv
import hashlib
from pathlib import Path
from build_tables import HERE, RUNS, read, write_table

LABELS={"off_1024":"非思考，1,024", "on_1024":"思考，1,024",
        "on_12288":"思考，12,288", "on_wall":"思考，180,224 单次上限"}


def main():
    with (HERE/"trials.csv").open(encoding="utf-8-sig",newline="") as f:
        table=list(csv.DictReader(f))
    ex=read(HERE/"experiments.json")["runs"]
    prov=read(HERE/"provenance.json")
    cases=list(dict.fromkeys(row["case"] for row in table))
    def physical(row):
        t=row["case"]
        if "banana" in t:
            info=f"最高 {float(row['max_lift_cm']):.3f} cm"
            if "switch" in t:
                info += "，"+("切换于第 "+row["switch_step"]+" 步" if row["switch_step"] else "未切换")
            return info
        if t.startswith("grasp_"):
            return f"最高 {float(row['max_lift_cm']):.3f} cm，最长持握 {float(row['max_hold_s']):.2f} s"
        if t=="close_drawer":
            return f"最终开度 {float(row['drawer_final_cm']):.2f} cm"
        return f"最终屏盖角度 {float(row['laptop_final_deg']):.2f}°"
    lines=["# Qwen3.5-0.8B 微调前的 EASG 基线", "",
           "每种配置、每个任务各跑一局，共 32 局。所有运行均使用同一份原始 BF16 权重、vLLM 0.34.0 和 Isaac Sim 5.1.0.0。"
           "物理判定、动作格式、提示模板、三图顺序与任务切换规则一致。", "",
           "| 配置 | 物理成功 | 已完成模型请求 | 有最终文本 | 通过动作校验 | 已观察到的生成 token |",
           "|---|---:|---:|---:|---:|---:|"]
    for mode in RUNS:
        a=ex[mode]
        lines.append(f"| {LABELS[mode]} | {a['num_success']}/8 | {a['requests']:,} | {a['final_text']:,} | {a['actions']:,} | {a['total_observed_tokens']:,} |")
    lines+=["", "## 逐任务表现", "",
            "动作列采用“通过格式与幅度校验的动作数 / 发起的观测请求数”。墙钟优先组的 token 计数包含截止前已收到的流式 token。", "",
            "| 任务 | 非思考 1,024 | 思考 1,024 | 思考 12,288 | 思考 180,224 | 最后一组墙钟 / 仿真秒 | 最后一组物理结果 |",
            "|---|---:|---:|---:|---:|---:|---|"]
    hashes=[]
    for case in cases:
        trials={r["mode"]:r for r in table if r["case"]==case}
        w=trials["on_wall"]
        cells=[]
        for mode in RUNS:
            r=trials[mode];fra=f"{r['valid_actions']}/{r['submitted_steps']}"
            cells.append(f"[{fra}]({r['result']})")
            p=HERE/r["raw_dir"]
            snapshot=dict(case=case,mode=mode,render_gpu=read(p/"run_config.json")["gpu"])
            for name in ("prompt.txt","external.png","wrist_tcp.png","wrist.png"):
                snapshot[name+"_sha256"]=hashlib.sha256((p/"step_001"/name).read_bytes()).hexdigest()
            hashes.append(snapshot)
        lines.append("| "+w["task"]+" | "+" | ".join(cells)+f" | {float(w['wall_s']):.2f} / {float(w['simulation_s']):.2f} | "+physical(w)+" |")
    write_table(HERE/"initial_inputs.csv",hashes)
    wall=[r for r in table if r["mode"]=="on_wall"]
    wall_timeouts=sum(r["stop"]=="wall_time_limit" for r in wall)
    lines+=["","## 从记录读到的差异","",
            "非思考模式共返回 1,229 条动作文本，94 条通过格式与运动幅度校验，94 条均要求夹爪全开。普通和遮挡香蕉分别有 30、28 条合规动作，每条都是平移 1 cm、旋转 −60°。黄瓜的 36 条合规动作均为零平移、旋转 −45°。笔记本的 229 条回复全部要求旋转 90°，超过 60° 单步上限。", "",
            "Thinking 在 1,024 和 12,288 两种额度下，每个任务都在首轮用尽额度，返回的 token 全部记入思考，最终文本为空。两组都由原有的无最终动作规则结束。", "",
            f"将单次额度提高至 180,224 后，{wall_timeouts}/8 局运行到墙钟上限。八局共观察到 {ex['on_wall']['total_observed_tokens']:,} 个生成 token，收到 {ex['on_wall']['final_text']} 条最终文本，{ex['on_wall']['actions']} 条通过校验。"
            "普通香蕉的第一条最终文本包含三个平移数值，要求的第四个数值（距离）缺失。", "",
            "切换任务的侧抓建议会在达到抬升阈值后出现在新提示里。trials.csv 中的 actual_book_prompts 和 side_hint_prompts 可以分别核对抓书指令和侧抓提示实际送达的次数。", "",
            "## 计时与评分","",
            "每局从创建 Isaac 进程开始计时。480 秒包含初始化、推理等待和执行动作。模型服务预热及结束后的录像落盘、关停另记。"
            "仿真秒从开始观测时的物理 tick 计算。返回的最终文本为空时，EASG 会按原规则结束该局。已发起但在截止时仍未完成的模型请求通过流式 token 计数追踪。明细表的 model_sum_s 和 model_median_request_s 只统计已经完成的请求。", "",
            "普通香蕉和遮挡香蕉沿用白盘稳定放置判据。两种切换设置由双指接触且香蕉抬升超过 6 cm 触发新目标；带提示的设置在切换时才发送侧抓建议。"
            "黄瓜和方块需要抬升超过 6 cm，双指各超过 0.1 N 并保持至少 0.5 仿真秒。抽屉从 12 cm 开始，需要推至 0.50 cm 以内并稳定；笔记本从约 65° 开始，评测器同时检查闭合、接触与撤手。", "",
            "三组 Thinking 采用原生思考输出，只有最终回答交给动作解析器。温度 0.7、top-p 0.8、top-k 20、presence penalty 1.5 与非思考组相同，每步随机种子为 41 加步骤序号。"
            "使用共享 RTX 5090，非思考和 1,024-token Thinking 最多四局并行，另外两组最多三局并行。渲染和批处理可能产生不同的首帧与采样轨迹。逐局第一步提示和图像摘要见 [首步输入](initial_inputs.csv)。", "",
            "1,024-token Thinking 的黄瓜有一次渲染显存不足，腕部相机未输出有效深度，模型请求数为零。该启动单独保存在对应原始目录的 infrastructure_attempts 中，重新从初始场景运行的有效结果已计入上表。", "",
            "## 下次微调后对比","",
            "冻结权重的 Hugging Face revision 为 `"+prov["revision"]+"`。归档包括本次实际使用的工作树代码、模型与场景资产 SHA-256、每步三图/提示/回答、轨迹、录像、计时和物理结果。"
            "在同名八个 EASG 场景使用微调权重后，可逐项计算动作率、抬升、关节状态和成功变化。LIBERO-Spatial 自身的任务成功率另列。", "",
            "```bash","python compare_after_finetune.py /path/to/new/eight_case_run --baseline off_1024 --output new_vs_base.csv","```","",
            "可选基线为 `off_1024`、`on_1024`、`on_12288`、`on_wall`。输出的 protocol_differences 列列出提示、动作判据、解码或时间预算差异。", "",
            "完整归档位于本目录的上一级。相邻的 .sha256 文件用来校验压缩包。解包后可在四个原始运行目录的上一级执行以下命令逐文件校验。", "",
            "```bash", "sha256sum -c baseline_comparison_20261204/files.sha256", "```", "",
            "[逐局明细和录像路径](trials.csv) · [横向任务对照](by_task.csv) · [各组原始目录索引](experiments.json) · [代码和权重指纹](provenance.json) · [资产校验清单](assets.sha256)"]
    (HERE/"README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
