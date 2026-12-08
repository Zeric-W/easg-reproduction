"""Build the human-readable report from validated outcomes and actual training metadata."""
import csv
import math
import os
import shutil
import subprocess
from collections import Counter, defaultdict
from statistics import mean
from score import *

OFFICIAL_GIT='https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1/libero-finetune'
PAPER='https://arxiv.org/html/2610.12832v1#S4.T5'
def pct(d):return f"{d['success']}/{d['n']}（{d['pct']:.2f}%）"
def hours(s):return f'{s/3600:.2f} 小时'
def relative_gain(pp):
    return f'高 {pp:.3f}' if pp>0 else f'低 {abs(pp):.3f}' if pp<0 else '相同，差 0.000'
def training():
    out=RUN/'training'
    audit=read(out/'data_audit.json')
    assert audit['paired_rows']==62250 and audit['matching_rgb_images']==124500
    capture=['learning_rate','num_train_epochs','per_device_train_batch_size','gradient_accumulation_steps','max_seq_length','lora_r','lora_alpha','lora_dropout','ce_weight','gripper_ce_weight','sign_format_weight','digit_format_weight','lr_scheduler_type','warmup_ratio','weight_decay','bf16','optim','seed','answer_only_logits','channels_last_vision_patches']
    common_args=None; windows=[]; details={}
    for b in ('frame','tcp'):
        args=read(out/f'{b}_final.json')['script_args']
        state=read(out/f'{b}_trainer_state.json')
        assert state['global_step']==TARGET and state['epoch']==70.0
        if common_args is None:common_args={k:args[k] for k in capture}
        else:assert all(args[k]==v for k,v in common_args.items())
        train=training_dir(b)
        with (train/'loss_components.jsonl').open() as fh:
            # Resume can re-log a small suffix. Count each completed optimizer step once.
            hist={int(x['step']):x for l in fh if (x:=json.loads(l)).get('step')}
        assert max(hist)==TARGET
        for first in range(0,TARGET,2000):
            end=min(first+2000,TARGET)
            rows=[x for k,x in hist.items() if first<k<=end and 'loss' in x]
            windows.append(dict(branch=b,start=first+1,end=end,n_logged=len(rows),mean_loss=mean(x['loss'] for x in rows),mean_ce_raw=mean(x['loss_component/ce_raw'] for x in rows)))
        details[b]=dict(step=TARGET,epoch=state['epoch'],training_seed=args['seed'],resume=args.get('resume_from_checkpoint'),last_logged_loss=hist[TARGET]['loss'],hash=read(RUN/b/'checkpoint.json')['sha256'])
    shutil.copy2(REPO/'output/training/libero_spatial_lora70/run.py',out/'train_launcher.py')
    shutil.copy2(REPO/'output/training/libero_spatial_lora70/sequence.log',out/'sequence.log')
    events=(out/'sequence.log').read_text().splitlines()
    for branch,project_name in [('frame','libero-finetune'),('tcp','libero-finetune-easg')]:
        starts=[line.split()[0] for line in events if f' starting {project_name} on GPUs ' in line and line.endswith('from base weights')]
        ends=[line.split()[0] for line in events if line.endswith(' completed '+project_name)]
        if starts and ends:
            from datetime import datetime
            start,end=datetime.fromisoformat(starts[-1]),datetime.fromisoformat(ends[-1])
            details[branch].update(start_utc=start.isoformat(),end_utc=end.isoformat(),training_elapsed_s=(end-start).total_seconds())
    table(RUN/'loss_windows.csv',windows)
    return dict(common=common_args,details=details,audit=audit)
def main():
    for b in BRANCHES:assert (RUN/b/'finished.json').is_file(),b
    official_commit=read(RUN/'provenance.json')['official_commit']
    for filename in ('adapter_config.json','adapter_model.safetensors'):
        ref=f'{official_commit}:libero-finetune/checkpoints/spatial/checkpoint/{filename}'
        published=subprocess.check_output(['git','-C',str(REPO),'show',ref])
        assert published==(RUN/'official/adapter'/filename).read_bytes(),filename
    d=score()
    d['isaac']=transfers();d['training']=training()
    d['paper_pct']=92.5;d['paper_pm']=2.08
    save(RUN/'summary.json',d)
    subprocess.run([SIM_PY,RUN/'protocol/plot.py',RUN],cwd=REPO,check=True)
    s=d['overall']; match=d['paired'][0]; assert match['first']=='tcp' and match['other']=='frame' and match['seed'] is None
    seeds=d['seeds']; tr=d['training'];details=tr['details']
    report=f"""# EASG 复现实验：相同训练步数的 TCP 与 Base Frame

两条本地分支均完成 **136,220 次优化器更新（70 epoch）**。在相同的 LIBERO-Spatial 任务、种子和初态上，TCP 成功 **{pct(s['tcp'])}**，Frame 成功 **{pct(s['frame'])}**。TCP 成功率比 Frame {relative_gain(match['delta_pp'])} 个百分点。官方 Spatial LoRA 实测 **{pct(s['official'])}**，论文报告 **92.5 ± 2.08%**。官方发布权重的实际训练步数未知。[官方权重和配方]({OFFICIAL_GIT}) · [论文表 5]({PAPER})

## 1. 实验设计

主比较固定基础模型、示范、观测、训练步数、环境初态和推理后端，比较两套完整动作表示。Frame 和 TCP 各自独立从同一基座训练，均使用一组训练随机种子 42。评测的三个种子是环境种子。迁移测试沿用已有的 8 个 Isaac 场景，每种接口各运行一局。

| 项目 | Base Frame | TCP |
|---|---|---|
| 输入 | 128 × 128 外部相机、原始腕部 RGB、基座系末端位姿、夹爪开度 | 相同，训练与评测均用 raw 腕图 |
| 监督动作 | 基座系位移分量与轴角增量，七字段，有一个占位手臂，数值编码为符号位和绝对值 | 夹爪 TCP 系平移方向与距离、旋转轴与有符号角度、开度，四字段，数值显式带正负号 |
| 控制 | 动作换算为 LIBERO 七维 OSC_POSE 命令 | 按当前 TCP 朝向转回基座系，再进入相同控制器 |
| 训练损失 | 回答交叉熵、两组夹爪字段交叉熵、符号和数字格式损失 | 权重同为 5、5、1、1，夹爪项作用在唯一的末尾夹爪字段 |
| 约束解码 | 七字段动作语法 | 四字段语法，非零运动另按方向、距离等语义规则校验 |

逐条比对 10 项任务、500 段演示的 **{tr['audit']['paired_rows']:,}** 个样本。样本顺序、原始控制向量、当前位姿、夹爪状态和动作对齐索引全部一致；两版 **{tr['audit']['byte_equal_pngs']:,}** 张训练 PNG 逐字节相同。帧间隔为 1，观测帧 i 对应下一条动作，演示末帧增加保持动作。[数据核验](training/data_audit.json) · [Frame 标签与提示](training/frame) · [TCP 标签与提示](training/tcp)

两版使用 Qwen3.5-0.8B（基座版本 `2fc06364715b967f1860aea9cf38778875588b17`），LoRA r=16、alpha=32、dropout=0.05，4 张 RTX 5090 × 每卡 4 × 梯度累积 2，有效全局 batch **32**。学习率 5e-5，4% warmup、cosine、AdamW、BF16、SDPA、最大序列长度 8192，两版均仅计算助手回答所需的 logits，并使用相同视觉卷积内存布局。训练开启梯度检查点。Frame 最终训练段从 {Path(details['frame']['resume']).name if details['frame']['resume'] else '基座'} 恢复或启动，TCP 最终训练段从 {Path(details['tcp']['resume']).name if details['tcp']['resume'] else '基座'} 恢复或启动。[Frame 实际配置](training/frame_final.json) · [TCP 实际配置](training/tcp_final.json) · [训练事件](training/sequence.log)

从产生最终权重的那次基座初始化至训练完成，Frame 日历用时 {hours(details['frame']['training_elapsed_s'])}（含断点恢复间隔），TCP 日历用时 {hours(details['tcp']['training_elapsed_s'])}。

官方 Spatial 配方同为 70 epoch、每卡 batch 4、累积 2、学习率 5e-5、相同 LoRA 结构。公开脚本的 Spatial 配方计算全序列 logits；发布权重未附完整训练日志，实际 GPU 数、有效 batch、最后更新步和选模过程均无法核实。全局 batch 对官方与本地的差距是**未验证假设**，本实验没有更改全局 batch。

## 2. LIBERO-Spatial 主结果

每个模型运行 10 个任务 × 初态索引 0–15 × 环境基础种子 7、107、207，共 480 局。每局以基础种子加初态序号设置环境种子，5 步预热，最多 600 个策略动作。三组复用同一套 160 个任务初态组合；每次均重新运行物理仿真。成功由 `env.check_success()` 确认。模型报告任务完成不会提前终止，非法动作按分支评测器默认规则结束并计为失败。所有主结果均使用本地 vLLM 0.34.0、合并 BF16、关闭思考、贪心解码，最大 128 个输出 token。[原始逐局索引](episodes.csv)

| 权重 | 种子 7（160 局） | 种子 107（160 局） | 种子 207（160 局） | 合计 | 三个种子成功率的样本标准差 |
|---|---:|---:|---:|---:|---:|
"""
    for b in ('tcp','frame','official'):
        report+=f"| {LABEL[b]} | "+" | ".join(pct(seeds[b][str(k)]) for k in SEEDS)+f" | {pct(s[b])} | {s[b]['three_seed_sd_pp']:.2f} 个百分点 |\n"
    report+=f"""
三方逐局按（种子、任务、初态）配对。首个策略步同时有记录的 {d['first_state_comparison']['eligible']} 组中，有 {d['first_state_comparison']['exact_matches']} 组的三方夹爪开度、末端位置与姿态逐值完全相同；任务指令也逐项核对。以下“仅前者”和“仅后者”都以同一行的两个模型为准。[逐局成败](paired_outcomes.csv) · [分种子配对计数](paired_counts.csv)

| 对照（前者 / 后者） | 两者成功 | 仅前者成功 | 仅后者成功 | 两者失败 | 成功率差（百分点） |
|---|---:|---:|---:|---:|---:|
"""
    for a in d['paired']:
        if a['seed'] is None:
            report+=f"| {LABEL[a['first']]} / {LABEL[a['other']]} | {a['both']} | {a['first_only']} | {a['other_only']} | {a['neither']} | {a['delta_pp']:+.3f} |\n"
    report+="\n### 分任务表现\n\n所有任务均为将指定位置的黑碗移到盘中。以下每格为成功局数，分母均为 48。\n\n| 黑碗起始位置 | TCP | Frame | 官方 | TCP 减 Frame（局） |\n|---|---:|---:|---:|---:|\n"
    for x in d['tasks']:
        report+=f"| {x['bowl']} | {x['tcp']} | {x['frame']} | {x['official']} | {x['tcp_minus_frame']:+d} |\n"
    diffs=[x['tcp_minus_frame'] for x in d['tasks']]
    def extrema(value):
        return '、'.join(x['bowl'] for x in d['tasks'] if x['tcp_minus_frame']==value)
    report+=f"\nTCP 减 Frame 的逐任务差值范围为 {min(diffs):+d} 到 {max(diffs):+d} 局，两端分别对应{extrema(min(diffs))}和{extrema(max(diffs))}。[逐任务 CSV](tasks.csv)\n\n![三种权重的逐任务成功率](libero_tasks.png)\n"
    report+="\n### 停止原因与时间\n\n| 权重 | 环境成功 | 600 步超时 | 解析失败 | 其他终止 | 实际执行控制步 | 生成 token / 次 | 成功局步数中位数 | 单局墙钟中位数 |\n|---|---:|---:|---:|---:|---:|---:|---:|---:|\n"
    for b in ('tcp','frame','official'):
        z=s[b];to=z['stops'].get('max_steps',0);pe=z['stops'].get('parse_error',0)
        report+=f"| {LABEL[b]} | {z['success']} | {to} | {pe} | {z['n']-z['success']-pe-to} | {z['executed']:,} | {z['tokens_per_step']:.1f} | {z['median_success_steps']:.0f} | {z['median_wall_s']:.1f} 秒 |\n"
    report+="\n每局墙钟从预热结束计时，包含图像处理、服务排队、解码和仿真。不同作业并发和 GPU 负载不同，输出 token 数与实际控制步数更适合解释分支的工作量。\n"
    for b in ('tcp','frame','official'):
        for e,n in s[b]['parse_examples'].items():
            report+=f"\n{LABEL[b]} 有 {n} 局因 `{e}` 终止。\n"
    t,f=s['tcp'],s['frame']
    report+=f"\nTCP 每次回复平均生成 {t['tokens_per_step']:.1f} 个 token，Frame 为 {f['tokens_per_step']:.1f} 个。整个评测中，TCP 实际执行 {t['executed']:,} 个控制步，Frame 执行 {f['executed']:,} 个。TCP 的四字段表示缩短了单次回复，但本次闭环中没有提高总成功率。\n"
    unparsed=t['stops'].get('parse_error',0)
    if t['success']+unparsed<f['success']:
        report+=f"\n保持其余回合的实测结果固定，即使把 TCP 的 {unparsed} 个解析失败回合全部改计为成功，TCP 的成功数上限也是 {t['success']+unparsed}/{t['n']}，仍比 Frame 少 {f['success']-t['success']-unparsed} 局。这项算术上限说明解析失败只能解释部分差距；修复解析器后的真实轨迹需要另行实测。\n"
    report+="\n## 3. Isaac 迁移测试\n\n8 项场景的每次试验预算是 **480 秒实际墙钟**，包含启动、相机就绪、推理和执行。原接口提供原三图、提示和采样配置；训练接口提供双图及各自训练提示，贪心解码。八项成功率是每种设置单场景的一次观测。\n\n| 权重 | 接口 | 成功 | 通过格式与运动检查 / 完整模型回复 | 执行到位的控制目标 | 墙钟中位数 |\n|---|---|---:|---:|---:|---:|\n"
    for b in ('tcp','frame','official'):
        for m,title in [('easg','原三图'),('easg_native','训练双图')]:
            x=d['isaac'][b][m]
            report+=f"| {LABEL[b]} | {title} | {x['success']}/8 | {x['parsed']}/{x['replies']} | {x['executed']} | {x['median_wall_s']:.1f} 秒 |\n"
    report+="\n各单元为“原三图 / 训练双图”的物理终态。\n\n| 场景 | TCP | Frame | 官方 |\n|---|---|---|---|\n"
    cases=list(csv.DictReader((RUN/'isaac_trials.csv').open(encoding='utf-8-sig')))
    look={(a['branch'],a['interface'],a['case']):a for a in cases}
    for a in cases[:8]:
        line=[a['task']]
        for b in ('tcp','frame','official'):
            line.append(' / '.join('成功' if look[b,m,a['case']]['success']=='True' else '失败' for m in ('easg','easg_native')))
        report+='| '+' | '.join(line)+' |\n'
    drawer=look['tcp','easg_native','close_drawer']
    if drawer['success']=='True':
        p=Path(drawer['physical_result'])
        physical=read(RUN/p);timing=read(RUN/p.with_name('trial_timing.json'))
        report+=f"\nTCP 的训练双图接口在关抽屉任务中成功。抽屉初始打开 {100*physical['initial_opening_m']:.1f} cm，手指接触抽屉后，末态开度距零位不足 {physical['closed_tolerance_m']*1000:.0f} mm，稳定关闭 {physical['closed_stable_seconds']:.2f} 秒。实际用时 {timing['elapsed_wall_s']:.1f} 秒（含启动 {timing['startup_s']:.1f} 秒），对应 {timing['elapsed_sim_s']:.1f} 秒仿真时间；{timing['model_responses']} 次回复全部通过动作解析。[物理终态]({p}) · [计时与调用]({p.with_name('trial_timing.json')}) · [该回合录像]({p.with_name('execution.mp4')})\n"
    report+="\n遮挡换目标场景须同时达到香蕉抬升超过 6 cm 和两侧指尖接触力超过 0.1 N，随后才切换为原地放下香蕉并抓书。物体升高、通过语法检查或执行到位本身都不能代替最终任务成功。[48 条试验与物理结果](isaac_trials.csv) · [TCP 切换核验](tcp/verification/switches.json) · [Frame 切换核验](frame/verification/switches.json) · [官方切换核验](official/verification/switches.json)\n"
    switches=[(b,a) for b in BRANCHES for a in read(RUN/b/'verification/switches.json')]
    switched=sum(a['switched'] for _,a in switches)
    hints=sum(a['side_hint_prompts'] for _,a in switches)
    native_switch={a['case']:a['max_height_gain_cm'] for b,a in switches if b=='tcp' and a['mode']=='easg_native'}
    report+=f"\n三种权重的 {len(switches)} 次换目标试验中，共有 {switched} 次实际切换，向模型发出 {hints} 条侧抓提示。TCP 双图接口在预设切换后给侧抓提示的一局中最高抬升 {native_switch['occluded_banana_switch_book_side_hint']:.2f} cm，在无提示的一局中最高抬升 {native_switch['occluded_banana_switch_book']:.2f} cm。"
    if not switched:
        report+="这些回合都停留在抓香蕉阶段，无法据此比较侧抓提示对抓书的效果。"
    report+="\n"
    report+=f"""
## 4. 对比的边界

- 两个本地模型使用相同的有效 batch 和同一步数。观察到的差异涵盖动作坐标系、标签编码、提示、语法以及控制转换。一个训练种子无法估计模型重新训练的方差。
- 三个环境种子重复使用 160 个固定任务初态。种子间标准差描述本次闭环波动，不是 480 个独立场景的置信区间。
- 官方权重在本机的结果与论文均值相差 **{s['official']['pct']-92.5:+.2f} 个百分点**。论文未列出三个环境种子的编号，本次沿用既有官方权重实测时选择的三组。官方历史单局核对中，Transformers + PEFT 与 vLLM 在相同首步输入下从第 6 个控制步开始执行不同动作，最终都走满 600 步。[后端核对](official_hf_check.json)
- 已有历史点包括 Frame 第 15,600 步的 78/160 和 TCP 第 79,300 步的 117/160，仅作各自训练进程的参照。本文的主要结论使用两版最终第 136,220 步。
- 左图为每 2,000 次更新内日志记录的平均训练损失，末段为剩余步数。两种编码的监督 token 和夹爪字段不同，损失绝对值不能直接当作闭环任务能力。

![各自的训练损失趋势与分种子闭环成绩](training_and_seeds.png)

## 5. 执行时间与恢复记录

TCP 最终训练于北京时间 2026-12-08 02:37 完成。此前已完成的官方 Isaac 录像在推理环境里校验时缺少 `imageio_ffmpeg`，串行调度因此延迟了 TCP 评测。09:05 已用仿真环境重新校验官方的 16 段录像，并固定了 TCP 的最终权重。补验复用了原始录像与轨迹。三组 TCP LIBERO 推理分别使用 GPU 4、6、3；Isaac 使用单独的 GPU 2 进行推理，1、3、5 进行渲染。[TCP 本次 GPU 分配](tcp/verification/inference_gpus.json) · [官方录像核验](official/verification/artifacts.json)

## 6. 复现与产物

官方实测使用的适配器权重和配置均已与上游固定提交中的文件逐字节核对。[官方 Spatial 权重目录]({OFFICIAL_GIT}/checkpoints/spatial/checkpoint)

| 权重 | 更新步数 | 适配器 SHA-256 |
|---|---:|---|
"""
    for b in ('tcp','frame','official'):
        c=read(RUN/b/'checkpoint.json')
        report+=f"| {LABEL[b]} | {c['step'] if c['step'] else '未公开'} | `{c['sha256']}` |\n"
    repair=read(RUN/'tcp/verification/video_recovery.json')
    video_gap=repair['total_active_sim_s']-repair['recovered_duration_s']
    report+=f"\n录像完整性例外：TCP 训练双图接口的普通香蕉试验运行满 480 秒，物理结果、全部逐步动作与 {repair['telemetry_samples']:,} 条遥测均已保存。原 MP4 尾部截断，保留了 {repair['decoded_frames']:,} 个可完整解码的原始画面。已按 15 fps 恢复为 {repair['recovered_duration_s']:.2f} 秒可播放视频，并逐帧验证像素哈希。与 {repair['total_active_sim_s']:.2f} 秒的仿真计时相比，缺少末尾约 {video_gap:.1f} 秒画面。该局仍按物理终态计为失败，未用重跑替代。[恢复记录](tcp/verification/video_recovery.json) · [原始截断文件](tcp/easg_native/pick_place_banana/execution_original_truncated.mp4)\n"
    report+="""
完整统计覆盖 **1,440 局 LIBERO** 和 **48 次 Isaac 试验**。从先前归档复用官方 480 局 LIBERO、Frame 的种子 7 共 160 局，以及 Frame 两种接口的 16 次 Isaac 试验。新增的 800 局 LIBERO 和 32 次 Isaac 试验均以主任务或真实墙钟终点完成。每条 LIBERO 轨迹的步序号、动作维数、解析失败和环境终态已交叉核验。新产生的 Isaac 录像逐个完整解码并检查首帧 RGB-D。

LIBERO 版本为 `f78abd68ee283de9f9be3c8f7e2a9ad60246e95c`。在同一工作区恢复既有 Python 环境、基座与仿真资产后，分支目录下的 `protocol/serve.sh` 启动权重服务；`protocol/libero_worker.py` 接收运行目录、Unix socket、渲染 GPU、worker 序号和基础种子。对每个模型使用各自的原始提示、动作解码及控制转换。训练与评测参数、完整执行入口和逐步日志均随结果保存。[分支启动与重试](protocol/stage.py) · [评分实现](protocol/score.py) · [环境及源码指纹](provenance.json) · [每步数窗口的训练损失](loss_windows.csv) · [汇总 JSON](summary.json)
"""
    temporary=RUN/'README.md.tmp'
    temporary.write_text(report)
    temporary.replace(RUN/'README.md')
    print('Validated', {b:pct(s[b]) for b in BRANCHES},flush=True)
if __name__=='__main__':main()
