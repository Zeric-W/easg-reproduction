import re
import time
from datetime import datetime,timedelta,timezone
from pathlib import Path
from common import *
BJ=timezone(timedelta(hours=8))
def main():
    f=REPO/'output/training/libero_spatial_lora70/libero-finetune-easg.log'
    with f.open('rb') as fh:
        fh.seek(max(0,f.stat().st_size-200000))
        matches=re.findall(rb'(\d+)/136220\s*\[(\d+):(\d+):(\d+)<',fh.read())
    step,elapsed=None,None
    if matches:
        step,h,m,s=map(int,matches[-1]);elapsed=h*3600+m*60+s
    if exported('tcp'): step=TARGET
    stage=read(RUN/'status.json')['stage'] if (RUN/'status.json').exists() else ''
    lines=['# 评测进度','',f'更新于北京时间 {datetime.now(BJ):%Y-%m-%d %H:%M}。','']
    if step:
        lines.append(f'TCP 训练已到第 {step:,}/{TARGET:,} 步。')
        if step<TARGET and elapsed:
            eta=datetime.now(BJ)+timedelta(seconds=(TARGET-step)*elapsed/step)
            lines.append(f'按当前全程平均速度估计，北京时间 {eta:%m 月 %d 日 %H:%M} 完成训练。最终权重写入后才启动 TCP 评测。')
    lines += ['', '| 权重 | 种子 7 | 种子 107 | 种子 207 | Isaac 已完成试验 |', '|---|---:|---:|---:|---:|']
    for branch,label in [('frame','Frame'),('tcp','TCP'),('official','官方')]:
        cells = []
        for seed in SEEDS:
            files = sorted(seed_dir(branch,seed).glob('task_*/rollout_*/summary.json'))
            if len(files)==160:
                successes=sum(read(f)['success'] for f in files)
                cells.append(f'{successes}/160 成功（{successes/160:.2%}）')
            else:
                cells.append(f'已完成 {len(files)}/160 局')
        if branch=='frame':
            isaac = sum(len(list((OLD_FRAME/mode).glob('*/trial_timing.json'))) for mode in ('easg','easg_native'))
        else:
            isaac = sum(len(list((RUN/branch/mode).glob('*/trial_timing.json'))) for mode in ('easg','easg_native'))
        lines.append('| '+' | '.join([label,*cells,f'{isaac}/16'])+' |')
    labels={'evaluating':'评测中','waiting_tcp_training':'等待 TCP 最终权重','auditing':'核对原始记录与生成报告','archiving':'压缩及校验归档','complete':'已完成'}
    lines.extend(['',f'当前阶段为{labels.get(stage,stage)}。','',
                  '[复现实验报告](README.md) · [训练集逐样本核验](training/data_audit.json) · [执行器状态](status.json)'])
    p=RUN/'STATUS.md';tmp=p.with_suffix('.md.tmp');tmp.write_text('\n'.join(lines)+'\n');tmp.replace(p)
if __name__=='__main__':
    while True:
        main()
        if (RUN/'complete.json').exists():break
        time.sleep(55)
