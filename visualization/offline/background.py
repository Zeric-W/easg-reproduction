import os
from pathlib import Path
import csv
import hashlib
import json
import re
import subprocess
import sys

import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager
from markdown_it import MarkdownIt


NAMES={'tcp':'论文动作复现','frame':'开源实现复训','official':'官方发布权重'}
PAPER='https://arxiv.org/html/2610.12832v1#S3.SS2'
COMMIT='ca10d8f9a08ceea1b8e6d6838391bb2d711544e1'
UPSTREAM=f'https://github.com/General-Robo/EASG/blob/{COMMIT}/libero-finetune/prompt.txt'

def terminology(text):
    # Keep TCP as the name of the physical tool frame wherever it describes geometry.
    text=text.replace('相同训练步数的 TCP 与 Base Frame','两种 LIBERO 动作实现的同训练步数对照')
    text=text.replace('用 LIBERO-Spatial 的取碗演示训练 136,220 步后，将 TCP、Frame 与官方权重放进 Isaac Sim 的八个场景，检验模型能否完成新的物理任务。','用 LIBERO-Spatial 的取碗示范分别训练两套动作实现，再与作者发布的权重一起评测八个 Isaac 场景。两套本地模型各训练 136,220 步。')
    text=text.replace('TCP 与 Frame 闭环评测','LIBERO 动作实现与 Isaac 迁移评测')
    text=text.replace('官方 Spatial LoRA','官方发布权重').replace('官方 LoRA','官方发布权重').replace('官方权重','官方发布权重')
    if text=='官方' or text.endswith(' / 官方') or text.startswith('官方录像核验') or text.startswith('官方切换核验'):
        text=text.replace('官方','官方发布权重')
    text=text.replace('复用官方 480','复用官方发布权重的 480')
    text=text.replace('的官方 Isaac','的官方发布权重 Isaac')
    if '夹爪 TCP 系' not in text and '当前 TCP 朝向' not in text:
        text=text.replace('TCP',NAMES['tcp'])
    return text.replace('Base Frame',NAMES['frame']).replace('Frame',NAMES['frame'])

def transform_html(source):
    # Do not change evidence paths, machine-readable keys, or model responses.
    return ''.join(part if part.startswith('<') else terminology(part) for part in re.split(r'(<[^>]+>)',source))

def plots(root,s):
    labels=NAMES; colors={'frame':'#167481','tcp':'#a04b27','official':'#58637a'}
    cfg=font_manager.FontProperties(fname=os.environ['EASG_CJK_FONT'])
    plt.rcParams['font.family']=cfg.get_name()
    fig,ax=plt.subplots(figsize=(8.7,5.3),layout='constrained')
    for j,b in enumerate(colors):
        ax.scatter([100*t[b]/t['n'] for t in s['tasks']],[i+(j-1)*.22 for i in range(10)],color=colors[b],label=labels[b],s=35,zorder=3)
    ax.set_yticks(range(10),[t['bowl'] for t in s['tasks']]);ax.invert_yaxis();ax.set_xlim(-2,102);ax.grid(axis='x',alpha=.25);ax.set_axisbelow(True)
    ax.set_xlabel('成功率（%），每项任务、每套权重各 48 局')
    ax.legend(loc='upper center',bbox_to_anchor=(.5,-.13),ncol=3,frameon=False)
    fig.savefig(root/'assets/tasks-by-implementation.png',dpi=160);plt.close(fig)
    with (root/'data/loss_windows.csv').open(encoding='utf-8-sig') as f: loss=list(csv.DictReader(f))
    fig,(a,h)=plt.subplots(1,2,figsize=(9.4,3.6),layout='constrained')
    for b in ['frame','tcp']:
        rows=[x for x in loss if x['branch']==b]
        a.plot([int(x['end'])/1000 for x in rows],[float(x['mean_loss']) for x in rows],label=labels[b],color=colors[b])
    a.set_yscale('log');a.set_xlabel('优化器更新（千步）');a.set_ylabel('平均加权损失')
    for b in colors:
        h.plot([0,1,2],[s['seeds'][b][str(k)]['pct'] for k in (7,107,207)],'o-',label=labels[b],color=colors[b])
    h.set_xticks(range(3),['7','107','207']);h.set_ylim(0,101);h.set_ylabel('成功率（%）');h.set_xlabel('环境基础种子')
    for ax in (a,h):ax.grid(alpha=.22); ax.legend(frameon=False)
    fig.savefig(root/'assets/training-by-implementation.png',dpi=160);plt.close(fig)

def build(root, archive):
    repo=Path(os.environ['EASG_ROOT']).resolve()
    info=root/'background';info.mkdir(exist_ok=True)
    data={}
    official=subprocess.check_output(['git','-C',str(repo),'show',COMMIT+':libero-finetune/prompt.txt'])
    assert official==(root/'data/training/frame/prompt.txt').read_bytes()
    for key,folder in [('frame','libero-finetune'),('tcp','libero-finetune-easg')]:
        ds=repo/folder/'data/training_data/libero_spatial'
        with (ds/'samples.jsonl').open() as f:
            row=json.loads(next(f))
        data[key]={'id':row['id'],'answer':row['answer'],'metadata':row['metadata'],'image_sha256':[hashlib.sha256((ds/im).read_bytes()).hexdigest() for im in row['images']]}
    a,b=data['frame'],data['tcp']
    assert a['id']==b['id'] and a['image_sha256']==b['image_sha256']
    assert a['metadata']['raw_libero_action']==b['metadata']['raw_libero_action']
    assert a['metadata']['observation_frame_index']==0 and b['metadata']['supervised_action_index']==1
    actions=repo/'libero-finetune-easg/scripts';sys.path.insert(0,str(actions))
    from tcp_action import tcp_to_base
    rot=tcp_to_base(b['metadata']['current_ee_axis_angle_rad'])
    ta=b['metadata']['action'];fa=a['metadata']['action']
    assert np.allclose(rot@np.array(ta['direction'])*ta['distance_cm'],fa['translation_cm'])
    assert np.allclose(rot@np.array(ta['axis'])*ta['angle_deg'],fa['rotation_axis_angle_deg'])
    data['rotation_tcp_to_base']=rot.tolist()
    (info/'paired_training_sample.json').write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    names_table='''| 报告名称 | 动作实现 | 评测权重从哪里来 | 原始日志键 |
|---|---|---|---|
| **开源实现复训** | 官方仓库的 LIBERO 开源接口，基座系、七字段 | 本地从 Qwen3.5-0.8B 训练 136,220 步 | `frame` |
| **论文动作复现** | 按论文第 3 节实现的动作接口，夹爪系、四字段 | 本地从同一基座训练 136,220 步 | `tcp` |
| **官方发布权重** | 与开源实现复训使用同一套基座系接口 | 作者发布的 LIBERO-Spatial LoRA，直接加载评测；实际训练步数未公开 | `official` |'''
    intro='''EASG 让视觉语言模型看图后用文本写出下一步机器人动作。本实验有**两套动作实现、三套权重**。“开源”指作者公开的 LIBERO 代码，“发布”指作者提供的已训练权重。旧名 Frame 专指本地复训的基座系分支；TCP 专指本地实现的夹爪系分支。两边都使用参考坐标系（frame）。'''
    fuller='''**坐标系决定一句动作指向哪里。** 基座系固定在机器人底座上。工具中心点（Tool Center Point，TCP）位于两指之间，夹爪系随手腕转动。假设要沿指尖方向前进 2 cm：在夹爪系中始终是沿自身 +Z 移动 2 cm；用基座系书写时，需要根据手腕当前朝向，把这 2 cm 分配到基座的 X、Y、Z 三个方向。

**动作文本也有区别。** 开源接口分别写基座系的三维位移和三维旋转向量；单臂 Panda 使用右臂字段，左臂填零。论文动作复现把平移拆成单位方向与距离，把旋转拆成单位转轴和有符号角度；执行时按当前夹爪朝向换回基座系。两套接口都写任务状态和目标夹爪开度，最后驱动同一个 LIBERO 七维控制器。

**本次复现的范围。** 论文还描述了在腕部图像上投影 TCP 坐标轴。本地这组配对训练统一使用外部 RGB 图、原始腕部 RGB 图及末端状态，腕图没有叠加坐标轴。两组同时改变了动作坐标、文本格式、提示和相应的解码规则。'''
    example=f'''**同一条真实示范，两种写法。** 取“盘子与烤盅之间的黑碗”，演示 0、观测帧 0，对应动作索引 1。开源标签将位移写成基座系 **(+0.39, 0.00, +0.55) cm**；论文式标签写成夹爪系方向 **(+0.00, −0.53, −0.85)**、距离 **0.67 cm**。两者描述同一次运动；下列字符串是训练标签，均已按各自格式保留两位小数。

开源实现复训的七字段标签

```text
{a["answer"]}
```

论文动作复现的四字段标签

```text
{b["answer"]}
```

[配对样本与坐标变换](background/paired_training_sample.json) · [开源训练提示](data/training/frame/prompt.txt) · [本地论文式训练提示](data/training/tcp/prompt.txt) · [坐标变换代码](data/training/tcp/scripts/tcp_action.py) · [官方固定版本的提示词（联网）]({UPSTREAM}) · [论文第 3 节，式 6、9、10（联网）]({PAPER})'''
    md=MarkdownIt('commonmark').enable('table')
    def render(txt):return md.render(txt).replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
    home_method='<section id="methods" class="section methods"><div class="eyebrow">实验背景</div><h2>两套动作实现，三套权重</h2>'+render(intro+'\n\n'+names_table)+ '<p>基座系的轴固定在底座上，夹爪系的轴随手腕转动。两套本地实现用同一批取碗示范学习下一步动作。</p><a href="report.html#methods">看同一条示范的两种动作标签</a></section>'
    main_method='<section id="methods" class="method-detail"><h2>动作表示与权重来源</h2>'+render('\n\n'.join([intro,names_table,fuller,example]))+'</section>'
    for name in ['index.html','report.html','trace.html']:
        path=root/name
        src=transform_html(path.read_text())
        if name=='index.html':
            src=src.replace('<section class="section" id="isaac">',home_method+'<section class="section" id="isaac">',1)
        if name=='report.html':
            # Background precedes the numerical results and is reachable from the report outline.
            src=src.replace('</h1>','</h1>'+main_method,1).replace('<b>报告目录</b>','<b>报告目录</b><a href="#methods">动作表示与权重来源</a>',1)
            src=src.replace('src="data/libero_tasks.png"','src="assets/tasks-by-implementation.png"').replace('src="data/training_and_seeds.png"','src="assets/training-by-implementation.png"')
        if name=='trace.html':
            src=src.replace('<div class="trace-controls">','<p><a href="report.html#methods">如何读两种动作格式</a></p><div class="trace-controls">',1)
        if name=='report.html':
            src=src.replace('</aside>','<a href="README.md" download>下载 Markdown 报告</a></aside>',1)
        path.write_text(src)
    j=root/'assets/results.js';prefix='const experiment = ';obj=json.loads(j.read_text().removeprefix(prefix).strip().removesuffix(';'))
    for m in obj['movies']:m['title']=terminology(m['title'])
    j.write_text(prefix+json.dumps(obj,ensure_ascii=False,separators=(',',':'))+';\n')
    for k in ('frame','tcp'):
        path=root/'data/training'/k/'index.html'
        path.write_text(transform_html(path.read_text()))
    s=json.loads((root/'data/summary.json').read_text())
    plots(root,s)
    css=root/'assets/style.css'
    marker='/* Action representations */'
    if marker not in css.read_text():
        with css.open('a') as f:f.write('\n'+marker+'\n.methods,.method-detail{scroll-margin:16px}.methods h2{margin:9px 0 14px;font-size:clamp(1.65rem,3vw,2.45rem)}.methods p{margin:12px 0}.methods table{min-width:620px}.method-detail pre{background:#edf2f1;padding:13px 15px}.method-detail .scroll{margin:15px 0}#libero .tasktable{min-width:650px}.document aside{max-height:95vh;overflow:auto}\n')
    from bs4 import BeautifulSoup
    from markdownify import markdownify
    article=BeautifulSoup((root/'report.html').read_text(),'html.parser').article
    (root/'README.md').write_text(markdownify(str(article),heading_style='ATX',wrap=False,strip=['div','section','figure','article']))
    with (root/'使用说明.txt').open('a') as f:
        f.write('README.md 是本版完整报告的 Markdown 版本。原始数据键 frame、tcp、official 分别对应开源实现复训、论文动作复现、官方发布权重。\n')
