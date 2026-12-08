import os
from pathlib import Path
import csv, html, json, re, shutil
from collections import defaultdict
from markdown_it import MarkdownIt
from PIL import Image
from fontTools import subset
from fontTools.ttLib import TTFont

BASE=Path(__file__).parent
OUT=BASE/'site'
R=Path(os.environ['EASG_REPORT_RUN']).absolute()
AS=OUT/'assets'
def readobj(p): return json.loads(p.read_text())
def rows(name):
    with (R/name).open(encoding='utf-8-sig',newline='') as f: return list(csv.DictReader(f))
def dump(path,o):path.write_text(json.dumps(o,ensure_ascii=False,separators=(',',':')))
def copy(rel):
    src=R/rel; dst=OUT/'data'/rel
    dst.parent.mkdir(parents=True,exist_ok=True)
    if not dst.is_file():shutil.copy2(src,dst)
    return 'data/'+str(rel)
def jpeg(source,name):
    with Image.open(source) as im:
        im=im.convert('RGB'); im.thumbnail((1080,810)); im.save(AS/name,quality=85,optimize=True)
    return 'assets/'+name
def page(title,body,script='',active=''):
    nav=[('index.html#libero','LIBERO'),('index.html#isaac','Isaac'),('index.html#files','数据'),('report.html','完整报告')]
    def navlink(h,t):return f'<a href="{h}"'+(' aria-current="page"' if t==active else '')+f'>{t}</a>'
    return f'''<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><meta name="color-scheme" content="light"><title>{title} · EASG</title><link rel="stylesheet" href="assets/style.css"></head><body>
<a class="skip" href="#main">跳至正文</a><header class="top"><div class="bar"><a href="index.html" class="brand" aria-label="EASG 实验首页"><i aria-hidden="true"></i>EASG</a><span class="identity">机器人实验档案</span><nav aria-label="主导航">{''.join(navlink(h,t) for h,t in nav)}</nav></div></header>
<main id="main">{body}</main><footer><div class="wrap foot"><span><b>EASG</b>　Qwen3.5-0.8B 复现实验</span><a href="#main">回到顶部</a></div></footer>{script}</body></html>'''
def anchor(file,title):return f'<a href="{file}">{html.escape(title)}</a>'
def label_for(b):return {'tcp':'TCP','frame':'Frame','official':'官方 LoRA'}[b]
def heading(k,t,description=''):
    return f'<div class="sectionhead"><div><div class="eyebrow">{k}</div><h2>{t}</h2></div>'+ (f'<p>{description}</p>' if description else '')+'</div>'
def segment(values,group):
    return '<div class="segment" role="group" aria-label="'+group+'">'+''.join(f'<button type="button" data-seed="{v}" aria-pressed="{str(i==0).lower()}">{t}</button>' for i,(v,t) in enumerate(values))+'</div>'
def tdbar(value,n,b):
    return f'<td><div class="barcell"><span class="track"><i class="{b}" style="width:{100*value/n:.4f}%"></i></span><span>{value}</span></div></td>'
def taskrow(t,n,vals):
    diff=vals[0]-vals[1]
    return '<tr><th scope="row">'+html.escape(t)+'</th>'+''.join(tdbar(v,n,b) for v,b in zip(vals,branches))+f'<td class="delta">{diff:+d}</td></tr>'
def blurb(a,b):return f'<div><dt>{a}</dt><dd>{b}</dd></div>'
def datafile(rel,label,desc):
    path=copy(rel)
    return f'<a class="file" href="{path}" download><span class="format">{Path(rel).suffix[1:].upper()}</span><span><strong>{label}</strong><small>{desc}</small></span></a>'

s=readobj(R/'summary.json'); episodes=rows('episodes.csv'); trials=rows('isaac_trials.csv')
branches=['tcp','frame','official']; keys=['all','7','107','207']
tasks=s['tasks']; byseed={}
for seed in keys:
    chosen=[ep for ep in episodes if seed=='all' or ep['seed']==seed]
    num=48 if seed=='all' else 16
    byseed[seed]=[[sum(ep['success']=='True' for ep in chosen if ep['branch']==b and int(ep['task'])==t['task']) for b in branches] for t in tasks]
    assert all(0<=v<=num for row in byseed[seed] for v in row)
assert byseed['all']==[[t[b] for b in branches] for t in tasks]
movies=[]
for branch,case,title,description,frame in [
    ('tcp','close_drawer','TCP · 关抽屉','初始开度 12.0 cm，最终在关闭位置稳定 3.73 秒。','step_022'),
    ('frame','close_drawer','Frame · 关抽屉','从相同开度出发，终态仍打开 11.67 cm。物理日志未检测到手指接触抽屉。','step_001'),
    ('tcp','occluded_banana_switch_book_side_hint','TCP · 遮挡香蕉','最高抬升 5.30 cm，尚未达到 6 cm 的切换阈值，抓书指令和侧抓提示均未发出。','step_013'),
]:
    rel=Path(branch)/'easg_native'/case
    tm=readobj(R/rel/'trial_timing.json')
    movies.append(dict(title=title,desc=description,wall=round(tm['elapsed_wall_s'],1),sim=round(tm['elapsed_sim_s'],1),
                       success=tm['success'],src=copy(rel/'execution.mp4'),poster=jpeg(R/rel/frame/'external.png',branch+'-'+case+'.jpg'),
                       result=copy(rel/'result.json'),timing=copy(rel/'trial_timing.json')))
for t in trials:
    rel=Path(t['physical_result'])
    copy(rel);copy(rel.with_name('trial_timing.json'))
trace_data={}
for b in branches:
    e=next(ep for ep in episodes if ep['branch']==b and ep['seed']=='207' and ep['task']=='4' and ep['state']=='0')
    raw=Path(e['log']);copy(raw);copy(raw.with_name('summary.json'))
    records=[json.loads(line) for line in (R/raw).read_text().splitlines()]
    assert len(records)==int(e['steps'])
    trace_data[b]=dict(n=len(records),success=e['success']=='True',log='data/'+str(raw),
        records=[dict(prompt=z['prompt'],prediction=z['model']['prediction'],state=z['robot_state'],action=z.get('action_conversion',{}).get('normalized_action'),error=z.get('parse_error'),success=z.get('success',False),index=z['step']) for z in records])
# The browser reads classic local scripts directly from a file URL.
def jsdata(name, key, data):
    (AS/name).write_text(f'const {key} = '+json.dumps(data,ensure_ascii=False,separators=(',',':'))+';\n')
jsdata('trace-data.js','traceData',trace_data)
jsdata('results.js','experiment',dict(seeds=byseed,trials=[{k:z[k] for k in ['branch','interface','task','success','elapsed_s','sim_s','physical_result']} for z in trials],movies=movies))
# Preserve all sections of the archived report and point references at the actual portable subset.
md=MarkdownIt('commonmark',{'html':False}).enable('table')
source=(R/'README.md').read_text()
sections=[]
for no,title in re.findall(r'^## (\d+)\. (.+)$',source,flags=re.M):
    sections.append((no,title))
def src_link(m):
    text,rel=m.groups()
    if rel.startswith('https://'):return '['+text+'（联网）]('+rel+')'
    if rel.endswith('execution_original_truncated.mp4'):return text+'（存于完整实验归档）'
    if (R/rel).is_dir():
        outputs=[]
        for f in sorted((R/rel).rglob('*')):
            if f.is_file():
                rr=f.relative_to(R);copy(rr);outputs.append('<li>'+anchor(html.escape(str(f.relative_to(R/rel))),str(f.relative_to(R/rel)))+'</li>')
        (OUT/'data'/rel/'index.html').write_text('<!doctype html><html lang="zh-CN"><meta charset="utf-8"><title>'+text+'</title><body><h1>'+text+'</h1><ul>'+''.join(outputs)+'</ul></body></html>')
        return '['+text+'](data/'+rel+'/index.html)'
    return '['+text+']('+copy(Path(rel))+')'
source=re.sub(r'\[([^\]]*)\]\(([^)]+)\)',src_link,source)
rendered=md.render(source)
rendered=re.sub(r'<h2>(\d+)\. ',r'<h2 id="sec-\1">',rendered)
rendered=rendered.replace('<table>','<div class="scroll"><table>').replace('</table>','</table></div>')
rendered=rendered.replace('<h1>EASG 复现实验：相同训练步数的 TCP 与 Base Frame</h1>','<div class="eyebrow">2026.12.08　/　完整报告</div><h1>相同训练步数的 TCP 与 Base Frame</h1>')
toc=''.join('<a href="#sec-'+n+'">'+title+'</a>' for n,title in sections)
(OUT/'report.html').write_text(page('完整复现实验报告','<div class="wrap document"><aside><b>报告目录</b>'+toc+'</aside><article>'+rendered+'</article></div>',active='完整报告'))
def cells(vid):
    return blurb('实际用时',f'{vid["wall"]:.1f} 秒')+blurb('仿真时间',f'{vid["sim"]:.1f} 秒')+blurb('物理判据','成功' if vid['success'] else '失败')
v=movies[0]
hero=f'''<section class="hero"><div class="hero-text"><div class="hero-meta">Qwen3.5-0.8B <span>/</span> 2026.12.08</div><h1>TCP 与 Frame<br>闭环评测</h1><p>在相同的 136,220 次训练更新下，对照两种动作表示与官方权重的真实仿真结果。</p><a class="primary" href="report.html">阅读完整报告</a></div>
<figure class="hero-figure"><img src="{v['poster']}" alt="Isaac Sim 的机械臂伸向桌上的抽屉"><figcaption>Isaac Sim　/　TCP 关抽屉 · 第 22 步</figcaption></figure></section>'''
stats='<section class="stats" aria-label="三套权重在 LIBERO-Spatial 上的总成绩">'
for b in branches:
    o=s['overall'][b];stats+=f'<div class="stat {b}"><div class="model"><i></i>{label_for(b)}</div><div class="big">{o["pct"]:.2f}<small>%</small></div><div class="units">LIBERO 成功 <b>{o["success"]} / {o["n"]}</b> 局</div></div>'
stats+='</section>'
libero=heading('LIBERO-SPATIAL','十项取碗任务','黑碗起始位置不同，目标均为将碗放到盘中。三套权重的任务、初态和种子逐局配对。')
libero+=segment([('all','全部种子'),('7','种子 7'),('107','种子 107'),('207','种子 207')],'环境基础种子')
libero+='<div class="tablemeta"><span id="denom" aria-live="polite">每项 48 局 · 单元格为成功局数</span><span>差值 = TCP − Frame</span></div>'
libero+='<div class="scroll"><table class="tasktable"><thead><tr><th scope="col">黑碗起始位置</th><th scope="col">TCP</th><th scope="col">Frame</th><th scope="col">官方</th><th scope="col">差值</th></tr></thead><tbody id="taskrows">'
libero+=''.join(taskrow(t['bowl'],48,row) for t,row in zip(tasks,byseed['all']))+'</tbody></table></div>'
libero+='''<div class="conclusion"><span class="calloutmark"></span><p>在全部 480 对回合中，Frame 比 TCP 多成功 <b>15 局</b>。上层抽屉取碗差距最大，Frame 为 <b>40/48</b>，TCP 为 <b>26/48</b>。</p><a href="trace.html">查看同一初态的动作记录</a></div>'''
isaac=heading('ISAAC SIM','迁移任务与录像','8 项场景、2 种输入接口，每项设置各运行一局。每局预算为 480 秒实际时间。')
isaac+='<div class="film"><div class="film-image"><video id="player" controls playsinline preload="none" poster="'+v['poster']+'" src="'+v['src']+'">请使用下方录像链接打开文件。</video></div><div class="film-copy"><div class="eyebrow">训练双图接口</div><h3 id="filmtitle">'+v['title']+'</h3><p id="filmdesc">'+v['desc']+'</p><dl class="timing" id="filmstats">'+cells(v)+'</dl><div class="film-links"><a id="filmfile" href="'+v['src']+'">打开 MP4</a><a id="filmresult" href="'+v['result']+'">物理终态</a></div></div></div>'
isaac+='<div class="filmchoices" role="group" aria-label="选择案例录像">'+''.join(f'<button type="button" data-movie="{i}" aria-pressed="{str(i==0).lower()}">{m["title"]}</button>' for i,m in enumerate(movies))+'</div>'
isaac+='''<div class="trialtitle"><h3>48 次试验明细</h3><div class="filters"><label>权重 <select id="branch"><option value="tcp">TCP</option><option value="frame">Frame</option><option value="official">官方 LoRA</option></select></label><label>输入 <select id="iface"><option value="easg_native">训练双图</option><option value="easg">原始三图</option></select></label></div></div>
<div class="scroll"><table><thead><tr><th>场景</th><th>结果</th><th>实际秒数</th><th>仿真秒数</th><th>证据</th></tr></thead><tbody id="trials">'''
def trialrow(t):
    ok=t['success']=='True';rp=Path('data')/t['physical_result']
    return '<tr><th scope="row">'+html.escape(t['task'])+'</th><td><span class="outcome '+('yes' if ok else '')+'">'+('成功' if ok else '失败')+'</span></td>'+f'<td>{float(t["elapsed_s"]):.1f}</td><td>{float(t["sim_s"]):.1f}</td><td>'+anchor(str(rp),'终态')+' · '+anchor(str(rp.with_name('trial_timing.json')),'计时')+'</td></tr>'
isaac+=''.join(trialrow(t) for t in trials if t['branch']=='tcp' and t['interface']=='easg_native')+'</tbody></table></div>'
downloads=heading('DATA','数据与核验','可直接保存 CSV、JSON 或在离线报告中查看实验设计与训练曲线。')+'<div class="filelist">'+''.join(datafile(*entry) for entry in [
    ('episodes.csv','LIBERO 逐局成绩','1,440 条 · 种子、耗时、停止原因'),('isaac_trials.csv','Isaac 试验明细','48 条 · 时间、成功判据与执行结果'),('tasks.csv','分任务对照','10 项任务 · 三套权重'),('paired_outcomes.csv','逐初态配对结果','480 组 · 同一回合的三方成败'),('summary.json','实验总表','训练配置、主评测与迁移结果'),('loss_windows.csv','训练损失','TCP 与 Frame 的分区间日志')])+'</div>'
home='<div class="wrap home">'+hero+stats+'<section class="section" id="libero">'+libero+'</section><section class="section" id="isaac">'+isaac+'</section><section class="section" id="files">'+downloads+'</section></div>'
(OUT/'index.html').write_text(page('TCP 与 Frame 闭环评测',home,'<script src="assets/results.js"></script><script src="assets/home.js"></script>'))
trace='''<div class="wrap trace"><div class="eyebrow">LIBERO-SPATIAL　/　动作记录</div><h1>从上层抽屉取碗</h1><p>环境基础种子 207，初态 0。三套权重从同一机器人状态出发。TCP 在第 346 次回复时未通过动作解析，Frame 和官方权重分别在第 120、122 个控制步达到成功判据。</p>
<div class="trace-controls"><label>权重 <select id="tracemodel"><option value="tcp">TCP</option><option value="frame">Frame</option><option value="official">官方 LoRA</option></select></label>
<button id="first" type="button">首步</button><button id="last" type="button">末步</button><label class="range">回复序号 <input id="step" aria-label="回复序号" type="range" value="1" min="1" max="346"></label><output id="current" for="step">1 / 346</output></div>
<div class="tracegrid"><section><h2>模型输出</h2><pre id="prediction"></pre><p id="stepstatus"></p></section><section><h2>七维控制动作</h2><pre id="action"></pre></section></div>
<details open><summary>输入提示词</summary><pre id="prompt"></pre></details><details><summary>观测到的机器人状态</summary><pre id="state"></pre></details>
<p><a id="rawlog" download>下载此回合的完整逐步记录（JSONL）</a></p></div>'''
(OUT/'trace.html').write_text(page('上层抽屉取碗 · 逐步记录',trace,'<script src="assets/trace-data.js"></script><script src="assets/trace.js"></script>'))
(OUT/'使用说明.txt').write_text('EASG 离线复现实验报告\n\n请先完整解压 ZIP，再用浏览器双击打开 index.html。资料与 assets、data 文件夹需放在一起。\nreport.html 是可打印的完整报告。trace.html 可浏览三套权重在同一初态的逐步动作。\n随包附三段原始 MP4、全部 1,440 局 LIBERO 与 48 次 Isaac 试验的成绩；逐步原始记录精选三个配对回合。CSV 中的 log 列保留完整实验归档的原路径。\n普通香蕉录像的截断和恢复记录在完整报告第六节。\n')
from migration import build as add_migration
add_migration(OUT,R)
from background import build as add_background
add_background(OUT,R)
# Embed just the glyphs needed to read this report on a machine without Chinese fonts.
font=TTFont(os.environ['EASG_CJK_FONT'], recalcTimestamp=False)
# OpenType uses seconds since 1904. Default to the archived stage publication timestamp.
font['head'].modified = int(os.environ.get('SOURCE_DATE_EPOCH', '1796698949')) + 2082844800
opts=subset.Options()
opts.name_IDs=['*']
subset_font=subset.Subsetter(options=opts)
texts=[p.read_text() for p in list(OUT.glob('*.html'))+list(AS.glob('*.js'))]
subset_font.populate(text=''.join(texts)+''.join(chr(i) for i in range(32,127)))
subset_font.subset(font); font.save(AS/'report-han.otf')
(AS/'FONT-LICENSE.txt').write_text('Noto Sans CJK SC Regular. © 2014–2021 Adobe.\nThis offline report includes a subset of glyphs from the original font.\n\n'+(BASE/'OFL.txt').read_text())
