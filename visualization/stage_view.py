"""Render the stage report and bundle its local data, interactive comparison and example films."""
import argparse
import html
from pathlib import Path
import zipfile

from markdown_it import MarkdownIt

EXAMPLES = [
    ('GPT · 普通香蕉', 'gpt-6.2-sol/pick_place_banana/unguided'),
    ('GPT · 书遮挡香蕉', 'gpt-6.2-sol/occluded_banana_place/baseline'),
    ('Nemotron · 无指定恢复动作', 'nvidia@nemotron-3.5-super-vl+free/pick_place_banana/unguided'),
]
STYLE = """
:root{color-scheme:light;font:17px/1.72 system-ui,'Noto Sans CJK SC',sans-serif;color:#22332f;background:#f5f6f2}
*{box-sizing:border-box}body{margin:0}.inner,main{max-width:1100px;margin:auto;padding:24px clamp(14px,4vw,54px)}
header{background:#113f37;color:white}nav{display:flex;flex-wrap:wrap;align-items:center;gap:12px 26px}
nav strong{margin-right:auto;letter-spacing:.07em}header a{color:#ceefe2}main{background:#fff}
h1{font-size:clamp(29px,4.5vw,54px);line-height:1.17;letter-spacing:-.035em;max-width:920px}
h2{font-size:clamp(22px,3vw,32px);line-height:1.35;margin:2.2em 0 .5em;padding-top:.45em;border-top:2px solid #2a665a}
h3{font-size:1.1rem}p{margin:1em 0}a{color:#176453;text-underline-offset:3px}strong{color:#123e33}header strong{color:white}
.tbl{overflow-x:auto}table{border-collapse:collapse;font-size:.91rem;width:100%}th,td{padding:9px 12px;border-bottom:1px solid #d5dfd9;vertical-align:top;text-align:left}th{background:#e7efea}
pre{padding:14px;background:#eaf1ed;overflow:auto;font-size:.94rem}
.gallery{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(230px,100%),1fr));gap:14px}video{width:100%;background:#12201d;aspect-ratio:4/3}figure{margin:0}figcaption{font-size:.91rem}
@media print{header,video{display:none}body,main{background:white}h2{break-after:avoid}.tbl{overflow:visible}}
"""

def build(stage):
    reports = stage / 'reports'
    md = MarkdownIt('commonmark').enable('table')
    article = md.render((reports / 'STAGE_REPORT.md').read_text())
    article = article.replace('<table>', '<div class="tbl"><table>').replace('</table>', '</table></div>')
    films = []
    media = []
    for title, run in EXAMPLES:
        src = Path('zero-shot') / run / 'execution.mp4'
        media.append(reports / src)
        films.append(f'<figure><video controls preload="none" src="{src}" aria-label="{html.escape(title)}"></video><figcaption>{html.escape(title)}</figcaption></figure>')
    html_text = ('<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
                 '<meta name="viewport" content="width=device-width,initial-scale=1">'
                 '<title>EASG 复现与零样本迁移 · 阶段报告</title><style>'+STYLE+'</style></head><body>'
                 '<header><nav class="inner"><strong>EASG 实验档案</strong><a href="#film">三次香蕉成功录像</a>'
                 '<a href="offline/index.html">LIBERO 与 Isaac 配对评测</a><a href="STAGE_REPORT.md">Markdown 原文</a></nav></header>'
                 '<main>'+article+'<section id="film"><h2>三次从初始场景完成的香蕉任务</h2><div class="gallery">'
                 +''.join(films)+'</div><p><a href="offline/index.html#isaac">查看 0.8B 关抽屉录像与八项迁移终态</a></p></section></main></body></html>')
    entry = reports / 'stage.html'
    entry.write_text(html_text)
    paths = [entry, reports / 'STAGE_REPORT.md', *media]
    for folder in ('evidence', 'offline'):
        paths.extend(p for p in (reports / folder).rglob('*') if p.is_file())
    target = reports / 'stage-viewer.zip'
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=5) as out:
        for p in sorted(paths):
            kind = zipfile.ZIP_STORED if p.suffix in {'.mp4','.jpg','.png'} else zipfile.ZIP_DEFLATED
            out.write(p, 'EASG-stage/'+str(p.relative_to(reports)), compress_type=kind)
    with zipfile.ZipFile(target) as verify:
        if verify.testzip() is not None:
            raise ValueError('Invalid offline reader ZIP')
    print(entry, target.stat().st_size)

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', type=Path)
    build(parser.parse_args().stage.resolve())
