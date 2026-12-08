import os
from pathlib import Path
from urllib.parse import urlsplit, unquote
from html.parser import HTMLParser
import csv,json,sys
from playwright.sync_api import sync_playwright
root=Path(sys.argv[1]).resolve()
work=Path(__file__).parent
class Links(HTMLParser):
    def __init__(self):super().__init__();self.refs=[];self.ids=set()
    def handle_starttag(self,tag,attrs):
        a=dict(attrs)
        if a.get('id'):self.ids.add(a['id'])
        for k in ('src','href','poster'):
            if a.get(k):self.refs.append((tag,a[k]))
docs={}
for p in root.rglob('*.html'):
    parser=Links();parser.feed(p.read_text());docs[p]=parser
for p,doc in docs.items():
    for tag,ref in doc.refs:
        q=urlsplit(ref)
        if q.scheme in ('http','https'):
            assert p.name=='report.html' and tag=='a';continue
        assert not q.scheme and not q.netloc,ref
        t=(p.parent/unquote(q.path)).resolve() if q.path else p
        assert t.is_relative_to(root) and t.is_file(),(p,ref)
        if t in docs and q.fragment:assert q.fragment in docs[t].ids
print('HTML links verified',sum(len(d.refs) for d in docs.values()),flush=True)
with sync_playwright() as pw:
    chrome=pw.chromium.launch(executable_path=os.environ.get('EASG_CHROMIUM'),args=['--no-sandbox','--autoplay-policy=no-user-gesture-required'])
    ctx=chrome.new_context(offline=True,viewport={'width':1380,'height':950},device_scale_factor=1)
    page=ctx.new_page()
    errors=[];network=[];request_fail=[]
    page.on('request',lambda r: network.append(r.url) if r.url.startswith(('http:','https:')) else None)
    page.on('requestfailed',lambda r: request_fail.append((r.url,r.failure)))
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto((root/'index.html').as_uri()); page.evaluate('document.fonts.ready')
    assert page.locator('h1').inner_text().replace('\n','')=='从 LIBERO 取碗到 Isaac 关抽屉'
    page.screenshot(path=work/'desktop.png')
    assert page.locator('#methods tbody tr').count()==3
    assert page.locator('#branch option').all_text_contents()==['论文动作复现','开源实现复训','官方发布权重']
    assert page.locator('#methods a[href="report.html#methods"]').count()==1
    assert page.locator('#history .history-chart img').evaluate('(img)=>img.complete && img.naturalWidth>0')
    assert page.locator('#history tbody tr').count()==3
    assert '2.49 cm' in page.locator('#history tbody').inner_text()
    assert page.locator('#isaac').evaluate("(el)=>!!(el.compareDocumentPosition(document.querySelector('#libero')) & Node.DOCUMENT_POSITION_FOLLOWING)")
    trials=list(csv.DictReader((root/'data/isaac_trials.csv').open(encoding='utf-8-sig')))
    ep=list(csv.DictReader((root/'data/episodes.csv').open(encoding='utf-8-sig')))
    for seed in ('7','107','207','all'):
        page.locator(f'[data-seed="{seed}"]').click()
        counts=page.locator('#taskrows tr').evaluate_all('(rows) => rows.map(r=>[...r.querySelectorAll(".barcell")].map(c=>Number(c.innerText)))')
        for i,row in enumerate(counts):
            assert row==[sum(z['success']=='True' for z in ep if z['branch']==b and z['task']==str(i) and (seed=='all' or seed==z['seed'])) for b in ('tcp','frame','official')]
    for model in ('tcp','frame','official'):
        for mode in ('easg','easg_native'):
            page.select_option('#branch',model);page.select_option('#iface',mode)
            assert page.locator('#trials tr').count()==8
            assert page.locator('#trials .yes').count()==sum(t['success']=='True' for t in trials if t['branch']==model and t['interface']==mode)
            for link in page.locator('#trials a').evaluate_all('(as)=>as.map(a=>a.href)'): assert Path(unquote(urlsplit(link).path)).is_file()
    for i in range(3):
        page.locator(f'[data-movie="{i}"]').click()
        assert page.locator('#filmtitle').inner_text()==page.locator(f'[data-movie="{i}"]').inner_text()
        playback=page.locator('video').evaluate("""async v => {try{await v.play();await new Promise(r=>setTimeout(r,450));v.pause();return [v.currentTime,v.videoWidth,v.duration,v.canPlayType('video/mp4; codecs="avc1.640020"')]}catch(e){return [String(e),v.error?.code,v.canPlayType('video/mp4; codecs="avc1.640020"')]}}""")
        print('video',i,playback,flush=True)
        assert isinstance(playback[0],float) and playback[0]>0 and playback[1]>0
    page.goto((root/'trace.html').as_uri());page.wait_for_selector('#prediction')
    for model in ('tcp','frame','official'):
        page.select_option('#tracemodel',model);page.locator('#last').click()
        assert ('解析失败' if model=='tcp' else '环境确认任务成功') in page.locator('#stepstatus').inner_text()
        page.locator('#first').click()
        assert '1 /' in page.locator('#current').inner_text() and '|' in page.locator('#prediction').inner_text()
    page.goto((root/'report.html').as_uri());assert page.locator('article h2').count()==7
    assert page.locator('article img').evaluate_all('(imgs)=>imgs.every(i=>i.complete && i.naturalWidth>0)')
    page.set_viewport_size({'width':390,'height':844})
    for name in ['index.html','trace.html','report.html']:
        page.goto((root/name).as_uri());page.evaluate('document.fonts.ready')
        assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),name
        if name=='index.html':page.screenshot(path=work/'mobile.png')
    assert not errors and not network,(errors,network)
    print('offline browser PASS',len(errors),'JS errors;',len(network),'network requests;',request_fail[:3])
    chrome.close()
