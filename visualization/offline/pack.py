import os
from pathlib import Path
import hashlib,shutil,zipfile,tempfile,os,sys
from urllib.parse import quote
w=Path(__file__).parent
staged=w/'site'
r=Path(os.environ['EASG_REPORT_RUN']).absolute()
name='libero_spatial_tcp_frame_136220_offline'
expected=['index.html','report.html','trace.html','使用说明.txt']
assert all((staged/i).is_file() for i in expected)
# Include a record of the exact bytes supplied to the viewer.
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def regular(root):return sorted(p for p in root.rglob('*') if p.is_file())
for f in regular(staged/'data'):
 if f.name=='index.html':continue
 assert digest(f)==digest(r/f.relative_to(staged/'data')),f
manifest=staged/'SHA256SUMS.txt'
manifest.write_text(''.join(digest(f)+'  '+str(f.relative_to(staged))+'\n' for f in regular(staged) if f!=manifest))
package=w/(name+'.zip')
with zipfile.ZipFile(package,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 for f in regular(staged):
  arc=name+'/'+str(f.relative_to(staged))
  mode=zipfile.ZIP_STORED if f.suffix.lower() in ('.mp4','.png','.jpg') else zipfile.ZIP_DEFLATED
  z.write(f,arc,compress_type=mode)
verify=w/'异地 解压验证'
verify.mkdir(exist_ok=True)
with zipfile.ZipFile(package) as z:
 assert z.testzip() is None
 z.extractall(verify)
extracted=verify/name
for line in (extracted/manifest.name).read_text().splitlines():
 sig,rel=line.split('  ',1)
 assert digest(extracted/rel)==sig
print('ZIP files',len(regular(extracted)),'size',package.stat().st_size,'sha256',digest(package))
print(extracted)
