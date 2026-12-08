"""Create a portable SHA-256 manifest; archive full Frame Isaac records through its local links."""
import os
from common import *
exclude={'merged','merge_work','interrupted','infrastructure','__pycache__','.libero_config'}
extra={'status.json','complete.json','pipeline.lock','pipeline.log','SHA256SUMS','STATUS.md'}
def included(path):
    parts=path.relative_to(RUN).parts
    return not(set(parts)&exclude or path.name in extra or path.suffix in ('.tmp','.lock','.pyc','.sock'))
def main():
    with (RUN/'SHA256SUMS').open('w') as manifest:
        for root,dirs,files in os.walk(RUN,followlinks=True):
            root=Path(root)
            dirs[:]=sorted(d for d in dirs if included(root/d))
            for name in sorted(files):
                p=root/name
                if included(p) and p.is_file():
                    manifest.write(f'{sha(p)}  {p.relative_to(RUN.parent)}\n')
if __name__=='__main__':main()
