from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json

RUN = Path(__file__).resolve().parents[1]
REPO = Path('/data/wjy/EASG')
MODELS = REPO / 'output/models/Qwen3.5-0.8B'
OLD_FRAME = MODELS/'libero_spatial_frame_step136220_20261207'
OLD_TCP = MODELS/'libero_spatial_tcp_step79300_20261207'
OLD_OFFICIAL = MODELS/'libero_spatial_official_480_20261207'
SEEDS = (7, 107, 207)
TARGET = 136220
BASE = REPO/'output/setup/Qwen3.5-0.8B'
MODEL_PY = REPO/'output/.libero-model-fast/bin/python'
SIM_PY = REPO/'output/.libero-sim/bin/python'
VLLM_PY = Path('/home/dex/.cache/easg-models/vllm-cu130/bin/python')
KNOWN = {'frame':'519b388fa0b19910575113f0812ead8e7e3668db881159423fac1ebda1788284',
         'official':'f402efcd747fd9d8926eb0d26cabd939587b3692a9e88cf5e319d6c2194e322b'}
def read(p):
    return json.loads(Path(p).read_text())
def save(p, data):
    p=Path(p)
    tmp=p.with_suffix(p.suffix+'.tmp')
    tmp.write_text(json.dumps(data,ensure_ascii=False,indent=2)+'\n')
    tmp.replace(p)
def sha(p):
    with Path(p).open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def utc():
    return datetime.now(timezone.utc).isoformat()
def project(branch):
    return REPO/('libero-finetune-easg' if branch=='tcp' else 'libero-finetune')
def training_dir(branch):
    return project(branch)/'outputs/libero_spatial_lora70'
def exported(branch):
    root=training_dir(branch)
    meta=root/'finetune_metadata.json'
    if not meta.exists(): return False
    try:
        data=read(meta)
    except (ValueError,OSError): return False
    return data.get('status')=='completed' and data['global_step']==TARGET
def seed_dir(branch,seed):
    return RUN/branch/'seeds'/f'seed_{seed}'/'libero_spatial'
