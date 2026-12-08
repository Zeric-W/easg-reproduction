import hashlib
import json
import subprocess
from datetime import datetime, timezone
from pathlib import Path
r=Path(__file__).resolve().parents[1]
repo=Path.cwd()
p=r/'protocol/official'
def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def cmd(*args):
    return subprocess.check_output(args, text=True).strip()
rev=cmd('git','rev-parse','HEAD')
base=repo/'output/setup/Qwen3.5-0.8B'
weight=next(base.glob('*.safetensors'))
base_sha=sha(weight)
assert base_sha=='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
sources={}
for local, gitpath in [(p/'evaluate.py','libero-finetune/scripts/evaluate.py'),(p/'prompt.txt','libero-finetune/prompt.txt')]+[(f,'libero-finetune/checkpoints/spatial/checkpoint/'+f.name) for f in sorted((r/'adapter').iterdir())]:
    blob=cmd('git','rev-parse',f'{rev}:{gitpath}')
    assert blob==cmd('git','hash-object',str(local))
    sources[gitpath]=dict(git_blob=blob,sha256=sha(local),bytes=local.stat().st_size)
libero_root=repo/'output/setup/LIBERO-pinned'
conf=dict(repository=cmd('git','remote','get-url','origin'),revision=rev,files=sources,
          base='Qwen/Qwen3.5-0.8B',base_revision=(base/'.cache/huggingface/download/config.json.metadata').read_text().splitlines()[0],
          base_weight=weight.name,base_sha256=base_sha,
          libero_revision=cmd('git','-C',str(libero_root),'rev-parse','HEAD'), benchmark='libero_spatial',
          base_seeds=[7,107,207],episode_seed='base_seed + episode_index',initial_states=list(range(16)),
          warmup_steps=5,max_steps=600,success='env.check_success()',camera=['agentview','robot0_eye_in_hand'],
          rgb_size=[128,128], inference='vLLM 0.34.0, merged BF16, nonthinking, greedy, 128 max new tokens, 7-field grammar with single-character alphabet',sim_env={'torch':'2.7.0+cu128','robosuite':'1.4.1','mujoco':'3.2.3'},
          official_reference={'suite':'libero_spatial','seed':7,'task':0,'state':0,'inference':'unmerged PEFT 0.19.1, Transformers 5.14.1, BF16, SDPA, torch 2.9.1+cu128','paper_setup_torch':'2.11.0+cu129'},
          reported_paper_spatial={'mean_percent':92.5,'plus_minus_pp':2.08,'url':'https://arxiv.org/html/2610.12832v1#S4.T5'},
          reference_local='libero_spatial_frame_step136220_20261207',utc_recorded=datetime.now(timezone.utc).isoformat())
(r/'protocol.json').write_text(json.dumps(conf,indent=2)+'\n')
