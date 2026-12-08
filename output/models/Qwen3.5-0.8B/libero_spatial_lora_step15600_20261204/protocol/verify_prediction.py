from pathlib import Path
from types import SimpleNamespace as NS
import sys,json
from PIL import Image
import numpy as np
sys.path.insert(0,str(Path.cwd()/'libero-finetune/scripts'))
from evaluate import QwenPolicyWorker
r,snap=map(Path,sys.argv[1:]);f=r/'native_interface_probe/step_001'
args=NS(model_python=Path.cwd()/'output/.libero-model-fast/bin/python',model_path=Path.cwd()/'output/setup/Qwen3.5-0.8B',
        adapter_path=snap,device='cuda:0',torch_dtype='bfloat16',attn_implementation='sdpa',max_new_tokens=128,
        constrained_decoding=True)
p=QwenPolicyWorker(args)
try:
    p.start()
    views=[np.asarray(Image.open(f/n).convert('RGB').resize((128,128),Image.Resampling.BILINEAR)) for n in ['external.png','wrist.png']]
    x=p.predict((f/'native_prompt.txt').read_text(),views)
finally:p.close()
y=json.loads((f/'native_prediction.json').read_text())
(r/'verification/reference_prediction.json').write_text(json.dumps(dict(example='unscored first grasp_cube observation',reference=x,vllm=y,
   same_text=x['prediction']==y['prediction'],same_prompt_tokens=x['prompt_tokens']==y['prompt_tokens']),indent=2))
print(x['prediction']==y['prediction'], x['prompt_tokens'],y['prompt_tokens'],flush=True)
