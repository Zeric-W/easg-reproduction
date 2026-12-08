from pathlib import Path
import shutil
import subprocess
from common import *
def collect():
    expected=REPO/'output/training/libero_spatial_lora70/run.py'
    dst=RUN/'protocol/shared_source'
    baseline=OLD_FRAME/'protocol/source'
    files={}
    for f in sorted(baseline.rglob('*')):
        if not f.is_file() or '__pycache__' in f.parts:continue
        rel=f.relative_to(baseline)
        if rel.parts[0] not in ('script','output','python.sh'): continue
        src=REPO/rel
        if not src.is_file(): continue
        target=dst/rel;target.parent.mkdir(exist_ok=True,parents=True);shutil.copy2(src,target)
        files[str(rel)]=dict(sha256=sha(src),matches_previous_frame_protocol=sha(src)==sha(f))
    for name in ['README.md','requirements-model.txt','recipes/libero_spatial.sh','scripts/train.sh','scripts/finetune.py','prompt.txt']:
        p=dst/'official_training'/name;p.parent.mkdir(exist_ok=True,parents=True)
        p.write_bytes(subprocess.check_output(['git','show','ca10d8f9:libero-finetune/'+name],cwd=REPO))
    shutil.copy2(OLD_OFFICIAL/'verification/backend_comparison.json',RUN/'official_hf_check.json')
    fbase=sha(next(BASE.glob('*.safetensors')))
    assert fbase=='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'
    versions={}
    for name,python in [('training',MODEL_PY),('simulation',SIM_PY),('inference',VLLM_PY)]:
        code="from importlib import metadata as m; import json; pkgs={x.metadata['Name'].lower():x.version for x in m.distributions() if x.metadata['Name']}; print(json.dumps({p:pkgs.get(p) for p in ('torch','transformers','peft','accelerate','vllm','robosuite','mujoco')}))"
        versions[name]=json.loads(subprocess.check_output([python,'-c',code],text=True))
    ref=dict(git_repository='https://github.com/General-Robo/EASG',official_commit='ca10d8f9a08ceea1b8e6d6838391bb2d711544e1',
        libero_commit=subprocess.check_output(['git','-C',str(REPO/'output/setup/LIBERO-pinned'),'rev-parse','HEAD'],text=True).strip(),
        base_revision='2fc06364715b967f1860aea9cf38778875588b17',base_weight_sha256=fbase,
        versions=versions,shared_sources=files,
        reused=dict(official_libero=str(OLD_OFFICIAL),frame_seed_7_and_isaac=str(OLD_FRAME)),environment_seeds=list(SEEDS),
        starts=list(range(16)),max_steps=600,warmup=5,training_step=TARGET,training_gpus=[1,3,4,5],
        isaac_wall_limit_s=480,protocol_note='GPU choice and evaluation timestamps recorded in branch stage logs')
    save(RUN/'provenance.json',ref)
if __name__=='__main__':collect()
