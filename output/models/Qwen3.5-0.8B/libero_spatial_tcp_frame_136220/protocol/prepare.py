"""Pin each training result, freeze the evaluation code and reuse verified baselines."""
import os
import shutil
import subprocess
import sys
from common import *

def link_or_copy(src,dst):
    if dst.exists(): return
    try: os.link(src,dst)
    except OSError: shutil.copy2(src,dst)

def copy_episode_set(src,dst):
    """Package the original episode and step records, never write into earlier runs."""
    if len(list(src.glob('task_*/rollout_*/summary.json')))!=160:
        raise RuntimeError(f'incomplete source: {src}')
    for task in src.glob('task_??_*'):
        out=dst/task.name;out.mkdir(parents=True,exist_ok=True)
        link_or_copy(task/'task.json',out/'task.json')
        for ep in task.glob('rollout_*'):
            sub=out/ep.name;sub.mkdir(exist_ok=True)
            for name in ('summary.json','steps.jsonl'):
                link_or_copy(ep/name,sub/name)

def prepare(branch):
    r=RUN/branch; p=r/'protocol'; p.mkdir(exist_ok=True)
    (r/'verification').mkdir(exist_ok=True)
    adapter=r/'adapter'; adapter.mkdir(exist_ok=True)
    src=(OLD_OFFICIAL/'adapter') if branch=='official' else training_dir(branch)/f'checkpoint-{TARGET}'
    if branch!='official':
        if not exported(branch): raise RuntimeError(f'{branch} final export is pending')
        st=read(src/'trainer_state.json')
        assert st['global_step']==st['max_steps']==TARGET and st['epoch']==70.0
        assert sha(src/'adapter_model.safetensors')==sha(training_dir(branch)/'adapter_model.safetensors')
        for name in ('finetune_metadata.json','trainer_state.json'):
            shutil.copy2(src/name,RUN/'training'/f'{branch}_{name}')
        shutil.copy2(training_dir(branch)/'finetune_metadata.json',RUN/'training'/f'{branch}_final.json')
    fingerprint=sha(src/'adapter_model.safetensors')
    if branch in KNOWN: assert fingerprint==KNOWN[branch]
    for name in ('adapter_model.safetensors','adapter_config.json'):
        if not (adapter/name).exists(): shutil.copy2(src/name,adapter/name)
        assert sha(src/name)==sha(adapter/name)
    step=None if branch=='official' else TARGET
    save(r/'checkpoint.json',dict(branch=branch, step=step, epoch=70 if step else None,sha256=fingerprint, source=str(src), timestamp=utc()))
    old=OLD_TCP if branch=='tcp' else OLD_FRAME
    model={'tcp':'Qwen3.5-0.8B-tcp-step136220','official':'Qwen3.5-0.8B-EASG-official-Spatial','frame':'Qwen3.5-0.8B-frame-step136220'}[branch]
    old_model='Qwen3.5-0.8B-tcp-step79300' if branch=='tcp' else 'Qwen3.5-0.8B-frame-step136220'
    old_step=79300 if branch=='tcp' else TARGET
    old_sha=read(old/'merge_verified.json')['adapter_sha256']
    suite_code=p/'suite';suite_code.mkdir(exist_ok=True)
    if branch=='tcp':
        for name in ('evaluate.py','tcp_action.py','wrist_view.py','action_grammar.py'):
            shutil.copy2(project(branch)/'scripts'/name,suite_code/name)
        shutil.copy2(project(branch)/'prompt.txt',suite_code/'prompt.txt')
    else:
        for name in ('evaluate.py','prompt.txt'): shutil.copy2(OLD_OFFICIAL/'protocol/official'/name,suite_code/name)
    scripts=['alphabet.json','libero_policy.py','serve.sh','merge.py','camera_ready.py','run_isaac.py',
             'isaac_suite.py','native_suite.py','trial.py','native_trial.py','native.py','bridge.py','check_switches.py','verify_artifacts.py','report.py']
    specdir='libero-finetune-easg' if branch=='tcp' else 'libero-finetune'
    for name in scripts:
        s=(old/'protocol'/name).read_text().replace(old_model,model).replace(old_sha,fingerprint)
        if name in ('trial.py','native_trial.py','report.py'):
            s=s.replace(f'checkpoint_step={old_step}',f'checkpoint_step={step}').replace(f'"checkpoint_step":{old_step}',f'"checkpoint_step":{step}')
        s=s.replace(f"Path.cwd()/'{specdir}/scripts'", "Path(__file__).resolve().parent/'suite'").replace(f'Path.cwd() / "{specdir}/scripts"', 'Path(__file__).resolve().parent / "suite"')
        s=s.replace(f"Path.cwd()/'{specdir}/prompt.txt'", "Path(__file__).resolve().parent/'suite/prompt.txt'")
        if name=='native.py': s=s.replace("'engine4.sock'","'model.sock'")
        if name=='report.py':
            s=s.replace("    save(root/'summary.json',s)", "    gpu_log=run/'verification/inference_gpus.json'\n    if gpu_log.exists():s['settings']['inference_gpu']=read(gpu_log)['isaac']\n    save(root/'summary.json',s)")
        (p/name).write_text(s)
    # One physical rollout per locked (seed, task, initial state). Branch-native predictor and grammar.
    worker=(OLD_OFFICIAL/'protocol/libero_worker.py').read_text().replace("parent/'official", "parent/'suite")
    if branch=='tcp':worker=worker.replace('seed=a.seed,','wrist_view="raw",seed=a.seed,')
    worker=worker.replace("                pol.capture_next = a.run/'verification' if (a.seed,task_id,idx)==(7,0,0) else None\n",'')
    (p/'libero_worker.py').write_text(worker)
    if branch=='frame':
        copy_episode_set(OLD_FRAME/'libero_spatial',seed_dir(branch,7))
    if branch=='official':
        for seed in SEEDS: copy_episode_set(OLD_OFFICIAL/f'seeds/seed_{seed}/libero_spatial',seed_dir(branch,seed))
    schema=['evaluate.py','prompt.txt']
    if branch=='tcp':schema+=['tcp_action.py','action_grammar.py','wrist_view.py']
    save(r/'verification/source.json',dict(model=model, schema_sha256={n:sha(suite_code/n) for n in schema},vllm='0.34.0',dtype='bfloat16',seed42='engine',base_revision='2fc06364715b967f1860aea9cf38778875588b17',env_revision='f78abd68ee283de9f9be3c8f7e2a9ad60246e95c',base_sha256='04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696'))
    if branch in ('frame','official'):
        baseline=OLD_FRAME if branch=='frame' else OLD_OFFICIAL
        assert read(baseline/'merge_verified.json')['adapter_sha256']==fingerprint
        if not (r/'merged').exists(): (r/'merged').symlink_to(baseline/'merged',target_is_directory=True)
        record=read(baseline/'merge_verified.json');record.update(adapter=str(adapter),source=str(baseline/'merged'))
        save(r/'merge_verified.json',record)
    elif not (r/'merged').exists():
        stage=r/'merge_work'; stage.mkdir(exist_ok=True)
        work=stage/'merged'
        if work.exists(): work.rename(stage/f'interrupted_{os.getpid()}')
        with (r/'merge.log').open('a') as log:
            subprocess.run([MODEL_PY,p/'merge.py',BASE,adapter,work],check=True,stdout=log,stderr=subprocess.STDOUT)
        assert read(stage/'merge_verified.json')['adapter_sha256']==fingerprint
        shutil.copy2(stage/'merge_verified.json',r/'merge_verified.json');work.rename(r/'merged')
    assert read(r/'merge_verified.json')['adapter_sha256']==fingerprint
    return r

if __name__=='__main__': prepare(sys.argv[1])
