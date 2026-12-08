"""Run and resume the actual closed loops. Only stop processes created for this stage."""
import contextlib
import fcntl
import os
import signal
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from prepare import prepare
from common import *

ENV=dict(os.environ,PATH='/home/dex/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin',
         OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',PYTHONUNBUFFERED='1',
         MUJOCO_GL='egl',PYOPENGL_PLATFORM='egl',HF_HUB_OFFLINE='1',CUDA_DEVICE_ORDER='PCI_BUS_ID')
RENDER=[1,3,4,5,6,1,3,4,5,1,3,4,5,6]
def event(message):
    print(utc(),message,flush=True)
def stop(proc):
    if proc.poll() is None:
        try: os.killpg(proc.pid,signal.SIGTERM)
        except ProcessLookupError: return
        try: proc.wait(timeout=40)
        except subprocess.TimeoutExpired:
            try: os.killpg(proc.pid,signal.SIGKILL)
            except ProcessLookupError: pass
            proc.wait()
def finished(branch,seed):
    return len(list(seed_dir(branch,seed).glob('task_*/rollout_*/summary.json')))==160
@contextlib.contextmanager
def engine(r,td,gpu):
    tag=f'engine{gpu}'; sock=td/(tag+'.sock');sock.unlink(missing_ok=True)
    log=r/(tag+'.log')
    if log.exists() and log.stat().st_size:
        log.rename(r/f'{tag}-{time.time_ns()}.log')
    proc=subprocess.Popen(['/bin/bash',r/'protocol/serve.sh',r,td,str(gpu),tag],cwd=REPO,env=ENV,start_new_session=True)
    try:
        for _ in range(240):
            if proc.poll() is not None: raise RuntimeError(f'{tag} exited {proc.returncode}')
            health=subprocess.run(['curl','--silent','--fail','--max-time','2','--unix-socket',sock,'http://localhost/health'],stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
            if health.returncode==0: break
            time.sleep(2)
        else: raise RuntimeError(f'{tag} startup timeout')
        yield sock,proc
    finally: stop(proc)
def seed_job(r,seed,server):
    socket,engine_proc=server; folder=r/'libero_logs';folder.mkdir(exist_ok=True)
    last_count=-1
    for attempt in range(4):
        if finished(r.name,seed):return
        start=time.monotonic()
        handles=[]; workers=[]
        try:
            for i,gpu in enumerate(RENDER):
                log=(folder/f'seed-{seed}-lane-{i}.log').open('a')
                handles.append(log)
                workers.append(subprocess.Popen([SIM_PY,r/'protocol/libero_worker.py',r,socket,str(gpu),str(i),str(seed)],stdout=log,stderr=subprocess.STDOUT,env=ENV,cwd=REPO,start_new_session=True))
            while any(p.poll() is None for p in workers):
                if engine_proc.poll() is not None:raise RuntimeError('inference engine exited during rollouts')
                count=len(list(seed_dir(r.name,seed).glob('task_*/rollout_*/summary.json')))
                if count!=last_count:
                    start=time.monotonic();last_count=count
                if time.monotonic()-start>1800:raise RuntimeError(f'no completed episodes in 30 minutes for seed {seed}')
                time.sleep(4)
        finally:
            for proc in workers:stop(proc)
            for f in handles:f.close()
    if not finished(r.name,seed):raise RuntimeError(f'incomplete seed {seed}')
def isaac(r,td,server):
    sock,engine_proc=server
    link=td/'model.sock';link.unlink(missing_ok=True);link.symlink_to(sock)
    with (r/'isaac.log').open('a') as log:
        subprocess.run([VLLM_PY,r/'protocol/bridge.py',sock,'--warm',MODELS/'isaac_wall480_20261204/close_laptop/step_001'],cwd=REPO,env=ENV,check=True,stdout=log,stderr=subprocess.STDOUT,timeout=600)
        subprocess.run([VLLM_PY,r/'protocol/run_isaac.py',r,td,'1','3','5'],cwd=REPO,env=ENV,check=True,stdout=log,stderr=subprocess.STDOUT)
        assert engine_proc.poll() is None

def verify_isaac(r):
    for mode in ('easg','easg_native'):
        subprocess.run([VLLM_PY,r/'protocol/report.py',r,mode],cwd=REPO,env=ENV,check=True)
    for script in ('verify_artifacts.py','check_switches.py'):
        subprocess.run([SIM_PY,r/'protocol'/script,r],cwd=REPO,env=ENV,check=True)
def gpu_order(branch,count):
    table=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
    free={int(s.split(',')[0]):int(s.split(',')[1]) for s in table.splitlines()}
    available=[g for g in ([6,4,3,5,1] if branch=='frame' else [4,6,3,5,1]) if free.get(g,0)>9500]
    if not available: raise RuntimeError('no eligible GPU with enough free memory')
    return available[:count]
def run(branch):
    if (RUN/branch/'finished.json').is_file():return
    r=prepare(branch)
    td=Path('/tmp')/f'easg-paired136220-{branch}';td.mkdir(exist_ok=True)
    needed=[s for s in SEEDS if not finished(branch,s)]
    verified_isaac=all((r/path).is_file() for path in ('verification/artifacts.json','verification/switches.json','easg/summary.json','easg_native/summary.json'))
    isaac_cases=('pick_place_banana','occluded_banana_place','occluded_banana_switch_book_side_hint','occluded_banana_switch_book','close_drawer','close_laptop','grasp_cucumber','grasp_cube')
    def trial_done(folder):
        return (folder/'trial_timing.json').is_file() and (folder/'process.json').is_file() and read(folder/'process.json')['returncode']==0
    want_isaac=branch!='frame' and not all(trial_done(r/m/case) for m in ('easg','easg_native') for case in isaac_cases)
    if needed or want_isaac:
        gpus=gpu_order(branch,3 if branch=='tcp' else 1)
        extra=None
        if needed and want_isaac:
            free_rows=subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True)
            free={int(x.split(',')[0]):int(x.split(',')[1]) for x in free_rows.splitlines()}
            extra=next((g for g in (2,0,1,5) if g not in gpus and free.get(g,0)>12000),None)
        event(f'{branch}: seeds={needed}, inference GPUs={gpus}, Isaac={want_isaac}, dedicated Isaac inference GPU={extra}')
        save(r/'verification/inference_gpus.json',dict(libero=gpus,isaac=extra if extra is not None else gpus[0],isaac_render=[1,3,5]))
        with contextlib.ExitStack() as stack:
            def start(gpu):return engine(r,td,gpu)
            servers=[stack.enter_context(start(g)) for g in gpus]
            separate=stack.enter_context(start(extra)) if extra is not None else None
            with ThreadPoolExecutor(len(servers)+1) as pool:
                side=pool.submit(isaac,r,td,separate) if separate else None
                for offset in range(0,len(needed),len(servers)):
                    chunk=needed[offset:offset+len(servers)]
                    jobs=[pool.submit(seed_job,r,s,servers[i]) for i,s in enumerate(chunk)]
                    for job in jobs:job.result()
                if side:side.result()
                elif want_isaac:isaac(r,td,servers[0])
    if branch!='frame' and not verified_isaac:
        verify_isaac(r)
    assert all(finished(branch,s) for s in SEEDS)
    if branch=='frame':
        for mode in ('easg','easg_native'):
            dest=r/mode
            if not dest.exists():dest.symlink_to(OLD_FRAME/mode,target_is_directory=True)
        for name in ('artifacts.json','switches.json'):
            shutil.copy2(OLD_FRAME/'verification'/name,r/'verification'/name)
    assert len(read(r/'verification/artifacts.json'))==16
    assert len(read(r/'verification/switches.json'))==4
    for mode in ('easg','easg_native'):
        assert len(read(r/mode/'summary.json')['trials'])==8
    save(r/'finished.json',dict(utc=utc(),sets=480,isaac_episodes=16,checkpoint=read(r/'checkpoint.json')))
    event(f'{branch} complete')
if __name__=='__main__':
    branch=sys.argv[1]
    if branch not in ('frame','tcp','official'):raise ValueError(branch)
    with (RUN/branch/'stage.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        run(branch)
