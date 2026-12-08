"""Finish the direct and native rollouts on each renderer, retaining infrastructure-only attempts."""
import json,os,subprocess,sys,time
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
from isaac_suite import ORDER

def lane(i,gpu,root,sock):
    cases=ORDER[i::3]
    for c in cases:
        while not (root/'easg'/c/'process.json').exists():
            time.sleep(2)
    for mode,script in [('easg','isaac_suite.py'),('easg_native','native_suite.py')]:
        for c in cases:
            p=root/mode/c
            for attempt in range(4):
                if (p/'trial_timing.json').exists() and (p/'process.json').is_file():
                    break
                if p.exists():
                    failed=root/'infrastructure';failed.mkdir(exist_ok=True)
                    p.rename(failed/f"{mode}_{c}_{time.time_ns()}")
                print('New physical rollout:',mode,c,'gpu',gpu,flush=True)
                cmd=[sys.executable,root/'protocol'/script,root/mode,sock,'--gpus',str(gpu),'--cases',c,
                     '--max-tokens','128' if mode=='easg_native' else '1024']
                subprocess.run(cmd,check=True)
            if not (p/'trial_timing.json').is_file():raise RuntimeError(f'{mode}/{c} missing valid trial')
root=Path(sys.argv[1]);sock=Path(sys.argv[2])
with ThreadPoolExecutor(3) as pool:
    fs=[pool.submit(lane,i,g,root,sock) for i,g in enumerate([0,2,4])]
    for f in fs:f.result()
