"""Fresh 480-second scene per task and interface, retrying infrastructure interruptions only."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import os,sys,json,time,subprocess
from isaac_suite import ORDER
run, sockets=map(Path,sys.argv[1:3])
gpus=list(map(int,sys.argv[3:]))
def lane(index,gpu):
    for mode,script,cap in [('easg','isaac_suite.py',1024),('easg_native','native_suite.py',128)]:
        for name in ORDER[index::len(gpus)]:
            folder=run/mode/name
            for attempt in range(4):
                if (folder/'process.json').exists() and (folder/'trial_timing.json').exists() and json.loads((folder/'process.json').read_text())['returncode']==0:
                    break
                if folder.exists():
                    infra=run/'infrastructure';infra.mkdir(exist_ok=True)
                    folder.rename(infra/f'{mode}_{name}_{time.time_ns()}')
                subprocess.run([sys.executable,run/'protocol'/script,run/mode,sockets,'--gpus',str(gpu),'--cases',name,'--max-tokens',str(cap)],check=True)
            if not (folder/'trial_timing.json').is_file():raise RuntimeError(f'Missing {mode}/{name}')
with ThreadPoolExecutor(len(gpus)) as pool:
    list(pool.map(lane,range(len(gpus)),gpus))
