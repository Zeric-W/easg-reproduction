from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess,sys,time,json
r=Path(sys.argv[1])
def part(mode):
    while True:
        if mode=="libero":
            ready=len(list(r.glob('libero_spatial/task_*/rollout_*/summary.json')))==160
        else:
            ready=len([f for f in (r/mode).glob('*/trial_timing.json') if (f.parent/'process.json').exists()])==8
        if ready:break
        time.sleep(5)
    subprocess.run([sys.executable,r/'protocol/report.py',r,mode],check=True)
with ThreadPoolExecutor(3) as pool:
    list(pool.map(part,['easg','easg_native','libero']))
subprocess.run([sys.executable,r/'protocol/check_settings.py',r],check=True)
subprocess.run([sys.executable,r/'protocol/check_switches.py',r],check=True)
subprocess.run(['output/.isaac-cached/bin/python',r/'protocol/verify_artifacts.py',r],check=True)
subprocess.run([sys.executable,r/'protocol/compare.py',r],check=True)
