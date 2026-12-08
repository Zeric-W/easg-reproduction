import argparse,json,time
from pathlib import Path
def status(run):
    eps = [json.loads(f.read_text()) for f in run.glob("libero_spatial/task_*/rollout_*/summary.json")]
    isaac=[]
    for mode in ("easg","easg_native"):
        complete=[]
        active=[]
        for case in sorted((run/mode).glob("*")):
            if not case.is_dir():continue
            if (case/"trial_timing.json").exists():
                complete.append(json.loads((case/"trial_timing.json").read_text())["success"])
            else:
                active.append((case.name,len(list(case.glob("step_*/response.txt")))))
        isaac.append((sum(complete),len(complete),active))
    print(time.strftime("%T",time.gmtime()),f"LIBERO {sum(x['success'] for x in eps)}/{len(eps)}/160",f"Isaac {isaac}",flush=True)
    return len(eps)==160 and all(c[1]==8 for c in isaac)
if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument('run',type=Path);p.add_argument('--once',action='store_true');a=p.parse_args()
    while not status(a.run) and not a.once:time.sleep(45)
