import json
import sys
from datetime import datetime,timezone
from pathlib import Path
from time import sleep
r = Path(__file__).resolve().parents[1]
def status():
    got = []
    for s in [7,107,207]:
        folder = r/f'seeds/seed_{s}/libero_spatial'
        docs=[]
        for f in folder.glob('task_*/rollout_*/summary.json'):
            try: docs.append(json.loads(f.read_text()))
            except json.JSONDecodeError: continue
        got.append((len(docs),sum(x['success'] for x in docs)))
    ref = list((r/'verification/official_hf_seed7_task0_state0').glob('task_*/rollout_*/summary.json'))
    logs = list((r/'verification/official_hf_seed7_task0_state0').glob('task_*/rollout_*/steps.jsonl'))
    ref_steps = sum(1 for _ in logs[0].open()) if logs else 0
    line=f"{datetime.now(timezone.utc).strftime('%H:%M:%S')} UTC | (completed, success) {got} | ref step={ref_steps} done={bool(ref)}"
    print(line,flush=True)
    return all(x[0]==160 for x in got) and bool(ref)
if __name__=='__main__':
    while True:
        if status() or '--watch' not in sys.argv:break
        sleep(45)
