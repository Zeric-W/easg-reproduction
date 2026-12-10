"""Measure throughput from completed optimizer steps and the previous physical evaluation records."""
import argparse
import os
import json
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path
import subprocess
from collect import SSH,DST,REMOTE


def main(run, root):
    code = """from pathlib import Path
import re,json,subprocess,sys
from datetime import datetime,timezone
r=Path(sys.argv[1])
content=(r/'logs/node0.log').read_text(errors='replace')
ticks={}
for step,clock in re.findall(r'(\\d+)/34090 \\[(\\d+(?::\\d+)+)', content):
 parts=clock.split(':'); val=0
 for part in parts:val=val*60+int(part)
 ticks[int(step)]=val
last=max(ticks)
assert last>250
first=max(30,last-800)
assert first in ticks
ck=max((d for d in (r/'training').glob('checkpoint-*') if (d/'finetune_metadata.json').exists()),key=lambda d:int(d.name[11:]))
state=json.loads((ck/'trainer_state.json').read_text())
assert state['max_steps']==34090
assert all((ck/f).is_file() for f in ['adapter_model.safetensors','optimizer.pt','scheduler.pt',*[f'rng_state_{i}.pth' for i in range(8)]])
peer=' && '.join(f'test -s {ck}/rng_state_{i}.pth' for i in range(8,16))
subprocess.run(['ssh','-o','BatchMode=yes',sys.argv[2],peer],check=True)
print(json.dumps(dict(utc=datetime.now(timezone.utc).isoformat(),first=first,last=last,elapsed_meter_seconds=ticks[last]-ticks[first],checked_full_checkpoint=ck.name,checked_checkpoint_epoch=state['epoch'],ranks_rng_states=16)))"""
    rec=json.loads(subprocess.check_output([*SSH,DST,'python3','-',REMOTE,os.environ.get('EASG_PEER_HOST','easg-a800-peer')],text=True,input=code,timeout=60))
    period=rec['elapsed_meter_seconds']/(rec['last']-rec['first'])
    rec.update(seconds_per_update=period,samples_per_second=128/period,global_batch=128,target_updates=34090)
    prior=root/'output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/tcp/easg_native'
    rec['historical_isaac_process_sum_minutes']=sum(json.loads(p.read_text())['process_wall_s_including_shutdown'] for p in prior.glob('*/process.json'))/60
    stamp=datetime.fromisoformat(rec['utc'])
    china=timezone(timedelta(hours=8))
    rec['train_eta_beijing']=(stamp+timedelta(seconds=period*(34090-rec['last']))).astimezone(china).isoformat(timespec='minutes')
    rec['evaluation_budget_minutes']=[75,120]
    rec['result_eta_beijing']=[(stamp+timedelta(seconds=period*(34090-rec['last']),minutes=m)).astimezone(china).isoformat(timespec='minutes') for m in rec['evaluation_budget_minutes']]
    (run/'verification/throughput-forecast.json').write_text(json.dumps(rec,indent=2)+'\n')
    print(json.dumps(rec,indent=2))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('run',type=Path)
    p.add_argument('root',type=Path)
    a=p.parse_args()
    main(a.run,a.root)
