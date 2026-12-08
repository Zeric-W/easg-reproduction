"""Event-driven one-shot evaluation. Resumes from episode summaries after a restart."""
import fcntl
import os
import subprocess
import sys
import time
from datetime import timedelta
from common import *

def status(stage, **kwargs):
    save(RUN/'status.json',dict(stage=stage,updated_utc=utc(),**kwargs))
def start_stage(branch):
    dest=RUN/branch/'finished.json'
    if dest.exists():return
    status('evaluating',branch=branch)
    if branch=='frame':
        while subprocess.run(['systemctl','--user','show','-P','ActiveState','easg-paired-frame136220.service'],text=True,
                             stdout=subprocess.PIPE,stderr=subprocess.DEVNULL).stdout.strip() in ('active','activating','deactivating','reloading'):
            if dest.exists(): return
            time.sleep(45)
    if not dest.exists():
        with (RUN/(branch+'-stage.log')).open('a') as log:
            subprocess.run([sys.executable,RUN/'protocol/stage.py',branch],cwd=REPO,stdout=log,stderr=subprocess.STDOUT,check=True)
    assert dest.is_file()
def wait_training():
    while not exported('tcp'):
        # Check the real export marker and observed optimizer step each time.
        checkpoints=sorted([int(p.name[11:]) for p in training_dir('tcp').glob('checkpoint-*') if p.name[11:].isdigit()])
        unit=subprocess.run(['systemctl','--user','is-active','easg-spatial-lora70.service'],text=True,stdout=subprocess.PIPE)
        status('waiting_tcp_training',last_saved_step=max(checkpoints,default=0),target_step=TARGET,training_service=unit.stdout.strip())
        if unit.stdout.strip()=='failed':
            subprocess.run(['systemctl','--user','start','easg-spatial-lora70.service'],check=True)
        time.sleep(45)
def main():
    with (RUN/'pipeline.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if (RUN/'complete.json').exists(): return
        for branch in ('frame','official'):
            start_stage(branch)
        wait_training()
        start_stage('tcp')
        status('auditing')
        subprocess.run([sys.executable,RUN/'protocol/report.py'],cwd=REPO,check=True)
        status('archiving')
        subprocess.run(['/bin/bash',RUN/'protocol/archive.sh',RUN],cwd=REPO,check=True)
        package=RUN.with_suffix('.tar.zst')
        save(RUN/'complete.json',dict(utc=utc(),report='README.md',archive=str(package),archive_sha256=sha(package),summary=read(RUN/'summary.json')['overall']))
        status('complete',report='README.md',archive=str(package))
if __name__=='__main__': main()
