import csv, hashlib, json, math, os, subprocess, sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
ROOT=Path.cwd()
sys.path.insert(0,str(ROOT/'output/setup/qwen35_08b_wall'))
from summarize import summarize,NAMES
run=Path(sys.argv[1]);snap=Path(json.loads((run/'merge_verified.json').read_text())['adapter'])
def read(p):return json.loads(p.read_text())
def save(p,v):p.write_text(json.dumps(v,ensure_ascii=False,indent=2)+'\n')
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
def libero():
    r=run/'libero_spatial';all_ep=[];tasks=[]
    for d in sorted(r.glob('task_??_*')):
        if not (d/'task.json').is_file():continue
        t=read(d/'task.json');eps=[];cnt=Counter()
        for p in sorted(d.glob('rollout_*/summary.json')):
            ep=read(p);last=None;steps=0;parse_errors=0;executed=0
            with (p.parent/'steps.jsonl').open() as f:
                for l in f:
                    last=json.loads(l)
                    assert last['step']==steps
                    steps+=1;parse_errors+=bool(last.get('parse_error'));executed+=('action_conversion' in last)
            assert parse_errors==ep['parse_errors']
            if ep['success'] and ep['stop_reason']!='initial_success':
                assert last['success'] is True and ep['stop_reason']=='environment_success'
            if ep['stop_reason']=='max_steps':assert executed==600 and steps==600
            if ep['stop_reason']=='parse_error':assert last['parse_error'] and not ep['success'] and steps==executed+1
            assert steps==executed+parse_errors
            assert ep['episode_index']==ep['init_state_index']
            eps.append(dict(task_id=t['task_id'],episode=ep['episode_index'],init_state=ep['init_state_index'],success=ep['success'],steps=steps,executed_steps=executed,elapsed_s=round(ep['elapsed_s'],3),reason=ep['stop_reason'],parse_errors=parse_errors,log=str((p.parent/'steps.jsonl').relative_to(run))))
            cnt[ep['stop_reason']]+=1
        assert sorted(e['init_state'] for e in eps)==list(range(16)),(d,len(eps))
        total=sum(e['success'] for e in eps)
        rr=dict(task_id=t['task_id'],task_name=t['task_name'],instruction=t['instruction'],success=total,episodes=len(eps),rate=total/len(eps),median_steps=median(e['steps'] for e in eps),parse_errors=sum(e['parse_errors'] for e in eps))
        save(d/'summary.json',dict(**rr,reasons=cnt,rollouts=eps))
        tasks.append(rr);all_ep.extend(eps)
    assert sorted(t['task_id'] for t in tasks)==list(range(10)) and len(all_ep)==160
    n=len(all_ep);s=sum(e['success'] for e in all_ep)
    z=1.9599639845;v=s/n;h=z/(1+z*z/n)*math.sqrt(v*(1-v)/n+z*z/(4*n*n));c=(v+z*z/(2*n))/(1+z*z/n)
    out=dict(checkpoint=str(snap),checkpoint_step=136220,benchmark='libero_spatial',successful=s,episodes=n,overall_success_rate=v,descriptive_wilson_95=[c-h,c+h],
             steps=sum(e['steps'] for e in all_ep),executed_steps=sum(e['executed_steps'] for e in all_ep),parse_errors=sum(e['parse_errors'] for e in all_ep),stop_reasons=Counter(e['reason'] for e in all_ep),task_results=tasks)
    write_csv(r/'episodes.csv',all_ep);write_csv(r/'tasks.csv',tasks);save(r/'summary.json',out)
    print('LIBERO',s,n,out['stop_reasons'],flush=True)
    return out
def isaac(mode):
    root=run/mode
    for case in NAMES:
        d=root/case; t=read(d/'trial_timing.json');p=read(d/'process.json')
        assert p['returncode']==0 and (d/'execution.mp4').stat().st_size>1000
        assert t['success']==read(d/'result.json')['success'] and t['termination_reason'] in ('success','wall_time_limit','model_no_final_action')
        assert t['elapsed_wall_s']<=482
        assert len(list(d.glob('step_*/context.json')))>=1
    rows=summarize(root);s=read(root/'summary.json')
    s['settings'].update(adapter=str(snap),adapter_sha256=read(run/'merge_verified.json')['adapter_sha256'],checkpoint_step=136220,
                         observed_views=['external','wrist_tcp','wrist_raw'] if mode=='easg' else ['external','wrist_raw'],
                         protocol=mode,max_simultaneous_trials=3)
    if mode=='easg_native':
        s['settings'].update(temperature=0,top_p=1,top_k=None,presence_penalty=0,model_request_seed='greedy',native_action='four-field action directly in EASG paper TCP')
    gpu_log=run/'verification/inference_gpus.json'
    if gpu_log.exists():s['settings']['inference_gpu']=read(gpu_log)['isaac']
    save(root/'summary.json',s)
    print(mode,[(c['case'],c['success'],c['parsed_actions'],c['completed_replies']) for c in rows],flush=True)
    return rows
if __name__=='__main__':
    scope=sys.argv[2] if len(sys.argv)>2 else 'all'
    if scope in ('libero','all'):libero()
    if scope in ('easg','all'):isaac('easg')
    if scope in ('easg_native','all'):isaac('easg_native')
