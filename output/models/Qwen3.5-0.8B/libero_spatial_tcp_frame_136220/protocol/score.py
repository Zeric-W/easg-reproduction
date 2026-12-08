"""Score real environment outcomes, with exact matching of branch, seed, task and initial state."""
import csv
from collections import Counter
from itertools import combinations, product
from statistics import median, stdev
from common import *

BRANCHES=('frame','tcp','official')
LABEL={'frame':'Frame','tcp':'TCP','official':'官方'}
LOCATIONS=['盘子与烤盅之间','烤盅旁','桌面中央','饼干盒上','木柜上层抽屉内','烤盅上','饼干盒旁','炉灶上','盘子旁','木柜上']
def table(path,rows):
    with path.open('w',encoding='utf-8-sig',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(rows[0]));out.writeheader();out.writerows(rows)
def episode(branch,seed,task,state,path):
    s=read(path);p=path.with_name('steps.jsonl')
    assert s['episode_index']==s['init_state_index']==state
    last=None;calls=actions=tokens=errors=0
    first_state_hash=None
    for line in p.open():
        item=json.loads(line)
        assert item['step']==calls and (last is None or not last.get('success',False))
        assert item['prompt'] and item['model']['prediction']
        if calls==0:
            state_record=json.dumps(item['robot_state'],sort_keys=True,separators=(',',':')).encode()
            first_state_hash=hashlib.sha256(state_record).hexdigest()
        calls+=1;tokens+=item['model']['output_tokens'];errors+=int(bool(item['parse_error']))
        if 'action_conversion' in item:
            assert len(item['action_conversion']['normalized_action'])==7
            actions+=1
        last=item
    assert 0<=calls<=600 and calls==actions+errors and errors==s['parse_errors']
    reason=s['stop_reason']
    if reason=='environment_success': assert s['success'] and last['success']
    elif reason=='initial_success': assert s['success'] and not calls
    elif reason=='max_steps': assert not s['success'] and actions==600 and not last['success']
    elif reason=='parse_error': assert not s['success'] and last['parse_error'] and errors==1
    elif reason=='environment_done': assert not s['success'] and last['done']
    else:raise ValueError(reason)
    return dict(branch=branch,seed=seed,task=task,state=state,success=bool(s['success']),reason=reason,steps=calls,executed=actions,
                tokens=tokens,wall_s=s['elapsed_s'],first_robot_state_sha256=first_state_hash,parse_error=last.get('parse_error','') or '' if last else '',log=str(p.relative_to(RUN)))
def scan(branch,seeds=SEEDS):
    rows=[]
    for seed in seeds:
        d=seed_dir(branch,seed)
        for t in sorted(d.glob('task_??_*')):
            meta=read(t/'task.json');task=meta['task_id'];assert int(t.name[5:7])==task
            for f in sorted(t.glob('rollout_*/summary.json')):
                _,idx,_,init=f.parent.name.split('_');assert idx==init
                rows.append(episode(branch,seed,task,int(idx),f))
    assert len(rows)==len(seeds)*160
    assert {(a['seed'],a['task'],a['state']) for a in rows}==set(product(seeds,range(10),range(16)))
    return rows
def aggregated(rows):
    w=[x for x in rows if x['success']]
    elapsed=[x['wall_s'] for x in rows]
    n=len(rows);calls=sum(x['steps'] for x in rows);tok=sum(x['tokens'] for x in rows)
    return dict(n=n,success=len(w),pct=100*len(w)/n,steps=calls,executed=sum(x['executed'] for x in rows),tokens=tok,
                tokens_per_step=tok/calls,median_wall_s=median(elapsed),median_success_steps=median(x['executed'] for x in w) if w else None,
                stops=dict(Counter(x['reason'] for x in rows)),parse_examples=dict(Counter(x['parse_error'] for x in rows if x['parse_error'])))
def pairing(seen,first,other,seed=None):
    k=[key for key in sorted(seen[first]) if seed is None or key[0]==seed]
    counts=Counter((seen[first][key]['success'],seen[other][key]['success']) for key in k)
    return dict(first=first,other=other,seed=seed,n=len(k),both=counts[True,True],first_only=counts[True,False],
                other_only=counts[False,True],neither=counts[False,False],delta_pp=100*(counts[True,False]-counts[False,True])/len(k))
def score():
    rows={b:scan(b) for b in BRANCHES}
    overall={b:aggregated(xs) for b,xs in rows.items()}
    by_seed={b:{str(s):aggregated([x for x in rows[b] if x['seed']==s]) for s in SEEDS} for b in BRANCHES}
    assert overall['official']['success']==439 and by_seed['frame']['7']['success']==132
    for b in BRANCHES:
        overall[b]['three_seed_sd_pp']=stdev(by_seed[b][str(s)]['pct'] for s in SEEDS)
    index={b:{(x['seed'],x['task'],x['state']):x for x in group} for b,group in rows.items()}
    init_count=sum(all(index[b][key]['first_robot_state_sha256'] for b in BRANCHES) for key in index['tcp'])
    init_match=sum(bool(index['tcp'][key]['first_robot_state_sha256']) and len({index[b][key]['first_robot_state_sha256'] for b in BRANCHES})==1 for key in index['tcp'])
    instructions=set()
    for seed in SEEDS:
        for b in BRANCHES:
            metas=sorted((read(p) for p in seed_dir(b,seed).glob('task_*/task.json')),key=lambda m:m['task_id'])
            instructions.add(tuple((m['task_id'],m['task_name'],m['instruction']) for m in metas))
    if len(instructions)!=1: raise ValueError('Inconsistent task instructions or task IDs')
    pairs=[pairing(index,a,b,s) for a,b in [('tcp','frame'),('tcp','official'),('frame','official')] for s in (None,*SEEDS)]
    bycase=[dict(seed=k[0],task=k[1],initial_state=k[2],**{b:index[b][k]['success'] for b in BRANCHES}) for k in sorted(index['tcp'])]
    tasks=[]
    for t,title in enumerate(LOCATIONS):
        part={b:aggregated([x for x in rows[b] if x['task']==t]) for b in BRANCHES}
        tasks.append(dict(task=t,bowl=title,**{b:part[b]['success'] for b in BRANCHES},
                          n=48,tcp_minus_frame=part['tcp']['success']-part['frame']['success']))
    table(RUN/'episodes.csv',[x for b in BRANCHES for x in rows[b]]);table(RUN/'paired_outcomes.csv',bycase)
    table(RUN/'paired_counts.csv',pairs);table(RUN/'tasks.csv',tasks)
    return dict(overall=overall,seeds=by_seed,paired=pairs,tasks=tasks,first_state_comparison=dict(eligible=init_count,exact_matches=init_match))
def transfers():
    results={};details=[]
    for b in BRANCHES:
        r=RUN/b;results[b]={}
        assert len(read(r/'verification/artifacts.json'))==16
        for mode in ('easg','easg_native'):
            trials=read(r/mode/'summary.json')['trials']
            assert len(trials)==8 and len({x['case'] for x in trials})==8
            for x in trials:
                base=r/mode/x['case']; tm=read(base/'trial_timing.json');outcome=read(base/'result.json')
                assert x['success']==outcome['success']==tm['success'] and tm['wall_time_limit_s']==480
                assert read(base/'process.json')['returncode']==0
                details.append(dict(branch=b,interface=mode,case=x['case'],task=x['task'],success=x['success'],stop=x['stop'],
                                    elapsed_s=x['elapsed_wall_s'],sim_s=x['simulation_s'],replies=x['completed_replies'],
                                    parsed=x['parsed_actions'],control_targets=x['completed_control_targets'],
                                    lift_cm=x.get('max_lift_cm'), switch_step=x.get('switch_step'),plate_pct=x.get('plate_percent'),
                                    errors=json.dumps(x['execution_errors'],ensure_ascii=False),physical_result=str(base.relative_to(RUN)/'result.json')))
            results[b][mode]=dict(n=8,success=sum(x['success'] for x in trials),parsed=sum(x['parsed_actions'] for x in trials),
                replies=sum(x['completed_replies'] for x in trials),executed=sum(x['completed_control_targets'] for x in trials),
                median_wall_s=median(x['elapsed_wall_s'] for x in trials))
    table(RUN/'isaac_trials.csv',details)
    return results
