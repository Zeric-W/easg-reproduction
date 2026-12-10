"""One native LIBERO simulator per worker. Reuse the repository's rollout and success test."""
from pathlib import Path
import argparse,fcntl,json,os,sys,time,traceback
from types import SimpleNamespace
ROOT=Path.cwd()
sys.path.insert(0,str(Path(__file__).parent/'suite'))
import evaluate as ev
from libero_policy import Policy

def main():
    p=argparse.ArgumentParser()
    p.add_argument("run", type=Path);p.add_argument("socket",type=Path);p.add_argument("gpu",type=int);p.add_argument("lane",type=int)
    p.add_argument('seed', type=int)
    a=p.parse_args();out=a.run/'seeds'/f'seed_{a.seed}'/'libero_spatial';out.mkdir(parents=True,exist_ok=True)
    slot=a.lane
    args=SimpleNamespace(libero_root=ROOT/'output/setup/LIBERO-pinned',benchmark="libero_spatial",task_ids=None,
                         episodes_per_task=16,start_state_index=0,max_steps=600,warmup_steps=5,camera_size=128,
                         wrist_view=os.environ.get("EASG_WRIST_VIEW", "raw"),seed=a.seed,stop_on_task_state=False,parse_error_policy="stop",save_video=False,
                         save_input_images=False,video_fps=20,worker_id=slot,render_gpu_device_id=a.gpu)
    ev.configure_libero(args,out/f"lane_{slot:02d}")
    import torch
    import robosuite as suite
    from libero.libero import benchmark,get_libero_path
    from libero.libero.envs import OffScreenRenderEnv
    from libero.libero.envs.bddl_utils import get_problem_info
    b=benchmark.get_benchmark_dict()['libero_spatial'](0)
    ctl=suite.load_controller_config(default_controller="OSC_POSE")
    prompt=(Path(__file__).parent/'suite/prompt.txt').read_text()
    pol=Policy(a.socket,list(json.loads((a.run/'protocol/alphabet.json').read_text()).values()))
    env=None;prior=None;init=None
    pairs=[(t,i) for i in range(16) for t in range(10)]
    # Each lane prefers reusing its current task; other tasks remain eligible.
    while True:
        claimed=False
        for task_id,idx in sorted(pairs,key=lambda pair: (pair[0]!=prior,pair[1],(pair[0]-slot)%10)):
            task=b.get_task(task_id)
            folder=out/f"task_{task_id:02d}_{task.name}"
            folder.mkdir(exist_ok=True)
            ep=folder/f"rollout_{idx:03d}_state_{idx:03d}"
            if (ep/'summary.json').exists():continue
            lockfile=folder/f".episode_{idx:03d}.lock"
            with lockfile.open("a") as lock:
                try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
                except BlockingIOError:continue
                if (ep/'summary.json').exists():continue
                if ep.exists():
                    failed=out/'interrupted';failed.mkdir(exist_ok=True)
                    ep.rename(failed/f"{task_id:02d}_{idx:02d}_{time.time_ns()}")
                if prior!=task_id:
                    if env is not None:env.close()
                    bddl=b.get_task_bddl_file_path(task_id)
                    instruction=get_problem_info(str(bddl))['language_instruction']
                    init=torch.load(Path(get_libero_path('init_states'))/task.problem_folder/task.init_states_file,weights_only=False)
                    env=OffScreenRenderEnv(bddl_file_name=bddl,camera_heights=128,camera_widths=128,
                                           render_gpu_device_id=a.gpu,horizon=606,ignore_done=False)
                    prior=task_id
                    rec=dict(task_id=task_id,task_name=task.name,instruction=instruction,bddl_file=str(bddl))
                    meta=folder/f".task.{slot}.tmp";meta.write_text(json.dumps(rec));meta.replace(folder/'task.json')
                print(f"start lane={slot} task={task_id} state={idx}",flush=True)
                args.save_video = args.wrist_view == "tcp-compass-two" and a.seed == 7 and idx == 0
                ev.run_episode(args,pol,env,init,instruction,prompt,ctl,folder,idx)
                claimed=True
                break
        if not claimed:break
    if env is not None:env.close()

if __name__=='__main__':main()
