"""Audit actual SFT answers, cabinet joint trajectories and a completed Isaac policy run."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import tarfile
import xml.etree.ElementTree as ET

import h5py
import numpy as np


def parse(text):
    state, motion, rotation, grip = text.strip().split("|")
    d, r = [tuple(map(float, part.split(","))) for part in (motion, rotation)]
    assert len(d) == len(r) == 4
    return int(state), d, r, float(grip)


def stats(values):
    if not values:
        return {"n": 0}
    a = [parse(v) for v in values]
    ds = np.array([v[1] for v in a])
    rs = np.array([v[2] for v in a])
    gs = np.array([v[3] for v in a])
    def direction(vec, factor):
        components = vec[:, :3] * factor[:, None]
        valid = np.any(components != 0, axis=1)
        counts = Counter()
        ties = 0
        for v in components[valid]:
            axis = int(np.argmax(abs(v)))
            if np.count_nonzero(abs(v) == abs(v[axis])) != 1:
                ties += 1
            else:
                counts[("+" if v[axis] > 0 else "-") + "XYZ"[axis]] += 1
        return dict(**counts, tie=ties, zero=int((~valid).sum()))
    return dict(n=len(a), state_one=sum(v[0] == 1 for v in a), grip_open=int(sum(gs == 1)), grip_closed=int(sum(gs == 0)),
                grip_other=int(sum((gs != 0) & (gs != 1))), distance_median_cm=float(np.median(ds[:,3])),
                distance_zero=int(sum(ds[:,3] == 0)), tz_positive=int(sum(ds[:,2]*ds[:,3]>0)),
                dominant_translation=direction(ds, ds[:,3]), dominant_rotation=direction(rs, rs[:,3]),
                abs_rotation_median_deg=float(np.median(abs(rs[:,3]))), exact_unique=len(set(values)))


def write_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


def read_targets(root):
    data=root/"libero-finetune-easg/data/training_data/libero_spatial/samples.jsonl"
    tasks=defaultdict(list); demos=defaultdict(set); texts=defaultdict(set); subsets=defaultdict(list)
    examples=defaultdict(int); sha=hashlib.sha256()
    with data.open("rb") as f:
        for line in f:
            sha.update(line); row=json.loads(line); m=row["metadata"]; t=m["task_slug"]; demo=m["demo"]
            a=row["answer"]; assert a == row["messages"][-1]["content"][0]["text"]
            tasks[t].append(a); demos[t].add(demo); texts[t].add(m["instruction"])
            k=(t,demo)
            if examples[k]==0:
                assert m["observation_frame_index"]==0
                subsets["first"].append(a)
            examples[k]+=1
            subsets["terminal" if m["terminal_observation"] else "nonterminal"].append(a)
    bddl=root/"output/setup/LIBERO-pinned/libero/libero/bddl_files/libero_spatial"
    records={}
    for t, labels in tasks.items():
        b=(bddl/(t+".bddl")).read_text()
        goal=" ".join(b.split("(:goal")[1].split())
        records[t]=dict(demos=len(demos[t]),instructions=sorted(texts[t]),goal=goal,**stats(labels))
    assert len(examples)==sum(len(v) for v in demos.values())
    return dict(path=str(data),sha256=sha.hexdigest(),tasks=records,**{k:stats(v) for k,v in subsets.items()},
                all=stats([a for group in tasks.values() for a in group])),examples


def read_joints(root, examples):
    folder=root/"output/setup/libero-demos/libero_spatial"
    records=[]; seen=set()
    for path in sorted(folder.glob("*.hdf5")):
        slug=path.name.removesuffix("_demo.hdf5")
        with h5py.File(path,"r") as f:
            for name, demo in f["data"].items():
                key=(slug,name); assert key in examples
                seen.add(key); w=ET.fromstring(demo.attrs["model_file"]).find("worldbody")
                nq=nv=0; indices={}
                for j in w.iter():
                    if j.tag not in ("joint","freejoint"): continue
                    typ="free" if j.tag=="freejoint" else j.get("type","hinge")
                    indices[j.get("name")]=1+nq
                    nq+={"free":7,"ball":4}.get(typ,1); nv+={"free":6,"ball":3}.get(typ,1)
                states=demo["states"][:]
                assert states.shape[1]==1+nq+nv
                # Verify qpos offset against the independently stored robot observations.
                robot=states[:,[indices[f"robot0_joint{i}"] for i in range(1,8)]]
                err=float(np.max(abs(robot[1:]-demo["obs/joint_states"][:-1])))
                assert err < 1e-8, (path,name,err)
                for level in ("top","middle","bottom"):
                    opening=-100*states[:,indices["wooden_cabinet_1_"+level+"_level"]]
                    traveled=np.maximum.accumulate(opening)-opening
                    records.append(dict(task=slug,demo=name,drawer=level,frames=len(states),
                        qpos_observation_max_error=err, start_cm=opening[0],end_cm=opening[-1],
                        min_cm=opening.min(),max_cm=opening.max(),max_closing_travel_cm=traveled.max(),
                        ten_cm_then_half_cm=bool(np.any((np.maximum.accumulate(opening)>=10)&(opening<=0.5))),
                        official_open_then_closed=bool(np.any((np.maximum.accumulate(opening)>14)&(opening<0)))))
    assert seen==set(examples)
    return records


def inspect_isaac(previous):
    cases={}; steps=[]
    for archive in sorted(previous.glob("isaac/*/trial.tar.zst")):
        case=archive.parent.name
        files=defaultdict(dict); telemetry=[]
        with subprocess.Popen(["zstd","-dc",archive], stdout=subprocess.PIPE) as proc:
            with tarfile.open(fileobj=proc.stdout,mode="r|") as tar:
                for m in tar:
                    if case=="close_drawer" and m.name=="./telemetry.json":
                        telemetry=json.load(tar.extractfile(m)); continue
                    match=re.search(r"/step_(\d+)/(native_prediction.json|execution_error.txt|evaluation.json|observation.json)$",m.name)
                    if match:
                        number, filename=match.groups(); buf=tar.extractfile(m).read()
                        files[int(number)][filename]=buf.decode() if filename.endswith(".txt") else json.loads(buf)
            proc.stdout.read()
            if proc.wait(): raise RuntimeError(archive)
        values=[]; first_contact=None; first_closed=None; errors=[]
        for number, entry in sorted(files.items()):
            err=entry.get("execution_error.txt","").strip()
            if err: errors.append(number)
            ev=entry.get("evaluation.json",{})
            if first_contact is None and ev.get("robot_drawer_contact_seen"): first_contact=number
            if first_closed is None and "final_opening_m" in ev and abs(ev["final_opening_m"])<=0.005: first_closed=number
            if "native_prediction.json" not in entry: continue
            value=entry["native_prediction.json"]["prediction"].strip(); values.append(value)
            obs=entry["observation.json"]; direction=parse(value)[1]
            basis=np.array(obs["tcp_world"])[:3,:3]
            world=basis @ direction[:3]
            world_cm=world * (direction[3]/np.linalg.norm(world)) if np.linalg.norm(world)>0 else np.zeros(3)
            steps.append(dict(world_x_cmd_cm=world_cm[0],world_y_cmd_cm=world_cm[1],world_z_cmd_cm=world_cm[2],case=case,step=number,prediction=value,execution_error=err,
                              opening_cm=round(100*ev["final_opening_m"],4) if "final_opening_m" in ev else None,
                              contact_seen=ev.get("robot_drawer_contact_seen"),success=ev.get("success")))
        result=json.loads((archive.parent/"result.json").read_text())
        cases[case]=dict(**stats(values),success=result["success"],first=values[0] if values else None,last=values[-1] if values else None,
                         first_contact_step=first_contact,first_closed_step=first_closed,execution_error_steps=errors,
                         result=result)
        if telemetry:
            t0=telemetry[0]["time"]
            contact=next((r for r in telemetry if max(r["finger_contact_N"])>0.1),None)
            closed=next((r for r in telemetry if abs(r["drawer_opening_m"])<=0.005),None)
            later=[abs(r["drawer_opening_m"])*100 for r in telemetry
                   if closed and contact and closed["time"]<=r["time"]<=contact["time"]]
            cases[case]["telemetry"]=dict(samples=len(telemetry),
                first_closed_elapsed_sim_s=closed["time"]-t0 if closed else None,
                first_finger_contact_elapsed_sim_s=contact["time"]-t0 if contact else None,
                opening_at_first_contact_cm=contact["drawer_opening_m"]*100 if contact else None,
                max_abs_opening_between_first_closed_and_contact_cm=max(later) if later else None)
    return cases,steps


def inspect_libero(previous):
    episodes=[]; values=[]; first=[]; errors=0
    for filename in sorted(previous.glob("seeds/seed_*/libero_spatial/task_*/rollout_*/steps.jsonl.gz")):
        episode=[]; parse_errors=0
        with gzip.open(filename,"rt") as f:
            for line in f:
                row=json.loads(line)
                parse_errors+=bool(row.get("parse_error"))
                episode.append(row["model"]["prediction"].strip())
        if episode: first.append(episode[0])
        values.extend(episode);errors+=parse_errors
        episodes.append(dict(seed=int(filename.parents[3].name.split("_")[1]),task=int(filename.parents[1].name.split("_")[1]),
                             state=int(filename.parent.name.split("_")[-1]),steps=len(episode),parse_errors=parse_errors))
    assert len(episodes)==480 and len(set((r['seed'],r['task'],r['state']) for r in episodes))==480
    return dict(episodes=len(episodes),parse_errors=errors,all=stats(values),first=stats(first)),episodes


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for arg in ("root","previous","out"):p.add_argument(arg,type=Path)
    args=p.parse_args(); out=args.out; out.mkdir(parents=True,exist_ok=True)
    training,examples=read_targets(args.root)
    tracks=read_joints(args.root,examples)
    write_csv(out/"training_drawer_joints.csv",tracks)
    prev,steps=inspect_isaac(args.previous); write_csv(out/"isaac_predictions.csv",steps)
    top=[r for r in tracks if "top_drawer" in r["task"] and r["drawer"]=="top"]
    joint=dict(demos=len(examples),tracks=len(tracks),frames=sum(r["frames"] for r in tracks if r["drawer"]=="top"),
               max_qpos_obs_error=max(r["qpos_observation_max_error"] for r in tracks),
               opened_then_near_closed=sum(r["ten_cm_then_half_cm"] for r in tracks),
               official_open_then_closed=sum(r["official_open_then_closed"] for r in tracks),top_drawer_task={
                   k:[min(r[k] for r in top),max(r[k] for r in top)] for k in ("start_cm","end_cm","min_cm","max_closing_travel_cm")})
    libero,episodes=inspect_libero(args.previous); write_csv(out/"libero_episode_counts.csv",episodes)
    pooled=stats([r["prediction"] for r in steps]); first=stats([r["prediction"] for r in steps if r["step"]==1])
    (out/"drawer_action_audit.json").write_text(json.dumps(dict(training=training,joints=joint,
        policy_source=str(args.previous),isaac=prev,isaac_pooled=pooled,isaac_first=first,libero=libero),indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    main()
