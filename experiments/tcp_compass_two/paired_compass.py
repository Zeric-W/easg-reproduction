"""Pair both compass experiments by seed, task and initial state."""
import csv
import json
import subprocess
from pathlib import Path


def comparison(run, rows, trials):
    prior = run.parent / "libero_spatial_tcp_compass_three_a800_20261208"
    with (prior/"libero_episodes.csv").open() as f:
        baseline = {}
        for r in csv.DictReader(f):
            key = tuple(int(r[k]) for k in ("seed","task","state"))
            assert key not in baseline and r["success"] in ("True","False")
            baseline[key] = r["success"] == "True"
    pairs=[]
    for r in rows:
        key=tuple(r[k] for k in ("seed","task","state"))
        pairs.append(dict(seed=key[0],task=key[1],state=key[2],two=r["success"],three=baseline.pop(key)))
    assert not baseline and len(pairs)==480
    with (run/"paired_compass_episodes.csv").open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(pairs[0]));w.writeheader();w.writerows(pairs)
    def count(two,three):
        return sum(p["two"]==two and p["three"]==three for p in pairs)
    old={r["case"]:r["success"] for r in json.loads((prior/"isaac/summary.json").read_text())["trials"]}
    now={r["case"]:r["success"] for r in trials}
    assert len(old)==8 and old.keys()==now.keys()
    wins=count(True,False); losses=count(False,True)
    summary=dict(baseline=str(prior),both=count(True,True),neither=count(False,False),two_only=wins,
                 three_only=losses,delta_pp=100*(wins-losses)/480,isaac_two=now,isaac_three=old)
    (run/"paired_compass_summary.json").write_text(json.dumps(summary,indent=2)+"\n")
    report=["","## 与同批量三图实验的配对对照","",
        f"两组均为 70 epoch、全局 batch 128、34,090 次更新。双图组采用 8 张 A800、梯度累积 2，三图组采用 16 张 A800、梯度累积 1。",
        f"480 局中两组均成功 {summary['both']} 局，仅双图成功 {wins} 局，仅三图成功 {losses} 局，均失败 {summary['neither']} 局。双图减三图为 {summary['delta_pp']:+.2f} 个百分点。",
        f"Isaac 双图 {sum(now.values())}/8，三图 {sum(old.values())}/8，每种设置每任务仅 1 局。","","## 视频",""]
    report.extend(f"- [{case}](isaac/{case}/execution.mp4)" for case in now)
    report.extend(f"- [LIBERO {p.parents[1].name}]({p.relative_to(run)})" for p in sorted(run.glob("seeds/seed_7/*/task_*/rollout_000_state_000/rollout.mp4")))
    script=Path(__file__).with_name("policy_pair_audit.py")
    runtime=run.parents[3]/"output/.libero-sim/bin/python"
    subprocess.run([runtime,script,prior,run],check=True)
    report += ["","## 动作方向与夹爪偏好","",(run/"audit/paired_policy.md").read_text()]
    return report
