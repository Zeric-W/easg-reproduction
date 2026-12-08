"""Merge the Thinking records into the existing EASG comparison table."""
import csv
import os
from pathlib import Path
import tempfile
from build_tables import HERE, RUNS, read


def main():
    project=next(p for p in HERE.parents if (p/"script/run.py").is_file())
    target=project/"output/easg-model-comparison.csv"
    before=target.stat()
    with target.open(encoding="utf-8-sig",newline="") as f:
        reader=csv.DictReader(f);fields=reader.fieldnames;old=list(reader)
    updated=[]
    for mode,dirname in RUNS.items():
        if mode=="off_1024":
            continue
        root=HERE.parent/dirname
        s=read(root/"summary.json")
        for row in s["trials"]:
            n=row["completed_replies"]
            req_sum=row["model_request_sum_s"]
            case=row["case"]
            result={"wall_time_limit":"实际用时达到8分钟","model_no_final_action":"未输出最终动作","success":"物理判定成功"}[row["stop"]]
            physical=root/row["physical_result"]; timing=root/row["timing_file"]
            data=["Qwen3.5-0.8B","0.8B","本地 vLLM BF16，无适配器，思考，单次上限 "+str(s["settings"]["max_new_tokens"]),
                  "Isaac Sim",row["task"],dirname,0,row["replies_with_final_text"],result,round(row["elapsed_wall_s"],3),
                  "启动每局 Isaac 进程至停止控制，含初始化与推理等待",round(row["simulation_s"],3),
                  "trial_timing.json 首次观测起的物理时钟",n,round(req_sum,3),round(req_sum/n,3) if n else "",
                  round(row["max_lift_cm"],6) if "banana" in case else "",
                  round(row["plate_percent"],5) if "banana" in case else "",
                  str(physical.relative_to(project)),str(timing.relative_to(project))]
            assert len(data)==len(fields)
            updated.append(dict(zip(fields,data)))
    paths={r[fields[-2]] for r in updated}
    rows=[r for r in old if r[fields[-2]] not in paths]+updated
    with tempfile.NamedTemporaryFile("w",dir=target.parent,encoding="utf-8-sig",newline="",delete=False) as f:
        tmp=Path(f.name)
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)
    if target.stat().st_mtime_ns!=before.st_mtime_ns:
        tmp.unlink()
        raise RuntimeError("Comparison table changed while merging; rerun to include its latest rows")
    os.chmod(tmp,before.st_mode & 0o777);os.replace(tmp,target)
    print("merged",len(updated),"records into",len(rows),"total rows")


if __name__=="__main__":
    main()
