"""Wait for the final C checkpoint, evaluate both simulators, and publish verified local results."""
import argparse
import csv
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from datetime import datetime, timezone

from historical import compare
from isaac_cases import CASES
from train import current_checkpoint, FINAL_STEP, MODE

HERE = Path(__file__).resolve().parent
from view_settings import VIEWS
SEEDS = (7, 107, 207)
OPTIONS = dict(pair for lane in CASES for pair in lane)


def utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    temp.replace(path)


def sha(path):
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def mark(run, stage, **info):
    record = dict(utc=utc(), stage=stage, **info)
    write(run / "status.json", record)
    print(json.dumps(record), flush=True)


def stop(process):
    if process.poll() is None:
        try:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        except ProcessLookupError:
            process.wait()


def wait_checkpoint(run, target, ranks):
    folder = run / "training"
    ckpt = folder / f"checkpoint-{target}"
    mark(run, "waiting_for_final_checkpoint", target_step=target)
    while True:
        try:
            meta = read(folder / "finetune_metadata.json")
        except (FileNotFoundError, json.JSONDecodeError):
            meta = {}
        if meta.get("status") == "completed":
            if (meta["global_step"] != target or meta["wrist_view"] != MODE
                    or current_checkpoint(folder, ranks) != ckpt
                    or read(ckpt / "trainer_state.json")["epoch"] != 70):
                raise RuntimeError("Final checkpoint metadata or optimizer state is inconsistent")
            break
        time.sleep(30)
    digest = sha(ckpt / "adapter_model.safetensors")
    if sha(folder / "adapter_model.safetensors") != digest:
        raise RuntimeError("Exported adapter differs from final checkpoint")
    write(run / "checkpoint.json", dict(step=target, wrist_view=MODE, path=str(ckpt), sha256=digest))
    return ckpt, digest


def models(socket):
    response = subprocess.run(["curl", "-sf", "--max-time", "3", "--unix-socket", socket,
                               "http://localhost/v1/models"], capture_output=True)
    return [obj["id"] for obj in json.loads(response.stdout)["data"]] if response.returncode == 0 else []


@contextmanager
def serve(root, run, scratch, gpu, env, tag="model"):
    logfile = run / f"{tag}.log"
    if logfile.exists():
        logfile.rename(run / f"{tag}-{time.time_ns()}.log")
    process = subprocess.Popen(["bash", HERE / "serve.sh", run, scratch, str(gpu), tag],
                               cwd=root, env=env, start_new_session=True)
    socket = scratch / (tag + ".sock")
    try:
        deadline = time.monotonic() + 600
        while env["EASG_POLICY_MODEL"] not in models(socket):
            if process.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError(f"Inference engine unavailable, see {logfile}")
            time.sleep(3)
        yield socket, process
    finally:
        stop(process)


def warm(root, run, socket, env):
    # Use the identical regex, alphabet, images and greedy decoding as the scored path.
    cmd = [root / "output/.libero-sim/bin/python", HERE / "warm.py", run, socket]
    subprocess.run(cmd, cwd=root, env=env, check=True, timeout=240)


def isaac_case(root, run, scratch, socket, gpu, env, case):
    output = run / "isaac" / case
    output.mkdir(exist_ok=True, parents=True)
    if (output / "verified.json").exists():
        return read(output / "verified.json")
    local = scratch / case
    local.mkdir()
    command = [root / "python.sh", HERE / "native_trial.py", "--headless", "--gpu", str(gpu), "--output", local,
               "--provider", "local", "--local-socket", socket, "--model", env["EASG_POLICY_MODEL"], "--max-tokens", "128",
               "--chat-connection-mode", "separate", "--max-task-steps", "1000000", "--wall-seconds", "480",
               *OPTIONS[case]]
    with (output / "isaac.log").open("a") as log:
        started = time.monotonic()
        child = subprocess.Popen(command, cwd=root, env=dict(env, EASG_TRIAL_START_MONOTONIC=str(started)),
                                 stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            if child.wait(timeout=565):
                raise RuntimeError(f"{case} failed, see {log.name}")
        finally:
            stop(child)
    timing = read(local / "trial_timing.json")
    result = read(local / "result.json")
    cfg = read(local / "run_config.json")
    if (cfg["model"] != env["EASG_POLICY_MODEL"] or cfg["adapter_sha256"] != env["EASG_ADAPTER_SHA256"]
            or cfg["policy_input_views"] != VIEWS or timing["wall_time_limit_s"] != 480
            or result["success"] != timing["success"]):
        raise RuntimeError(f"Unexpected evaluation settings or success mismatch for {case}")
    responses = list(local.glob("step_*/native_prediction.json"))
    timed_out = timing["termination_reason"] == "wall_time_limit"
    difference = len(responses) - timing["model_responses"]
    if difference not in ((0, 1) if timed_out else (0,)) or (not responses and not timed_out):
        raise RuntimeError(f"Incomplete model response log for {case}")
    for prediction in responses:
        parent = prediction.parent
        names = [v + "_policy.png" for v in VIEWS]
        paths = read(parent / "context.json")["current"]["images"]
        if [Path(p).name for p in paths] != names or not all((parent / n).is_file() for n in names):
            raise RuntimeError(f"Missing policy inputs in {parent}")
    rec = dict(case=case, checkpoint_sha256=env["EASG_ADAPTER_SHA256"], **timing,
               process_wall_s_including_shutdown=time.monotonic()-started, renderer_gpu=gpu)
    write(local / "process.json", rec)
    # Keep all model inputs, actions, physics and video. Original acquisition RGB/depth are much larger.
    archive = output / "trial.tar.zst"
    part = archive.with_suffix(".zst.partial")
    excludes = ["depth_m.npy", "external.png", "wrist.png", "wrist_tcp.png"]
    subprocess.run(["tar", "--zstd", "-cf", part, *["--exclude=" + n for n in excludes], "-C", local, "."],
                   check=True, env=env)
    subprocess.run(["zstd", "-qt", part], check=True, env=env)
    part.replace(archive)
    for name in ("run_config.json", "trial_timing.json", "result.json", "process.json"):
        shutil.copy2(local / name, output / name)
    if MODE == "tcp-compass-two":
        shutil.copy2(local / "execution.mp4", output / "execution.mp4")
    rec["archive_sha256"] = sha(archive)
    write(output / "verified.json", rec)
    shutil.rmtree(local)
    return rec


def episode_files(run, seed):
    return sorted((run / "seeds" / f"seed_{seed}" / "libero_spatial").glob("task_*/rollout_*/summary.json"))


def seed_job(root, run, socket, engine, gpus, env, seed, lanes=None):
    logs = run / "libero_logs"
    logs.mkdir(exist_ok=True)
    states_per_task = 16
    count_goal = 10 * states_per_task
    if len(episode_files(run, seed)) < count_goal:
        with ExitStack() as stack:
            workers = []
            for lane, gpu in enumerate(lanes if lanes is not None else gpus * 2):
                log = stack.enter_context((logs / f"seed-{seed}-lane-{lane}.log").open("a"))
                cmd = [root / "output/.libero-sim/bin/python", HERE / "libero_worker.py",
                       run, socket, str(gpu), str(lane), str(seed)]
                proc = subprocess.Popen(cmd, env=env, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                                        start_new_session=True)
                stack.callback(stop, proc)
                workers.append(proc)
            last, changed = -1, time.monotonic()
            while any(proc.poll() is None for proc in workers):
                count = len(episode_files(run, seed))
                if count != last:
                    last, changed = count, time.monotonic()
                    write(logs / f"seed-{seed}-progress.json", dict(utc=utc(), seed=seed, finished=count, total=count_goal))
                if engine.poll() is not None or time.monotonic() - changed > 1800:
                    raise RuntimeError(f"Stalled LIBERO seed {seed}")
                time.sleep(5)
    paths = episode_files(run, seed)
    expected = {(task, state) for task in range(10) for state in range(states_per_task)}
    rows = []
    for path in paths:
        obj = read(path)
        task = int(path.parent.parent.name.split("_")[1])
        ep = obj["episode_index"]
        if ep != obj["init_state_index"] or (task, ep) not in expected:
            raise RuntimeError(f"Unexpected or duplicated episode {path}")
        expected.remove((task, ep))
        raw = path.parent / "steps.jsonl"
        packed = path.parent / "steps.jsonl.gz"
        if raw.exists():
            tmp = packed.with_suffix(".gz.partial")
            with raw.open("rb") as f, gzip.open(tmp, "wb", compresslevel=2) as out:
                shutil.copyfileobj(f, out)
            tmp.replace(packed)
        with gzip.open(packed, "rb") as f:
            steps = sum(1 for line in f if line.strip())
        if steps > 600 or (steps == 0 and obj["stop_reason"] != "initial_success"):
            raise RuntimeError(f"Invalid episode length {steps} for {path}")
        obj["steps_log"] = str(packed)
        write(path, obj)
        raw.unlink(missing_ok=True)
        rows.append(dict(seed=seed, task=task, state=ep, success=obj["success"], steps=steps,
                         stop_reason=obj["stop_reason"], elapsed_s=obj["elapsed_s"]))
    if expected:
        raise RuntimeError(f"Missing {len(expected)} episodes for seed {seed}")
    return rows


def tally(rows):
    return dict(successes=sum(bool(row["success"]) for row in rows), total=len(rows))


def evaluate(root, run, allowed):
    if (run / "complete.json").is_file():
        return
    config_path = run / "protocol/eval_contract.json"
    config = read(config_path) if config_path.exists() else {}
    target = config.get("target_step", FINAL_STEP)
    ckpt, digest = wait_checkpoint(run, target, config.get("ranks",4))
    base = root / "output/setup/Qwen3.5-0.8B"
    env = dict(os.environ, EASG_WRIST_VIEW=MODE, EASG_ADAPTER_SHA256=digest, EASG_POLICY_MODEL=f"Qwen3.5-0.8B-{MODE}-step{target}",
               EASG_CHECKPOINT_STEP=str(target),
               CUDA_DEVICE_ORDER="PCI_BUS_ID", HF_HUB_OFFLINE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", PYTHONUNBUFFERED="1", MUJOCO_GL="egl", PYOPENGL_PLATFORM="egl",
               OMNI_KIT_ACCEPT_EULA="YES", PATH="/home/dex/miniconda3/bin:" + os.environ["PATH"])
    query = subprocess.check_output(["nvidia-smi", "--query-gpu=index,memory.free",
                                     "--format=csv,noheader,nounits"], text=True)
    free = {int(g): int(m) for g, m in (line.split(",") for line in query.splitlines())}
    gpus = sorted([g for g in allowed if free.get(g, 0) > 12000], key=free.get, reverse=True)
    if not gpus:
        raise RuntimeError("Allocated GPUs are busy, retry later")
    with tempfile.TemporaryDirectory(prefix="easg-c3-", dir="/dev/shm") as tmp:
        scratch = Path(tmp)
        env["EASG_MERGED_MODEL"] = str(scratch / "merged")
        mark(run, "merging", adapter_sha256=digest, gpus=gpus)
        with (run / "merge.log").open("a") as log:
            subprocess.run([root / "output/.libero-model-fast/bin/python", HERE / "merge.py", base,
                            ckpt, env["EASG_MERGED_MODEL"]], env=env, check=True,
                           stdout=log, stderr=subprocess.STDOUT)
        merge = read(scratch / "merge_verified.json")
        if (merge["adapter_sha256"] != digest or merge["merged_lora_modules"] != 128
                or merge["vision_modules"] != 50 or not merge["changed_tensor_elements"]):
            raise RuntimeError("Invalid merge provenance")
        write(run / "verification/merge.json", merge)
        def isaac_suite(server, gpu):
            socket, _ = server
            warm(root, run, socket, env)
            trials = []
            (run / "isaac").mkdir(exist_ok=True)
            for case in OPTIONS:
                write(run / "isaac/progress.json", dict(utc=utc(), case=case, completed=len(trials), total=len(OPTIONS)))
                trials.append(isaac_case(root, run, scratch, socket, gpu, env, case))
            write(run / "isaac/summary.json", dict(**tally(trials), trials=trials))
            return trials

        with ExitStack() as stack:
            count = min(len(gpus), config.get("engines", 1))
            servers = [stack.enter_context(serve(root, run, scratch, gpu, env, tag=f"model{gpu}")) for gpu in gpus[:count]]
            mark(run, "closed_loop_evaluation", gpus=gpus[:count], isaac_cases=8, libero_episodes=480)
            rows = []
            if count == 1:
                isaac = isaac_suite(servers[0], gpus[-1])
                for seed in SEEDS:
                    rows.extend(seed_job(root, run, *servers[0], gpus, env, seed))
            else:
                # One warm engine exclusively handles wall-clock-limited Isaac trials.
                with ThreadPoolExecutor(count) as pool:
                    side = pool.submit(isaac_suite, servers[-1], gpus[count-1])
                    for offset in range(0, len(SEEDS), count-1):
                        jobs = []
                        for i, seed in enumerate(SEEDS[offset:offset+count-1]):
                            gpu = gpus[i]
                            jobs.append(pool.submit(seed_job, root, run, *servers[i], [gpu], env, seed, [gpu]*10))
                        for job in jobs:
                            rows.extend(job.result())
                    isaac = side.result()
    with (run / "libero_episodes.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    by_task = {task: tally([r for r in rows if r["task"] == task]) for task in range(10)}
    by_seed = {s: tally([r for r in rows if r["seed"] == s]) for s in SEEDS}
    summary = dict(**tally(rows), by_task=by_task, by_seed=by_seed)
    write(run / "libero_summary.json", summary)
    title = "# 外部原图＋修正坐标轴腕图闭环评测" if MODE == "tcp-compass-two" else "# C 组三图 TCP 闭环评测"
    report = [title, "", f"最终权重 step {target}，SHA-256 `{digest}`。", "",
              f"LIBERO-Spatial 共 {summary['successes']}/480 成功，成功率 {summary['successes']/480:.1%}。",
              "", "| 种子 | 成功 / 总数 |", "|---|---|"]
    report.extend(f"| {s} | {v['successes']} / {v['total']} |" for s, v in by_seed.items())
    report += ["","| LIBERO 任务 ID | 成功 / 总数 |","|---|---|"]
    report.extend(f"| {t} | {v['successes']} / {v['total']} |" for t, v in by_task.items())
    report += ["",f"Isaac 共 {tally(isaac)['successes']}/8 成功，每个任务一次。","",
               "| Isaac 任务 | 成功 | 实际用时（秒） | 仿真用时（秒） | 结束原因 |","|---|---|---:|---:|---|"]
    report.extend(f"| {r['case']} | {r['success']} | {r['elapsed_wall_s']:.1f} | {r['elapsed_sim_s']:.1f} | {r['termination_reason']} |" for r in isaac)
    if MODE == "tcp-compass-two":
        from paired_compass import comparison
        report.extend(comparison(run, rows, isaac))
    else:
        paired = compare(root, run, rows, isaac)
        write(run / "paired_tcp_summary.json", paired)
        report += ["", "## 与上轮同为 70 个 epoch 的双图 TCP 对照", "",
                   f"LIBERO 相同种子、任务和初态下，双图和三图均成功 {paired['both']} 局，"
                   f"仅双图成功 {paired['two_only']} 局，仅三图成功 {paired['three_only']} 局，"
                   f"均失败 {paired['neither']} 局。成功率变化 {paired['delta_percentage_points']:+.2f} 个百分点。",
                   "", f"Isaac 历史双图 {sum(paired['isaac_two_image'].values())}/8，本轮三图 {sum(paired['isaac_three_image'].values())}/8。"
                   "每个任务各测一次。三图方案同时引入坐标标记、第三个图像槽位及对应的提示文字，差值衡量整套方案的效果。"]
        if config.get("global_batch") and config["global_batch"] != 32:
            report.append(f"两组均完整训练 70 个 epoch。本轮全局 batch {config['global_batch']}，共 {target:,} 次更新；历史双图全局 batch 32，共 136,220 次更新。图像和训练批量同时变化，差值包含两者影响。")
    (run / "RESULTS.md").write_text("\n".join(report) + "\n")
    done = dict(utc=utc(), checkpoint_sha256=digest, libero=tally(rows), isaac=tally(isaac))
    write(run / "complete.json", done)
    mark(run, "complete", **{k: v for k,v in done.items() if k != "utc"})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", type=int, nargs="+", required=True)
    args = parser.parse_args()
    with (args.run / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            evaluate(args.root.resolve(), args.run.resolve(), args.gpus)
        except Exception as error:
            mark(args.run, "retry_pending", error=repr(error))
            raise
