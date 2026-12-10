"""Freeze the executable C protocol and the common training code into the result directory."""
import argparse
import json
import shutil
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
SHARED = PROJECT / "output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/tcp/protocol"


def freeze(run):
    protocol = run / "protocol"
    suite = protocol / "suite"
    suite.mkdir(parents=True, exist_ok=True)
    for name in ("prompt.txt", "recipes", "scripts", "tests"):
        src = PROJECT / "libero-finetune-easg" / name
        if src.is_dir():
            shutil.copytree(src, suite / name, dirs_exist_ok=True, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(src, suite / name)
    for name in ("evaluate", "tcp_action", "wrist_view", "action_grammar"):
        dest = suite / (name + ".py")
        if not dest.exists():
            dest.symlink_to("scripts/" + dest.name)
    for source in (*HERE.glob("*.py"), HERE / "serve.sh", SHARED / "merge.py",
                   SHARED / "camera_ready.py", SHARED / "alphabet.json"):
        if source.name != "prepare.py":
            shutil.copy2(source, protocol / source.name)
    shutil.copy2(PROJECT / "output/setup/qwen35_08b_wall/suite.py", protocol / "isaac_cases.py")
    (run / "verification").mkdir(exist_ok=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--a800", action="store_true", help="Freeze the scored 16-GPU, global-batch-128 protocol")
    args = parser.parse_args()
    run = args.run.resolve()
    freeze(run)
    if args.a800:
        cluster = run / "protocol/cluster"
        cluster.mkdir(exist_ok=True)
        for name in ("cluster.py","collect.py","measure.py","node.sh","stage.sh","status_remote.py","unpack.sh"):
            shutil.copy2(HERE / "a800" / name, cluster / name)
        shutil.copy2(HERE / "a800/audit_libero_image_slots.py", run / "verification")
        config = dict(target_step=34090, ranks=16, epochs=70, global_batch=128, engines=4,
                      expected_dataset_rows=62250, wrist_view="tcp-compass-three")
        (run / "protocol/eval_contract.json").write_text(json.dumps(config, indent=2) + "\n")
