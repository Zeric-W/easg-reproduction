"""Run the single-node matched-batch ablation, or resume its own last full checkpoint."""
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
FINAL = 34090
MODE = "tcp-compass-two"
RANKS = 8


def read(path):
    return json.loads(path.read_text())


def latest():
    for ck in sorted((ROOT / "training").glob("checkpoint-*"), key=lambda p: int(p.name[11:]), reverse=True):
        files = ["optimizer.pt", "scheduler.pt", "adapter_model.safetensors", "adapter_config.json", "finetune_metadata.json",
                 "trainer_state.json", *[f"rng_state_{rank}.pth" for rank in range(RANKS)]]
        if all((ck / f).is_file() and (ck / f).stat().st_size > 0 for f in files):
            try:
                state = read(ck / "trainer_state.json")
                view = read(ck / "finetune_metadata.json")["wrist_view"]
            except (OSError, ValueError, KeyError):
                continue
            if state.get("global_step") == int(ck.name[11:]) and state.get("max_steps") == FINAL and view == MODE:
                return ck
    return None


def main():
    os.chdir(ROOT)
    done = ROOT / "final.ready"
    if done.exists():
        return
    ck = latest()
    root_meta = ROOT / "training/finetune_metadata.json"
    if not (ck and int(ck.name[11:]) == FINAL and root_meta.exists() and read(root_meta)["status"] == "completed"):
        busy = subprocess.check_output(["nvidia-smi","--query-compute-apps=pid","--format=csv,noheader,nounits"],text=True)
        if busy.strip():
            raise RuntimeError("The training node has active GPU processes. Retry when idle.")
        with (ROOT/"logs/node0.log").open("a") as log:
            subprocess.run(["bash", "node.sh", *([str(ck)] if ck else [])], check=True, stdout=log, stderr=subprocess.STDOUT)
    ck = latest()
    assert ck and read(ck/"trainer_state.json")["epoch"] == 70 and int(ck.name[11:]) == FINAL
    assert read(root_meta)["status"] == "completed" and read(root_meta)["wrist_view"] == MODE
    done.write_text(ck.name+"\n")


if __name__ == "__main__":
    main()
