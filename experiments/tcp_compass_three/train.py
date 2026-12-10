"""Run or resume the 70-epoch three-image TCP experiment in an isolated run directory."""
from pathlib import Path
import argparse
import json
import os
import subprocess

from datetime import datetime, timezone

from view_settings import MODE
FINAL_STEP = 136220

def json_data(path):
    return json.loads(path.read_text())

def current_checkpoint(out, ranks=4):
    directories = sorted(out.glob("checkpoint-[0-9]*"), key=lambda p: int(p.name.split("-")[-1]), reverse=True)
    for folder in directories:
        required = ["optimizer.pt", "scheduler.pt", "adapter_model.safetensors", "adapter_config.json",
                    "finetune_metadata.json", "trainer_state.json", *[f"rng_state_{rank}.pth" for rank in range(ranks)]]
        if not all((folder / f).is_file() and (folder / f).stat().st_size for f in required):
            continue
        try:
            state = json_data(folder / "trainer_state.json")
            meta = json_data(folder / "finetune_metadata.json")
        except (OSError, ValueError):
            continue
        if state["global_step"] == int(folder.name.split("-")[-1]) and meta.get("wrist_view") == MODE:
            return folder
    return None

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="EASG installation with data and Python environments")
    parser.add_argument("run", type=Path)
    parser.add_argument("--gpus", required=True)
    args = parser.parse_args()
    root, run = args.root.resolve(), args.run.resolve()
    project = run / "protocol/suite"
    out = run / "training"
    out.mkdir(exist_ok=True, parents=True)
    latest = current_checkpoint(out)
    metadata = out / "finetune_metadata.json"
    if metadata.exists():
        entry = json_data(metadata)
        if (entry.get("status") == "completed" and entry["global_step"] == FINAL_STEP
                and entry["wrist_view"] == MODE and latest == out / f"checkpoint-{FINAL_STEP}"):
            return
    env = {**os.environ, "CUDA_DEVICE_ORDER":"PCI_BUS_ID", "CUDA_VISIBLE_DEVICES":args.gpus, "NUM_GPUS":"4",
           "PYTHON_BIN":str(root / "output/.libero-model-fast/bin/python"),
           "MODEL_PATH":str(root / "output/setup/Qwen3.5-0.8B"),
           "DATA_ROOT":str(root / "libero-finetune-easg/data/training_data/libero_spatial"),
           "OUTPUT_DIR":str(out), "SUITE":"libero_spatial", "RECIPE":"libero_spatial", "WRIST_VIEW":MODE,
           "NUM_TRAIN_EPOCHS":"70", "MAX_STEPS":"-1", "PER_DEVICE_TRAIN_BATCH_SIZE":"4",
           "GRADIENT_ACCUMULATION_STEPS":"2", "ANSWER_ONLY_LOGITS":"true", "CHANNELS_LAST_VISION_PATCHES":"true",
           "LOGGING_STEPS":"5", "SAVE_STEPS":"100", "SAVE_TOTAL_LIMIT":"2", "DATALOADER_NUM_WORKERS":"3",
           "OMP_NUM_THREADS":"2", "MKL_NUM_THREADS":"2", "OPENBLAS_NUM_THREADS":"1",
           "HF_HUB_OFFLINE":"1", "TOKENIZERS_PARALLELISM":"false", "PYTHONUNBUFFERED":"1",
           "PYTORCH_ALLOC_CONF":"expandable_segments:True", "RESUME_FROM_CHECKPOINT":str(latest or ""),
           "ADAPTER_PATH":"", "INIT_ADAPTER_FROM":""}
    print(datetime.now(timezone.utc).isoformat(), "training", MODE, "GPUs", args.gpus, "resume",latest,flush=True)
    subprocess.run(["bash", "scripts/train.sh"], cwd=project, env=env, check=True)
    state = json_data(metadata)
    if not (state["status"] == "completed" and state["global_step"] == FINAL_STEP
            and state["wrist_view"] == MODE and current_checkpoint(out) == out / f"checkpoint-{FINAL_STEP}"):
        raise RuntimeError("Training ended without a verified final three-view checkpoint")

if __name__ == "__main__":
    main()
