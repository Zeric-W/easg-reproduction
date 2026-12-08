"""Run the two full Spatial recipes in order and resume interrupted stages."""
import json
import os
import subprocess
from datetime import datetime, timezone
from pathlib import Path

RUN = Path(__file__).resolve().parent
ROOT = RUN.parents[2]
GPUS = "1,3,4,5"
STAGES = ("libero-finetune", "libero-finetune-easg")


def event(message):
    print(datetime.now(timezone.utc).isoformat(), message, flush=True)


def completed(output):
    metadata = output / "finetune_metadata.json"
    if not metadata.exists():
        return False
    try:
        d = json.loads(metadata.read_text())
    except json.JSONDecodeError:
        return False
    return (d.get("status") == "completed" and d["global_step"] > 0
            and d["script_args"]["num_train_epochs"] == 70
            and d["script_args"]["max_steps"] == -1
            and (output / "adapter_config.json").is_file()
            and (output / "adapter_model.safetensors").is_file()
            and (output / "adapter_model.safetensors").stat().st_size > 0)


def resume_checkpoint(output):
    candidates = [p for p in output.glob("checkpoint-*") if p.name[11:].isdigit()]
    for p in sorted(candidates, key=lambda path: int(path.name[11:]), reverse=True):
        files = ["optimizer.pt", "scheduler.pt", "trainer_state.json", "adapter_config.json",
                 "adapter_model.safetensors", "finetune_metadata.json"]
        files += [f"rng_state_{i}.pth" for i in range(len(GPUS.split(",")))]
        if all((p / f).is_file() and (p / f).stat().st_size > 0 for f in files):
            try:
                if json.loads((p / "trainer_state.json").read_text())["global_step"] == int(p.name[11:]):
                    return p
            except (ValueError, KeyError):
                pass
    return None


def run_stage(name):
    project = ROOT / name
    output = project / "outputs/libero_spatial_lora70"
    if completed(output):
        event(f"{name} already completed")
        return
    env = dict(os.environ)
    env.update(
        SUITE="libero_spatial", RECIPE="libero_spatial", WRIST_VIEW="raw",
        CUDA_DEVICE_ORDER="PCI_BUS_ID", CUDA_VISIBLE_DEVICES=GPUS,
        PYTHON_BIN=str(ROOT / "output/.libero-model-fast/bin/python"),
        MODEL_PATH=str(ROOT / "output/setup/Qwen3.5-0.8B"),
        DATA_ROOT=str(project / "data/training_data/libero_spatial"), OUTPUT_DIR=str(output),
        ADAPTER_PATH="", INIT_ADAPTER_FROM="", RESUME_FROM_CHECKPOINT="",
        NUM_TRAIN_EPOCHS="70", MAX_STEPS="-1", PER_DEVICE_TRAIN_BATCH_SIZE="4",
        GRADIENT_ACCUMULATION_STEPS="2", ANSWER_ONLY_LOGITS="true", CHANNELS_LAST_VISION_PATCHES="true",
        LOGGING_STEPS="5", SAVE_STEPS="100", SAVE_TOTAL_LIMIT="2", DATALOADER_NUM_WORKERS="3",
        OMP_NUM_THREADS="2", MKL_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
        PYTHONUNBUFFERED="1", TOKENIZERS_PARALLELISM="false", HF_HUB_OFFLINE="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
    )
    checkpoint = resume_checkpoint(output)
    if checkpoint is not None:
        env["RESUME_FROM_CHECKPOINT"] = str(checkpoint)
    event(f"starting {name} on GPUs {GPUS} from {checkpoint or 'base weights'}")
    with (RUN / (name + ".log")).open("a") as log:
        log.write(f"\n{datetime.now(timezone.utc).isoformat()} start, resume={checkpoint}\n")
        log.flush()
        subprocess.run(["/bin/bash", "scripts/train.sh"], cwd=project, env=env,
                       stdout=log, stderr=subprocess.STDOUT, check=True)
    if not completed(output):
        raise RuntimeError(f"Training exited without completed adapter metadata in {output}")
    event(f"completed {name}")


if __name__ == "__main__":
    for stage in STAGES:
        run_stage(stage)
    event("both 70-epoch stages completed")
