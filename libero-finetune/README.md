# Qwen3.5-0.8B on LIBERO

The [upstream EASG release](https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1/libero-finetune/checkpoints) provides LoRA checkpoints for four LIBERO suites. Copy the required upstream checkpoint into the corresponding local path before evaluation. Start with the [one-time setup](#one-time-setup), then choose a workflow:

- [Evaluate a bundled checkpoint](#evaluate-a-bundled-checkpoint) to run the policy in LIBERO. The checkpoints are included, so you can go straight to evaluation without downloading demonstrations.
- [Train and evaluate your own checkpoint](#train-and-evaluate-your-own-checkpoint) to fine-tune Qwen3.5-0.8B on a suite’s demonstrations and evaluate the resulting adapter.

## One-time setup

Run the commands from the `libero-finetune` directory in one Bash session on a Linux machine with an NVIDIA GPU. The driver must support the CUDA builds below. Headless simulation requires EGL. Evaluation uses both Conda environments: `easg-libero` runs the simulator and `easg-qwen` predicts actions.

Choose `libero_spatial`, `libero_goal`, `libero_object`, or `libero_10` for `SUITE`. The commands below clone the simulator source into `third_party/LIBERO` and download the base model into `models/`.

```bash
export SUITE=libero_spatial
conda create -n easg-libero python=3.11 pip -y
conda activate easg-libero
python -m pip install torch==2.7.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-sim.txt
export LIBERO_ROOT="$PWD/third_party/LIBERO"
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git "$LIBERO_ROOT"
git -C "$LIBERO_ROOT" checkout f78abd68ee283de9f9be3c8f7e2a9ad60246e95c
python -m pip install --no-deps -e "$LIBERO_ROOT"

conda create -n easg-qwen python=3.11 pip -y
conda activate easg-qwen
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -r requirements-model.txt
export MODEL_PYTHON="$(command -v python)"
export MODEL_PATH="$PWD/models/Qwen3.5-0.8B"
hf download Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17 --local-dir "$MODEL_PATH"
```

In a new shell, restore `SUITE`, `LIBERO_ROOT`, and `MODEL_PATH` from the project directory. Activate `easg-qwen` and run `export MODEL_PYTHON="$(command -v python)"` before switching to `easg-libero`.

## Evaluate a bundled checkpoint

```bash
conda activate easg-libero
python scripts/evaluate.py --benchmark "$SUITE"
```

The evaluator loads the checkpoint for the selected suite automatically. For example, `libero_10` uses `checkpoints/long/checkpoint`. By default it runs 16 episodes per task on one GPU, with up to 600 steps per episode. Add `--save-video` to record rollouts.

Results go to `EASG/output/models/<base model directory name>/<benchmark>/<UTC timestamp>/`. Each run has a `task_XX_*/` directory for each evaluated task and records the adapter path in `run_config.json`. Pass `--output-dir` to choose the exact run directory. Open its `summary.json` to check `num_tasks_completed`, `worker_failures`, and `overall_success_rate`.

## Train and evaluate your own checkpoint

### 1. Prepare the demonstrations

Download the HDF5 demonstrations for your suite. LIBERO distributes `libero_10` in the `libero_100` archive. If prompted to customize the dataset directory, enter `n` to use the default.

```bash
conda activate easg-libero
DOWNLOAD_SUITE="$SUITE"
if [[ "$SUITE" == libero_10 ]]; then DOWNLOAD_SUITE=libero_100; fi
python "$LIBERO_ROOT/benchmark_scripts/download_libero_datasets.py" \
  --datasets "$DOWNLOAD_SUITE" --download-dir "$LIBERO_ROOT/libero/datasets"
```

If you already have demonstrations, start here and set `DEMO_DIR` to the directory containing the suite’s `.hdf5` files. Convert the data and validate the sample manifest and images:

```bash
conda activate easg-libero
DEMO_DIR="$LIBERO_ROOT/libero/datasets/$SUITE"
export DATA_ROOT="$PWD/data/training_data/$SUITE"

python scripts/convert_libero_hdf5.py --input-dir "$DEMO_DIR" --output-dir "$DATA_ROOT"
python scripts/validate_dataset.py "$DATA_ROOT"
```

#### Single-step JEV wrist-optical labels for Spatial

The JEV variant uses the same two RGB images, measured world-frame proprioception, task state and gripper labels as the Frame Spatial run. At observation `t`, it expresses Frame's original OSC command at `t+1` in the current wrist camera's optical axes (right, down, forward). Translation is in centimetres and rotation is a right-handed axis-angle vector in degrees. The final observation of each demonstration keeps Frame's terminal no-op and last gripper command. See the [model prompt](prompt_jev_wrist1.txt).

Run from `libero-finetune/` in the simulation environment with NumPy, SciPy, h5py and Pillow. Point `DATA_ROOT` at the complete converted Frame Spatial directory and `DEMO_DIR` at its original HDF5 files.

```bash
JEV_DIR="$(dirname "$DATA_ROOT")/libero_spatial_jev_wrist1"
python scripts/build_jev_wrist1.py --frame-dir "$DATA_ROOT" --hdf5-dir "$DEMO_DIR" --output-dir "$JEV_DIR"
python scripts/validate_dataset.py "$JEV_DIR" --skip-image-decode
python scripts/verify_jev_wrist1.py "$JEV_DIR" --hdf5-dir "$DEMO_DIR"
```

The builder writes a new directory atomically, with relative image paths, a copy of the prompt, and input/output JSONL checksums in `dataset.json`. Images share storage with Frame through hard links on the same filesystem. Treat the pixels as immutable. On a different filesystem the builder copies the images. The verifier decodes every PNG and compares its pixels to HDF5, then checks full-precision and text-quantized actions against the raw controller commands.

For the full Spatial release, the Frame source used by both December 25 training runs has SHA-256 `5d8c8774abb8e6af39032ae62da88141695ad93f37b70aaeb2d0863bcadb432a`. The wrist dataset contains 62,250 samples from 500 demonstrations across 10 tasks. Its JSONL SHA-256 for this build is `d3c113dd2824f24f578dd47a9e502fcbdaa119b2e06f34cc476ff638ac81085d`.

**Training compatibility.** The reproduction branch's `scripts/finetune.py` (SHA-256 `21ebf0845f6bbc0c702ef409f1a8c9e561e84e564464407161947d2826da0436`) and `recipes/libero_spatial.sh` (SHA-256 `d99f82e8c6ff7596e9ffa8cc7217d9df5912b5ce3b7ea1881fd46d3f884b67e1`) match both active Frame snapshots. For a matched training run, reuse the chosen run's launcher arguments and initialization, using `--train-file "$JEV_DIR/samples.jsonl" --image-root "$JEV_DIR"` and a fresh output directory. The generic reproduction launcher defaults to 70 epochs. For closed-loop evaluation, pass `--action-frame wrist-optical --adapter-path /path/to/jev/checkpoint` to `scripts/evaluate.py`. This selects the JEV prompt and rotates both predicted vectors using the wrist camera pose from the same observation before OSC normalization. Each step records the rotation and the command actually sent to the controller.

### 2. Train the adapter

Each suite’s recipe trains a new LoRA adapter on the pretrained base model with a learning rate of `5e-5`, 4 samples per GPU, and 2 gradient accumulation steps. The schedules are 70 epochs for Spatial/Goal, 80 for Object, and 75 for Long (`libero_10`).

```bash
conda activate easg-qwen
export OUTPUT_DIR="$PWD/outputs/$SUITE"
RECIPE="$SUITE" bash scripts/train.sh
```

The launcher uses the GPUs listed in `CUDA_VISIBLE_DEVICES` and defaults to GPU 0 when it is unset. To use a specific allocation, set the variable before launching training or keep the value supplied by your scheduler. Effective batch size is the number of GPUs × `PER_DEVICE_TRAIN_BATCH_SIZE` × `GRADIENT_ACCUMULATION_STEPS`.

### 3. Evaluate the trained adapter

Pass the training output directory to the evaluator so it loads your weights. To evaluate an intermediate checkpoint, use a path such as `$OUTPUT_DIR/checkpoint-500`.

```bash
conda activate easg-libero
python scripts/evaluate.py --benchmark "$SUITE" --adapter-path "$OUTPUT_DIR"
```

The run writes its own `summary.json` using the same directory layout and evaluation settings as the bundled checkpoint.
