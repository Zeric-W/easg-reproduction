# 恢复数据、训练与复评

从此 Git 仓库根目录运行命令。REPO 指当前代码目录。下文的 STAGE 指含 assets、manifests、reports、repository 和 SHA256SUMS 的交付目录。WORK 指空间充足的新工作目录。所有解压、训练、评测输出均使用新的目标路径。完整迁移用 rsync -aL 复制并在目的端校验，确保跨卷文件也被复制。

## 1. 验证并恢复训练输入

需要 Python 3.11+、GNU tar 和 zstd。将整个阶段目录放在一起后执行以下命令。

```bash
export REPO="$(pwd)"
export STAGE=/data/wjy/EASG-stage-20261208
export WORK=/path/to/new-easg-work
mkdir -p "$WORK"
python "$REPO/tools/verify_assets.py" "$STAGE"
python "$REPO/tools/restore_training.py" "$STAGE" "$WORK/sft"
```

恢复工具先核对压缩包 SHA，再核对两个 manifests 和全部共享图像，在全新目录创建 frame/images 与 tcp/images。样本 images 字段是分支内相对路径；source_hdf5 记录实验当时的绝对来源。仅恢复数据时可复制 assets/training/spatial-sft.tar.zst、SHA256SUMS、manifests/prepared.sha256 以及 repository/tools 中两个脚本。全包成员级再验证可给 verify_assets.py 增加 --deep。

从原始演示重建时，用 data 或 simulation 环境运行。下例使用单独的数据输出路径，避免覆盖快照。按需设置 SIM_PY，原机为 /data/wjy/EASG/output/.libero-sim/bin/python。

```bash
export SIM_PY=/path/to/libero-sim/bin/python
mkdir -p "$WORK/raw-input"
tar --zstd -xf "$STAGE/assets/training/spatial-raw.tar.zst" -C "$WORK/raw-input"
(cd "$WORK/raw-input" && sha256sum -c "$STAGE/manifests/raw-hdf5.sha256")
for project in libero-finetune libero-finetune-easg; do
  "$SIM_PY" "$REPO/$project/scripts/convert_libero_hdf5.py" \
    --input-dir "$WORK/raw-input/raw/libero_spatial" --output-dir "$WORK/rebuilt/$project" \
    --alignment next --frame-stride 1 --image-format png
  "$SIM_PY" "$REPO/$project/scripts/validate_dataset.py" "$WORK/rebuilt/$project"
done
```

原始 HDF5 路径改变时，重新导出的来源字段也会改变，逐文件复刻可使用保存的 spatial-sft。重建语义可用 id、images 对应像素、answer、位姿、raw_libero_action 与对齐索引核对。全量训练集核对方法在 [audit_training.py](../output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/protocol/audit_training.py)。

## 2. 基座与训练

从来源表下载固定基座，设置 BASE 指向含 config、处理器、tokenizer 与权重的目录。原机训练 Python 为 /data/wjy/EASG/output/.libero-model-fast/bin/python。上游 requirements-model.txt 与实际环境版本有差别，优先参考本地环境指纹。Isaac、LIBERO 仿真、训练和 vLLM 分别使用各自的解释器。[版本表](../provenance/environments) · [来源表](SOURCES.md)

```bash
export BASE=/path/to/Qwen3.5-0.8B
export PYTHON_BIN=/path/to/training/bin/python
export CUDA_VISIBLE_DEVICES=0,1,2,3
bash "$REPO/recipes/train_spatial.sh" frame "$WORK/sft" "$BASE" "$WORK/train/frame"
bash "$REPO/recipes/train_spatial.sh" tcp "$WORK/sft" "$BASE" "$WORK/train/tcp"
```

在原机两次使用可见卡 1,3,4,5。封装调用各分支自己的 Spatial recipe 和 finetune.py。实际生产参数见 [Frame](../provenance/frame-training.json)、[TCP](../provenance/tcp-training.json)。2 步与 20 步试跑也各自有对应的 metadata。继续训练时用 RESUME_FROM_CHECKPOINT 指向含优化器、调度器和对应进程随机状态的同分支检查点；从头训练使用新目录。完整训练日志与逐项 loss 在阶段根目录 reports/training。

## 3. 恢复和使用本地权重

```bash
mkdir -p "$WORK/adapters"
tar --zstd -xf "$STAGE/assets/models/local-lora.tar.zst" -C "$WORK/adapters"
export BRANCH=tcp
export ADAPTER="$WORK/adapters/$BRANCH/lora70/checkpoint-136220"
export PROTOCOL="$REPO/output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220"
mkdir -p "$WORK/serve/$BRANCH"
"$PYTHON_BIN" "$PROTOCOL/$BRANCH/protocol/merge.py" \
  "$BASE" "$ADAPTER" "$WORK/serve/$BRANCH/merged"
```

merge.py 在 BF16 基座上加载显式提供的适配器、验证合并改变的张量并保存处理器。历史合并记录显示 128 个 LoRA 模块，其中 50 个涉及视觉。也可在 Transformers 中先加载 BASE，再调用 PeftModel.from_pretrained(base, ADAPTER)。adapter_config 内记录原训练机的 base 路径；在新机器上显式传入正确的基座即可。两个分支的训练输出与 prompt、动作语法、控制坐标必须配套。

## 4. 复查 LIBERO 和 Isaac

最快的核对方式是打开完整离线报告，按分支、任务和初态查逐局数据。要看全量步骤，在新目录解压对应 assets/evaluation/rollouts-分支.tar.zst，得到 分支/seeds/seed_编号、分支/easg、分支/easg_native、分支/verification。前两个 Isaac 接口键分别为 easg（三图）和 easg_native（训练双图）。同一分支的 480 份 steps.jsonl 及 16 段 Isaac 录像都在卷里。早期轨迹、失败运行、基线和对照另有各自的卷。

如需重新运行，先建一份可写的本仓库副本，将 scene-assets 解压到该副本根目录，将 libero-upstream 解压后以 output/setup/LIBERO-pinned 为环境代码路径，安装固定环境及场景依赖。原生 LIBERO 的直接 HF/PEFT 入口可用下面的每任务一局（共十局）检查模型加载、模拟器和动作回路，建议将 MODEL_PY 与 SIM_PY 设置为各自的环境。

```bash
export MODEL_PY="$PYTHON_BIN"
mkdir -p "$WORK/libero-env"
tar --zstd -xf "$STAGE/assets/evaluation/libero-upstream.tar.zst" -C "$WORK/libero-env"
"$SIM_PY" "$REPO/libero-finetune-easg/scripts/evaluate.py" \
  --model-path "$BASE" --adapter-path "$ADAPTER" --model-python "$MODEL_PY" \
  --libero-root "$WORK/libero-env/LIBERO" --benchmark libero_spatial \
  --episodes-per-task 1 --devices 0 --wrist-view raw --seed 7 --max-steps 600 \
  --output-dir "$WORK/hf-control"
```

复现主表使用留档的 vLLM 协议。每个分支有 serve.sh、Alphabet、训练 prompt、libero_policy.py、libero_worker.py、原三图和双图驱动。评测过程由 [stage.py](../output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/protocol/stage.py) 编排。历史调度脚本保留当时的绝对工作区、解释器、GPU 序号及 Unix socket 约定；异机重跑时将这些路径映射到新工作区，并将输出指向新的空目录。已有 summary.json 的回合会跳过。主表预算为 LIBERO 600 步、Isaac 每局实际时间 480 秒。单局 HF 与 vLLM 在历史相同输入上出现过解码分歧，应记录所用后端。

## 5. 重建图表和网页

阶段页只依赖同一交付目录中的数据与视频。Python 安装 markdown-it-py 后，用 python repository/visualization/stage_view.py STAGE 生成 reports/stage.html 及小型阅览包。成品可直接用浏览器打开。

等步对比的完整网页构建器在 [visualization/offline](../visualization/offline)。其输入是保留原层级的 EASG 工作树、两份展开的训练数据、原始各模型输出和配对试验目录。设置 EASG_ROOT 为原布局的工作树，EASG_REPORT_RUN 为配对试验目录，EASG_CJK_FONT 指向 NotoSansCJKsc-Regular.otf。先将 offline 源码复制到可写目录，再运行 build.py、pack.py。依赖 numpy、matplotlib、Pillow、fontTools、markdown-it-py、beautifulsoup4 和 markdownify。qa.py 接受生成的 site 目录，用 Playwright 的本地 Chromium（或 EASG_CHROMIUM 路径）检查离线交互和媒体。历史页面随包另附可直接使用的离线 ZIP。

## 12 月 9 日补充实验

本机 `EASG/output/models/Qwen3.5-0.8B/` 下有三个独立结果目录。

| 目录 | 内容 |
|---|---|
| `libero_spatial_tcp_compass_three_a800_20261208` | 三图组的最终 adapter、480 局 LIBERO、8 局 Isaac、8 段 Isaac 视频、逐步输入 token 核查 |
| `libero_spatial_tcp_compass_two_a800_20261209` | 修正双图组的最终 adapter、480 局 LIBERO、8 局 Isaac。每个 Isaac 任务有一段视频，LIBERO 另存种子 7、初态 0 的十个任务视频 |
| `libero_spatial_tcp_frame_136220_isaac_diagnosis_20261209` | 历史原始双图 checkpoint 的抽屉对照、固定帧换图和换指令、香蕉抓稳后的模型接手 |

每个训练目录下的 `training/checkpoint-34090/adapter_model.safetensors` 是最终 LoRA。`isaac/<任务>/execution.mp4` 可直接播放；双图组的十段 LIBERO 录像在 `seeds/seed_7/libero_spatial/task_*/rollout_000_state_000/rollout.mp4`。原始指标、逐步轨迹和完整协议分别在各实验目录的 `RESULTS.md`、`seeds/`、`isaac/` 和 `protocol/`。[最终权重的 SHA-256](../provenance/compass-20261209/results.json)

两组通用的准备及检查入口如下。设置 `ROOT` 为带有本地数据、仿真器和两个 Python 环境的 EASG 根目录，`RUN` 为本组独立的运行目录。三图选择 A800 配方；双图使用[单机八卡配方](../experiments/tcp_compass_two/README.md)。为复跑双图配对审计，按链接先生成三图基线的动作统计。

```bash
# 双图协议
python experiments/tcp_compass_two/prepare.py "$RUN"
# 三图协议在另一个 RUN 中准备
# python experiments/tcp_compass_three/prepare.py "$RUN" --a800
"$ROOT/output/.libero-model-fast/bin/python" "$RUN/protocol/check_training.py" "$ROOT" "$RUN"
(cd "$ROOT" && output/.libero-sim/bin/python "$RUN/protocol/check_inputs.py" libero "$ROOT" "$RUN")
(cd "$ROOT" && ./python.sh "$RUN/protocol/check_inputs.py" isaac "$ROOT" "$RUN")
```

评测器读取 `protocol/eval_contract.json` 选择图像模式、最终步数和进程数。最终 checkpoint 回传至 `RUN/training/` 后，运行 `python "$RUN/protocol/evaluate_run.py" "$ROOT" "$RUN" --gpus 1 4 5 6`；GPU 编号按机器调整。[双机训练脚本和参数](../experiments/tcp_compass_three/a800/README.md) · [诊断入口说明](../output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220_isaac_diagnosis_20261209/README.md)
