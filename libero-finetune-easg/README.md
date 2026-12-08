# Qwen3.5-0.8B 的 LIBERO TCP 动作微调

这套实现使用 EASG 论文式 (6)、(9)、(10) 的动作表示。每条样本包含当前观测下的 TCP 平移方向、距离（cm）、旋转轴、有符号角度（度），以及夹爪目标开度。示例为 `0|+0.60,-0.80,+0.00,+2.50|+0.00,+0.00,+1.00,-8.00|+1.00`。[EASG 论文](https://arxiv.org/html/2610.12832v1#S3.SS2)

同一份数据支持两种腕部输入。默认的 `raw` 使用两张 RGB 原图、当前手部位姿和夹爪观测，可以单独比较动作表示。`tcp-axes` 在第二张腕图上投影 TCP 原点与三根 2.5 cm 正轴，保留相同的样本、动作标签和图像数量。官方 Spatial HDF5 保存了 RGB 和相机标定，未保存腕部深度，因此这里的轴长表示固定的物理尺度。两组可以共享只读 HDF5、Python 环境、LIBERO 安装和基础模型。此目录包含自身的转换、验证、训练、评测代码，生成自己的图像、样本、adapter 和评测日志。

## 坐标与时序

- LIBERO 的 `obs/ee_ori` 是 `robot0_right_hand` 在基座/世界系中的旋转向量（rad）。作用点取 OSC 控制的 `grip_site`。按照 Panda 指关节方向，TCP 的 +X、+Y、+Z 分别对应 hand 的 +Y、−X、+Z。
- 先按 HDF5 的 OSC 控制器上下限缩放原始命令，再用**观测帧**的 TCP 旋转矩阵转置分别变换位移和旋转向量。在新坐标系中对它们进行方向与模长分解。旋转标签选绝对值最大分量为正的轴，平局按 XYZ 顺序，以角度符号保留旋转方向。所有连续标量显式带符号并保留两位小数。
- LIBERO 采集脚本先执行动作再保存图像。因此默认与官方转换一致，观测 `i` 监督动作 `i+1`，末帧为零运动并保持最后一次夹爪命令。距离舍入为零时方向取零，角度舍入为零时轴取 +Z。夹爪 1 表示张开，0 表示闭合。[LIBERO 采集脚本](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c/scripts/create_dataset.py)
- 转换按每条演示 MJCF 中腕相机的位姿、垂直视场角、TCP 位置以及图像翻转方式计算投影，像素坐标保存在 `metadata.wrist_tcp_pixels`（原点、X、Y、Z）。训练时按需绘制。评测从 checkpoint 的 `finetune_metadata.json` 读取腕图模式，并用当前仿真相机和 TCP 重算投影。
- 每个 rollout 步骤取当次观测，重新归一化模型输出方向和轴，乘上距离和有符号角度，转回基座系，再反解 OSC 缩放并限幅。格式损失和解码语法兼容 Qwen 的合并 token，例如 `,+` 和 `,-`。

## 转换、训练和评测

下面从本目录运行，展示本机已安装的环境。已有 `data/training_data/libero_spatial/dataset.json` 时，可以直接使用训练和评测命令。也可将路径换成独立安装的 LIBERO（版本 `f78abd68`）和 Qwen3.5-0.8B（版本 `2fc06364`）。环境依赖分别见 `requirements-sim.txt` 和 `requirements-model.txt`。[本次使用的原始 HDF5](https://huggingface.co/datasets/yifengzhu-hf/LIBERO-datasets/tree/f13aa24a3da8c43c7225569f28c562979fa0e35a/libero_spatial)

```bash
export SUITE=libero_spatial
export LIBERO_ROOT=/data/wjy/EASG/output/setup/LIBERO-pinned
export MODEL_PATH=/data/wjy/EASG/output/setup/Qwen3.5-0.8B
export MODEL_PYTHON=/data/wjy/EASG/output/.libero-model-fast/bin/python
SIM_PYTHON=/data/wjy/EASG/output/.libero-sim/bin/python
DEMO_DIR="/data/wjy/EASG/output/setup/libero-demos/$SUITE"
export DATA_ROOT="$PWD/data/training_data/$SUITE"

"$SIM_PYTHON" scripts/convert_libero_hdf5.py --input-dir "$DEMO_DIR" --output-dir "$DATA_ROOT"
"$SIM_PYTHON" scripts/validate_dataset.py "$DATA_ROOT"
RECIPE="$SUITE" PYTHON_BIN="$MODEL_PYTHON" WRIST_VIEW=raw bash scripts/train.sh
"$SIM_PYTHON" scripts/evaluate.py --benchmark "$SUITE" --adapter-path "outputs/$SUITE"

RECIPE="$SUITE" PYTHON_BIN="$MODEL_PYTHON" WRIST_VIEW=tcp-axes bash scripts/train.sh
"$SIM_PYTHON" scripts/evaluate.py --benchmark "$SUITE" --adapter-path "outputs/${SUITE}_tcp_axes"
```

训练入口读取 `CUDA_VISIBLE_DEVICES`。Spatial 配方为 70 epoch、每卡 batch 4、梯度累积 2、学习率 5e-5、LoRA r=16、alpha=32。权重从基础模型初始化。评测默认每任务 16 局，单局最多 600 步，结果保存在 `outputs/eval/<suite>/<UTC时间>/summary.json`。用 `--devices cuda:4` 可指定评测卡。

共享显存有限时，可在启动命令前加 `ANSWER_ONLY_LOGITS=true`。该开关让仓库的 trainer 仅计算覆盖助手回答的输出 logits。短跑使用 `MAX_STEPS=20`、`LOGGING_STEPS=5`、`SAVE_STEPS=20` 以及单独的 `OUTPUT_DIR`，完整 Spatial 配方使用 70 epoch。

几何及动作回环测试可用 `"$SIM_PYTHON" -m unittest discover -s tests -p 'test_tcp_action.py'` 运行。设置上述 `MODEL_PATH` 后，用 `"$MODEL_PYTHON" -m unittest discover -s tests -p 'test_qwen_grammar.py'` 检查真实分词器的解码与训练标记。
