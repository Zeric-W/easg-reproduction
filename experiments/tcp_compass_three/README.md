# 三图 TCP 训练与评测

正式计分采用 [16 卡 A800 配方](a800/README.md)，全局 batch 128，最终为 34,090 步。下文四卡方案是早期运行配置，实际提前切换集群，未纳入正式成绩。

使用 Qwen3.5-0.8B，从基座训练 LIBERO-Spatial LoRA。每步依次输入外部 RGB、叠加 TCP 坐标轴的腕部 RGB、同一帧的原始腕部 RGB。三图各 128 × 128，组成同一条 user 消息。白点标出抓取中心，红、绿、蓝线分别投影固定 2.5 cm 的正 X、Y、Z 轴。三图共享当前时刻，由两个相机采集。训练与两套闭环评测使用相同顺序和轴定义。

动作、样本、损失和优化器配方沿用上一轮论文坐标实现的 TCP 训练。X 指向手部 +Y，Y 指向手部 −X，Z 指向手部 +Z。模型输出任务状态、TCP 平移、TCP 旋转、夹爪四个字段。70 个 epoch 共 136,220 个优化步，4 张卡 × 每卡 4 样本 × 2 次累积，全局 batch 32，种子 42。每 100 步落盘，轮换保留最近两个 checkpoint。最终 adapter 的权重 SHA-256 随闭环结果记录。

## 重跑

从复现仓库根目录执行，在原机设置已有仿真安装路径和新的输出路径。已有数据和基座的路径见 [训练入口](train.py)。GPU 编号按所在机器调整。

```bash
ROOT=/data/wjy/EASG
RUN="$ROOT/output/models/Qwen3.5-0.8B/libero_spatial_tcp_compass_three_20261208"
python experiments/tcp_compass_three/prepare.py "$RUN"
"$ROOT/output/.libero-model-fast/bin/python" "$RUN/protocol/check_training.py" "$ROOT" "$RUN"
export CUDA_DEVICE_ORDER=PCI_BUS_ID EASG_WRIST_VIEW=tcp-compass-three
(cd "$ROOT" && output/.libero-sim/bin/python "$RUN/protocol/check_inputs.py" libero "$ROOT" "$RUN" --gpu 1)
(cd "$ROOT" && ./python.sh "$RUN/protocol/check_inputs.py" isaac "$ROOT" "$RUN")
python "$RUN/protocol/train.py" "$ROOT" "$RUN" --gpus 1,4,5,6
python "$RUN/protocol/evaluate_run.py" "$ROOT" "$RUN" --gpus 1 4 5 6
```

评测入口可提前启动，会等待第 136,220 步及最终导出的 adapter 后再合并。使用本地 vLLM、BF16、贪心解码、四字段语法限制、单步三图。8 个 Isaac 任务各 1 局，含启动计时，每局 480 秒墙钟。LIBERO-Spatial 采用 10 个任务 × 16 个初态 × 3 个基础种子（7、107、207），每局最多 600 步，按环境成功信号计分。

## 记录位置

| 路径 | 内容 |
|---|---|
| `protocol/` | 当次执行代码、训练提示与配方 |
| `verification/` | 训练真实样本、两套评测器实际传给策略的三张图、几何检查 |
| `training/`、`train.log` | adapter、训练器状态、损失、实际训练进度 |
| `status.json`、`eval.log` | 评测服务的等待状态、阶段及错误 |
| `isaac/<task>/` | 结果、每局计时、SHA-256 和经校验的轨迹压缩包，含每个决策的三张策略图、动作、提示、遥测与视频 |
| `seeds/`、`libero_episodes.csv` | 分种子逐局记录和压缩逐步日志 |
| `RESULTS.md`、`complete.json` | 全部 480 + 8 局结束后生成的结果 |

Isaac 压缩包保留模型收到的 128 × 128 PNG。原始采集分辨率的 RGB 和深度数组体积较大，在本轮归档中省略。所有权重和实验数据存于本地。历史原始双图 TCP 与 A800 正式组的训练遍数相同，更新次数不同。C 同时增加了一个图像槽位和画轴像素，单独一组结果无法区分两者各自的贡献。
