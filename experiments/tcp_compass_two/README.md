# 外部原图与修正 TCP 坐标轴腕图

两张策略图分别为外部原图、修正 TCP 坐标轴腕图。对照组另附同一时刻的原始腕图。两组均使用 62,250 个监督样本，从同一 Qwen3.5-0.8B 基座开始，训练 70 epoch、34,090 次更新、全局 batch 128。本组使用 8 张 A800，每卡 8 个样本、梯度累积 2。坐标、目标动作和颜色约定与三图组一致。[训练参数](node.sh) · [结果](../../provenance/compass-20261209/results.json)

从仓库根目录运行 `python experiments/tcp_compass_two/prepare.py "$RUN"`，使用新的本地结果目录。实际 A800 工作目录含 `base/`、`data/tcp/`、`runtime/`、`overlay/`、`logs/`、冻结的 `suite/`、`node.sh` 与 `run_training.py`。在已备好训练环境的节点执行 `python3 run_training.py`。脚本读取本组完整 checkpoint 并可断点续训。[训练及回传入口](collect.py)

使用 [输入校验、训练资产与评测的布局](../../docs/RUNBOOK.md)部署协议。配对报告读取同级三图组 `libero_spatial_tcp_compass_three_a800_20261208` 目录。先在具有 NumPy 和 h5py 的 LIBERO 环境运行 `python "$RUN/protocol/audit_drawer.py" "$ROOT" "$THREE_RUN" "$RUN/audit"`。完成双图闭环后，评测脚本按种子、任务和初态配对并比较动作分布。Isaac 每项一次、480 秒实际用时上限；LIBERO 每组 480 局、每局最多 600 步。
