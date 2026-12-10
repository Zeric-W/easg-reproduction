# A800 三图组

正式三图组采用 16 张 A800（两机各 8 卡）、每卡 8 个样本、梯度累积 1 次。全局 batch 128，70 epoch，共 34,090 次更新。训练和评测均按外部原图、修正 TCP 坐标轴腕图、原始腕图的顺序输入。逐任务分数和最终权重摘要见[阶段报告](../../../docs/STAGE_REPORT.md)与[配对汇总](../../../provenance/compass-20261209/results.json)。

在本地运行环境中设置新的输出目录 `RUN`。从仓库根目录运行 `python experiments/tcp_compass_three/prepare.py "$RUN" --a800`，冻结套件、评测配置、节点脚本和图像槽位审计。原机的运行目录及布局见[复跑手册](../../../docs/RUNBOOK.md)。两台节点的同一绝对路径放置 `base/`、`data/tcp/`、`suite/`、Python 运行环境 `runtime/`、`overlay/` 和 `logs/`。双机调度器使用节点本地盘，保存最后两个 checkpoint 并校验全部 16 个进程的随机状态。

- [训练参数](node.sh) · [双机调度和断点恢复](cluster.py) · [最终权重回传](collect.py)
- 在本机 SSH 配置中定义主机别名 `easg-a800-primary`，在主节点定义 `easg-a800-peer`。可用 `EASG_TRAIN_HOST` 和 `EASG_PEER_HOST` 覆盖。双机 torchrun 使用两端均可访问的 `EASG_MASTER_ADDR`。
- 480 局 LIBERO 完成后，在含模型处理器的环境运行 `python "$RUN/verification/audit_libero_image_slots.py"`，按每一步的实际提示对照 vLLM 返回的 token 数。[本轮核查结果](../../../provenance/compass-20261209/three-image-audit.json)
