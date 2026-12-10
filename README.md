# EASG 复现与 Isaac 零样本迁移

截至 2026-12-10，本项目考察仅用 LIBERO 取碗示范微调后，模型能否在 Isaac 上完成未见任务。Qwen3.5-0.8B 基座八项均失败。修正 TCP 坐标轴双图组在 LIBERO 成功 330/480、Isaac 成功 0/8；三图组分别为 269/480、1/8。唯一成功项为关抽屉。另一组抽屉诊断表明，在同一布局回放抓香蕉失败时的动作也能触发成功。现有结果尚不足以证明微调提升了可靠的零样本操作能力。[阶段实验报告](docs/STAGE_REPORT.md) · [双图和三图原始计分汇总](provenance/compass-20261209/results.json)

12 月 8 日阶段包 `EASG-stage-20261208` 保存了当时的原始资产。后续实验的权重、图像、逐步轨迹、视频和冻结的实际运行协议保存在本机 EASG 运行目录。[本地资产定位](docs/RUNBOOK.md#12-月-9-日补充实验)

- [阶段实验报告](docs/STAGE_REPORT.md) 从一次真实图像输入和动作输出讲起，给出成功、失败、调试、迁移与下一阶段实验。
- [复跑手册](docs/RUNBOOK.md) 列出从 HDF5 生成样本、加载 LoRA、训练与复查评测的入口。
- [第三方数据与权重来源](docs/SOURCES.md) 给出固定提交、模型 ID 和可用的校验值。
- [上游工作说明](README-EASG.md) 记录场景构造、原接口、提示和单局运行参数。

| 内容 | 入口 |
|---|---|
| 开源实现复训，基座坐标七字段 | [转换、训练与评测](libero-finetune/scripts) · [Spatial 配方](libero-finetune/recipes/libero_spatial.sh) |
| 论文动作复现，夹爪坐标四字段 | [转换、训练与评测](libero-finetune-easg/scripts) · [坐标变换与控制测试](libero-finetune-easg/tests) |
| Isaac 的场景、观测和物理裁判 | [场景源代码](script/construct_scene) · [三图传感输入](script/observation.py) · [仿真主循环](script/run.py) |
| 原始试验与诊断 | [8B 零位移探针、NVFP4 推理桥与 0.8B 基线](output/setup) · [分阶段冻结的评测代码](output/models/Qwen3.5-0.8B) |
| 训练与配对主评测 | [四卡训练入口](recipes/train_spatial.sh) · [实际训练调度器](output/training/libero_spatial_lora70/run.py) · [评测编排、评分与绘图](output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220/protocol) |
| 训练环境、参数、来源 | [四个实际环境的软件版本](provenance/environments) · [训练配置和检查点指纹](provenance) |
| 修正 TCP 腕图与迁移诊断 | [双图](experiments/tcp_compass_two) · [三图 A800](experiments/tcp_compass_three/a800) · [回放与观测替换代码](output/models/Qwen3.5-0.8B/libero_spatial_tcp_frame_136220_isaac_diagnosis_20261209) · [逐任务结果和训练样本分布](provenance/compass-20261209/tasks.csv) |
| 结果与浏览器报告 | [阶段报告](docs/STAGE_REPORT.md) · [可视化构建代码](visualization) · [资产校验与数据恢复](tools) |

本地资产可按[分卷目录与 SHA-256](provenance/asset-catalog.csv)定位，训练适配器使用[本地模型清单](provenance/local-models.json)中的分支、步数和文件摘要匹配。
