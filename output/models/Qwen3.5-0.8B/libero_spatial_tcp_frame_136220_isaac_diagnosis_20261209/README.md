# Isaac 抽屉与抓放诊断

诊断使用历史原始双图 TCP checkpoint-136220。输入是外部原图和原始腕图。[实验解读](../../../../docs/STAGE_REPORT.md) · [判分、接手和固定帧探针结果](../../../../provenance/compass-20261209/diagnosis.json)

在带有历史 `libero_spatial_tcp_frame_136220/tcp`、原始训练清单、物理诊断轨迹和已安装仿真环境的 EASG 根目录运行。脚本按本目录相对于工程根目录的位置定位数据；冻结的输入资产见[本地目录](../../../../docs/RUNBOOK.md#12-月-9-日补充实验)。诊断代码入口如下。

| 入口 | 用途 |
|---|---|
| [control.py](control.py)、[live.py](live.py) | 静止、香蕉动作回放、固定开爪，以及抽屉与香蕉指令的闭环对照 |
| [grasp_handoff.py](grasp_handoff.py) | 用已保存的动作前缀抬起香蕉，再从该状态交给策略闭环 |
| [probe.py](probe.py)、[input_swap.py](input_swap.py)、[libero_grip_probe.py](libero_grip_probe.py) | 固定真实观测，分别替换指令、状态、外部图或腕图，统计首次预测 |
| [training_check.py](training_check.py) | 核查微调标签及演示中三个抽屉滑轨 |
| [analyze.py](analyze.py)、[verify.py](verify.py)、[plot.py](plot.py)、[camera_figure.py](camera_figure.py) | 从逐步记录重算指标、核验回放和视频、生成诊断图 |
