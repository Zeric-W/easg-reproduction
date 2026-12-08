# 外部来源与模型边界

本项目产生的是两套本地 LoRA 训练产物。训练与加载所需的基座、仅评测的作者 LoRA 和通用 VLM 按下表获取。云服务按当次调用的模型 ID 留档，服务方提供的实际权重版本未记录。

| 用途 | 固定来源或实验时的模型 ID |
|---|---|
| EASG 论文、官方代码、训练接口 | [论文 v1](https://arxiv.org/abs/2610.12832v1) · [EASG 提交 ca10d8f9](https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1) |
| 本地训练与未微调对照共用基座 | [Qwen/Qwen3.5-0.8B 固定版本](https://huggingface.co/Qwen/Qwen3.5-0.8B/tree/2fc06364715b967f1860aea9cf38778875588b17)，model.safetensors SHA-256 为 04b1c301231dd422b8860db31311ab2721511346a32cb1e079c4c4e5f1fe4696 |
| 官方发布的任务适配器 | [Spatial](https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1/libero-finetune/checkpoints/spatial/checkpoint) 的 adapter_model.safetensors SHA-256 为 f402efcd747fd9d8926eb0d26cabd939587b3692a9e88cf5e319d6c2194e322b。早期试跑还使用过 [Goal](https://github.com/General-Robo/EASG/tree/ca10d8f9a08ceea1b8e6d6838391bb2d711544e1/libero-finetune/checkpoints/goal/checkpoint) |
| Qwen3-VL-8B-Instruct、Thinking BF16 | [Instruct 固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct/tree/0c351dd01ed87e9c1b53cbc748cba10e6187ff3b) · [Thinking 固定版本](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking/tree/92f3c4b4feadd3a016ef468d103bb5f58b2a2c6b) |
| Qwen3-VL-8B-Thinking GGUF | [官方量化发布](https://huggingface.co/Qwen/Qwen3-VL-8B-Thinking-GGUF/tree/bca5838231f8cc1303cf8810afffcfbdc41bc75a)，语言 Q4_K_M、视觉投影 Q8_0 |
| Qwen3.5-9B BF16、NVFP4 | [Qwen 基座](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)，按本机目录记录的前缀 c202236 解析到固定提交。[ykarout 量化固定版本](https://huggingface.co/ykarout/Qwen3.5-9B-NVFP4/tree/bd8c8f493d2e147f1fd3bdb6af922d5d8c78087f) · [surogate 量化固定版本](https://huggingface.co/surogate/Qwen3.5-9B-NVFP4/tree/3410fbc4f4075661f58f6b222d05b6dde646b8c1) |
| 在线零样本试验 | OpenRouter 路由 [nvidia/nemotron-3.5-super-vl:free](https://openrouter.ai/nvidia/nemotron-3.5-super-vl:free)、[qwen/qwen3.8-27b](https://openrouter.ai/qwen/qwen3.8-27b)、[google/gemma-4-31b-it:free](https://openrouter.ai/google/gemma-4-31b-it:free)。OpenAI API 模型 ID 为 gpt-6.2-sol。[OpenAI 模型目录](https://platform.openai.com/docs/models) |
| 示范与 LIBERO 仿真环境 | [LIBERO 固定提交 f78abd68](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c) · [该版本下载清单](https://github.com/Lifelong-Robot-Learning/LIBERO/blob/f78abd68ee283de9f9be3c8f7e2a9ad60246e95c/libero/libero/utils/download_utils.py) · [Spatial 官方下载地址](https://utexas.box.com/shared/static/04k94hyizn4huhbv5sz4ev9p2h1p6s7f.zip) |
| Isaac 运行环境与报表字体 | [NVIDIA Isaac Sim](https://docs.isaacsim.omniverse.nvidia.com/5.1.0/index.html) · [Noto Sans CJK SC](https://github.com/notofonts/noto-cjk/tree/main/Sans/OTF/SimplifiedChinese) |

固定提交和本地摘要分别验证来源与文件身份。复查早期运行时以其 run_config、prompt 快照、推理探针及 result 为准。数据卷中名为 rollouts-official 的文件保存用官方模型跑出的观测、动作和结果。历史中期卷内各有一个本项目的中期适配器副本。
