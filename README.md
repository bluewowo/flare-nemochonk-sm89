# flare-nemochonk-sm89

在两张 **RTX 4090 48 GB** 上部署 **NemoChonk Nano 95B-A7B Preview**。仓库包含 NVIDIA Hyperflare Inference 完整引擎源码、SM89 补丁、导出与签名流程、双卡优化内核和服务端实测。

A standalone Ada TP2 deployment of [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) based on [NVIDIA Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference/tree/7af47681272586bf3d106b432e8cfc7f54444a2a). The build scripts prepare isolated, version-pinned sources, export a local core and reconstruct the layout-specific production graphs. See the [upstream README](README.upstream.md) for the base engine.

[部署手册](sm89-nemochonk/README.md) · [优化原理与验证边界](sm89-nemochonk/OPTIMIZATIONS.md) · [全流程脚本](sm89-nemochonk/scripts/deploy.sh) · [实测数据](sm89-nemochonk/evidence/)

## 实测配置

| 生产配置 | 数据 |
|---|---|
| 硬件 | 2 × 48 GB RTX 4090，SM89，PCIe P2P |
| 单会话上下文 | 输入与输出合计 1,048,576 token |
| 共享 KV | 预留档实测 3,495,168 token，最多 8 路 |
| 多模态 | Pixtral 视觉塔双卡分片，图像并发 1 |
| 单路解码 | BF12 无损主输出头、NVFP4 全词表草稿头、最多 3 枚草稿 |
| 预填充 | 每块 8,192 token，SM89 FP8 密集层、MoE FC1/FC2 加宽、稀疏注意力尾块裁剪 |
| 启动 | 127.0.0.1 端口 8085，默认每卡预留 1,110 MiB，可选独占档 |

## 性能

| 任务 | 对照，token/s | 优化后，token/s | 增幅 |
|---|---:|---:|---:|
| 131K 英文检索预填充 | 15,064 | 18,794 | +24.8% |
| 500K 英文检索预填充 | 13,388 | 16,158 | +20.7% |
| 300K 单路解码 | 207.76 | 229.08 | +10.3% |
| 400K 单路解码 | 198.17 | 219.27 | +10.6% |
| 500K 单路解码 | 193.89 | 210.07 | +8.3% |

预填充对比 C 与 C-FADR2，解码对比 C-FADR2 与 C-FADR2-multiD2。每种预填充任务测一次，解码每档各一条说明文和代码请求。六条解码请求合计从 199.77 提升到 219.20 token/s。以上均为原生产主机测量值，受输入内容、缓存、硬件和投机接受率影响。

## 从源码部署

请先阅读[环境和容量要求](sm89-nemochonk/README.md)。以下命令在仓库根目录运行，适用于全新部署。它会下载固定版本的模型，编译引擎与内核，使用两张空闲卡导出，重建三阶段核心，完成图对照后在前台启动。首次运行需交互确认本地发布者和许可。

```bash
export CUDA_VISIBLE_DEVICES=0,1
export NEMO_STATE="$HOME/.local/share/flare-nemochonk"
./sm89-nemochonk/scripts/deploy.sh "$HOME/nemochonk-build"
```

权重、已签名核心、密钥和其他计算业务均不随仓库分发。普通 24 GB 版 4090 未验证。脚本不会接管已运行的服务。已有模型或构建环境时使用[分步部署](sm89-nemochonk/README.md)，避免重复下载或覆盖。

## 源码与验证

| 路径 | 用途 |
|---|---|
| [helios](helios/)、[flare-cli](flare-cli/)、[ignition](ignition/)、[heliopause](heliopause/) | 固定提交的上游引擎和导出工具源码 |
| [patches](sm89-nemochonk/patches/) | 生产引擎、Recipes 和 FlashInfer 的独立补丁。构建脚本在工作目录应用，直接编译根目录得到上游基线 |
| [scripts](sm89-nemochonk/scripts/) | 环境、基础导出、内核编译及生产核心组装 |
| [kernels](sm89-nemochonk/kernels/) | BF12 与 NVFP4 打包、CUDA 源码及 CuTe 变体 |
| [converters](sm89-nemochonk/converters/)、[rebuild.py](sm89-nemochonk/rebuild.py) | DSA、双卡通信、输出头、预填充和长上下文改写，验证原签名并对产物重新签名 |

已复核三个源码树、两卡输出头完整打包结果，以及从 C 重建后两阶段的执行描述与每卡 52 张图。重建测试使用留存的编译产物和临时密钥。基础导出核心已清理，尚未在空环境重新跑通基础导出至 C 的全链路。构建流程只适用于匹配的布局。出现断言失败时请保留基线，勿禁用校验。

本仓库为社区适配。许可与归属见 [LICENSE](LICENSE)、[NOTICE](NOTICE)、[第三方说明](THIRD_PARTY_NOTICES.md) 和[依赖说明](sm89-nemochonk/README.md#来源与许可)。
