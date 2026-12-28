# flare-nemochonk-sm89

在两张 **RTX 4090 48 GB** 上部署 **NemoChonk Nano 95B-A7B Preview**。仓库包含 NVIDIA Hyperflare Inference 完整引擎源码、SM89 补丁、导出与签名流程、双卡优化内核和服务端实测。

A standalone Ada TP2 deployment of [NemoChonk Nano](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) based on [NVIDIA Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference/tree/7af47681272586bf3d106b432e8cfc7f54444a2a). The build scripts prepare isolated, version-pinned sources, export a local core and reconstruct the layout-specific production graphs. See the [upstream README](README.upstream.md) for the base engine.

[部署手册](sm89-nemochonk/README.md) · [优化原理与验证边界](sm89-nemochonk/OPTIMIZATIONS.md) · [全流程脚本](sm89-nemochonk/scripts/deploy.sh) · [实测数据](sm89-nemochonk/evidence/)

## 快速部署

适用于 Linux、两张各 48 GB 的 SM89 显卡、双向 P2P 和完整 CUDA 工具链。先读[主机依赖与验收](sm89-nemochonk/README.md)。下面的脚本在独立目录准备源码，编译带 **near2 长材料缓存与顺序 DMA 回迁保护** 的 Flare，导出并签名双卡核心，完成计算图重建，最后在本机前台启动。直接在仓库根目录编译只会得到上游基线。

```bash
git clone https://github.com/bluewowo/flare-nemochonk-sm89.git
cd flare-nemochonk-sm89
export CUDA_VISIBLE_DEVICES=0,1
export WORK="$HOME/nemochonk-build"
export NEMO_STATE="$HOME/.local/share/flare-nemochonk"
./sm89-nemochonk/scripts/deploy.sh "$WORK"
```

- **已有原始权重**　用 `./sm89-nemochonk/scripts/deploy.sh "$WORK" /models/NemoChonk-snapshot` 替换最后一行。须提供[指定版本](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6)的完整目录，不能只提供分片。源码和依赖仍需联网或本地缓存。
- **已有本仓库导出的兼容核心**　按[仅升级运行时](sm89-nemochonk/README.md#仅升级运行时)另编引擎，保留原核心与本机信任记录。无需重导、重签或把私钥复制到推理机。
- **首次签名**　安装脚本先在临时目录自检。正式导出由本机生成独立密钥。首次启动核对发布者和许可。仓库不提供权重、核心、密钥或信任文件。

## 长材料复用与缓存回迁

同一份长材料只改最后的问题时，near2 在整块缓存点之外尝试保存更靠近末尾的状态，减少重复预填充。工具、图像、多轮和受约束请求沿用原缓存策略。高占用、修改正文或切换任务后仍可能失去命中。

在双卡定制运行时上，八份独立文档合计约 99.4 万 token，首次换题最慢首段从单点的 5.315 秒降至 0.617 秒。两组都已使用顺序 DMA。这个对照衡量换题等待，不代表冷预填充或解码提速。公开配方移植到仓库固定版本，未在该版本完成相同的端到端 GPU 对照。

换批从主机回迁缓存时，运行时在原 CUDA 流上逐项提交复制并检查上下文。无法确认传输结束时阻止缓冲区复用，Linux 进程会以 70 退出。此保护针对回迁中观察到的 Xid 32 风险，不替换驱动，也不保证消除其他原因的 Xid。[原理与故障边界](sm89-nemochonk/OPTIMIZATIONS.md#长材料缓存和顺序回迁) · [复测与回退](sm89-nemochonk/README.md#验收缓存和工具调用)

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

以下数据来自对应计算图的基准测量，未将 near2 的缓存收益计入冷预填充速度。

### Prefill · 单路预填充

双 RTX 4090 48 GB，TP2，预填充分块 8,192 token。优化后，**10 万 token 的中文表格用时 5.31 秒，50 万 token 的英文检索材料用时 30.95 秒**。

| 输入材料 | 输入 token | C 基线（token/s） | C-FADR2（token/s） | 提速 | 预填充耗时（秒） |
|---|---:|---:|---:|---:|---:|
| 源码 | 33,901 | 15,288 | **18,818** | +23.1% | 2.217 → 1.801 |
| 中文表格 | 99,998 | 15,155 | **18,836** | +24.3% | 6.597 → 5.308 |
| 英文检索 | 131,118 | 15,064 | **18,794** | +24.8% | 8.703 → 6.976 |
| 英文检索 | 500,046 | 13,388 | **16,158** | +20.7% | 37.351 → 30.947 |

两版使用相同权重，分别启动服务并用短请求预热。每种输入各测一次，均只命中 13 个模板 token。速度按服务端实际新计算的 token 数和预填充耗时统计，不含解码与网络耗时。[查看预填充优化细节](sm89-nemochonk/OPTIMIZATIONS.md#预填充)

**生产版复测**　C-FADR2-multiD2 在约 496K token 的中文档案上完成 4 次请求，前缀命中 0 或 13 个 token。预填充速度为 **16,112–16,212 token/s**，耗时 30.60–30.79 秒。[查看逐条记录](sm89-nemochonk/evidence/quality.csv)

**重复提问**　对同一份 100,003 token 的中文质检表只修改末尾问题，C-FADR2 复用了 98,317 个 token，整次请求耗时从 6.905 秒降至 0.464 秒。这组数据单独衡量前缀缓存收益。

### Decode · 单路解码

| 输入长度 | C-FADR2（token/s） | C-FADR2-multiD2（token/s） | 提速 |
|---|---:|---:|---:|
| 300K | 207.76 | **229.08** | +10.3% |
| 400K | 198.17 | **219.27** | +10.6% |
| 500K | 193.89 | **210.07** | +8.3% |

每档各一条说明文和代码请求。六条请求的合计解码速度从 199.77 提升到 219.20 token/s，增幅 9.7%。结果受生成内容和投机接受率影响。[查看解码计数和耗时](sm89-nemochonk/evidence/decode.csv)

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
