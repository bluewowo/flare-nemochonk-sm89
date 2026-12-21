# NemoChonk Nano 95B-A7B 双 RTX 4090 48 GB 部署配方

This community profile targets two 48 GB Ada cards (SM89, TP2). It includes source overlays, a signed three-stage rebuild, kernel sources and measured results. The production graph rewrites require the matching captured layouts. No weights, executable cores or signing keys are distributed.

模型为 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6)。这里记录的是两张**每卡 48 GB** 的 RTX 4090 在 Linux 单机上的 Flare 配置。两张标准 24 GB 卡未验证。

| 目标 | 入口 | 范围 |
|---|---|---|
| 在自己的机器上导出和启动 | [prepare.sh](prepare.sh)、[nemo.sh](nemo.sh) | 固定三套源码，使用原始检查点，导出 TP2 基础核心 |
| 理解生产版的速度和容量 | [内核与计算图](OPTIMIZATIONS.md) | 输出头、MoE、稀疏注意力、通信重叠、前缀复用和计算图对照 |
| 查看或复测性能 | [测量方法与结果](#测量方法与结果) | 原生 HTTP 接口、单路解码、长档案检索和生成 |

**复现边界**　线上核心标记为 `C-FADR2-multiD2`。基础导出使用 MXFP8 草稿头。线上单路计算图另有 BF12 主头、NVFP4 草稿头、预填充与长上下文改写。`nemo.sh export` 只生成基础核心。生产流程还需调用 [build_production.sh](scripts/build_production.sh)，该脚本会按指定布局改写、重打包并用本地开发密钥签名。请在专用工作区运行，仅处理自己导出的可信核心和自己构建的内核。

## 1. 准备源码和环境

参考环境为 Python 3.12、CUDA Toolkit 13.2、PyTorch 2.14.1+cu132、torchvision 0.29.1+cu132、Transformers 5.23.0、FlashInfer Python 0.7.3、Triton 3.8.0。需要支持该工具链的驱动、Git、Rust/Cargo、C++ 编译器、CMake、Ninja、pkg-config、Protobuf 编译器、zstd、GNU patch 和 uv。预留足够的主机内存给嵌入表、前缀缓存和导出临时对象，磁盘需同时容纳约 63 GB 检查点、导出权重、源码和构建缓存。

```bash
# 在已克隆的仓库根目录执行
cd sm89-nemochonk
export WORK="$HOME/nemochonk-build"
export NEMO_STATE="$HOME/.local/share/flare-nemochonk"
export CUDA_HOME=/usr/local/cuda
export PATH="$CUDA_HOME/bin:$PATH"
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1
nvidia-smi topo -m
nvidia-smi topo -p2p r
nvidia-smi topo -p2p w
```

先确认两卡之间 P2P 读写可用。物理卡由 `CUDA_VISIBLE_DEVICES` 选择，脚本中的 `--gpus 0,1` 为进程内编号。不要让其他作业与导出进程争抢显存。脚本不改驱动、功耗、显存频率或系统服务。

[sources.lock](sources.lock) 每行依次给出目录名、上游仓库、基准提交和打补丁后的 Git tree。脚本将补丁加入独立源码目录的暂存区，重复执行时核对文件树。发现版本或文件不符就停止。保留现有工作，另选空目录重试即可。

```bash
./scripts/setup_env.sh "$WORK"
source "$WORK/venv/bin/activate"
export PATH="$WORK/target/release:$PATH"
python -c 'import b12x, ignition, hyperflare_recipes as r; print(b12x.__file__, ignition.__file__, r.__file__)'
ignition export --help
flare run --help
```

检查三个模块路径均来自本次构建目录。切回终端时重新激活环境并恢复上述路径。EP 构建项仅涉及此双卡配置不使用的专家并行组件。依赖版本以固定源码中的 pyproject.toml 为准。以上安装步骤提供独立环境的构建方法，本次发布未从空环境重新构建整条 GPU 链路。

## 2. 获取检查点并导出

```bash
./nemo.sh init
hf download mistralai/NemoChonk-Nano-95B-A7B-Preview \
    --revision 9cd610c3f4de49ebdaed5ca745acee74757713d6 --cache-dir "$NEMO_STATE/hub"
./nemo.sh check
./nemo.sh export
find "$NEMO_STATE/cores" -name model.safetensors
```

遵守模型仓库的许可证和访问条件。已有相同版本的完整 Hub 缓存时，可在下载前把缓存接到 `$NEMO_STATE/hub`。检查脚本核对索引、张量区间和分片字节数，参考值为 4 个分片、60,861 个索引项。该检查无法发现所有等长内容损坏。导出使用离线模式。`local/nemochonk-nano-sm89` 是本地导出目标名称，源检查点由配方固定。

首次初始化创建 config.toml，已有文件不会被覆盖。Ignition 默认在配置旁创建本地开发密钥和公开验证文件。保留原密钥，勿提交目录、密钥或信任记录。对外分发核心需要另行配置[正式签名](https://github.com/NVIDIA/hyperflare-inference/blob/7af47681272586bf3d106b432e8cfc7f54444a2a/docs/signing.md)。

## 3. 从基础核心生成生产核心

在同一个文件系统给中间产物留出空间。脚本以硬链接复用未修改的数据文件，勿就地修改任一版本的共享文件。下方 BASE 是包含 model.safetensors 和关联文件的完整导出目录。使用全新的输出目录。

```bash
export BASE=/path/to/exported-core-directory
./scripts/build_production.sh "$WORK" "$BASE" "$NEMO_STATE/production"
```

1. 从经过补丁处理的 FlashInfer 分别构建 FC1、FC2 与注意力变体，编译两个 rank 的通信程序及输出头、候选合并内核。
2. C 阶段按权重目录定位 BF16 主头，生成压缩主表、例外表、NVFP4 草稿表，改写 DSA 与通信调用。单路计算图换用新头，其余并发保留基础头。
3. FADR2 阶段写入 4 个预填充模块，重排通信依赖。multiD2 阶段合并单路索引打分并复用候选合并模块。
4. 每阶段核对签名及受影响的资源块，重建资源目录、描述和签名，保留独立完整目录。两个对照程序复验图描述与解压后的图数据。

若需要单独复建某阶段，激活环境并设置 `export PYTHONPATH="$WORK/proto:$PWD"`，执行 `python rebuild.py --help`。参数依次为阶段名、上一个核心目录、空缺的目标路径、本地开发签名密钥路径和本机编译产物目录。未支持外部发布者托管的核心。布局不符、签名不匹配或缺少数据时停止，保留原始核心。

此次离线验证从留存的 C 版开始，用临时测试密钥和留存的内核重建 FADR2、multiD2。两个阶段的两个 rank 执行描述与全部计算图均与生产样本一致。重新打包的双卡输出头有效载荷分别为 831,209,472 和 831,414,272 字节，摘要均与生产样本匹配。原始 DCP 核心已清理，未重新执行该基础核心至 C 的转换、整套 GPU 编译与新部署推理。

## 4. 本机启动、调用和停止

```bash
# 按导出结果填写完整路径，保留整个核心目录及关联数据文件
export CORE="$NEMO_STATE/production/multiD2/model.safetensors"
./nemo.sh run "$CORE" reserved
```

进程在前台运行。首次使用按 Flare 提示核对签名、命名空间与许可证。脚本沿用生产配置跳过启动性能检查，签名和信任检查仍然保留。默认绑定本机回环地址，无认证接口不宜直接暴露到公网。

```bash
curl -fsS http://127.0.0.1:8085/v1/models
curl -fsS http://127.0.0.1:8085/v1/chat/completions \
    -H 'Content-Type: application/json' \
    -d '{"model":"NemoChonk-Nano-95B-A7B-Preview","messages":[{"role":"user","content":"请用一句话解释前缀缓存。"}],"max_tokens":512,"temperature":1}'
```

停止接入、等待在途请求结束，在服务终端按 Ctrl+C。需要回退时，用原配套引擎、原配置及已验证的完整核心重启，再核对模型列表和短请求。请勿仅复制主清单文件。

| 配置 | 值及含义 |
|---|---|
| 调度 | throughput，最大并发 8，图像并发 1，预填充分块 8,192，MTP 最多 3 枚草稿 |
| 显存 | `reserved` 每卡预留 1,110 MiB。`dedicated` 省略这项预留 |
| 共享使用 | 原部署外部调度器在空闲 60 秒后检查两卡余量。此处仅提供显存预留，未安装热切守护进程或其他计算任务 |
| 缓存 | 嵌入表驻留主机 RAM，前缀缓存预算 64G，KV 按内存限制配置 |
| 线上容量 | 单会话输入和输出合计最高 1,048,576 token。预留模式实测共享 3,495,168 token，27,306 页，每页 128 token。并发会话分摊容量 |
| 采样 | 配方默认 temperature 1.0、top_p 1.0、min_p 0.005。以所导出核心的采样范围为准 |

若启动失败，依次核对模块路径、P2P、可用显存、主机内存及锁页限制、签名文件和核心完整性。导出或运行前检查 `ulimit -Hn` 至少为 65536。出现 CUDA 错误或 Xid 时停止压测，保留内核日志和设备编号，先排除设备状态异常，再验证基线。

## 测量方法与结果

2026-12-21，双 48 GB RTX 4090，原生 Flare HTTP，单路请求。下表比较相同预填充实现下，单路稀疏索引改写对解码的影响。

| 输入约数 | C-FADR2，token/s | C-FADR2-multiD2，token/s | 变化 |
|---|---:|---:|---:|
| 300K | 207.76 | 229.08 | +10.3% |
| 400K | 198.17 | 219.27 | +10.6% |
| 500K | 193.89 | 210.07 | +8.3% |
| 六条合计 | 199.77 | 219.20 | +9.7% |

[原始计数和耗时](evidence/decode.csv)可直接复算。每档各一条说明文和代码请求，分别输出 640、384 token。按所有请求的 `sum(predicted_n - 1) * 1000 / sum(predicted_ms)` 计算，首 token 不计入。先预热，再按 500K、400K、300K 运行。500K 后附一次 128 token 的 logprobs 探针，预热与探针均不计分。400K 代码请求两组都命中 393,229 个缓存 token。此表衡量解码，不能用来推导冷预填充或并发吞吐。单次样本受草稿接受率和生成内容影响。

```bash
python -m unittest -v test_profile
python bench.py
# 以下两项会占用服务，请仅在空闲且资源充足时运行
python bench.py run local > "$WORK/local.csv"
python bench.py report "$WORK/local.csv"
python quality.py "$WORK/answers"
```

[长档案复测](evidence/quality.csv)使用约 496K token 的合成材料。每版分别测两种顺序检索、审计方案和 Python 解析器。8 条均以 stop 结束并返回正文。131,072 是请求给出的输出预算，思考和正文共享，最长实际生成 11,765 token。生成的代码仅检查语法。脚本按序写出四份答案，复测需换文件名前缀。两次检索的期望顺序分别是 SKY-594、OAK-381、WAX-716 和倒序。小样本不足以证明全任务精度等价。

## 来源与许可

本分支是面向 SM89 的社区部署资料。补丁分别修改 [Hyperflare Recipes](https://github.com/local-inference-lab/hyperflare-recipes)、[FlashInfer / b12x](https://github.com/local-inference-lab/flashinfer) 和 [Hyperflare Inference](https://github.com/NVIDIA/hyperflare-inference)。感谢 hughmadden 的 Ada SM89 实现（提交 `16d1b4dd5`）及社区的 [DCP](https://github.com/local-inference-lab/hyperflare-recipes/pull/538)、[临时显存复用](https://github.com/local-inference-lab/hyperflare-recipes/pull/539)、[Pixtral 视觉分片](https://github.com/local-inference-lab/hyperflare-recipes/pull/553)。源码修改以 [Apache-2.0](../LICENSE) 发布，保留[各项目 NOTICE](patches/)及对应上游文件中列出的第三方许可。模型权重受其自身许可约束。
