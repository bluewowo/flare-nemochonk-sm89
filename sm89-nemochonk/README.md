# NemoChonk Nano 95B-A7B LA15 双 RTX 4090 48 GB 部署配方

This community profile targets two 48 GB Ada cards (SM89, TP2). It includes source overlays, a signed multi-stage rebuild, kernel sources and measured results. The production graph rewrites require the matching captured layouts. No weights, executable cores or signing keys are distributed.

模型为 [mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview/tree/9cd610c3f4de49ebdaed5ca745acee74757713d6)。这里记录的是两张**每卡 48 GB** 的 RTX 4090 在 Linux 单机上的 Flare 配置。两张标准 24 GB 卡未验证。

| 目标 | 入口 | 范围 |
|---|---|---|
| 在自己的机器上导出和启动 | [prepare.sh](prepare.sh)、[nemo.sh](nemo.sh) | 固定三套源码，使用原始检查点，导出 TP2 基础核心 |
| 理解生产版的速度和容量 | [内核与计算图](OPTIMIZATIONS.md) | 输出头、MoE、稀疏注意力、通信重叠、前缀复用和计算图对照 |
| 查看或复测性能 | [测量方法与结果](#测量方法与结果) | 原生 HTTP 接口、单路解码、长档案检索和生成 |

**默认部署 LA15**。从指定快照导出基础核心，再依次生成 `C → FADR2 → multiD2 → scratch → LA15`。中间结果可单独启动和回退。导出和重建在私有目录完成。首次部署直接用[首页命令](../README.md#快速部署)，下文分步命令用于排障和已有核心升级。只有原始权重和匹配的图布局受支持。

## 选择部署路径

[首页快速部署](../README.md#快速部署)和下文的分步部署二选一。两者都使用 [sources.lock](sources.lock) 中的固定提交和补丁后源码树。请完整克隆仓库，保留 Git 元数据。直接下载 ZIP 可能无法使用本地历史，需要从上游获取基准提交。默认只监听 127.0.0.1 的 8085 端口。公开配方没有主机专用服务、显卡热切或 DUO 向量。服务端含原生搜索参数的有限校验。

从空目录部署时，把工作目录和状态目录放在仓库外，分开存放，路径避免空格。使用普通用户，执行 `umask 077`，不要给其他用户读写状态目录。先核实两张显卡空闲和主机可用空间。完整导出要保留原始权重、基础核心、多个重建目录以及编译缓存。主机前缀缓存预算默认 64G，另需给模型和系统保留内存。内存不足时在启动前下调 config.toml 中的 `[prefix_cache]` 的 `memory`，不要把主机缓存容量加到单请求窗口。

## 运行时源码预检

在已克隆的仓库根目录执行。帮助命令不初始化状态目录。预检需要 Bash、Git 和上游网络，无需 GPU、模型权重或签名密钥。

```bash
./sm89-nemochonk/scripts/deploy.sh --help
./sm89-nemochonk/nemo.sh --help
probe=$(mktemp -d)
./sm89-nemochonk/scripts/prepare_runtime.sh "$probe/runtime" &&
  ./sm89-nemochonk/scripts/prepare_runtime.sh "$probe/runtime" &&
  git -C "$probe/runtime" write-tree
```

两次分别核对空目录和已准备的目录。结果应与[准备脚本](scripts/prepare_runtime.sh)中的 `expected` 一致。即使目录已经打过补丁，脚本也会在临时 Git 索引中从固定提交重新应用 `runtime-0711.patch`。导出源码的 `prepare.sh` 对三组补丁分别做相同检查。缺件、源码改动或目录版本不符时保留现场，先核对仓库版本及补丁，再用新目录复查。预检不编译引擎，验证后可移除本次新建的临时目录。

## 1. 准备源码和环境

参考环境为 Python 3.12、CUDA Toolkit 13.2、PyTorch 2.14.1+cu132、torchvision 0.29.1+cu132、Transformers 5.23.0、FlashInfer Python 0.7.3、Triton 3.8.0。需要支持该工具链的驱动、Git、Rust/Cargo、C++ 编译器、CMake、Ninja、pkg-config、Protobuf 编译器、OpenSSL 开发头文件、zstd、GNU patch 和 uv。预留足够的主机内存给嵌入表、前缀缓存和导出临时对象，磁盘需同时容纳约 63 GB 检查点、导出权重、源码和构建缓存。

```bash
# 在已克隆的仓库根目录执行
umask 077
# Debian / Ubuntu 构建依赖示例，另行安装驱动、CUDA Toolkit、Rust 和 uv
sudo apt-get install -y build-essential git pkg-config libssl-dev libzstd-dev zstd protobuf-compiler cmake ninja-build nasm patch libibverbs-dev
pkg-config --modversion openssl
nvcc --version
rustc --version
ulimit -Hn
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

[sources.lock](sources.lock) 每行依次给出目录名、上游仓库、基准提交和打补丁后的 Git tree。服务端独立固定在 [Flare 0.7.11](https://github.com/NVIDIA/hyperflare-inference/tree/bf94837e48acaba844eea1718be6f32c2115d4c2)。[准备脚本](scripts/prepare_runtime.sh)核对基准提交和[补丁](patches/runtime-0711.patch)应用后的整树摘要。`$WORK/inference` 只用于导出，`$WORK/runtime` 用于服务，两者不要混编。脚本将补丁加入独立源码目录的暂存区，重复执行时核对文件树。发现版本或文件不符就停止。保留现有工作，另选空目录重试即可。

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
# 检查索引、分片长度及非空的 params.json 和 tekken.json
./nemo.sh check && ./nemo.sh export
find "$NEMO_STATE/cores" -name model.safetensors
```

遵守模型仓库的许可证和访问条件。已有相同版本的完整 Hub 缓存时，可在下载前把缓存接到 `$NEMO_STATE/hub`。检查脚本核对索引、张量区间和分片字节数，参考值为 4 个分片、60,861 个索引项。该检查无法发现所有等长内容损坏。导出使用离线模式。`local/nemochonk-nano-sm89` 是本地导出目标名称，源检查点由配方固定。

若已有完整下载目录，优先使用首页的双参数命令。脚本核对权重索引、分片区间、字节数、params.json 与 tekken.json，将本地目录作为符号链接接入指定版本缓存。不会覆盖已有目标。原目录及其链接指向的 blobs 必须始终可读。长度检查无法证明权重版本，使用者需自行核对来源和提交。分步部署时，可在 init 后执行 `./nemo.sh attach /models/NemoChonk-snapshot`。已接入相同版本缓存时无需 attach，确认 `./nemo.sh check` 通过即可跳过 hf download。

### 本地签名与验签

环境安装调用 [check_signing.py](scripts/check_signing.py)。它使用临时目录生成开发发布者，重复初始化确认指纹不变，再用公钥验证测试签名。退出后临时目录自动清理。手动复测用 `python scripts/check_signing.py`。该操作不访问正式私钥。

首次初始化创建 config.toml，已有文件不会被覆盖。Ignition 默认在配置旁创建本地开发密钥和公开验证文件。保留原密钥，勿提交目录、密钥或信任记录。对外分发核心需要另行配置[正式签名](https://github.com/NVIDIA/hyperflare-inference/blob/7af47681272586bf3d106b432e8cfc7f54444a2a/docs/signing.md)。

导出用户独占 `$NEMO_STATE/development-signing-key.pem`，重建要求普通文件、本人所有且权限为 0600。重建时必须使用与基础核心相同的签名者，不能用另一把新密钥替代。仅服务需要完整核心、配置、`development-publisher.json` 和本机核准的 `trust.toml`。迁机先独立核对公钥，再按提示建立信任。私钥丢失时仍可验证原核心，重新制作则需重新导出并用自己的密钥签名。不要提交状态目录、复制他人的信任文件或关闭验签。不要设置 PYTHONOPTIMIZE 或使用 python -O。

## 3. 从基础核心生成生产核心

在同一个文件系统给中间产物留出空间。脚本以硬链接复用未修改的数据文件，勿就地修改任一版本的共享文件。下方 BASE 是包含 model.safetensors 和关联文件的完整导出目录。使用全新的输出目录。

```bash
mapfile -d '' -t files < <(find "$NEMO_STATE/cores" -name model.safetensors -print0)
[[ ${#files[@]} == 1 ]] || { echo '需要唯一的基础导出目录'; exit 1; }
export BASE="$(dirname "${files[0]}")"
./scripts/build_production.sh "$WORK" "$BASE" "$NEMO_STATE/production"
./scripts/upgrade_la15.sh "$WORK" "$NEMO_STATE/production/multiD2" "$NEMO_STATE/la15"
```

1. 从经过补丁处理的 FlashInfer 分别构建 FC1、FC2 与注意力变体，编译两个 rank 的通信程序及输出头、候选合并内核。
2. C 阶段按权重目录定位 BF16 主头，生成压缩主表、例外表、NVFP4 草稿表，改写 DSA 与通信调用。单路计算图换用新头，其余并发保留基础头。
3. FADR2 阶段写入 4 个预填充模块，重排通信依赖。multiD2 阶段合并单路索引打分并复用候选合并模块。
4. 每阶段核对签名及受影响的资源块，重建资源目录、描述和签名，保留独立完整目录。两个对照程序复验图描述与解压后的图数据。

若需要单独复建某阶段，激活环境并设置 `export PYTHONPATH="$WORK/proto:$PWD"`，执行 `python rebuild.py --help`。参数依次为阶段名、上一个核心目录、空缺的目标路径、本地开发签名密钥路径和本机编译产物目录。未支持外部发布者托管的核心。布局不符、签名不匹配或缺少数据时停止，保留原始核心。

此次离线验证从留存的 C 版开始，用临时测试密钥和留存的内核重建 FADR2、multiD2。两个阶段的两个 rank 执行描述与全部计算图均与生产样本一致。重新打包的双卡输出头有效载荷分别为 831,209,472 和 831,414,272 字节，摘要均与生产样本匹配。原始 DCP 核心已清理，未重新执行该基础核心至 C 的转换、整套 GPU 编译与新部署推理。

### 从 multiD2 升级到 LA15

若已执行上节两条重建命令，直接进入第 4 节。已有符合本项目布局的 multiD2 时，在新版仓库的 `sm89-nemochonk` 目录使用原 `NEMO_STATE` 和完整编译环境。`WORK` 应含 `venv`、`proto` 及固定导出工具链，缺少时在新 WORK 运行 `./scripts/setup_env.sh "$WORK"`。保留旧二进制供回退。

```bash
export CUDA_VISIBLE_DEVICES=0,1
./scripts/build_runtime.sh "$WORK"
export PATH="$WORK/target/release:$PATH"
./scripts/upgrade_la15.sh "$WORK" "$NEMO_STATE/production/multiD2" "$NEMO_STATE/la15"
```

重建脚本要求源、目标位于同一文件系统，输出目录必须不存在。先复用 44 MiB 临时区，再重建两卡的 `prefill8192`。检查每卡日志中的 `exact fusion 28`、`wide 44`、`cut 28`。两个阶段都核对输入发布者、签名和受影响的资源块，写出后再次验证签名。私钥不匹配就停止。旧版若使用额外修改的图或缺少原签名密钥，从官方快照在新状态目录重新导出。

## 4. 本机启动、调用和停止

```bash
# 按导出结果填写完整路径，保留整个核心目录及关联数据文件
export CORE="$NEMO_STATE/la15/LA15/model.safetensors"
flare inspect "$CORE" --config "$NEMO_STATE/config.toml" \
  --publisher-keys "$NEMO_STATE/development-publisher.json" \
  --trust-store "$NEMO_STATE/trust.toml" --json >/dev/null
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
| 线上容量 | 单会话输入和输出合计最高 1,048,576 token。预留模式实测共享 3,497,984 token，27,328 页，每页 128 token。并发会话分摊容量 |
| 采样 | 配方默认 temperature 1.0、top_p 1.0、min_p 0.005。以所导出核心的采样范围为准 |

若启动失败，依次核对模块路径、P2P、可用显存、主机内存及锁页限制、签名文件和核心完整性。导出或运行前检查 `ulimit -Hn` 至少为 65536。出现 CUDA 错误或 Xid 时停止压测，保留内核日志和设备编号，先排除设备状态异常，再验证基线。

### 回退到 multiD2

先等请求排空，停止前台进程。恢复之前的 PATH，在原状态目录运行 `./nemo.sh run "$NEMO_STATE/production/multiD2/model.safetensors" reserved`。不要原位覆盖 LA15 或删除被引用的权重。旧启动命令启动成功后，核对 `/v1/models` 并做一次短问答。

## 仅升级运行时

保持已签名核心、图和权重不变时，可在独立目录编译服务端。以下命令从更新后的仓库根目录执行，示例使用 LA15。仍在使用 multiD2 时，将 `CORE` 那一行替换成 `export CORE="$NEMO_STATE/production/multiD2/model.safetensors"`。要改变图布局，请改走[从 multiD2 升级到 LA15](#从-multid2-升级到-la15)。保留旧二进制和原核心供回退。

```bash
cd sm89-nemochonk
export NEMO_STATE="$HOME/.local/share/flare-nemochonk"
export CORE="$NEMO_STATE/la15/LA15/model.safetensors"
export WORK="$HOME/nemochonk-runtime-la15"
export CUDA_VISIBLE_DEVICES=0,1
./scripts/build_runtime.sh "$WORK"
export PATH="$WORK/target/release:$PATH"
command -v flare
flare inspect "$CORE" --config "$NEMO_STATE/config.toml" \
  --publisher-keys "$NEMO_STATE/development-publisher.json" \
  --trust-store "$NEMO_STATE/trust.toml" --json >/dev/null
```

上述命令不启动第二个服务。对照 `scripts/prepare_runtime.sh` 中的 expected 核对 `git -C "$WORK/runtime" write-tree`。确认旧进程的活动、排队及 HTTP 在途请求都为零，再用 Ctrl+C 或 SIGTERM 停止，确认 GPU 和端口释放，执行 `./nemo.sh run "$CORE" reserved`。在新终端重启也需恢复 NEMO_STATE、CORE、CUDA_VISIBLE_DEVICES 和 PATH。不要只依据 `flare --version` 判断补丁，固定源码的版本号可能为 0.0.0。需要退回时排空、停服，将旧引擎目录置于 PATH 最前，再用相同配置和核心启动。若 inspect 报格式或签名不符，先停在旧版，核对来源和密钥，不能绕过校验。

## 验收缓存和工具调用

服务空闲后，从 sm89-nemochonk 目录在另一个终端执行。默认单路，四路和八路会占用更多 KV。按需要选择，不要在有其他流量时压测。

```bash
python3 check_cache.py --lanes 1
python3 check_cache.py --lanes 8
```

[验收脚本](check_cache.py)按独立材料依次测首次载入、原题重发、换末尾问题和修改正文。输出每批总输入、命中、重算、最慢首个非空思考或正文片段的秒数、编号完全匹配数。前两步询问 alpha，后两步询问 beta，最后一步更换正文中的 beta。先确认答案及 stop 原因，再比较重算量。只改末尾通常比修改正文重算更少。冷启和混合流量分开测，缓存紧张时仍会淘汰。该脚本不强制主机回迁，也不作为 Xid 压力测试。

工具回归要单独测。使用只读测试函数，分别验证普通调用、带引号与反斜杠的数组、流式分片以及多轮结果回填。按调用索引拼接参数，用 JSON 解析后逐值比对，核对 tool_call_id 和最终答案。不要执行模型返回的任意命令。短尾优化不应介入带工具定义的输入。若需排查换批故障，记录驱动、GPU、进程、时间、主机回迁次数、退出码与 `journalctl -k` 中对应的 Xid。退出码 70 表示复制完成状态无法确认，应先检查 GPU 与驱动，避免自动无限重启。

## 公开代码的验证范围

LA15 复核使用已有的双卡 multiD2 基础图，无 DUO。两卡分别完成 scratch 和 LA15 重建，每张满块图 7,552 个节点、10,951 条依赖边。重新编译的融合与打分内核反汇编和参考实现一致。新服务端完成离线 inspect。错误发布者的重建请求被拒绝。本次未在空白双卡机器重新执行全量导出、八路请求与驱动压力测试。

### 早期版本验证

固定源码树已在空工作目录准备并重复校验。Flare CLI 和 Heliopause 已编译，临时开发签名验证通过。用编译出的 CLI 执行 inspect，能读取双卡原版及定制版的签名核心。原始快照接入测试核对了 4 个分片和 60,861 个索引项。没有在公开版本上重新执行 GPU 导出、三阶段改图、八路推理和驱动压力测试全流程。

在 sm89-nemochonk 目录运行以下检查。完整 Helios 测试需要额外的模型模板，参见[仓库测试说明](../AGENTS.md#build-run-and-test)。单元测试不能证明某个驱动版本不会再出现 Xid。

```bash
python3 -m unittest test_profile
./scripts/prepare_runtime.sh "$WORK/runtime"
for test in near_cut_reserves_suffix nemo_tool_anchor_preserves_near2_and_releases_the_guard host_copy_drain_requires_positive_confirmation; do
  cargo test --locked --release --manifest-path "$WORK/runtime/helios/Cargo.toml" \
    --features runtime-core,server --target-dir "$WORK/target" --lib "$test" || exit 1
done
```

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
