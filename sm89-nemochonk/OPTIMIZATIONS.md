# 双卡 SM89 的计算图与性能边界

[部署入口](README.md)负责基础核心。以下三个标记对应三个不同的本地核心。所有计算图改写都在准备阶段完成，服务阶段由 Flare 执行捕获好的程序。

| 核心 | 主要变化 | 对照方法 |
|---|---|---|
| C | TP2 分片、临时显存复用、单路主头与草稿头优化 | [解码改写](converters/decode.py)、[输出头实现](kernels/nv.cu)和[打包脚本](kernels/pack_head.py) |
| C-FADR2 | 加宽预填充 MoE、跳过注意力尾部空块、替换候选合并、重排通信依赖 | [verify_prefill.py](verify_prefill.py) 读取 C 和 C-FADR2 |
| C-FADR2-multiD2 | 合并单路解码的索引打分，复用候选合并内核 | [verify_graphs.py](verify_graphs.py) 读取 C-FADR2 和 C-FADR2-multiD2 |

## 基础导出

- [Recipes 补丁](patches/recipes.patch)保留检查点的专家打包格式，适配 SM89 上的变长注意力、密集层和 MoE。密集预填充采用混合 FP8 路径，M 至少为 256，逐行量化的 K 门槛为 2,048。小批量验证图不走这条大矩阵路径。
- 两个 rank 分摊上下文 KV。每个 rank 计算本地候选，再合并两侧候选。分片的逻辑位置、局部位置和回滚状态必须一致。Pixtral 的 30 层塔分片，前端和适配层保留副本。临时存储只允许不重叠的生命周期复用。预留的页数还受权重、图数量和服务显存限制影响。
- [FlashInfer 补丁](patches/flashinfer.patch)包含 Ada 的 b12x 算子、持久化 DSA 索引与双卡通信支持。这里采用 PCIe i8_ring。运行时启用 TP2 remote push，关闭小 M 路径的主机屏障重置。外部环境变量是这组特定源码的配套选项，换用其他版本需逐项核实。
- [引擎补丁](patches/inference.patch)处理映射主机内存的复制端点与注册边界，导出连续的投机验证宽度，并为长文本增加可选前缀快照。末尾用户消息很长时，模板标记的位置可能离实际问题很远。调度器对符合条件的文本，按最大分块取整，在末尾留出至少八分之一块，再把该位置交给现有保留策略评估。已有近邻边界、图像、特殊条件窗口、指定预填充跨度或提示词 logprobs 等情况会限制此路径。命中取决于共享前缀与缓存压力。可用相同长材料配不同末尾问题，比较响应中 timings.cache_n 与 prompt_ms，并检查新问题确实被回答。

## 单路输出头

每卡主头形状为 131,072 × 3,072。每 8 个 BF16 值组成一组，低 8 位原样存放，符号和受限高位编码进 4 位。超出编码范围或元数据为零时，整组转入例外表。两卡例外组分别为 46,067 和 58,824。生产验证中每卡 402,653,184 个原值逐位还原。BF12 无损仅指这份主头的存储。

草稿头从 BF16 主头构造，每 16 个值共用一枚 E4M3 缩放，权重用 E2M1，保留完整词表。这一步有量化误差，草稿分布和接受率可能变化。单路图使用新头，其他批量仍引用基础头，因而额外占用约 794 MiB/卡。

```bash
# 输入为单个 rank 的连续小端 BF16 原始矩阵，无 safetensors 头
python kernels/pack_head.py rank0.bf16 "$WORK/packed-rank0"
nvcc -O3 -arch=sm_89 --cubin kernels/nv.cu -o "$WORK/nv.cubin"
nvcc -O3 -arch=sm_89 --cubin kernels/select2.cu -o "$WORK/select2.cubin"
```

打包脚本需要 NumPy。normal、exception、four 分别为压缩主表、例外表与草稿表。它们无法直接作为 Flare 核心加载。生产图还要声明权重资源、映射地址、模块、函数和同步依赖。此次离线重编译的 nv.cubin 与生产样本完全一致。select2.cubin 的 cuobjdump SASS 输出相同，二进制文件有差异，原因尚未确定。独立复核时默认匹配生产样本。对本地新建核心，给 verify_graphs.py 追加第三个参数指向同一次构建产生的 select2.cubin，核对其与 FADR2 内嵌模块的摘要。

## 预填充

只针对 prefill4096、prefill6144、prefill8192。下列差异文件分别以打过基础补丁的 FlashInfer 为起点，适用于给定形状的独立编译。FC1 和 FC2 两份变体修改同一源文件，分别生成，不能依次叠加到通用模块。

| 变体 | 针对的瓶颈 | 绑定条件 |
|---|---|---|
| [wide.diff](kernels/wide.diff) | 加宽 FC1，减少重复读入 | 128 线程，grid.x 从 64 到 16，共享内存 16,192 B |
| [second.diff](kernels/second.diff) | FC2 输出块扩至 128，保留 FP8 MMA 和 FP32 原子累加 | 128 线程，grid.x 从 12 到 6，共享内存 15,936 B |
| [attcut.diff](kernels/attcut.diff) | 扫描全部 2,048 个位置，定位最后有效块，避免中间空洞提前截断 | 每块 64 列，128 线程，共享内存 44,880 B |
| [select2.cu](kernels/select2.cu) | 两卡候选合并，4,096 选 2,048 | 256 线程，动态共享内存为零 |

通信重排先检查两半输入、量化收发缓冲区、输出和信号地址。确认不冲突后，每图对 101 组通信放宽第二半量化的依赖，保留消费者与信号顺序。具体边关系见 [pipeline](verify_prefill.py)。不能把固定节点偏移直接套到其他核心。

同一组权重，分别启动服务并预热短请求，每格一次，仅命中 13 个模板 token。按服务端新算 token 统计。

| 输入 | C，token/s | C-FADR2，token/s | 预填充耗时变化 |
|---|---:|---:|---:|
| 源码 33,901 | 15,288 | 18,818 | 2.217 → 1.801 秒 |
| 中文表 99,998 | 15,155 | 18,836 | 6.597 → 5.308 秒 |
| 英文检索 131,118 | 15,064 | 18,794 | 8.703 → 6.976 秒 |
| 英文检索 500,046 | 13,388 | 16,158 | 37.351 → 30.947 秒 |

FC2 抽测中 BF16 输出有 14 / 6,291,456 个元素不同，原内核重复运行有 13 个不同。注意力尾块的 13 组边界样本中 BF16 输出和 FP32 LSE 逐位相同。验证覆盖空行、短行、空洞和不齐行，不能推及全部输入。

## 长上下文解码

单路 speculative1x1 至 speculative1x4 的每条索引链有 9 段打分和 9 个局部 TopK。把打分合成一次连续写入，保留 9 个原 TopK 窗口、偏移和后续归并次序。删除多余节点时重连边，刷新图中实际引用的函数表。候选合并复用预填充已加载的 merge2。只处理单路图，多路并发不能套用此收益。

参考实现检查工作区大小、窗口偏移、网格、共享内存、边依赖及函数签名。它依赖固定布局。跨 300K 的速度变化同时受有效索引长度、投机宽度和每轮实际产出影响。比较同一组提示词的原生解码耗时，还需区分不同草稿接受率以及缓存命中对首 token 时间的影响。

## 离线复核

仅对自己持有且信任的匹配核心运行。使用与 Python protobuf 兼容的现代 protoc，从固定引擎源码生成绑定，安装 zstd 命令行工具。变量 C、FADR2、MULTID2 各指向包含 model.safetensors 及关联数据文件的完整目录。

```bash
proto="$WORK/inference/helios/proto"
mkdir -p "$WORK/proto"
protoc -I "$proto" --python_out="$WORK/proto" "$proto"/{runtime_core,core}.proto
PYTHONPATH="$WORK/proto" python verify_prefill.py "$C" "$FADR2"
PYTHONPATH="$WORK/proto" python verify_graphs.py "$FADR2" "$MULTID2"
```

复核器只在内存中改写并比对图描述和解压后的图数据。第一步从目标核心读取新增函数编号，第二步复用已存在的候选合并模块。生产样本每卡 52 张图，第一步重写 3 张，第二步重写 4 张，两步中所有图都通过逐字节比对。这项测试不验证全部权重、签名或 GPU 数值正确性。若布局断言失败，请保留原始核心，重新分析地址别名、并行依赖和数值，不要关闭断言。
