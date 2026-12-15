# LLM-RPC

LLM-RPC 是一个 C++14 CPU 推理与 RPC 学习项目，支持 **Qwen3-0.6B 中文单轮问答**，兼容 Qwen2.5-0.5B-Instruct。Prefill 和 Decode 由两个独立进程执行，协调器通过 TCP RPC 传递请求内 KV 快照。Decode 恢复缓存后继续生成，无需重算 prompt。

## 验证摘要（历史 Qwen2.5 基准）

| 维度 | 结论 | 证据 |
| --- | --- | --- |
| 正确性 | 与官方 transformers 对照：分词与 chat 模板 35/35 一致，logits 最大绝对误差 5.8e-5（相对 2.7e-6），greedy 16/16 逐 token 一致 | [参考校验](docs/reference-check.md) |
| 分离推理 | Decode 侧 prompt 前向量为 0；单进程 / P-D 冷 / P-D 热三种模式输出逐 token 相同；单 token KV 24 KB，64 token 快照 1.5 MB | [推理基准](docs/benchmark.md) |
| 可靠性 | 客户端断连由每层推理检查点感知，取消发现延迟 0–28 ms，推理槽位毫秒级释放 | [取消传播](docs/cancel-propagation.md) |
| 性能 | P/D 回包 25 ms、完整交接约 40 ms，占端到端 0.17%–0.28%；decode 4.4 tok/s，受内存带宽约束（约 8.7 GB/s） | [推理基准](docs/benchmark.md) |

实测环境为 WSL2 + Qwen2.5-0.5B-Instruct（FP32 CPU）、单推理槽位；上表数字均可由 `scripts/bench.sh`、`scripts/cancel_demo.sh`、`scripts/ref_check.py` 复现。

## 系统架构

```mermaid
flowchart LR
    U[中文问题] --> C[协调器-分词与聊天模板]
    C -. 服务发现 .-> Z[ZooKeeper]
    P[Prefill Worker] -. 服务注册 .-> Z
    D[Decode Worker] -. 服务注册 .-> Z
    C -->|prompt token IDs| P
    P -->|KV 快照与首 token| C
    C -->|KV 快照与生成上限| D
    D -->|输出 token IDs| C
    C --> A[反分词后的文本回答]
```

- **原生推理**。项目内实现 FP32 CPU Transformer 前向、GQA、RoPE、RMSNorm 和 greedy 生成。支持 `stories260K`，以及由 `safetensors-cpp` 直接读取的 Qwen 官方 BF16 权重。Qwen 权重加载后以 FP32 计算。
- **请求内 KV Cache**。按层存储每条序列的 K/V，支持版本化快照、跨进程文件交接和 RPC 交接。恢复时校验模型指纹、张量形状和位置。
- **RPC 传输**。以 Muduo 和 Protobuf 实现 TCP RPC，支持 ZooKeeper 注册与发现、连接复用、完整收发、帧长度校验和建连及收发截止时间。
- **文本问答**。C++ 客户端负责 Qwen BPE、单轮聊天模板和反分词。运行无需 Python。当前使用 256 token 的模型上下文，提示词模板和问题也占用上下文。

## 本机环境（无需 sudo）

本机已将 CMake 3.22.1、Protobuf 3.12.4、Muduo 2.0.2、Boost 1.74、glog、ICU 70.1、ZooKeeper 3.4.13 和 Java 17 配置到 `~/.local/share/llm-rpc/env/`。包版本清单位于该目录的 `packages.txt`；未修改系统包或 shell 启动文件。

每次打开终端后，在项目目录加载环境：

```bash
source scripts/env.sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j4

# 本地 ZooKeeper 只监听 127.0.0.1:2181
./scripts/zookeeper.sh start
./scripts/zookeeper.sh status

# 运行短用例，验证单进程与 P/D
PROMPT_TOKENS=16 GEN_TOKENS=8 REPS=3 ./scripts/bench.sh

# 不再使用时停止本脚本启动的 ZooKeeper
./scripts/zookeeper.sh stop
```

ZooKeeper 配置、数据、PID 与日志保存在 `~/.local/share/llm-rpc/run/zookeeper/`。可用 `LLM_RPC_DEPS_ROOT` 覆盖依赖前缀（指向 `env/usr`），用 `LLM_RPC_STATE_DIR` 覆盖运行数据目录。依赖位于 Linux 文件系统，避免在 Windows 分区上处理软件包符号链接；`build/` 与 `bin/` 保留在项目内。新机器仍须安装前述依赖，本节环境路径仅描述当前机器。

## 快速运行 Qwen 问答

环境为 Linux 或 WSL Ubuntu。构建需 C++14 编译器、CMake、Protobuf 开发库及 `protoc`、Muduo、ZooKeeper 多线程客户端库、glog 和 ICU 开发库（Ubuntu 包名 `libicu-dev`）。运行分离推理还需可连接的 ZooKeeper 服务。

在 `~/Qwen3-0.6B/` 放置 `model.safetensors`、`config.json`、`tokenizer.json` 和 `tokenizer_config.json`，四个文件应使用同一官方版本。 [Qwen 官方模型文件](https://huggingface.co/Qwen/Qwen3-0.6B/tree/main)

在项目根目录构建并创建 worker 配置：

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 4
sudo systemctl start zookeeper

sed 's/^rpcserverport=.*/rpcserverport=8101/' bin/test.conf > bin/prefill.conf
sed 's/^rpcserverport=.*/rpcserverport=8102/' bin/test.conf > bin/decode.conf
```

在两个终端分别执行以下命令。两个终端都从项目根目录启动：

```bash
# 终端 1
./bin/llm_rpc_inference_worker prefill \
  "~/Qwen3-0.6B/model.safetensors" -i bin/prefill.conf

# 终端 2
./bin/llm_rpc_inference_worker decode \
  "~/Qwen3-0.6B/model.safetensors" -i bin/decode.conf
```

两个 worker 都输出 `RpcProvider start service` 后，在第三个终端发起问答：

```bash
./bin/llm_rpc_inference_client -i bin/test.conf --chat \
  "~/Qwen3-0.6B" \
  '1加1等于几？只回答数字。' 4 60000 42
```

最后三个参数依次为最大输出 token 数、RPC 超时毫秒数和请求 ID。使用 `Release` 构建可以缩短 CPU 前向耗时。

Qwen3 使用单轮、无工具、`enable_thinking=false` 的官方模板，不自动添加旧版 system 提示词。上下文上限仍为 256 token；这不代表模型官方上下文长度。加载器支持官方单文件 BF16 safetensors，将权重转换为 FP32 后计算，不支持量化权重。

Qwen3-0.6B 的隐藏维度为 1024、28 层、16 个 Q 头、8 个 KV 头、独立 head_dim=128；Q 投影宽度为 2048，逐头 Q/K RMSNorm 位于 RoPE 之前，QKV 无 bias。FP32 KV 每 token 为 224 KiB，64 token 为 14 MiB（不含快照头）；P/D 两侧需使用同一模型文件。旧模型快照不能交给新模型恢复。RPC 帧上限已从 8 MiB 调整为 64 MiB，以容纳 256 token 的 56 MiB KV；请一起重新编译并重启协调器和两个 worker。

迁移后的验证命令：

```bash
# Python 仅用于开发校验；Qwen3 需要 transformers>=4.51.0，以及 torch、numpy
python3 scripts/ref_check.py --model "~/Qwen3-0.6B" --root .
./bin/llm_rpc_prefill_check "~/Qwen3-0.6B/model.safetensors" 9
scripts/bench.sh "~/Qwen3-0.6B/model.safetensors"
```

上表及 `docs/` 中的实测数字来自 Qwen2.5，不代表 Qwen3 的正确性或性能；Qwen3 的完整权重与 RPC 基准需在具备模型和运行依赖的环境重新执行。

## 分段耗时与输出一致性验证

```bash
source scripts/env.sh
./scripts/zookeeper.sh start
PROMPT_TOKENS=16 GEN_TOKENS=8 REPS=3 ./scripts/bench.sh
# 仅测单进程
MODE=single PROMPT_TOKENS=16 GEN_TOKENS=8 REPS=3 ./scripts/bench.sh
```

脚本保留 Prefill、KV 编码、传输、导入与整段生成耗时，验证所测模式的输出一致、Decode 无 prompt 重算。结果位于 `/tmp/llm_bench/result.md`、`runs.jsonl` 和 `summary.json`，可通过 `WORK` 指定目录；热态预热样本不计入统计。完整参数见 [基准说明](docs/benchmark.md)。

## 项目结构

| 位置 | 内容 |
| --- | --- |
| `src/`、`src/include/` | RPC 客户端与服务端、连接池、服务发现 |
| `src/inference/` | 模型加载与前向、KV 快照、分词、推理协议和 worker |
| `example/` | 原有 Login RPC 客户端与服务端示例 |
| `third_party/` | 权重及 JSON 读取组件和对应许可 |
| `docs/` | 设计文档及请求时序图 |

## 实现进度与计划

| 阶段 | 状态 | 功能与验收 |
| --- | --- | --- |
| M0 单进程基线 | 已完成 | 原生权重加载和前向，以固定输入对照 logits 与 greedy token |
| M1 请求内 KV 与文件交接 | 已完成 | Prefill 导出快照，独立 Decode 进程恢复并续写，输出与单进程一致 |
| M2 RPC 分离 | 已完成 | 协调器经 ZooKeeper 路由并中转快照，已验证短读短写、超时恢复及 Decode 零 prompt 前向 |
| Qwen BF16 与文本问答 | 已完成 | 直接读取官方未量化权重，验证单进程、文件交接和 RPC 输出一致，实测中文单轮问答 |
| 三模式基准与分段耗时 | 已完成 | 单进程 / P-D 冷 / P-D 热三种模式，输出快照字节与 prefill、编码、传输、导入各段耗时；三种模式输出逐 token 一致，详见 [推理基准](docs/benchmark.md) |
| M3 跨请求复用 | 待实现 | Prefill 侧按模型指纹、快照配置和完整 prompt token 序列查找不可变快照，命中时跳过 Prefill。按字节预算做 LRU 淘汰，传输期间保持快照引用有效 |
| Qwen 独立参考校验 | 已完成 | 与官方 transformers 对照：分词与 chat 模板 35/35 一致、logits 最大绝对误差 5.8e-5、greedy 16/16 逐 token 一致，见 [参考校验](docs/reference-check.md) |
| Qwen Q4_K_M GGUF | 待实现 | 读取 GGUF 元数据与量化张量，验证量化模型的输出，记录耗时及内存占用 |
| 运行时扩展 | 待实现 | CUDA、连续批处理和流式输出 |

基准显示 P/D 交接开销约占端到端 0.17%，剩余成本受链路带宽与 CPU 前向支配；M3 将在其基础上增加跨请求 KV 复用，验收覆盖重复 prompt 命中、不同 token 序列未命中及超预算淘汰，复用收益需通过新的基准验证。基准方法与数据见 [推理基准](docs/benchmark.md)，客户端断连后的槽位释放见 [请求取消传播](docs/cancel-propagation.md)。
