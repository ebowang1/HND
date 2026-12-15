# Dualpath H2D 绕行 Kernel 设计

> 本文独立说明 `code draft/HND` 中新增的 dualpath 对照实现：它的目标、三条数据路径、代码位置、测试方法、实测结果和当前限制。
>
> 当前状态：**已在 238 的 H20 + CX7 环境完成 Demo 级正确性、NIC 流量和带宽验证；尚未接入真实 SGLang 调度和 EP 仲裁。**

## 一、设计目的

现有 In-Kernel QoS 方案在 EP 高优通信期间，通过 SM 搬运 Kernel 内的暂停、恢复和 CTA 限流，减少低优 KV load 对通信资源的影响。

本对照组回答另一个问题：

> 如果不依赖 SM 直接读取 Host 内存，而是让网卡 DMA 完成 Host DDR→GPU HBM 搬运，能否形成一条不同的低优数据路径？

因此测试保留三条路径：

| 路径 | 数据面 | 用途 |
| --- | --- | --- |
| Native SM | SGLang 通用 KVCacheIO，SM 直接读 Host、写 HBM | 原生基线 |
| QoS SM | 同系列通用 Kernel + In-Kernel 信号控制 | 当前降速方案 |
| NIC detour | CPU 或 GPU 生成 RDMA WRITE/SGE，NIC 从 Host gather 并写 HBM | 绕行对照组 |

NIC 路径的价值主要是**卸载数据面、减少 SM 数据搬运和 copy engine 使用**，不是保证比 PCIe 直搬有更高带宽。

## 二、实际数据通路

实现支持两种发起方式，数据面均为**本机 loopback + RDMA WRITE/SGE**：

```text
Host 上的源索引 ──CPU 组 WQE（主对照，对应旧 T0 s2host）─┐
                                                        │
GPU 上的源索引 ──gpu_write_gather_kernel 组 WQE（备选）──┤
                                                        ▼
                                         写 Host SQ + 敲 NIC doorbell
                                                        │
                                                        ▼
                         CX7 从 MR 注册的 pinned Host DDR 读取多个离散块
                                                        │
                                                        ▼
                         同一块 CX7 将数据 DMA 写入 MR 注册的 GPU HBM
                                                        │
                                                        ▼
                                         Host 轮询 CQ，确认传输完成
```

- `nic-mode=cpu-host`：调用 `gather_write_host_indices`，CPU 从 Host 索引构造 WQE，是对齐旧 T0 的主要对照；
- `nic-mode=gpu`：调用 `gather_gpu`，由 GPU Kernel 构造 WQE，用于单独分析 GPU 发起成本。

两者都是 RoCE v2 RC QP 自连的本机 RDMA 路径，不是 TCP/UDP socket，也不是 `cudaMemcpyAsync`。

### 路径边界

- 数据不经过交换机，不出物理链路；
- loopback 主要作用于 NIC 接收/DMA 管线；
- loopback 下不能声称 DSCP、ETS、PFC 等出口调度机制生效；
- 若未来要研究交换机和出口 QoS，需要单独使用 cross-NIC，并验证物理计数器。

## 三、为什么不直接用 RDMA READ

对于离散 Host 源：

- RDMA READ 的远端地址需要按消息描述，离散小块会产生大量 WR，并受 `max_rd_atomic` 限制；
- RDMA WRITE 的本地 SGE 列表可以描述多个离散 Host 块；
- 当前 CX7 的 `max_send_sge=30`，最多可将 30 个 entry 聚合到一个 WR；
- 一个 WR 写入一段连续 GPU 范围，适合 gather。

因此当前绕行 Kernel 使用 **WRITE/SGE gather**，不是逐项 READ。

## 四、代码位置

### 4.1 已复用的 CUDA / RDMA 实现

目录：`code draft/HND/csrc/hnd_ib/`

| 文件 | 作用 |
| --- | --- |
| `gpu_gather.cu` | `gpu_write_gather_kernel`：GPU 构造 WQE、写 SQ、敲 doorbell |
| `mlx5_wqe.cuh` | mlx5 WQE 布局、SGE 和 doorbell 操作 |
| `gpu_qp.cpp/.hpp` | 将 SQ、doorbell record 和 NIC MMIO 暴露给 CUDA |
| `ib_loopback.cpp/.hpp` | QP 建连、MR 注册、RDMA 提交与 CQ 轮询 |
| `ib_engine.hpp` | Host/GPU 缓冲区、MR 和引擎生命周期 |

`code draft/HND` 与参考目录 `Qos代码仓/HND` 的核心 CUDA 实现一致，没有另写一套不兼容的 WQE 格式。

### 4.2 新增 dualpath 对照层

| 文件 | 作用 |
| --- | --- |
| `hnd/dualpath.py` | `NicWriteGatherPath`：持有 NIC/QP/MR 资源，提供统一 gather 接口 |
| `tests/test_dualpath.py` | Native SM、QoS SM、NIC 三方正确性和带宽测试 |
| `DUALPATH_DESIGN.md` | 本文档 |

QoS 侧复用：`code draft/in_kernel_qos_demo/in_kernel_qos.py` 和 `csrc/hicache_qos_kernels.cu`。

容器内对应目录：

- `/vllm-workspace/HND/`
- `/vllm-workspace/in_kernel_qos_demo/`

## 五、对照语义

当前测试是 **gather**：

```text
dst[i] = host[src_indices[i]]
```

约束如下：

- 源索引是随机的；
- 目的索引为 `0..N-1`，即目的连续；
- item 大小固定；
- 三条路径读取同一份物理 pinned Host 数据；
- Native 和 QoS 的目的 tensor 不同，但索引和预期数据完全相同；
- NIC 使用自己的 MR 注册接收缓冲区，通过 `read_recv` 校验数据。

不能把当前结果解释为任意目的 scatter 的性能。一个 RDMA WRITE WR 只有一个远端地址；任意目的离散需要拆成更多 WR，数据通路和性能都会改变。

Host 源数据在引擎构造时复制到 MR 注册的 staging 缓冲区，**该初始化复制不计入带宽测试**。三条路径随后都读取这块相同的 Host 缓冲区。

## 六、完成语义与计时口径

两种 NIC 路径都由 Host 轮询 CQ 确认 DMA 完成：

- `cpu-host`：CPU 构造并提交 WQE，再等待 CQ；
- `gpu`：CUDA Kernel 构造 WQE 并敲 doorbell，再等待 CQ。

它们都不是“调用返回时仅完成入队”的普通异步 CUDA 拷贝。

测试使用完整 wall-clock 时延：

- Native/QoS：launch + `torch.cuda.synchronize()`；
- `cpu-host` NIC：CPU WQE 构造/提交、NIC DMA 和 Host CQ 等待；
- `gpu` NIC：Kernel、WQE 提交、NIC DMA 和 Host CQ 等待；
- 每条路径、每个形状取 50 个样本并报告 P50；
- `read_recv` 只在正确性校验阶段执行，不计入带宽；
- 正式测量不包含 QP/MR 创建、Host staging 初始化和结果校验。

这也意味着：**当前 NIC 路径不能直接进入 CUDA Graph**，因为捕获阶段不会执行 Host CQ 轮询。

## 七、正确性验证

测试包含以下门禁：

1. Native/QoS 输出逐字节一致；
2. Native/QoS 的 guard rows 保持初始值，检测越界写；
3. NIC 输出通过 `read_recv` 的 system fence/volatile load 校验，避免读取陈旧 L2；
4. `NicTrafficMonitor` 检查真实 NIC 计数器变化；
5. 正式测试退出码为 0 后才记录带宽。

在 4096×1KiB 的验证中，`mlx5_bond_4` 观察到约 `4.07MB` 接收流量，与 4MiB 载荷及协议开销一致。

## 八、H20 + CX7 实测结果

主对照采用与旧 T0 一致的方向：GPU 1、`mlx5_bond_4`（与 GPU1 为 PIX）、CPU 发起、64 QP、每 WR 最多 30 SGE、4096 items、目的连续、NUMA node 0。

| item 大小 | Native SM (GB/s) | QoS SM (GB/s) | NIC detour (GB/s) | NIC 相对 Native |
| --- | ---: | ---: | ---: | ---: |
| 1KiB | 38.14 | 32.71 | 33.20 | -12.96% |
| 2KiB | 43.96 | 39.41 | 40.54 | -7.78% |
| 4KiB | 47.11 | 43.69 | 45.89 | -2.59% |
| 8KiB | 48.06 | 45.68 | 48.56 | -1.05% |
| 16KiB | 48.81 | 46.74 | 50.49 | -3.45% |
| 32KiB | 49.40 | 47.38 | 51.38 | -4.02% |
| 64KiB | 49.32 | 47.39 | 51.93 | -5.30% |

日志：`/tmp/dualpath_h2d_cpu_host_64qp_bond4_numa0_all_gpu1.log`。

### 结果解读

在正确的 NIC 和拓扑下，HND 与 Native SM 很接近；8KiB 以上 NIC 略高。这里的负损失只表示本次测量中 NIC 更快，不能单独宣称方案普遍加速。

早期使用 `mlx5_bond_2`、GPU 发起、8 QP 时，NIC 只有约 18～23GB/s。原因不是单一的“数据过两次 PCIe”：

1. `mlx5_bond_2` 与 GPU1 是 `NODE`，而旧 T0 使用的 `mlx5_bond_4` 与 GPU1 是 `PIX`，NIC→GPU 的拓扑不同；
2. GPU 发起需要 SM 生成 WQE，CPU 发起则直接在 Host 构造 WQE；
3. QP 数、索引位置、内存分配和 NUMA/CPU 绑定也不同。

相同 CPU 发起、64QP 下，`bond_2` 仍只有约 19～21GB/s，而 `bond_4` 达到约 33～46GB/s（1/2/4KiB），说明**拓扑选择是这次差异的主要因素**。

旧 T0 文档中 HND 的 1/2/4KiB 分别约为 35.16/42.16/46.86GB/s，本次为 33.20/40.54/45.89GB/s；Native 实现、内存池、测量时间和系统状态不同，数值不要求逐项相同，但量级和趋势一致。

因此，不能把早期低带宽解释为 HND 的必然结果，也不能只归因于两次 PCIe 数据移动。Native/QoS 的数值与其他 CUDA Event 测试也受缓冲区、目的布局和 wall-clock 口径影响，不能跨表直接比较。

## 九、与 In-Kernel QoS 的关系

当前 dualpath 对照是：

```text
路径 A：SM 直接搬运 + In-Kernel QoS
路径 B：NIC RDMA WRITE/SGE 绕行
```

当前 `NicWriteGatherPath` **没有实现暂停、恢复或动态限流**，这是有意保留的对照边界。

需要区分：

- 停止生成新的 WQE：可以在未来扩展中实现；
- 暂停已提交给 NIC 的 WQE：不能通过现有 SM 信号召回；
- 限制活跃 QP/WR：需要重新定义限流粒度，不能直接照搬 CTA 限流；
- CUDA Graph：需要额外解决 GPU 内 CQ 等待或其他完成机制。

因此，不能把 NIC 路径称为“与 QoS Kernel 完全同语义的替代实现”。

## 十、构建与复现

在 `bo-sglang` 容器中执行：

```bash
cd /vllm-workspace/HND
HND_ENABLE_GIN=0 HND_ENABLE_IB=1 \
  /vllm-workspace/.sglang_venv/bin/python setup.py build_ext --inplace
```

运行完整对照：

```bash
cd /vllm-workspace/HND
set -o pipefail
taskset -c 0-15 numactl --membind=0 env \
  PYTHONPATH=/vllm-workspace/HND:/vllm-workspace/in_kernel_qos_demo \
  timeout 600 /vllm-workspace/.sglang_venv/bin/python -u tests/test_dualpath.py \
  --gpu 1 --device-name mlx5_bond_4 --nic-mode cpu-host \
  --num-qps 64 --gpu-num-qps 8 \
  --shapes 1024 2048 4096 8192 16384 32768 65536 \
  --num-items 4096 --warmup 2 --iters 25 \
  2>&1 | tee /tmp/dualpath_h2d_cpu_host_64qp_bond4_numa0_all_gpu1.log
```

如需单独复现 GPU 建 WQE 的路径，将 `--nic-mode cpu-host` 改为 `--nic-mode gpu`，并将 `--num-qps` 改为 8。更换机器或 GPU 时必须先根据 `nvidia-smi topo -m` 重新选择 NIC，不能直接照搬 `mlx5_bond_4`。

小批量冒烟：

```bash
cd /vllm-workspace/HND
PYTHONPATH=/vllm-workspace/HND:/vllm-workspace/in_kernel_qos_demo \
  /vllm-workspace/.sglang_venv/bin/python -u tests/test_dualpath.py \
  --gpu 1 --shapes 1024 --num-items 16 --guard-items 8 \
  --warmup 0 --iters 1
```

## 十一、依赖与当前限制

依赖：

- mlx5 / RoCE v2 / ibverbs / libmlx5；
- `nvidia_peermem` 和可注册的 GPU HBM MR；
- NIC BAR 可通过 `cudaHostRegisterIoMemory` 暴露给 CUDA；
- 合适的 GPU↔NIC PCIe 拓扑；
- pinned Host 源内存。

当前限制：

1. 只实现连续目的 gather，未实现任意目的 scatter；
2. 每种 item 大小创建一个引擎，尚非任意运行时变长接口；
3. Host 数据需要 staging 到已注册缓冲区，真实 SGLang 接入时应研究外部 MR 注册；
4. GPU 发起模式仍需要 SM 写 WQE，GPU 饱和时可能产生明显调度延迟；CPU 发起模式也需要 CPU 提交和 CQ 等待；
5. Host CQ 轮询使其不能直接进入 CUDA Graph；
6. 尚未实现 NIC 路径的 PAUSE/RESUME、QP 动态限流或 dualpath 自动切换；
7. 尚未与真实 EP 并发，未验证 TTFT、TPOT 或 SLO；
8. 已做基本 CPU/GPU 发起对照，但尚未在 GPU 满载下比较两者；
9. 未验证 cross-NIC、交换机出口 QoS 或多机路径。

## 十二、后续工作建议

1. 在相同 EP 负载下比较 SM QoS 与 NIC 绕行的 EP P99、低优吞吐和 SM 占用；
2. 在 GPU 满载和真实 EP 并发下比较 CPU/GPU 发起模式，分离发起成本与 NIC 数据面收益；
3. 将外部 SGLang pinned KV pool 注册为 MR，去掉初始化 staging 复制；
4. 如必须支持任意目的 scatter，评估逐项 WR 的目的地址开销；
5. 如必须支持 CUDA Graph，先设计 GPU 内 CQ 等待及错误恢复；
6. 如需 NIC 侧降速，定义 QP/WR 粒度控制，并单独测量在途 WQE 排空时间。

当前实现可以作为后续 dualpath 实验的**可运行对照基线**，但不能直接当作生产 KV load 的完整替代方案。

## 十三、接入 SGLang（三臂对照）

### 13.1 接入位置

SGLang 侧的 NIC 臂位于 `sglang-all/python/sglang/srt/mem_cache/nic_h2d.py`，与既有的 In-Kernel QoS 臂并列，二者互斥。三臂由启动参数区分：

| 臂 | 关键参数 | H2D | D2H |
| --- | --- | --- | --- |
| default | 无 | 原生 SM kernel | 原生 SM kernel |
| uniq | `--enable-prefill-ep-qos` | QoS kernel + 暂停/恢复 | 同左 |
| hnd | `--hicache-nic-h2d` | NIC RDMA WRITE | **原生 SM kernel** |

### 13.2 为什么是三段，而不是一段

HiCache 的 `load_to_device_per_layer` 要把 `host_pool[layer][host_indices]` 写入离散的 `device_pool[layer][device_indices]`，而 `IBGather` 只能写**连续**目的地，且数据源必须是自己的 MR staging。因此 NIC 臂实际执行：

```text
host_pool[layer][host_indices]  --① host index_select-->  staging rows
staging rows                    --② NIC RDMA WRITE/SGE-->  device recv buffer
device recv buffer              --③ device index_copy_-->  device_pool[layer][device_indices]
```

其中 ① 是 pinned host 内存的行拷贝，③ 是 HBM 内的行拷贝；只有 ② 走 NIC。**这两段额外拷贝是 NIC 臂相对原生 kernel 的结构性开销，必须如实报告，不能归因于 RDMA 本身。**

`nic_h2d.py` 为每层记录 `staging_s`、`nic_s`、`completion_s` 三段耗时（`NicH2dPlan.stats()`），使论文可以分别给出「NIC 传输」与「该臂端到端」两个数。

### 13.3 正确性与范围

- 数据可见性：`read_recv` 使用 system-scope fence 加 volatile load，规避 GPUDirect RDMA 绕过 GPU 缓存导致的陈旧读；不可用 `.clone()` 代替；
- DSA 的 indexer sidecar 保持原生 kernel，启动日志会显式告警；只有主 KV 池走 NIC；
- `offload_all` 在 NIC 臂直接抛 `NotImplementedError`，因为 HND 没有「离散设备行 → 离散 host 槽位」的原语。**NIC 臂的 D2H 由未绑定的原生路径承担**，这也意味着该臂不是「NIC 替代 QoS」的同语义实现；
- 不支持 draft KV 池；`hnd` 与 `uniq` 同时出现会在启动期报错，不允许混臂。

### 13.4 关键参数

| 参数 | 默认 | 说明 |
| --- | --- | --- |
| `--hicache-nic-max-fetch` | 8192 | 单批最大行数，决定 staging 显存 |
| `--hicache-nic-num-qps` | 64 | loopback QP 数（对照文档 §8 的最优档） |
| `--hicache-nic-qp-depth` | 64 | 每 QP 发送队列深度 |
| `--hicache-nic-device` | 自动 | 默认按 GPU 索引选 `mlx5_bond_<gpu+1>`；TP16 下**不要**全局指定单张网卡 |

默认自动选卡的前提是「每张 GPU 与同名 bond 处于同一 PCIe switch」，需用 `nvidia-smi topo -m` 核实；拓扑不同时必须显式覆盖。

### 13.5 已知限制（与本文 §11 一致）

1. staging 与 device 回填两段拷贝仍存在，需要外部 MR 注册才能消除（§12 第 3 条）；
2. NIC 路径无 PAUSE/RESUME，因此 hnd 臂**不是** QoS 机制，而是数据面绕行对照；
3. Host CQ 轮询是同步的，不能进入 CUDA Graph；
4. 尚未在真实 EP 并发下验证 TTFT / TPOT。

### 13.6 本地验证口径

`test/manual/hicache/test_nic_h2d_arm.py` 用假引擎锁定接线语义（三段顺序、越界拒绝、异池拒绝、D2H 拒绝、参数校验），**不测量带宽**。带宽结论仍以本文 §8 的 H20 + CX7 实测为准。
