# HND — Host DDR → NIC → Device HBM 离散小数据传输

> 与 In-Kernel QoS 的三路对照实现、实测结果和使用方式见 `DUALPATH_DESIGN.md`。

一个独立模块，实现**不走常规 PCIe H2D 拷贝**的主机到设备数据搬运：由 GPU kernel 主动发起单边 RDMA READ，
让网卡从固定住的 host DDR 取数，再直接 DMA 写入 GPU HBM。目标负载是**大量离散小块**（默认 1K个 1KB）。

设计范式来自本仓库的Engram（`deep_ep/include/deep_ep/impls/engram_fetch.cuh`）：GPU 发起、按索引 gather、
每warp 一条消息、多 QP 并行、doorbell 聚合、issue/wait 分离。HND 把其中"远端 rank 的 HBM"换成"本机 CPU DDR"。

---

## 1. 数据路径与取舍

```
   [Host DDR (pinned, 注册进 NCCL window)]
              |① NIC 发起 PCIe read
              v
          [ CX7 NIC ]
              |  ② NIC 发起 PCIe write（若与 GPU 同 PCIe switch 则走 P2P，不上 root complex）
              v
   [GPU HBM (NCCL window)]
```

**必须先认清代价**：CX7 单口 400 Gb/s ≈ 50 GB/s，低于 PCIe Gen5 x16 的 ~55–64 GB/s。
纯带宽上这条路**不可能赢过一次连续的 `cudaMemcpyAsync`**，而且同一份数据在 PCIe 上过两次
（NIC 读 + NIC 写）。如果 GPU 与 NIC 不在同一 PCIe switch 下，root complex 的带宽消耗是 2×。

**真正的收益只有三条**：

1. **离散 gather 不需要 CPU 打包**。1K 个不连续 1KB，memcpy 路线要么发 1K 次（launch 开销爆炸），
   要么先在 CPU 上 gather 成连续 buffer（吃 CPU 内存带宽 + 增加延迟）。网卡的 scatter-gather 天生做这件事。
2. **零 CPU 参与**。索引由 GPU 产生、由 GPU 发起传输，CPU 不在关键路径上。
3. **不占 copy engine，几乎不占 SM**（1K 条消息只要几个 CTA 写 WQE）。

**因此必须打赢的对手不是 memcpy，而是 zero-copy SM gather**（`cudaHostRegister` 后让 SM 直接读 host 内存）。
它同样免CPU 打包、同样支持离散访问，只是要烧 SM 且 PCIe 小包读效率较低。
`tests/test_latency.py` 把它作为一等基线并列输出——**如果 RDMA 路径打不赢它，就不该用这个方案**。

---

## 2. 代码结构

```
HND/
├── csrc/
│   ├── python_api.cpp           pybind 入口
│   └── hnd/
│       ├── common.hpp           异常 / 环境变量 / 断言宏
│       ├── ptx.cuh              elect_one_sync 等最小 PTX 工具
│       ├── gin.cuh              ★ 双 window 的 GIN 封装（host window 作源，device window 作目的）
│       ├── kernels.hpp          launch 函数声明
│       ├── gather.cu            ★ RDMA gather kernel（issue / wait / fused）
│       ├── baseline.cu          对照基线 kernel（zero-copy gather、reference gather）
│       ├── context.hpp/.cu★ NCCL 通信器 + GIN context + host/device window 注册与探测
│       └── engine.hpp           GatherEngine：预分配所有 buffer，pybind 类
├── hnd/
│   ├── engine.py                HNDGather Python API
│   ├── probe.py                 拓扑 / RDMA 设备 / window 能力探测 +网卡计数器校验
│   └── bench.py                 延迟分布测量（p50/p90/p99）
├── tests/
│   ├── test_gin.py             第 0 步：确定 rank 布局 / GIN 可用性
│   ├── test_probe.py           第 1 步：环境与能力探测（单进程）
│   ├── test_correctness.py     第 2 步：正确性
│   └── test_latency.py         第 3 步：延迟与基线对比
├── setup.py / build.sh
```

### 与 DeepEP 现有实现的关键差异

| 点 | DeepEP Engram | HND |
|---|---|---|
| RDMA 源 | 远端 rank 的 HBM | 本机（或对端）CPU DDR |
| window | 单个 window兼作源和目的 | **两个 window**：host window + device window |
| 地址换算 | `ptr - lsa_base_ptr` | 直接传逻辑 offset，热路径无指针运算 |
| peer | 多rank，per (qp, peer) 一个 request | 单 peer，per QP 一个 request |
| 完成 | issue kernel + wait kernel | 额外提供 **fused 单 kernel**（省一次 launch） |
| 消息 | 一entry 一消息 | 可选 **run-length 合并**连续索引 |

`handle::NCCLGin::get()` 不做 NVLink/对称指针短路（对比同文件 `put()` 的注释
"local or NVLink put will also go through NIC via this API"），所以 self-rank 的 GET 会真正下发到网卡——
这正是"强制绕道 NIC"所需的语义，HND 的 `gin.cuh` 沿用了这一点。

---

## 3. 快速开始

```bash
cd HND
bash build.sh                                # 就地编译（从Windows 检出时无执行位，故用 bash 调用）

torchrun --nproc-per-node=2 tests/test_gin.py# 第 0 步：确定 rank 布局（见下节）
python tests/test_probe.py                   # 第 1 步：go/no-go 探测
export HND_HOST_WINDOW_MODE=<探测给出的模式>   # 固定 window 注册方式

torchrun --nproc-per-node=2 tests/test_correctness.py
torchrun --nproc-per-node=2 tests/test_latency.py
torchrun --nproc-per-node=2 tests/test_latency.py --cuda-graph --with-memcpy-gather
```

### 需要几台机器？rank 怎么摆

**rank 对应 GPU，不对应网卡。** 单台 H20（8 卡）起 `--nproc-per-node=2` 就是 2 个 rank 各占一个 GPU，
NCCL 自动为每个 rank 选拓扑上最近的 CX7。**不需要两台机器。**

对自环场景（`src_rank=-1`），**第二个 rank 完全不干活**——数据流全在 rank 0 内部
（它自己的 DDR → 它自己的 NIC → 它自己的 HBM）。它存在的唯一目的是让 NCCL 愿意去初始化
RDMA 传输，因为 GIN 是搭在 RDMA transport 上的。

由此产生一个必须先测的风险：**单节点内所有 rank 都在同一 NVLink 域时，NCCL 可能判定"不需要网络"
而跳过 IB 传输初始化，导致 `ginType == NCCL_GIN_TYPE_NONE`，GIN 直接拿不到。**
`tests/test_gin.py` 就是为这件事准备的，按下面顺序试，命中即停：

```bash
# ① 单机2 卡，最省事，先试这个
torchrun --nproc-per-node=2 tests/test_gin.py

# ② 失败则强制 NCCL 在单节点内也建立网络传输
NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 torchrun --nproc-per-node=2 tests/test_gin.py

# ③ 指定具体 CX7 端口（先用 ibstat 确认设备名）
NCCL_IB_HCA=mlx5_0 NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 torchrun --nproc-per-node=2 tests/test_gin.py

# ④ 兜底：两台机器各 1 卡，跨节点必走 RDMA，GIN 一定可用
#   node0: torchrun --nnodes=2 --node-rank=0 --master-addr=<ip> --nproc-per-node=1 tests/test_gin.py
#   node1: torchrun --nnodes=2 --node-rank=1 --master-addr=<ip> --nproc-per-node=1 tests/test_gin.py

# 排查用
NCCL_DEBUG=INFO torchrun --nproc-per-node=2 tests/test_gin.py 2>&1 | grep -iE 'gin|transport|ib'
```

`test_gin.py` 会分别打印 `ncclCommQueryProperties` 的 `ginType` / `railedGinType`，以及
`ncclDevCommCreate` 带 `NCCL_GIN_CONNECTION_FULL` 请求 8 个 context 的结果，失败时给出下一步建议。

注意 ①②③ 都在单机上，**跨节点（④）虽然一定能建起 GIN，但此时 `src_rank=-1` 的自环仍是本机路径**，
所以哪种布局跑通都不影响自环语义；区别只在于 NCCL 肯不肯把网络拉起来。
如果 ①②③ 全失败而④成功，那就用两台机器做功能验证，同时说明单机自环需要走降级路线 C。

**必须用 ≥ 2 个 rank**：单 rank 的 NCCL 通信器可能完全不建立网络传输，此时 GIN 不可用，
连 loopback 都发不出去。`test_probe.py` 是例外，它只测window 注册，不需要 GIN。

最小使用示例：

```python
import torch, torch.distributed as dist
import hnd

engine = hnd.HNDGather(dist.group.WORLD,
                       num_storage_entries=65536,   # host侧 64 MB 暂存区
                       num_max_fetch_entries=1024,
                       entry_bytes=1024,
                       num_qps=8)

# 生产者把 payload 写进固定住的 host暂存区（这块内存已注册为RDMA 可读 window）
engine.host_storage()[...] = ...

# GPU 侧产生索引，然后一次 launch 完成 DDR -> NIC -> HBM
indices = my_kernel_producing_indices()               # int32, CUDA, 1-D
out = engine.fetch_fused(indices, src_rank=-1)         # [1024, 1024] uint8, 在 HBM 上

# 或者拆开以便与计算重叠
hook = engine.fetch(indices, src_rank=-1)
... 独立计算 ...
out = hook()
```

`src_rank=-1` 表示读本机 DDR（网卡自环）；传具体 rank 号则读该rank 的 DDR。
window 是对称的，所以同一 offset 在任意 rank 上语义一致。

---

## 4. go / no-go 验证清单

按顺序做，任一步失败都要先解决再往下：

- [ ] **GIN 可用**：`torchrun --nproc-per-node=2 tests/test_gin.py`。失败按上一节 ①②③④逐级尝试。
- [ ] **拓扑**：`nvidia-smi topo -m` 中 GPU↔NIC 应为 `PIX` 或 `PXB`。若是 `NODE`/`SYS`，
      NIC→HBM 的写要穿 root complex，方案收益大幅缩水。
- [ ] **NUMA**：host 暂存区应分配在 NIC 所在 NUMA node。用 `numactl --cpunodebind=N --membind=N` 起进程。
- [ ] **NIC 配置**：`sudo mlxconfig -y -d mlx5_$i set PCI_ATOMIC_MODE=4`（与主仓库 README 一致）。
- [ ] **host window 注册能否成功**（最关键）：`python tests/test_probe.py`。
      NCCL symmetric window 通常由 `ncclMemAlloc` 的显存支撑，能否接受 pinned host 内存是本方案的生死线。
      两种尝试顺序为：① `cudaHostGetDevicePointer` 得到的设备别名；② 原始 host 指针。
- [ ] **流量真的过网卡**：`test_correctness.py` 内置`NicTrafficMonitor`，会对比
      `/sys/class/infiniband/*/ports/*/counters/port_{xmit,rcv}_data` 的增量。
      **如果数据正确但计数器不动，说明被软件短路了，所有性能数字无意义。**
      此时改用 `--cross-rank`（读对端 DDR）验证路径，或走下面的降级路线 C。
- [ ] **基线对比**：`test_latency.py` 里`rdma fused` 必须优于 `zerocopy`，否则方案不成立。

---

## 5. 性能预期与判读

1 MB 总量 / 1024 条消息 / CX7：

| 项 | 估算 | 说明 |
|---|---|---|
| 数据传输下限 | ~20 us | 1 MB @ 50 GB/s |
| 消息速率开销 | ~10 us | 1024 条 @ ~100 Mmsg/s（多 QP 聚合后） |
| loopback RTT | ~2 us | |
| kernel launch | ~4 us | fused 模式只有一次 |
| **端到端 p50** | **25–40 us** | |

判读规则：

- 实测远超 40 us → 先查 doorbell 是否真的聚合了（`ncclGinOptFlagsAggregateRequests`）、QP 数是否合适。
- `blocked merged` 明显优于 `blocked no-merge` → 说明索引局部连续，应默认开 `coalesce=True`。
- `contiguous H2D memcpy` 是理论地板，它与 `rdma fused` 的差值就是"离散"这件事的定价。
- QP 扫描应看到先降后升的 U 形：太少受单QP 消息速率限制，太多受 doorbell 争抢和上下文 cache miss 限制。
  H20 上 8–16 通常是甜点，用 `--qp-sweep` 确认。

**CX7 双端口**：NCCL 会把 GIN context 分散到它选中的设备上。用 `NCCL_IB_HCA` 限定/放开设备集合，
对比单口与双口的消息速率上限。若双口未带来提升，说明瓶颈在 WQE 提交侧而非线速。

---

## 5b. 实测结果（ibverbs 后端，H20 + CX7 单机单卡）

`mlx5_bond_1` / RoCE v2 / MTU 4096 / `max_send_sge=30` / `max_rd_atomic=16`，随机索引，p50。
两种载荷形状，总字节几乎相同但消息数差 4 倍。

### 场景 A：1024 × 1 KB = 1.000 MiB

| 方案 | GPU 空闲 | 有效带宽 | GPU 满载 | 恶化 |
|---|---|---|---|---|
| 方案 1：GPU 发起（8 CTA × 128 线程） | **40.3 us** | 26.0 GB/s | 2365 us | **58.5×** |
| 方案 2：CPU 发起 WRITE+SGE（GPU 索引，含 D2H） | 43.8 us | 23.9 GB/s | 44.0 us | 1.00× |
| 方案 2：同上，索引已在 host | 32.8 us | 32.0 GB/s | 32.8 us | 1.00× |
| 方案 2：索引已在 host + 连续段合并 | **27.5 us** | 38.1 GB/s | 27.5 us | 1.00× |
| 基线：zero-copy SM gather（32 SM） | 30.1 us | 34.8 GB/s | 2378 us | 79.0× |
| 基线：连续 H2D memcpy（copy engine） | 28.3 us | 37.0 GB/s | 28.2 us | 1.00× |

### 场景 B：4096 × 276 B = 1.078 MiB

方案 1 用 32 CTA × 128 线程，方案 2 用 32 QP，均为各自扫描出的最优配置。

| 方案 | GPU 空闲 | 有效带宽 | 消息速率 | p99 | GPU 满载 | 恶化 |
|---|---|---|---|---|---|---|
| 方案 1：GPU 发起 | **54.6 us** | 20.7 GB/s | 75.0 Mmsg/s | 69.2 us | 2374 us | **43.5×** |
| 方案 2：GPU 索引（含 D2H） | 68.8 us | 16.4 GB/s | 59.6 Mmsg/s | 120.7 us | 69.1 us | 1.00× |
| 方案 2：索引已在 host | 56.1 us | 20.1 GB/s | 73.0 Mmsg/s | 59.2 us | 56.2 us | 1.00× |
| 方案 2：块索引但不合并 | 56.3 us | 20.1 GB/s | 72.8 Mmsg/s | 60.3 us | — | — |
| 方案 2：索引已在 host + 连续段合并 | **32.7 us** | 34.5 GB/s | 125.1 Mmsg/s | 44.0 us | 32.7 us | 1.00× |
| 基线：zero-copy SM gather（32 SM） | 71.4 us | 15.8 GB/s |57.4 Mmsg/s | 72.7 us | 2419 us | 33.9× |
| 基线：连续 H2D memcpy | 29.8 us | 37.9 GB/s | — | 30.3 us | 29.6 us | 1.00× |

结论：

- **方案 2 是唯一可用于生产的**。它不占 SM，实测在 GPU 100% 占用下延迟完全不变；而任何依赖
  SM 的路径（方案 1、zero-copy）在有计算负载时崩溃 34–79 倍。decode 场景 GPU 必然在算，所以
  这不是"通常更好"，而是"另一条路不可用"。
- 场景 A 里方案 2 开启连续段合并后 **27.5 us 快于连续 memcpy 的 28.3 us**，离散这件事不再定价。
  场景 B 里消息数翻 4 倍、单条只有 276 B，离散开始要钱了：不合并时 56.1 us 是memcpy 的 1.88 倍，
  瓶颈从字节数转移到 **消息速率（~73 Mmsg/s）**；开启合并后压回 32.7 us，逼近 memcpy 的 29.8 us。
  **小消息场景务必开 `coalesce`**，收益从场景 A 的 1.19× 涨到场景 B 的 1.72×。

### `coalesce`（连续段合并）到底值多少

`post_write_batch_sge` 扫一遍索引，把严格连续递增的一段（`indices[i+k] == indices[i] + k`）压成
一条 message。它不改变传输的任何字节、也不改变目的布局，纯粹是用更少的描述符描述同样的数据；
目的端连续是自动满足的（message 按目的顺序生成，`dst_entry_idx = i`），所以只需关心索引本身。
收益两级相乘：先减少 SGE 数，再减少按 30 个 SGE 打包出的 WR 数。

| 场景 | message 数 | WR 数 | p50 | 收益 |
|---|---|---|---|---|
| A：1024 × 1KB，随机索引不合并 | 1024 | 35 | 32.9 us | — |
| A：块索引（block=8）不合并 | 1024 | 35 | 32.9 us | 1.00× |
| A：块索引 + 合并 | 128 | 5 | **27.6 us** | 1.19× |
| B：4096 × 276B，随机索引不合并 | 4096 | 137 | 56.2 us | — |
| B：块索引（block=8）不合并 | 4096 | 137 | 56.3 us | 1.00× |
| B：块索引 + 合并 | 512 | 18 | **32.6 us** | **1.73×** |
| B：block=32 + 合并 | 128 | 5 | **30.9 us** | **1.82×** |

两个额外发现：

- **索引分布本身对延迟毫无影响**（随机 32.9 / 块 32.9；随机 56.2 / 块 56.3）。网卡 DMA 读分散
  地址和读连续地址一样快，说明瓶颈不在 DDR 侧的访问局部性，而**完全在描述符数量上**——这正是
  合并唯一在做的事，也是它为什么值钱。
- **边际收益衰减很快**。block 从 8 到 32、描述符再少 4 倍，只换来 32.6 → 30.9 us，因为已经贴到
  连续 memcpy 的 29.8 us 地板。所以 block=8 就够，不值得为凑连续段去改上层KV 布局。

默认就该开：索引完全随机时 `run` 恒为 1，退化成逐条路径，只多一遍 O(n) 整数比较。真正让它失效
的是把physical row id 哈希打散的映射策略——那种情况该改映射，而不是调这个开关。

### 网卡 gather（SGE）值多少：两套方案差7 倍

`coalesce` 和 SGE gather 是两个正交的机制，前者减少 SGE 数（软件，需要索引连续），后者减少 WR 数
（硬件，不需要连续）。完全离散的索引下 `coalesce` 归零，gather 照常全额生效。

每WR 的 gather 数扫描，完全离散索引，p50（us）：

| SGE/WR | 方案 1 (4096×276B) | 方案 1 (1024×1KB) | 方案 2 (4096×276B) | 方案 2 (1024×1KB) |
|---|---|---|---|---|
| 1 | — | — | 109.7 | 40.7 |
| 2 | 776.2 | 239.4 | 84.3 | 34.6 |
| 4 | 290.6 | 117.2 | 70.0 | 33.8 |
| 6 | 257.0 | 101.2 | — | — |
| 8 | — | — | 61.7 | 33.3 |
| 14 | 104.3 | 57.9 | — | — |
| 16 | — | — | 58.1 | **32.9** |
| 30 | **55.0** | **39.6** | **56.4** | 33.1 |
| **收益** | **14.1×** | **6.0×** | **1.94×** | **1.24×** |

方案 1 的 SGE 数只能取使 WQE 占据 2 的幂个 WQEBB 的值（见 `write_wqe_tiles_ring`），所以扫的是
2/4/6/14/30，其他值会被 `largest_tiling_sge` 自动降档。

方案 1 对 gather 的依赖强 7 倍，两个损失叠乘，都是方案 2 没有的：

1. **warp lane 空转**。kernel 是一个 warp 建一个 WR、lane *i* 写第 *i* 个 16B data segment，
   `sge=2` 时 32 个 lane 只有 2 个干活（6%），`sge=30` 时 94%。
2. **PCIe 写事务粒度崩塌**。send queue 在 host 内存，每个 WQE 都跨 PCIe 写。`sge=2` 时一个 WQE
   只 64 B 且 WR 数从 137 涨到 2048 —— PCIe 上变成 2048 次小事务，而PCIe 按事务收开销。

方案 2 不受这两条影响：CPU 写 WQE 是写本地 DRAM，cache 友好，只承担"WR 数变多"这一项。

**结论：方案 1 必须用满 30，这是前提不是调优。** 也说明方案 1 那个 55.0 us 完全建立在网卡 gather
之上——它省掉的 D2H 只值 12.7 us，而 gather 值 720 us。这套方案的主角始终是网卡的 gather 能力，
GPU 发起只是边角优化。

### 两层优化精确相乘（方案 2）

| | 场景 B (4096×276B) | 场景 A (1024×1KB) |
|---|---|---|
| SGE gather（不需连续） | 1.94× | 1.24× |
| coalesce（需要连续） | 1.73× | 1.19× |
| 相乘预期 | 3.36× | 1.48× |
| **实测总收益** | 109.7 → 32.6 = **3.36×** | 40.7 → 27.6 = **1.47×** |

吻合到小数点，确认两者是独立正交的机制。
- **方案 1 与方案 2 的强弱随消息数反转**。CPU 建 work request 的成本 ∝ 消息数（串行遍历 4096 条、
  填 4096 个 SGE），而 GPU 是并行填的：场景 A 方案 1 比"索引已在 host"的方案 2 慢 23%
  （40.3 vs 32.8），场景 B 已经反超 2.7%（54.6 vs 56.1）。若继续增加消息数，方案 1 的 p50 优势
  会扩大——但这不改变结论，因为满载崩溃是结构性的。
- **zero-copy 对小粒度极不友好**：30.1 → 71.4 us（2.4倍劣化），而同期memcpy 只从 28.3 → 29.8。
  276 B 既不是 128 B 对齐、也填不满一个 warp 的宽访问，PCIe 读事务被打碎。这一点对"目前用
  `torch.index_select` 读 UVA 表"的实现是直接的警告。
- **p99 值得单独看**。方案 2 走 D2H 的那条路径 p99 高达 120.7 us（同步引入长尾），而
  "索引已在 host + 合并"只有 44.0 us。延迟敏感场景应尽量让索引提前落到 host，或接受方案 1 的
  p99 69.2 us。

### 方案 1 的 CTA 扫描

p50（us），`--gpu-num-qps` × `--gpu-threads`，一个 CTA 绑一个 QP。

场景 A（1024 × 1 KB，共 35 个 work request）：

| 线程/CTA | 1 CTA | 2 | 4 | 8 | 16 | 32 |
|---|---|---|---|---|---|---|
| 32 | 75.0 | 52.3 | 50.5 | 48.6 | 47.1 | 48.0 |
| 64 | 65.9 | 45.6 | 45.6 | 45.7 | 46.3 | 44.7 |
| 128 | 63.6 | 43.0 | 41.5 | **40.2** | 44.6 | 45.8 |
| 256 | 71.7 | 75.5 | 121.5 | 40.4 | 43.8 | 44.9 |
| 512 | 131.4 | 141.7 | 79.3 | 41.0 | 44.0 | 44.5 |

场景 B（4096 × 276 B，共 137 个 work request）：

| 线程/CTA | 4 CTA | 8 | 16 | 32 | 64 |
|---|---|---|---|---|---|
| 32 | 100.5 | 93.6 | 86.1 | 85.3 | 78.9 |
| 64 | 86.8 | 81.0 | 80.2 | 78.8 | 77.4 |
| 128 | 76.9 | 70.9 | 61.9 | **55.5** | 76.6 |
| 256 | 129.2 | 142.7 | 209.6 | 65.3 | 76.9 |
| 512 | 337.9 | 369.3 | 103.8 | 63.6 | 77.1 |

那些 3–5 倍的劣化不是噪声，复测两次稳定复现。决定性能的是**每个 QP 上真正在建 work request
的 warp 数**，即 `min(warps_per_cta, wr_per_qp)`：

| 活跃 warp / QP | 3 | 4 | 5 | 8 | 16 | 35 |
|---|---|---|---|---|---|---|
| 场景 A p50 (us) | — | 40.2–43.0 | 41.0 | 75–118 | 128–136 | — |
| 场景 B p50 (us) | 76.6 | 55.5–76.9 | 65.3 | 142–210 | 337–369 | — |

两个场景独立验证了同一条规律：**4 个活跃 warp 是甜点，8 个开始崩，16 个崩得更狠**。最优 CTA 数
因此由 work request 总数决定——`num_wrs / 4` 左右：场景 A 是 35/4 ≈ 8，场景 B 是 137/4 ≈ 32，
与扫描结果完全一致。CTA 再往上（场景 B 的 64 CTA）会被 doorbell MMIO 与 CQE 数量拖回77 us。

这解释了表里看似矛盾的两格：8 CTA × 512 线程没事（35 个 WR 分到 8 个 QP，每 QP 只 5 个 WR，
16 个 warp 里只有 5 个有活），而 4 CTA × 256 线程慢 3 倍（每 QP 9 个 WR，8 个 warp 全在写）。
原因是 send queue 位于 write-combining 的host 内存，同一队列上并发写的 warp 一多，WC buffer
就开始 thrash，512B 的 WQE 被打散成大量小 PCIe 事务。

**调参结论：`num_threads` 固定 128，靠 CTA 数扩并行度，甜点是 8 CTA。**

### 方案 1 的两个硬件约束（实现踩过）

1. **零长度 gather entry 不可用**。为让 WQE 等长而把多余 entry 的 `byte_count` 置 0 会得到
   `local length error`：mlx5 provider 在 `ibv_post_send` 里是**跳过**零长度 SGE 并相应减少
   `ds` 的，硬件因此收到的字节数少于 `ds` 承诺的。现在改为多余 entry 重复本WR 的首个索引，
   多出的 payload 落进 recv buffer 尾部预留的 slack 区（额外流量约 2.5%）。
2. **send queue 必须紧密排布且WQE 不能跨环末尾**。`ibv_post_send` 内部会拆分/插 NOP，直写
   队列的 kernel 不会，所以 gather 数被限制为使 WQE 恰好占据 2 的幂个 WQEBB，即
   2 / 6 / 14 / 30 / 61（`write_wqe_tiles_ring`）。请求 32 会被自动降到 30。

---

## 6. 已知风险与降级路线

| 风险 | 现状 | 处置|
|---|---|---|
| **A. NCCL 不接受 host 内存作 window** | 生死线，`test_probe.py` 直接判定 | → 路线 C |
| **B. self-rank GET 被软件短路，不过网卡** | `NicTrafficMonitor` 判定 | 先用 `--cross-rank` 验证；仍需自环则走路线 C |
| **C. `ncclGin_SegmentDevice()` 是否适用于 host window** | `gin.cuh` 中标注，需实机确认 | 若 NCCL 提供 host segment 类型，改这一处即可 |
| **D. 单节点 rank 全在 NVLink 域内导致 GIN 不初始化** | `test_gin.py` 枚举判定 | `NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1`，或跨节点 |
| **E. `gin.wait` 无超时** | 挂死时无诊断 | 后续可仿 `comm::timeout_while` 加轮询超时 |

**降级路线 C（自管 ibverbs loopback QP）**：绕开 NCCL Gin，参照
`csrc/kernels/legacy/ibgda_device.cuh` 自建self-connected RC QP——
CPU 侧建 QP 并注册两个 MR（host 用 `ibv_reg_mr`，HBM 用 dmabuf / nvidia-peermem），
把 SQ buffer、DBR、BlueFlame register 映射到 GPU 可写，然后 GPU kernel 自己拼
`mlx5_wqe_ctrl_seg + raddr_seg + data_seg` 并敲 doorbell。
可直接复用该文件的 `ibgda_write_rdma_write_wqe`(281-320) 与 `ibgda_ring_db`(120-126)，
把 opcode 改成 RDMA READ。工作量大但完全可控，且能拿到最低延迟。

---

## 7. 调参指南

| 参数 | 默认 | 作用 |
|---|---|---|
| `num_qps` | 8 | GIN context 数，一个 CTA 独占一个。**首要调参项** |
| `num_threads` | 512 | 每 CTA 线程数。每 warp 只有 1 个lane 写 WQE，所以这实际决定"并发 WQE 写入者"数量 |
| `coalesce` | False | 索引局部连续时开启，直接减少消息条数 |
| `fetch_fused` vs `fetch` | — | 延迟敏感用 fused；能与计算重叠时用 split + hook |
| `sl_idx` | 3 | InfiniBand service level，做流量隔离 |
| `HND_HOST_WINDOW_MODE` | auto | 固定 window 注册方式，多 rank 下务必显式设置 |
| `HND_DEBUG=1` | 0 | 打印 context 初始化与 window 注册细节 |

---

## 8. 后续工作

- [ ] 索引排序后再合并（当前只合并输入序列中已相邻的 run），换取更少的消息数
- [ ] 双缓冲流水：`issue(i+1)` → `compute(i)` → `wait(i+1)`，把传输完全藏进计算
- [ ] `gin.wait` 超时与诊断
- [ ] 变长entry 支持（当前固定长度，offset 直接乘法）
- [ ] CUDA graph 下的多轮预取封装
