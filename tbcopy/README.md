# tbcopy：令牌桶控制 H2D/D2H 带宽的验证程序

默认搬运离散的 **N 个块 × 每块 M 字节**，用于模拟 KV load/offload。块内连续，主机和 GPU 块地址分别通过预先生成的地址表访问；不是把 N×M 当作一段连续大内存。

| 后端 | 一个含 q 块的离散 chunk 对应的提交 | 执行引擎 |
|---|---|---|
| `ce` | 每块一次 `cudaMemcpyAsync`，共实际块数次，最后记录一个 event | Copy Engine（DMA） |
| `sm` | 一次按块地址表映射的 `int4` copy kernel，最后记录一个 event | SM |

连续拷贝保留为对照：`--layout contiguous --chunks ...`，此时 CE 每 chunk 一次 memcpy，SM 使用原连续 grid-stride kernel。旧命令只提供 `--chunks` 时自动选择连续模式；不要混用离散参数。

## 离散数据与 chunk

- `--blocks N`、`--block-bytes M`、`--chunk-blocks q` 均可传逗号列表；扫描取笛卡尔积。默认 N=1024、M=16 KiB、q=1。
- 一批有效数据 D=N×M。每 chunk 最多 q 个完整块；不拆块、不跨批聚合。一批结束后立即循环下一批，不在批边界额外同步。
- 满 chunk 为 min(q,N)×M；尾 chunk 按实际块数扣令牌及计完成字节。q>N 时每批仍只有 N 块；`--chunk-blocks all` 将各测点 q 解析为 N。
- 默认物理槽步长为 M+4 KiB（`--gap 4K`），块槽留真实间隙，源/目标独立确定性打乱（`--order shuffled --seed 42`）。可选 sequential、gap=0 作布局对照，CE 不自动合并相邻块。
- 主机/GPU 内存池默认各 1 GiB，必须容纳跨度 `(N−1)×(M+gap)+M`；有效数据量与物理跨度分开记录。M 和 gap 要求 16 B 对齐，N/q 限制为 1～1048576。
- 地址表在 CPU 预先生成，SM 描述符上传、初始化和全部块/间隙哨兵校验均在计时外。没有常驻 kernel、动态 GPU 描述符队列或推理框架接入。
- 固定时长内循环批次；N 不是整个窗口的累计完成块数。复制字节含有效数据，不含间隙及地址表流量；统计仍按 CPU 观测 event 完成计算。

## 原理

执行器是一个忙轮询的 CPU 线程，所有 chunk 提交到同一条专用 stream，保证串行执行。放行下一个 chunk 的条件是：

```
tokens = min(B, tokens + R·Δt)      # 令牌按速率 R 补充
tokens ≥ s  且  inflight < K        # 令牌够、在途没满 → 提交一个 chunk，tokens -= s
```

| 参数 | 含义 | 命令行 |
|---|---|---|
| N / M / q | 每批块数 / 每块字节数 / 每 chunk 聚合块数 | `--blocks` / `--block-bytes` / `--chunk-blocks` |
| s | 满 chunk 的有效字节数 min(q,N)×M；尾 chunk 用实际字节 | 离散模式由 q/M 导出；连续模式用 `--chunks` |
| R | 令牌补充速率（GB/s，十进制）；`inf` 不限速，`0` 暂停提交 | `--rates` |
| K | 已提交、但 CPU 尚未观测到完成的 chunk 数上限；不是 PCIe 硬件事务数 | `--k` |
| B | 令牌桶容量，单位为 chunk，默认 1；允许最多一个 chunk 的初始突发 | `--bucket` |
| G | SM CTA 上限列表，0 表示设备 SM 数；CE 忽略此扫描维度 | `--grid` |
| block | 每 CTA 线程数，默认 512 | `--block` |

令牌桶控制平均注入速率，不限制 chunk 内部的瞬时带宽。小 chunk 可能受提交和完成查询开销限制，不预设 K=2 必然饱和，也不预设 CTA 数与带宽线性。

每个测点先预热并排空专用 stream，再开始独立测量窗口，重置软件计数和令牌桶。有限正 R 从满桶开始，短窗口可能包含 B 带来的初始突发；R=0 不提交任何测量或预热 chunk，而不是仅停止补令牌。启动正确性检查仍会进行数据传输。当前仅扫描固定 R，不支持运行中调 R 或阶跃响应。

## 编译

```bash
make            # 需要 nvcc；默认只生成 sm_90（H20）的 SASS
```

如果驱动比工具链旧（例如驱动 535 搭配 CUDA 12.8），只生成 SASS 可以避免 PTX JIT。如果运行时仍报驱动不兼容，请改用与驱动匹配的 CUDA 工具链：`make NVCC=/path/to/nvcc`。

## 运行

**0）N×M 离散块基线（q=N、R=∞，仍保留 K）**

```bash
SWEEP=block-size bash scripts/run_block_baseline.sh   # N=1024，扫 M=256B、512B、1K、2K、4K、8K、16K
SWEEP=block-count bash scripts/run_block_baseline.sh  # M=1K，扫 N=1～4096
```

扫描 M 固定 N；扫描 N 固定 M=1 KiB、保持 q=N 的整批规则。两者均改变 D=N×M，不能解释成固定 D 的碎片化比较。单次运行分别 56/104 个测点，独立重复 5 次需分次指定不同 OUT。

**1）固定 N/M，扫描每 chunk 聚合块数 q（不限速）**

```bash
BLOCKS=1024 BLOCK_BYTES=16K CHUNK_BLOCKS=1,2,4,8,16,32,64,256 bash scripts/run_chunk_sweep.sh
```

默认 8 个 q × 2 个 K × 4 种组合。连续对照使用 `LAYOUT=contiguous CHUNKS=4K,16K,64K,1M`。

**2）固定 N/M/q/grid，在每组配置下扫描 R**

```bash
BLOCKS=1024 BLOCK_BYTES=16K CHUNK_BLOCKS=1,4,16,64,256 RATES=0,1,4,8,16,inf \
  bash scripts/run_rate_sweep.sh
```

默认 R 列表仍为 1,2,4,8,12,16,20,24,inf，共 360 个点；R=0 可按需加入暂停检查。每个测点时长不含地址表准备、正确性校验及排空，因此总运行时间可能更长。

三个脚本都支持以下环境变量：

| 变量 | 含义 | 默认 |
|---|---|---|
| `GPU` | 使用的 GPU 编号 | 0 |
| `CORE` | 执行器线程绑定的 CPU 核，`-1` 表示不绑核 | -1 |
| `NUMA` | 用 `numactl` 把 CPU 和内存绑定到该 NUMA 节点，留空表示不绑定 | 空 |
| `BACKENDS` / `DIRS` / `KS` | 子集，例如 `BACKENDS=sm DIRS=h2d KS=2` | 全部 |
| `LAYOUT` | discrete 或 contiguous | discrete |
| `BLOCKS` / `BLOCK_BYTES` | N / M；基线脚本默认随 SWEEP 设置 | 1024 / 16K |
| `CHUNK_BLOCKS` | q 列表；基线固定为 all | chunk 扫描 1,2,4,8,16,32,64,256；R 扫描 1,4,16,64,256 |
| `GAP` / `ORDER` / `SEED` | 物理块间隙 / 地址排列 / 随机种子 | 4K / shuffled / 42 |
| `GRIDS` / `BLOCK` | SM CTA 上限列表 / 每 CTA 线程数；不要与 N/M 混淆 | 0 / 512 |
| `DURATION` / `WARMUP` | 每个测点的测量时长和预热时长（秒） | 2 / 0.5 |
| `OUT` | 输出目录 | `results/<类型>_<时间戳>` |
| `EXTRA` | 追加给程序的参数，例如 `"--grid 16 --block 256"` | 空 |

直接调用程序：

```bash
./build/tbcopy --help
./build/tbcopy --blocks 5 --block-bytes 16K --chunk-blocks 2 --dry-run
./build/tbcopy --backend sm --dir d2h --blocks 1024 --block-bytes 16K --chunk-blocks 16 --rates 4,8,inf --k 2 --out /tmp/x.csv
./build/tbcopy --layout contiguous --chunks 256K --rates inf --out /tmp/contiguous.csv
```

## 输出

每次运行会在 `OUT` 目录下生成：

| 文件 | 内容 |
|---|---|
| `result.csv` | 每个测点一行，包含后端/方向/K/chunk/R、grid 配置/解析上限/实际 CTA、block、提交与完成指标、缓冲区/计时/设备/正确性验证配置；已有 CSV 不覆盖 |
| `table.md` | chunk 表按配置分列；CTA 表区分配置值和实际 launch 数；速率表每个后端/方向/grid/block 一张，chunk/K 分行。不同设备、桶容量、计时等参数不混合 |
| `log.txt` | 完整命令和逐测点输出，开头包含设备信息和正确性校验结果 |
| `env.txt` | GPU 型号、驱动、PCIe 代数和链路宽度、拓扑、NUMA，以及当时 GPU 上的其他进程 |

指标说明：

- `bw_gbps`：CPU 在测量窗口内查询到完成的有效字节数 / 窗口时长（GB/s）。窗口按 `--duration` 取到纳秒，不按分箱宽度取整；窗口外完成不计入。
- `bw_p5` / `bw_p95`：默认 50 ms 分箱带宽的 P5/P95，末箱不足一箱时按实际箱宽归一化；不是独立重复实验的置信区间。
- `submit_us`：每个 chunk 的 CPU 平均提交耗时，CE 含该 chunk 全部块的 memcpy API 加一次 event record，SM 含一次 launch 加 event record；不是每块或 GPU 耗时。
- `grid_config` / `grid_cap` / `grid_actual` / `block`：配置值（0 为自动）、解析后的上限、满 chunk 实际 launch CTA 数、每 CTA 线程数。CE 分别记为 -1/0/0/0。
- `submitted_chunks` / `chunks`：测量阶段提交数 / 窗口内观测完成数。
- `layout,num_blocks,block_bytes,chunk_blocks,batch_bytes,span_bytes,gap_bytes,order,seed`：数据布局、N/M/q、每批有效数据量和物理跨度、块槽间隙、排列规则及种子；不同配置不混合统计。
- `tail_chunk_bytes` / `grid_actual_tail`：不足 q 块的尾 chunk 字节数 / 实际 CTA；不存在尾 chunk 或 CE 无 CTA 时记 0。
- `completed_bytes,completed_blocks,completed_batches`：窗口内观测完成的有效字节/块/完整批次数；窗口末尾未完成整批的 chunk 字节仍计入有效吞吐。
- `submitted_bytes,submitted_blocks,copy_api_calls`：窗口内提交的有效字节/块/后端提交 API 数（不含 event API）；CE 每离散块一次，SM 每 chunk 一次。连续模式块/批计数记 0。
- `peak_inflight` / `inflight_at_stop`：软件窗口峰值 / 停止提交时尚未观测完成数；应不超过 K。
- `drain_us`：停止提交后调用专用 stream 同步的 CPU 耗时，含同步/观测开销，不是纯硬件服务时间；不能把 Ks/C 当作竞争环境下无条件时延上界。
- `stop_lag_us`：停止检查相对测量截止时间的滞后，可能包含 CPU 抢占和提交 API 阻塞。排空时间不计入带宽分母。

从 CSV 重新生成其他指标的表格：

```bash
python3 scripts/to_table.py results/xxx/result.csv --metric submit_us
```

## 注意事项

1. **运行期间 GPU 和所在 PCIe Switch 下的设备应保持空闲**，否则结果会混入其他流量的干扰。`env.txt` 会记录当时 GPU 上的其他进程，方便事后核对。
2. **绑核和 NUMA**：执行器忙轮询，需要独占一个核。请选择与 GPU 同一 NUMA 节点、且不处理网卡中断的核。可通过 `nvidia-smi topo -m` 查看 GPU 的 CPU/NUMA 亲和性。
3. **SM 后端的 grid**：默认上限为 SM 数，每个 chunk 实际使用 `min(上限, ⌈s/16/block⌉)` 个 CTA。离散 CTA 扫描可设置 `BACKENDS=sm BLOCKS=4096 BLOCK_BYTES=16K CHUNK_BLOCKS=all GRIDS=1,2,4,8,16,32,64,0` 后运行 chunk 脚本。自动值与等效显式值保留不同配置标记。
4. **小 R 时的精度**：令牌间隔较大时可能被 CPU 抢占、量化和初始桶容量影响，应结合窗口长度、chunk、P5/P95 分析。
5. 对每个 N/M/q、SM grid、后端/方向做对应正确性校验，离散模式覆盖全部块和间隙，失败退出。`--no-verify` 只用于明确允许跳过校验的场景。
6. 转表默认拒绝重复测点。独立重复合并 CSV 后显式使用 `--aggregate median`；离散表逐单元格标注样本数。`--sweep chunk|rate|grid|block-size|block-count` 指定版式。旧 CSV 没有 CTA 元数据时明确标注未记录，不能区分历史 grid；离散和连续 CSV 禁止混合。
7. 主入口是本目录的 `src/tbcopy.cu` 和 `Makefile`；迁移遗留的嵌套 `tbcopy/`、原 ZIP 和 `build/host_executor_test.cpp` 是旧副本，不是新版验证证据。

## 回归验证

`make test` 运行 `tests/test_tbcopy.py`：表格分组与重复统计测试；已编译 binary 的无 CUDA 参数预检；Linux g++ 下从当前生产源码提取的 CPU 模拟执行器/离散拷贝校验。编译器或 binary 不存在时相关测试明确跳过。

CPU 模拟不代表 GPU kernel 正确性或带宽通过。正式运行前在 Linux CUDA 环境执行 `make`，再做小规模 GPU 正确性测试（例如 N=5、q=2 的尾 chunk），通过后运行正式基线。`--dry-run` 只输出配置，不初始化 CUDA、不写结果 CSV。
