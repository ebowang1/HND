# tbcopy：令牌桶控制 H2D/D2H 带宽的验证程序

用同一个"令牌桶 + 在途上限"执行器，驱动两种拷贝后端、两个方向，测量不同 chunk 大小和不同令牌速率下的实际带宽。

| 后端 | 一个 chunk 对应的提交 | 执行引擎 |
|---|---|---|
| `ce` | 一次 `cudaMemcpyAsync` | Copy Engine（DMA） |
| `sm` | 一次 copy kernel launch（每线程 16 B 向量读写，主机侧使用锁页并映射到 GPU 的内存） | SM |

## 原理

执行器是一个忙轮询的 CPU 线程，所有 chunk 提交到同一条专用 stream，保证串行执行。放行下一个 chunk 的条件是：

```
tokens = min(B, tokens + R·Δt)      # 令牌按速率 R 补充
tokens ≥ s  且  inflight < K        # 令牌够、在途没满 → 提交一个 chunk，tokens -= s
```

| 参数 | 含义 | 命令行 |
|---|---|---|
| s | chunk 的有效字节数；K/M/G 及 KiB/MiB/GiB 均按二进制解析 | `--chunks` |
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

**1）不限速时，不同 chunk 大小的带宽（先跑这个）**

```bash
GPU=0 CORE=8 NUMA=0 bash scripts/run_chunk_sweep.sh
```

默认 14 个 chunk 大小 × 2 个 K × 4 种组合，每个测点约 2.5 s，总计约 5 分钟。

**2）同一 chunk 大小下，不同令牌速率的带宽**

```bash
GPU=0 CORE=8 NUMA=0 CHUNKS=16K,64K,256K,1M,4M RATES=1,2,4,8,12,16,20,24,inf \
  bash scripts/run_rate_sweep.sh
```

默认 5 × 9 × 2 × 4 = 360 个测点，约 15 分钟。可以先跑第 1 步看满速，再据此调整 `RATES`。

两个脚本都支持以下环境变量：

| 变量 | 含义 | 默认 |
|---|---|---|
| `GPU` | 使用的 GPU 编号 | 0 |
| `CORE` | 执行器线程绑定的 CPU 核，`-1` 表示不绑核 | -1 |
| `NUMA` | 用 `numactl` 把 CPU 和内存绑定到该 NUMA 节点，留空表示不绑定 | 空 |
| `BACKENDS` / `DIRS` / `KS` | 子集，例如 `BACKENDS=sm DIRS=h2d KS=2` | 全部 |
| `GRIDS` / `BLOCK` | SM CTA 上限列表 / 每 CTA 线程数 | 0 / 512 |
| `DURATION` / `WARMUP` | 每个测点的测量时长和预热时长（秒） | 2 / 0.5 |
| `OUT` | 输出目录 | `results/<类型>_<时间戳>` |
| `EXTRA` | 追加给程序的参数，例如 `"--grid 16 --block 256"` | 空 |

直接调用程序：

```bash
./build/tbcopy --help
./build/tbcopy --backend sm --dir d2h --chunks 256K --rates 4,8,inf --k 2 --out /tmp/x.csv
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
- `submit_us`：仅测量阶段每次 memcpy/launch 加 event record 的 CPU 平均耗时。
- `grid_config` / `grid_cap` / `grid_actual` / `block`：配置值（0 为自动）、解析后的上限、实际 launch CTA 数、每 CTA 线程数。CE 分别记为 -1/0/0/0。
- `submitted_chunks` / `chunks`：测量阶段提交数 / 窗口内观测完成数。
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
3. **SM 后端的 grid**：默认上限为 SM 数，每个 chunk 实际使用 `min(上限, ⌈s/16/block⌉)` 个 CTA。CTA 扫描可在 chunk 脚本中设置 `BACKENDS=sm CHUNKS=64M GRIDS=1,2,4,8,16,32,64,0`，无需新脚本；直接调用支持 `--grid` 逗号列表。自动值与显式值即使相同也保留配置标记，不静默合并。
4. **小 R 时的精度**：令牌间隔较大时可能被 CPU 抢占、量化和初始桶容量影响，应结合窗口长度、chunk、P5/P95 分析。
5. 程序启动时对每个 SM grid 的后端/方向做正确性校验，失败退出。`--no-verify` 只用于明确允许跳过校验的场景。
6. 转表默认拒绝重复测点，不再以后面的值覆盖前面的值。独立重复实验合并 CSV 后可显式使用 `--aggregate median`；表格标明每单元格样本数。`--sweep chunk|rate|grid` 可指定版式。旧 CSV 没有 CTA 元数据时会明确标注未记录，不能据此区分历史 grid。
7. 主入口是本目录的 `src/tbcopy.cu` 和 `Makefile`；迁移遗留的嵌套 `tbcopy/` 及原 ZIP 不会随本轮修复自动更新，避免从旧副本编译。
