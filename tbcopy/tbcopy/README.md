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
| s | chunk 大小，即一次提交的数据量 | `--chunks` |
| R | 令牌速率，即目标平均带宽（GB/s，十进制）；`inf` 表示不限速 | `--rates` |
| K | 在途上限：已提交但未完成的 chunk 数的最大值 | `--k` |
| B | 令牌桶深度，单位为 chunk，默认 1，即不允许攒令牌后突发 | `--bucket` |

预期：实测带宽 ≈ min(R, 该 chunk 大小下的满速)。小 chunk 受每次提交的固定开销限制，满速较低。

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
| `result.csv` | 每个测点一行：`backend,dir,k,chunk_bytes,chunk,rate_gbps,bw_gbps,bw_p5,bw_p95,chunks,submit_us` |
| `table.md` | Markdown 表格。chunk 扫描生成一张表（行为 chunk，列为后端/方向/K）；速率扫描为每个后端/方向/K 生成一张表（行为 chunk，列为 R） |
| `log.txt` | 完整命令和逐测点输出，开头包含设备信息和正确性校验结果 |
| `env.txt` | GPU 型号、驱动、PCIe 代数和链路宽度、拓扑、NUMA，以及当时 GPU 上的其他进程 |

指标说明：

- `bw_gbps`：测量窗口内完成的字节数 / 窗口时长（GB/s，十进制，与 RDMA 表一致）。
- `bw_p5` / `bw_p95`：按 50 ms 分箱后各箱带宽的 P5 和 P95，反映稳定度（`--bin-ms` 可调）。
- `submit_us`：每次提交（memcpy 或 launch，加上 event record）的 CPU 平均耗时。

从 CSV 重新生成其他指标的表格：

```bash
python3 scripts/to_table.py results/xxx/result.csv --metric submit_us
```

## 注意事项

1. **运行期间 GPU 和所在 PCIe Switch 下的设备应保持空闲**，否则结果会混入其他流量的干扰。`env.txt` 会记录当时 GPU 上的其他进程，方便事后核对。
2. **绑核和 NUMA**：执行器忙轮询，需要独占一个核。请选择与 GPU 同一 NUMA 节点、且不处理网卡中断的核。可通过 `nvidia-smi topo -m` 查看 GPU 的 CPU/NUMA 亲和性。
3. **SM 后端的 grid**：默认 grid 上限等于 SM 数，每个 chunk 实际使用 `min(上限, ⌈n/block⌉)` 个 CTA。如果想测"带宽 – CTA 数"，可以使用 `EXTRA="--grid N"`。
4. **小 R 时的精度**：令牌间隔较大时依赖 CPU 时钟精度，忙轮询本身没有问题，但线程被抢占会引起抖动，可以通过 P5/P95 判断。
5. 程序启动时会对每种后端和方向做一次正确性校验（`# verify ... OK`），失败则退出。使用 `--no-verify` 可以跳过。
