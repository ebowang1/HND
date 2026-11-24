// tbcopy: token-bucket paced H2D/D2H copy benchmark.
//
// One executor (this process's main thread, busy polling) submits fixed-size
// chunks to a single CUDA stream. A chunk is released only when
//     tokens >= chunk_size  &&  inflight < K
// Tokens refill at rate R (GB/s == bytes/ns), bucket depth B = bucket * chunk.
// Backends:
//   ce : one cudaMemcpyAsync per chunk (copy engine)
//   sm : one copy-kernel launch per chunk (SM load/store over mapped pinned memory)

#include <cuda_runtime.h>

#include <pthread.h>
#include <sched.h>
#include <time.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <limits>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#define CK(x)                                                                  \
  do {                                                                         \
    cudaError_t e_ = (x);                                                      \
    if (e_ != cudaSuccess) {                                                   \
      fprintf(stderr, "CUDA error: %s\n  at %s:%d\n  %s\n", #x, __FILE__,      \
              __LINE__, cudaGetErrorString(e_));                               \
      exit(1);                                                                 \
    }                                                                          \
  } while (0)

static void die(const char* msg) {
  fprintf(stderr, "error: %s\n", msg);
  exit(1);
}

static inline int64_t now_ns() {
  timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

enum Backend { BK_CE = 0, BK_SM = 1 };
enum Dir { DIR_H2D = 0, DIR_D2H = 1 };

static const char* backend_name(Backend b) { return b == BK_CE ? "ce" : "sm"; }
static const char* dir_name(Dir d) { return d == DIR_H2D ? "h2d" : "d2h"; }

// ---------------------------------------------------------------------------
// SM copy kernel: grid-stride, 16B vector loads/stores, 4 loads in flight per
// thread before the stores.
// ---------------------------------------------------------------------------
__global__ void copy_kernel(const int4* __restrict__ src, int4* __restrict__ dst,
                            size_t n) {
  size_t stride = (size_t)gridDim.x * blockDim.x;
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  for (; i + 3 * stride < n; i += 4 * stride) {
    int4 a = src[i];
    int4 b = src[i + stride];
    int4 c = src[i + 2 * stride];
    int4 d = src[i + 3 * stride];
    dst[i] = a;
    dst[i + stride] = b;
    dst[i + 2 * stride] = c;
    dst[i + 3 * stride] = d;
  }
  for (; i < n; i += stride) dst[i] = src[i];
}

// ---------------------------------------------------------------------------
// Config / parsing
// ---------------------------------------------------------------------------
struct Config {
  std::vector<Backend> backends{BK_CE, BK_SM};
  std::vector<Dir> dirs{DIR_H2D, DIR_D2H};
  std::vector<size_t> chunks;
  std::vector<double> rates;  // GB/s; INFINITY = unlimited
  std::vector<int> ks{1, 2};
  size_t buf = 1ULL << 30;
  double warmup = 0.5;
  double duration = 2.0;
  double bin_ms = 50.0;
  double bucket = 1.0;
  int gpu = 0;
  int core = -1;
  std::vector<int> grids{0};  // SM backend CTA caps; 0 => number of SMs
  int block = 512;
  bool verify = true;
  std::string out = "result.csv";
};

static std::vector<std::string> split(const std::string& s) {
  std::vector<std::string> v;
  size_t p = 0;
  while (p <= s.size()) {
    size_t q = s.find(',', p);
    if (q == std::string::npos) q = s.size();
    if (q == p) die("empty item in argument list");
    v.push_back(s.substr(p, q - p));
    if (q == s.size()) break;
    p = q + 1;
  }
  return v;
}

static double parse_number(const std::string& t) {
  char* end = nullptr;
  errno = 0;
  double v = strtod(t.c_str(), &end);
  if (end == t.c_str() || *end != '\0' || errno == ERANGE || !std::isfinite(v))
    die(("bad finite number: " + t).c_str());
  return v;
}

static int parse_int(const std::string& t) {
  char* end = nullptr;
  errno = 0;
  long v = strtol(t.c_str(), &end, 10);
  if (end == t.c_str() || *end != '\0' || errno == ERANGE || v < INT_MIN || v > INT_MAX)
    die(("bad integer: " + t).c_str());
  return (int)v;
}

static size_t parse_size(const std::string& t) {
  char* end = nullptr;
  errno = 0;
  long double v = strtold(t.c_str(), &end);
  if (end == t.c_str() || errno == ERANGE || !std::isfinite(v) || v <= 0)
    die(("bad size: " + t).c_str());
  std::string u(end);
  for (auto& ch : u) ch = (char)toupper((unsigned char)ch);
  long double mul = 1;
  if (u.empty() || u == "B")
    mul = 1;
  else if (u == "K" || u == "KB" || u == "KIB")
    mul = 1024;
  else if (u == "M" || u == "MB" || u == "MIB")
    mul = 1024 * 1024;
  else if (u == "G" || u == "GB" || u == "GIB")
    mul = 1024ULL * 1024 * 1024;
  else
    die(("bad size unit: " + t).c_str());
  const long double bytes = v * mul;
  if (!std::isfinite(bytes) || bytes < 1 || bytes >= (long double)SIZE_MAX ||
      floorl(bytes) != bytes)
    die(("size must be a representable whole number of bytes: " + t).c_str());
  return (size_t)bytes;
}

static double parse_rate(const std::string& t) {
  std::string u = t;
  for (auto& ch : u) ch = (char)tolower((unsigned char)ch);
  if (u == "inf" || u == "max" || u == "unlimited") return INFINITY;
  double v = parse_number(t);
  if (v < 0) die(("bad rate (GB/s, >=0 or inf): " + t).c_str());
  return v;
}

static std::string chunk_label(size_t s) {
  char b[64];
  if (s >= (1ULL << 30) && s % (1ULL << 30) == 0)
    snprintf(b, sizeof b, "%zuGiB", s >> 30);
  else if (s >= (1ULL << 20) && s % (1ULL << 20) == 0)
    snprintf(b, sizeof b, "%zuMiB", s >> 20);
  else if (s >= 1024 && s % 1024 == 0)
    snprintf(b, sizeof b, "%zuKiB", s >> 10);
  else
    snprintf(b, sizeof b, "%zuB", s);
  return b;
}

static std::string rate_label(double r) {
  if (!std::isfinite(r)) return "inf";
  char b[32];
  snprintf(b, sizeof b, "%.17g", r);
  return b;
}

static void usage(const char* p) {
  printf(
      "usage: %s [options]\n"
      "  --backend ce,sm        copy backends (default ce,sm)\n"
      "  --dir h2d,d2h          directions (default h2d,d2h)\n"
      "  --chunks 4K,64K,1M     chunk sizes, multiple of 16B (required)\n"
      "  --rates 0,1,8,inf      token R in GB/s; 0 = pause, inf = unlimited (default inf)\n"
      "  --k 1,2                in-flight cap K in chunks (default 1,2)\n"
      "  --bucket 1             bucket depth B in units of chunk (default 1)\n"
      "  --buf 1G               host/device buffer size (default 1G)\n"
      "  --warmup 0.5           warmup seconds per point (default 0.5)\n"
      "  --duration 2           measured seconds per point (default 2)\n"
      "  --bin-ms 50            bin width for p5/p95 (default 50)\n"
      "  --gpu 0                CUDA device (default 0)\n"
      "  --core -1              pin executor thread to this CPU core (default off)\n"
      "  --grid 0               SM backend CTA cap(s), list allowed, 0 = #SMs (default 0)\n"
      "                         CTAs used per chunk = min(cap, ceil(chunk/16/block))\n"
      "  --block 512            SM backend threads per CTA (default 512)\n"
      "  --no-verify            skip correctness check\n"
      "  --out result.csv       output CSV\n",
      p);
}

static Config parse_args(int argc, char** argv) {
  Config c;
  std::vector<std::string> rates{"inf"};
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto val = [&]() -> std::string {
      if (i + 1 >= argc) die(("missing value for " + a).c_str());
      return argv[++i];
    };
    if (a == "-h" || a == "--help") {
      usage(argv[0]);
      exit(0);
    } else if (a == "--backend") {
      c.backends.clear();
      for (auto& t : split(val())) {
        if (t == "ce") c.backends.push_back(BK_CE);
        else if (t == "sm") c.backends.push_back(BK_SM);
        else die(("bad backend: " + t).c_str());
      }
    } else if (a == "--dir") {
      c.dirs.clear();
      for (auto& t : split(val())) {
        if (t == "h2d") c.dirs.push_back(DIR_H2D);
        else if (t == "d2h") c.dirs.push_back(DIR_D2H);
        else die(("bad dir: " + t).c_str());
      }
    } else if (a == "--chunks") {
      c.chunks.clear();
      for (auto& t : split(val())) c.chunks.push_back(parse_size(t));
    } else if (a == "--rates") {
      rates = split(val());
    } else if (a == "--k") {
      c.ks.clear();
      for (auto& t : split(val())) c.ks.push_back(parse_int(t));
    } else if (a == "--bucket") {
      c.bucket = parse_number(val());
    } else if (a == "--buf") {
      c.buf = parse_size(val());
    } else if (a == "--warmup") {
      c.warmup = parse_number(val());
    } else if (a == "--duration") {
      c.duration = parse_number(val());
    } else if (a == "--bin-ms") {
      c.bin_ms = parse_number(val());
    } else if (a == "--gpu") {
      c.gpu = parse_int(val());
    } else if (a == "--core") {
      c.core = parse_int(val());
    } else if (a == "--grid") {
      c.grids.clear();
      for (auto& t : split(val())) c.grids.push_back(parse_int(t));
    } else if (a == "--block") {
      c.block = parse_int(val());
    } else if (a == "--no-verify") {
      c.verify = false;
    } else if (a == "--out") {
      c.out = val();
    } else {
      usage(argv[0]);
      die(("unknown option: " + a).c_str());
    }
  }
  for (auto& r : rates) c.rates.push_back(parse_rate(r));
  if (c.chunks.empty()) die("--chunks is required");
  if (c.buf < (2ULL << 20) || c.buf % 16 != 0) die("--buf must be >= 2MiB and 16B aligned");
  if (c.backends.empty() || c.dirs.empty() || c.ks.empty() || c.rates.empty() || c.grids.empty())
    die("empty backend/dir/k/rate/grid list");
  for (size_t s : c.chunks) {
    if (s == 0 || s % 16 != 0) die("chunk size must be a positive multiple of 16B");
    if (s > c.buf) die("chunk size larger than --buf");
    if (!std::isfinite(c.bucket * (double)s)) die("bucket capacity overflow");
  }
  for (int k : c.ks)
    if (k < 1 || k > 4096) die("K must be in [1, 4096]");
  for (int grid : c.grids)
    if (grid < 0) die("--grid must be >= 0 (0 = #SMs)");
  if (c.gpu < 0) die("--gpu must be >= 0");
  if (c.core < -1 || c.core >= CPU_SETSIZE) die("--core outside supported CPU set");
  if (c.bucket < 1.0) die("--bucket must be >= 1");
  if (c.duration < 1e-9 || c.duration > 86400 || c.warmup < 0 || c.warmup > 86400 ||
      (c.warmup > 0 && c.warmup < 1e-9) || c.bin_ms < 1e-6 || c.bin_ms > 86400000)
    die("timing must be representable in ns, with duration/warmup/bin <= 1 day");
  const int64_t win = llround(c.duration * 1e9), bin = llround(c.bin_ms * 1e6);
  if (1 + (win - 1) / bin > 1000000) die("too many bins (maximum 1000000)");
  if (c.block <= 0 || c.block > 1024 || c.block % 32 != 0)
    die("--block must be a multiple of 32 in [32, 1024]");
  if (c.out.empty()) die("empty output path");
  return c;
}

// ---------------------------------------------------------------------------
// Runtime context and backends
// ---------------------------------------------------------------------------
struct Ctx {
  char* host = nullptr;      // pinned + mapped host buffer (host VA)
  char* host_dev = nullptr;  // same buffer, device VA
  char* dev = nullptr;       // device buffer
  size_t buf = 0;
  cudaStream_t stream{};
  int grid_max = 0;
  int block = 0;
  std::vector<cudaEvent_t> ev;  // completion-event ring, size >= max K
};

static int actual_grid(const Ctx& c, size_t s) {
  const size_t n = s / sizeof(int4);
  const size_t need = 1 + (n - 1) / c.block;
  return (int)std::min<size_t>((size_t)c.grid_max, need);
}

static inline void submit(Ctx& c, Backend b, Dir d, size_t off, size_t s) {
  if (b == BK_CE) {
    if (d == DIR_H2D)
      CK(cudaMemcpyAsync(c.dev + off, c.host + off, s, cudaMemcpyHostToDevice, c.stream));
    else
      CK(cudaMemcpyAsync(c.host + off, c.dev + off, s, cudaMemcpyDeviceToHost, c.stream));
  } else {
    size_t n = s / sizeof(int4);
    int grid = actual_grid(c, s);
    const int4* src = (const int4*)(d == DIR_H2D ? c.host_dev + off : c.dev + off);
    int4* dst = (int4*)(d == DIR_H2D ? c.dev + off : c.host_dev + off);
    copy_kernel<<<grid, c.block, 0, c.stream>>>(src, dst, n);
    CK(cudaGetLastError());
  }
}

static bool verify(Ctx& c, Backend b, Dir d) {
  const size_t s = (1u << 20) + 16 * 37;  // not a power of two, exercises tails
  std::vector<unsigned char> ref(s), got(s);
  for (size_t i = 0; i < s; ++i) ref[i] = (unsigned char)((i * 131 + b * 7 + d * 13 + 1) & 0xff);
  if (d == DIR_H2D) {
    memcpy(c.host, ref.data(), s);
    CK(cudaMemset(c.dev, 0, s));
    submit(c, b, d, 0, s);
    CK(cudaStreamSynchronize(c.stream));
    CK(cudaMemcpy(got.data(), c.dev, s, cudaMemcpyDeviceToHost));
  } else {
    CK(cudaMemcpy(c.dev, ref.data(), s, cudaMemcpyHostToDevice));
    memset(c.host, 0, s);
    submit(c, b, d, 0, s);
    CK(cudaStreamSynchronize(c.stream));
    memcpy(got.data(), c.host, s);
  }
  return memcmp(ref.data(), got.data(), s) == 0;
}

// ---------------------------------------------------------------------------
// One measurement point: token-bucket + in-flight-cap executor
// ---------------------------------------------------------------------------
struct Result {
  double bw = 0, p5 = 0, p95 = 0;
  uint64_t chunks = 0;
  uint64_t submitted = 0;
  double submit_us = 0;
  int peak_inflight = 0, inflight_at_stop = 0;
  double drain_us = 0, stop_lag_us = 0;
};

static double percentile(std::vector<double> v, double p) {
  if (v.empty()) return 0;
  std::sort(v.begin(), v.end());
  double idx = p * (v.size() - 1);
  size_t lo = (size_t)floor(idx), hi = (size_t)ceil(idx);
  return v[lo] + (v[hi] - v[lo]) * (idx - lo);
}

static Result run_point(Ctx& c, const Config& cfg, Backend b, Dir d, size_t s, int K,
                        double rate_gbps) {
  const bool unlimited = std::isinf(rate_gbps);
  const bool paused = rate_gbps == 0;
  const double R = unlimited ? 0.0 : rate_gbps;
  const double B = cfg.bucket * (double)s;
  const size_t slots = c.buf / s;
  const int P = (int)c.ev.size();
  const int64_t win_ns = llround(cfg.duration * 1e9);
  const int64_t bin_ns = llround(cfg.bin_ms * 1e6);
  const int nbins = (int)(1 + (win_ns - 1) / bin_ns);
  std::vector<double> bins(nbins, 0.0);
  Result r;
  double submit_ns = 0;

  auto phase = [&](int64_t duration_ns, bool measured) {
    double tokens = paused ? 0.0 : B;
    int head = 0, inflight = 0;
    size_t idx = 0;
    const int64_t start = now_ns(), end = start + duration_ns;
    int64_t last = start;
    for (;;) {
      if (now_ns() >= end) break;
      while (inflight > 0) {
        cudaError_t q = cudaEventQuery(c.ev[head]);
        if (q == cudaErrorNotReady) break;
        CK(q);
        const int64_t tc = now_ns();
        if (tc >= end) break;
        if (measured) {
          ++r.chunks;
          bins[(tc - start) / bin_ns] += (double)s;
        }
        head = (head + 1) % P;
        --inflight;
      }
      const int64_t t = now_ns();
      if (t >= end) break;
      if (!unlimited) {
        tokens = std::min(B, tokens + R * (double)(t - last));
        last = t;
      }
      if (!paused && inflight < K && (unlimited || tokens >= (double)s)) {
        const size_t off = idx * s;
        const int64_t ts = now_ns();
        if (ts >= end) break;
        if (!unlimited) tokens -= (double)s;
        submit(c, b, d, off, s);
        CK(cudaEventRecord(c.ev[(head + inflight) % P], c.stream));
        const int64_t te = now_ns();
        ++inflight;
        idx = (idx + 1) % slots;
        if (measured) {
          submit_ns += (double)(te - ts);
          ++r.submitted;
          r.peak_inflight = std::max(r.peak_inflight, inflight);
        }
      }
    }
    const int64_t stop = now_ns();
    if (measured) {
      r.inflight_at_stop = inflight;
      r.stop_lag_us = (double)(stop - end) / 1e3;
    }
    CK(cudaStreamSynchronize(c.stream));
    if (measured) r.drain_us = (double)(now_ns() - stop) / 1e3;
  };

  phase(llround(cfg.warmup * 1e9), false);
  phase(win_ns, true);
  r.bw = (double)r.chunks * (double)s / (double)win_ns;
  std::vector<double> bw_bins(nbins);
  for (int i = 0; i < nbins; ++i) {
    const int64_t width = std::min(bin_ns, win_ns - (int64_t)i * bin_ns);
    bw_bins[i] = bins[i] / (double)width;
  }
  r.p5 = percentile(bw_bins, 0.05);
  r.p95 = percentile(bw_bins, 0.95);
  r.submit_us = r.submitted ? submit_ns / r.submitted / 1e3 : 0;
  return r;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  Config cfg = parse_args(argc, argv);

  CK(cudaSetDevice(cfg.gpu));
  if (cudaSetDeviceFlags(cudaDeviceMapHost) != cudaSuccess) {
    (void)cudaGetLastError();  // with UVA, mapped pinned memory works anyway
    fprintf(stderr, "warning: cudaSetDeviceFlags(cudaDeviceMapHost) failed, relying on UVA\n");
  }
  CK(cudaFree(0));  // create the context

  cudaDeviceProp prop{};
  CK(cudaGetDeviceProperties(&prop, cfg.gpu));
  if (!prop.canMapHostMemory) die("device cannot map host memory");
  char pci_bus_id[32]{};
  CK(cudaDeviceGetPCIBusId(pci_bus_id, sizeof(pci_bus_id), cfg.gpu));
  int drv = 0, rt = 0;
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  printf("# device %d: %s, SMs=%d, copyEngines=%d, pci=%04x:%02x:%02x, driverAPI=%d, runtime=%d\n",
         cfg.gpu, prop.name, prop.multiProcessorCount, prop.asyncEngineCount,
         prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, drv, rt);

  if (cfg.block > prop.maxThreadsPerBlock) die("--block exceeds device limit");
  for (int grid : cfg.grids)
    if (grid > prop.maxGridSize[0]) die("--grid exceeds device limit");

  if (cfg.core >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cfg.core, &set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (rc != 0) die(("pthread_setaffinity_np: " + std::string(strerror(rc))).c_str());
    printf("# executor pinned to core %d\n", cfg.core);
  }

  Ctx c;
  c.buf = cfg.buf;
  c.block = cfg.block;
  c.grid_max = prop.multiProcessorCount;
  CK(cudaHostAlloc((void**)&c.host, c.buf, cudaHostAllocMapped | cudaHostAllocPortable));
  CK(cudaHostGetDevicePointer((void**)&c.host_dev, c.host, 0));
  CK(cudaMalloc((void**)&c.dev, c.buf));
  memset(c.host, 1, c.buf);
  CK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
  CK(cudaMemsetAsync(c.dev, 2, c.buf, c.stream));
  int maxk = *std::max_element(cfg.ks.begin(), cfg.ks.end());
  c.ev.resize(maxk);
  for (auto& e : c.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CK(cudaStreamSynchronize(c.stream));
  printf("# buf=%s, block=%d, bucket=%gx chunk, warmup=%gs, duration=%gs, R=0 pauses submission\n",
         chunk_label(c.buf).c_str(), c.block, cfg.bucket, cfg.warmup, cfg.duration);

  if (cfg.verify) {
    for (Backend b : cfg.backends)
      for (int grid : (b == BK_SM ? cfg.grids : std::vector<int>{-1})) {
        c.grid_max = grid > 0 ? grid : prop.multiProcessorCount;
        for (Dir d : cfg.dirs) {
          bool ok = verify(c, b, d);
          printf("# verify %s %s grid_config=%d grid_cap=%d: %s\n", backend_name(b),
                 dir_name(d), grid, b == BK_SM ? c.grid_max : 0, ok ? "OK" : "FAILED");
          if (!ok) die("correctness check failed");
        }
      }
  }

  FILE* f = fopen(cfg.out.c_str(), "wx");
  if (!f) die(("cannot create output (existing files are not overwritten): " + cfg.out).c_str());
  fprintf(f, "backend,dir,k,chunk_bytes,chunk,rate_gbps,bw_gbps,bw_p5,bw_p95,chunks,submit_us,"
             "grid_config,grid_cap,grid_actual,block,submitted_chunks,peak_inflight,inflight_at_stop,"
             "drain_us,stop_lag_us,buf_bytes,bucket,warmup_s,duration_s,bin_ms,gpu,core,pci_bus_id,verified\n");

  size_t grid_points = 0;
  for (Backend b : cfg.backends) grid_points += b == BK_SM ? cfg.grids.size() : 1;
  const size_t total = grid_points * cfg.dirs.size() * cfg.ks.size() *
                       cfg.chunks.size() * cfg.rates.size();
  size_t done = 0;
  for (Backend b : cfg.backends)
    for (int grid : (b == BK_SM ? cfg.grids : std::vector<int>{-1})) {
      c.grid_max = grid > 0 ? grid : prop.multiProcessorCount;
      for (Dir d : cfg.dirs)
        for (int K : cfg.ks)
          for (size_t s : cfg.chunks)
            for (double rate : cfg.rates) {
              const int cap = b == BK_SM ? c.grid_max : 0;
              const int actual = b == BK_SM ? actual_grid(c, s) : 0;
              const int block = b == BK_SM ? c.block : 0;
              Result r = run_point(c, cfg, b, d, s, K, rate);
              ++done;
              printf("[%zu/%zu] %s %s K=%d chunk=%s R=%s grid=%d/%d/%d block=%d  "
                     "bw=%.4f GB/s p5=%.4f p95=%.4f submit=%.2fus peak=%d pending=%d drain=%.2fus\n",
                     done, total, backend_name(b), dir_name(d), K, chunk_label(s).c_str(),
                     rate_label(rate).c_str(), grid, cap, actual, block, r.bw, r.p5, r.p95,
                     r.submit_us, r.peak_inflight, r.inflight_at_stop, r.drain_us);
              fflush(stdout);
              fprintf(f, "%s,%s,%d,%zu,%s,%s,%.9g,%.9g,%.9g,%llu,%.6f,"
                         "%d,%d,%d,%d,%llu,%d,%d,%.6f,%.6f,%zu,%.17g,%.9f,%.9f,%.9f,"
                         "%d,%d,%s,%d\n",
                      backend_name(b), dir_name(d), K, s, chunk_label(s).c_str(),
                      rate_label(rate).c_str(), r.bw, r.p5, r.p95, (unsigned long long)r.chunks,
                      r.submit_us, grid, cap, actual, block, (unsigned long long)r.submitted,
                      r.peak_inflight, r.inflight_at_stop, r.drain_us, r.stop_lag_us, c.buf,
                      cfg.bucket, llround(cfg.warmup * 1e9) / 1e9, llround(cfg.duration * 1e9) / 1e9,
                      llround(cfg.bin_ms * 1e6) / 1e6, cfg.gpu, cfg.core, pci_bus_id, cfg.verify ? 1 : 0);
              if (fflush(f) != 0) die("CSV write failed");
            }
    }
  if (fclose(f) != 0) die("CSV close failed");

  for (auto& e : c.ev) CK(cudaEventDestroy(e));
  CK(cudaStreamDestroy(c.stream));
  CK(cudaFree(c.dev));
  CK(cudaFreeHost(c.host));
  printf("# wrote %s\n", cfg.out.c_str());
  return 0;
}
