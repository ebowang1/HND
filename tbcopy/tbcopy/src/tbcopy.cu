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
#include <cmath>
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
    if (q > p) v.push_back(s.substr(p, q - p));
    p = q + 1;
  }
  return v;
}

static size_t parse_size(const std::string& t) {
  char* end = nullptr;
  double v = strtod(t.c_str(), &end);
  if (end == t.c_str()) die(("bad size: " + t).c_str());
  std::string u(end);
  for (auto& ch : u) ch = (char)toupper((unsigned char)ch);
  double mul = 1;
  if (u.empty() || u == "B")
    mul = 1;
  else if (u == "K" || u == "KB" || u == "KIB")
    mul = 1024.0;
  else if (u == "M" || u == "MB" || u == "MIB")
    mul = 1024.0 * 1024.0;
  else if (u == "G" || u == "GB" || u == "GIB")
    mul = 1024.0 * 1024.0 * 1024.0;
  else
    die(("bad size unit: " + t).c_str());
  return (size_t)llround(v * mul);
}

static double parse_rate(const std::string& t) {
  std::string u = t;
  for (auto& ch : u) ch = (char)tolower((unsigned char)ch);
  if (u == "inf" || u == "max" || u == "unlimited") return INFINITY;
  char* end = nullptr;
  double v = strtod(t.c_str(), &end);
  if (end == t.c_str() || v < 0) die(("bad rate (GB/s, >=0 or inf): " + t).c_str());
  return v;
}

static std::string chunk_label(size_t s) {
  char b[64];
  if (s >= (1ULL << 30) && s % (1ULL << 30) == 0)
    snprintf(b, sizeof b, "%zuGB", s >> 30);
  else if (s >= (1ULL << 20) && s % (1ULL << 20) == 0)
    snprintf(b, sizeof b, "%zuMB", s >> 20);
  else if (s >= 1024 && s % 1024 == 0)
    snprintf(b, sizeof b, "%zuKB", s >> 10);
  else
    snprintf(b, sizeof b, "%zuB", s);
  return b;
}

static std::string rate_label(double r) {
  if (!std::isfinite(r)) return "inf";
  char b[32];
  snprintf(b, sizeof b, "%g", r);
  return b;
}

static void usage(const char* p) {
  printf(
      "usage: %s [options]\n"
      "  --backend ce,sm        copy backends (default ce,sm)\n"
      "  --dir h2d,d2h          directions (default h2d,d2h)\n"
      "  --chunks 4K,64K,1M     chunk sizes, multiple of 16B (required)\n"
      "  --rates 1,8,inf        token rate R in GB/s, inf = unlimited (default inf)\n"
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
      for (auto& t : split(val())) c.chunks.push_back(parse_size(t));
    } else if (a == "--rates") {
      rates = split(val());
    } else if (a == "--k") {
      c.ks.clear();
      for (auto& t : split(val())) c.ks.push_back(atoi(t.c_str()));
    } else if (a == "--bucket") {
      c.bucket = atof(val().c_str());
    } else if (a == "--buf") {
      c.buf = parse_size(val());
    } else if (a == "--warmup") {
      c.warmup = atof(val().c_str());
    } else if (a == "--duration") {
      c.duration = atof(val().c_str());
    } else if (a == "--bin-ms") {
      c.bin_ms = atof(val().c_str());
    } else if (a == "--gpu") {
      c.gpu = atoi(val().c_str());
    } else if (a == "--core") {
      c.core = atoi(val().c_str());
    } else if (a == "--grid") {
      c.grid = atoi(val().c_str());
    } else if (a == "--block") {
      c.block = atoi(val().c_str());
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
  if (c.buf < (2ULL << 20)) die("--buf must be >= 2MB");
  if (c.backends.empty() || c.dirs.empty() || c.ks.empty() || c.rates.empty())
    die("empty backend/dir/k/rate list");
  for (size_t s : c.chunks) {
    if (s == 0 || s % 16 != 0) die("chunk size must be a positive multiple of 16B");
    if (s > c.buf) die("chunk size larger than --buf");
  }
  for (int k : c.ks)
    if (k < 1 || k > 4096) die("K must be in [1, 4096]");
  if (c.bucket < 1.0) die("--bucket must be >= 1");
  if (c.duration <= 0 || c.warmup < 0 || c.bin_ms <= 0) die("bad timing args");
  if (c.block <= 0 || c.block > 1024 || c.block % 32 != 0)
    die("--block must be a multiple of 32 in [32, 1024]");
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

static inline void submit(Ctx& c, Backend b, Dir d, size_t off, size_t s) {
  if (b == BK_CE) {
    if (d == DIR_H2D)
      CK(cudaMemcpyAsync(c.dev + off, c.host + off, s, cudaMemcpyHostToDevice, c.stream));
    else
      CK(cudaMemcpyAsync(c.host + off, c.dev + off, s, cudaMemcpyDeviceToHost, c.stream));
  } else {
    size_t n = s / 16;
    size_t need = (n + c.block - 1) / c.block;
    int grid = (int)std::min<size_t>((size_t)c.grid_max, std::max<size_t>(1, need));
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
  double bw = 0, p5 = 0, p95 = 0;  // GB/s
  uint64_t chunks = 0;             // completed in the measured window
  double submit_us = 0;            // avg CPU time of submit + event record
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
  const bool unlimited = !std::isfinite(rate_gbps);
  const double R = unlimited ? 0.0 : rate_gbps;  // GB/s == bytes per ns
  const double B = cfg.bucket * (double)s;
  const size_t slots = c.buf / s;
  const int P = (int)c.ev.size();

  const int64_t bin_ns = (int64_t)(cfg.bin_ms * 1e6);
  const int nbins = std::max(1, (int)llround(cfg.duration * 1e9 / bin_ns));
  std::vector<double> bins(nbins, 0.0);

  double tokens = B;
  int head = 0, inflight = 0;
  size_t idx = 0;
  uint64_t nsub = 0;
  double submit_ns = 0;
  Result r;

  const int64_t t0 = now_ns();
  const int64_t tm0 = t0 + (int64_t)(cfg.warmup * 1e9);
  const int64_t tm1 = tm0 + (int64_t)nbins * bin_ns;
  int64_t last = t0;

  for (;;) {
    const int64_t t = now_ns();
    if (!unlimited) {
      tokens = std::min(B, tokens + R * (double)(t - last));
      last = t;
    }

    // reap completions in order
    while (inflight > 0) {
      cudaError_t q = cudaEventQuery(c.ev[head]);
      if (q == cudaErrorNotReady) break;
      CK(q);
      const int64_t tc = now_ns();
      if (tc >= tm0 && tc < tm1) {
        r.chunks++;
        bins[std::min<int64_t>(nbins - 1, (tc - tm0) / bin_ns)] += (double)s;
      }
      head = (head + 1) % P;
      inflight--;
    }

    if (t >= tm1) break;

    // admission: token bucket + in-flight cap
    if (inflight < K && (unlimited || tokens >= (double)s)) {
      const size_t off = (idx % slots) * s;
      const int64_t ts = now_ns();
      submit(c, b, d, off, s);
      CK(cudaEventRecord(c.ev[(head + inflight) % P], c.stream));
      submit_ns += (double)(now_ns() - ts);
      nsub++;
      inflight++;
      idx++;
      if (!unlimited) tokens -= (double)s;
    }
  }
  CK(cudaStreamSynchronize(c.stream));

  const double win_ns = (double)nbins * bin_ns;
  r.bw = (double)r.chunks * (double)s / win_ns;
  std::vector<double> bw_bins(nbins);
  for (int i = 0; i < nbins; ++i) bw_bins[i] = bins[i] / (double)bin_ns;
  r.p5 = percentile(bw_bins, 0.05);
  r.p95 = percentile(bw_bins, 0.95);
  r.submit_us = nsub ? submit_ns / nsub / 1e3 : 0;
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
  int drv = 0, rt = 0;
  CK(cudaDriverGetVersion(&drv));
  CK(cudaRuntimeGetVersion(&rt));
  printf("# device %d: %s, SMs=%d, copyEngines=%d, pci=%04x:%02x:%02x, driverAPI=%d, runtime=%d\n",
         cfg.gpu, prop.name, prop.multiProcessorCount, prop.asyncEngineCount,
         prop.pciDomainID, prop.pciBusID, prop.pciDeviceID, drv, rt);

  Ctx c;
  c.buf = cfg.buf;
  c.block = cfg.block;
  c.grid_max = cfg.grid > 0 ? cfg.grid : prop.multiProcessorCount;
  CK(cudaHostAlloc((void**)&c.host, c.buf, cudaHostAllocMapped | cudaHostAllocPortable));
  CK(cudaHostGetDevicePointer((void**)&c.host_dev, c.host, 0));
  CK(cudaMalloc((void**)&c.dev, c.buf));
  memset(c.host, 1, c.buf);
  CK(cudaMemset(c.dev, 2, c.buf));
  CK(cudaStreamCreateWithFlags(&c.stream, cudaStreamNonBlocking));
  int maxk = *std::max_element(cfg.ks.begin(), cfg.ks.end());
  c.ev.resize(maxk + 1);
  for (auto& e : c.ev) CK(cudaEventCreateWithFlags(&e, cudaEventDisableTiming));
  CK(cudaDeviceSynchronize());

  // pin only the executor thread, after CUDA has spawned its helper threads
  if (cfg.core >= 0) {
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(cfg.core, &set);
    int rc = pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    if (rc != 0) fprintf(stderr, "warning: pthread_setaffinity_np(core %d) failed: %d\n", cfg.core, rc);
    else printf("# executor pinned to core %d\n", cfg.core);
  }
  printf("# buf=%s, sm grid_max=%d block=%d, bucket=%gx chunk, warmup=%gs, duration=%gs\n",
         chunk_label(c.buf).c_str(), c.grid_max, c.block, cfg.bucket, cfg.warmup, cfg.duration);

  if (cfg.verify) {
    for (Backend b : cfg.backends)
      for (Dir d : cfg.dirs) {
        bool ok = verify(c, b, d);
        printf("# verify %s %s: %s\n", backend_name(b), dir_name(d), ok ? "OK" : "FAILED");
        if (!ok) die("correctness check failed");
      }
  }

  FILE* f = fopen(cfg.out.c_str(), "w");
  if (!f) die(("cannot open output: " + cfg.out).c_str());
  fprintf(f, "backend,dir,k,chunk_bytes,chunk,rate_gbps,bw_gbps,bw_p5,bw_p95,chunks,submit_us\n");

  const size_t total = cfg.backends.size() * cfg.dirs.size() * cfg.ks.size() *
                       cfg.chunks.size() * cfg.rates.size();
  size_t done = 0;
  for (Backend b : cfg.backends)
    for (Dir d : cfg.dirs)
      for (int K : cfg.ks)
        for (size_t s : cfg.chunks)
          for (double rate : cfg.rates) {
            Result r = run_point(c, cfg, b, d, s, K, rate);
            ++done;
            printf("[%zu/%zu] %s %s K=%d chunk=%-6s R=%-5s  bw=%7.2f GB/s  p5=%7.2f  p95=%7.2f  submit=%.2fus\n",
                   done, total, backend_name(b), dir_name(d), K, chunk_label(s).c_str(),
                   rate_label(rate).c_str(), r.bw, r.p5, r.p95, r.submit_us);
            fflush(stdout);
            fprintf(f, "%s,%s,%d,%zu,%s,%s,%.4f,%.4f,%.4f,%llu,%.3f\n", backend_name(b),
                    dir_name(d), K, s, chunk_label(s).c_str(), rate_label(rate).c_str(), r.bw,
                    r.p5, r.p95, (unsigned long long)r.chunks, r.submit_us);
            fflush(f);
          }
  fclose(f);

  for (auto& e : c.ev) cudaEventDestroy(e);
  cudaStreamDestroy(c.stream);
  cudaFree(c.dev);
  cudaFreeHost(c.host);
  printf("# wrote %s\n", cfg.out.c_str());
  return 0;
}
