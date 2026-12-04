// tbcopy: token-bucket paced H2D/D2H copy benchmark.
//
// One CPU executor submits chunks to one CUDA stream, gated by tokens and K.
// Discrete workloads contain N blocks of M bytes; a chunk contains up to q blocks.
// Tokens pay actual chunk bytes, including shorter tail chunks.
// CE submits one memcpy per block; SM launches one address-table copy kernel.
// Contiguous --chunks workloads remain available as a control.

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
#include <numeric>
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
struct BlockOffsets {
  size_t host, device;
};

__global__ void copy_blocks_kernel(const char* src, char* dst, const BlockOffsets* offsets,
                                  size_t first, size_t count, size_t block_bytes, bool h2d) {
  const size_t vectors = block_bytes / sizeof(int4);
  const size_t total = count * vectors;
  const size_t stride = (size_t)gridDim.x * blockDim.x;
  for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += stride) {
    const BlockOffsets entry = offsets[first + i / vectors];
    const size_t offset = (i % vectors) * sizeof(int4);
    const size_t source = h2d ? entry.host : entry.device;
    const size_t target = h2d ? entry.device : entry.host;
    *reinterpret_cast<int4*>(dst + target + offset) =
        *reinterpret_cast<const int4*>(src + source + offset);
  }
}

struct Workload {
  bool discrete = false;
  size_t n = 0, m = 0, q = 0;
  size_t chunk_bytes = 0, span_bytes = 0;
};

struct Config {
  std::vector<Backend> backends{BK_CE, BK_SM};
  std::vector<Dir> dirs{DIR_H2D, DIR_D2H};
  std::vector<size_t> chunks;
  std::vector<size_t> counts{1024}, block_sizes{16 * 1024}, qs{1};
  std::string layout = "discrete", order = "shuffled";
  size_t gap = 4096;
  uint64_t seed = 42;
  bool q_all = false;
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
  bool verify = true, dry_run = false, chunk_latency = false;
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

static uint64_t parse_uint(const std::string& t) {
  if (t.empty() || t.find_first_not_of("0123456789") != std::string::npos)
    die(("bad unsigned integer: " + t).c_str());
  char* end = nullptr;
  errno = 0;
  unsigned long long value = strtoull(t.c_str(), &end, 10);
  if (*end != '\0' || errno == ERANGE) die(("integer overflow: " + t).c_str());
  return value;
}

static size_t parse_count(const std::string& t) {
  const uint64_t value = parse_uint(t);
  if (value == 0 || value > 1048576) die("block counts/q must be in [1, 1048576]");
  return (size_t)value;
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
      "  --layout discrete     discrete (default) or contiguous\n"
      "  --blocks 1024         N blocks per batch; list allowed\n"
      "  --block-bytes 16K     M bytes per block, 16B aligned; list allowed\n"
      "  --chunk-blocks 1      q blocks per chunk; list or all (=N)\n"
      "  --gap 4K              gap between physical block slots; 0 allowed\n"
      "  --order shuffled      shuffled (default) or sequential offsets\n"
      "  --seed 42             deterministic independent host/device permutations\n"
      "  --chunks 4K,64K,1M     contiguous mode only; old calls imply contiguous\n"
      "  --dry-run             validate/print workloads without CUDA or result CSV\n"
      "  --chunk-latency       append mean CPU submit-to-observed-complete time to CSV\n"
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
  bool layout_set = false, blocks_set = false;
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
    } else if (a == "--layout") {
      c.layout = val();
      layout_set = true;
    } else if (a == "--blocks") {
      c.counts.clear();
      for (auto& t : split(val())) c.counts.push_back(parse_count(t));
      blocks_set = true;
    } else if (a == "--block-bytes") {
      c.block_sizes.clear();
      for (auto& t : split(val())) c.block_sizes.push_back(parse_size(t));
      blocks_set = true;
    } else if (a == "--chunk-blocks") {
      const std::string value = val();
      c.q_all = value == "all";
      c.qs.clear();
      if (!c.q_all)
        for (auto& t : split(value)) c.qs.push_back(parse_count(t));
      blocks_set = true;
    } else if (a == "--gap") {
      const std::string value = val();
      c.gap = value == "0" ? 0 : parse_size(value);
      blocks_set = true;
    } else if (a == "--order") {
      c.order = val();
      blocks_set = true;
    } else if (a == "--seed") {
      c.seed = parse_uint(val());
      blocks_set = true;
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
    } else if (a == "--dry-run") {
      c.dry_run = true;
    } else if (a == "--chunk-latency") {
      c.chunk_latency = true;
    } else if (a == "--out") {
      c.out = val();
    } else {
      usage(argv[0]);
      die(("unknown option: " + a).c_str());
    }
  }
  for (auto& r : rates) c.rates.push_back(parse_rate(r));
  if (!layout_set && !c.chunks.empty()) c.layout = "contiguous";
  if (c.layout != "discrete" && c.layout != "contiguous") die("--layout must be discrete or contiguous");
  if (c.layout == "discrete" && !c.chunks.empty()) die("use --chunk-blocks, not --chunks, for discrete data");
  if (c.layout == "contiguous" && (c.chunks.empty() || blocks_set))
    die("contiguous mode requires --chunks and rejects discrete block parameters");
  if (c.order != "shuffled" && c.order != "sequential") die("--order must be shuffled or sequential");
  if (c.gap % 16 != 0) die("--gap must be a multiple of 16B (0 allowed)");
  if (c.buf < (2ULL << 20) || c.buf % 16 != 0) die("--buf must be >= 2MiB and 16B aligned");
  if (c.layout == "discrete") {
    for (size_t m : c.block_sizes) {
      if (m % 16 != 0 || m > c.buf || c.gap > SIZE_MAX - m)
        die("invalid M: must be 16B aligned, fit buffer, and not overflow stride");
      const size_t stride = m + c.gap;
      for (size_t n : c.counts) {
        if (n - 1 > (c.buf - m) / stride) die("N blocks plus gaps do not fit --buf");
        const size_t maxq = c.q_all ? n : *std::max_element(c.qs.begin(), c.qs.end());
        if (!std::isfinite(c.bucket * (double)(std::min(maxq, n) * m))) die("bucket capacity overflow");
      }
    }
  }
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

static std::vector<Workload> workloads(const Config& cfg) {
  std::vector<Workload> result;
  if (cfg.layout == "contiguous") {
    for (size_t s : cfg.chunks) result.push_back({false, 0, 0, 0, s, cfg.buf});
  } else {
    for (size_t n : cfg.counts)
      for (size_t m : cfg.block_sizes)
        for (size_t q : (cfg.q_all ? std::vector<size_t>{n} : cfg.qs))
          result.push_back({true, n, m, q, std::min(q, n) * m, (n - 1) * (m + cfg.gap) + m});
  }
  return result;
}

static uint64_t next_random(uint64_t& state) {
  uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
  z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
  z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
  return z ^ (z >> 31);
}

static std::vector<BlockOffsets> make_offsets(const Workload& w, const Config& cfg) {
  std::vector<size_t> host(w.n), device(w.n);
  std::iota(host.begin(), host.end(), 0);
  std::iota(device.begin(), device.end(), 0);
  if (cfg.order == "shuffled") {
    uint64_t state = cfg.seed;
    for (size_t i = w.n; i > 1; --i) std::swap(host[i - 1], host[next_random(state) % i]);
    for (size_t i = w.n; i > 1; --i) std::swap(device[i - 1], device[next_random(state) % i]);
  }
  std::vector<BlockOffsets> offsets(w.n);
  for (size_t i = 0; i < w.n; ++i) offsets[i] = {host[i] * (w.m + cfg.gap), device[i] * (w.m + cfg.gap)};
  return offsets;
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
  std::vector<BlockOffsets> offsets;
  BlockOffsets* offsets_dev = nullptr;
};

static void prepare(Ctx& c, const Workload& w, const Config& cfg) {
  CK(cudaStreamSynchronize(c.stream));
  if (c.offsets_dev) CK(cudaFree(c.offsets_dev));
  c.offsets_dev = nullptr;
  c.offsets = w.discrete ? make_offsets(w, cfg) : std::vector<BlockOffsets>{};
  if (!c.offsets.empty()) {
    const size_t bytes = c.offsets.size() * sizeof(BlockOffsets);
    CK(cudaMalloc((void**)&c.offsets_dev, bytes));
    CK(cudaMemcpyAsync(c.offsets_dev, c.offsets.data(), bytes, cudaMemcpyHostToDevice, c.stream));
    CK(cudaStreamSynchronize(c.stream));
  }
}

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

static void submit_chunk(Ctx& c, const Workload& w, Backend b, Dir d,
                         size_t first, size_t count, size_t bytes) {
  if (!w.discrete) {
    submit(c, b, d, first * w.chunk_bytes, bytes);
  } else if (b == BK_CE) {
    for (size_t i = first; i < first + count; ++i) {
      const BlockOffsets entry = c.offsets[i];
      if (d == DIR_H2D)
        CK(cudaMemcpyAsync(c.dev + entry.device, c.host + entry.host, w.m,
                           cudaMemcpyHostToDevice, c.stream));
      else
        CK(cudaMemcpyAsync(c.host + entry.host, c.dev + entry.device, w.m,
                           cudaMemcpyDeviceToHost, c.stream));
    }
  } else {
    const char* src = d == DIR_H2D ? c.host_dev : c.dev;
    char* dst = d == DIR_H2D ? c.dev : c.host_dev;
    copy_blocks_kernel<<<actual_grid(c, bytes), c.block, 0, c.stream>>>(
        src, dst, c.offsets_dev, first, count, w.m, d == DIR_H2D);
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
static bool verify_blocks(Ctx& c, const Workload& w, Backend b, Dir d) {
  const unsigned char guard = 0xa5;
  std::vector<unsigned char> expected(w.span_bytes, guard);
  memset(c.host, guard, w.span_bytes);
  auto pattern = [&](size_t block, size_t byte) {
    const size_t id_byte = block >> ((byte % sizeof(size_t)) * 8);
    return (unsigned char)((id_byte + byte * 131 + byte / 256 + b * 7 + d * 13 + 1) & 0xff);
  };
  for (size_t i = 0; i < w.n; ++i) {
    const size_t source = d == DIR_H2D ? c.offsets[i].host : c.offsets[i].device;
    for (size_t j = 0; j < w.m; ++j) {
      if (d == DIR_H2D) c.host[source + j] = (char)pattern(i, j);
      else expected[source + j] = pattern(i, j);
    }
  }
  if (d == DIR_H2D) {
    CK(cudaMemsetAsync(c.dev, guard, w.span_bytes, c.stream));
  } else {
    CK(cudaMemcpyAsync(c.dev, expected.data(), w.span_bytes, cudaMemcpyHostToDevice, c.stream));
    CK(cudaStreamSynchronize(c.stream));
    std::fill(expected.begin(), expected.end(), guard);
  }
  for (size_t i = 0; i < w.n; ++i) {
    const size_t target = d == DIR_H2D ? c.offsets[i].device : c.offsets[i].host;
    for (size_t j = 0; j < w.m; ++j) expected[target + j] = pattern(i, j);
  }
  for (size_t first = 0; first < w.n;) {
    const size_t count = std::min(w.q, w.n - first);
    submit_chunk(c, w, b, d, first, count, count * w.m);
    first += count;
  }
  if (d == DIR_H2D)
    CK(cudaMemcpyAsync(c.host, c.dev, w.span_bytes, cudaMemcpyDeviceToHost, c.stream));
  CK(cudaStreamSynchronize(c.stream));
  return memcmp(c.host, expected.data(), w.span_bytes) == 0;
}

struct Result {
  double bw = 0, p5 = 0, p95 = 0;
  uint64_t chunks = 0;
  uint64_t completed_bytes = 0, completed_blocks = 0, completed_batches = 0;
  uint64_t submitted_bytes = 0, submitted_blocks = 0, api_calls = 0;
  uint64_t submitted = 0;
  double submit_us = 0, chunk_latency_mean_us = 0;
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

static Result run_point(Ctx& c, const Config& cfg, Backend b, Dir d, const Workload& w, int K,
                        double rate_gbps) {
  const bool unlimited = std::isinf(rate_gbps);
  const bool paused = rate_gbps == 0;
  const double R = unlimited ? 0.0 : rate_gbps;
  const double B = cfg.bucket * (double)w.chunk_bytes;
  const size_t slots = w.discrete ? w.n : c.buf / w.chunk_bytes;
  struct Pending { size_t bytes = 0, blocks = 0; bool batch_end = false; };
  std::vector<Pending> pending(c.ev.size());
  std::vector<int64_t> submit_start_ns(cfg.chunk_latency ? c.ev.size() : 0);
  const int P = (int)c.ev.size();
  const int64_t win_ns = llround(cfg.duration * 1e9);
  const int64_t bin_ns = llround(cfg.bin_ms * 1e6);
  const int nbins = (int)(1 + (win_ns - 1) / bin_ns);
  std::vector<double> bins(nbins, 0.0);
  Result r;
  double submit_ns = 0, latency_ns = 0;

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
          r.completed_bytes += pending[head].bytes;
          r.completed_blocks += pending[head].blocks;
          r.completed_batches += pending[head].batch_end ? 1 : 0;
          if (cfg.chunk_latency) latency_ns += (double)(tc - submit_start_ns[head]);
          bins[(tc - start) / bin_ns] += (double)pending[head].bytes;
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
      const size_t count = w.discrete ? std::min(w.q, w.n - idx) : 0;
      const size_t bytes = w.discrete ? count * w.m : w.chunk_bytes;
      if (!paused && inflight < K && (unlimited || tokens >= (double)bytes)) {
        const int64_t ts = now_ns();
        if (ts >= end) break;
        if (!unlimited) tokens -= (double)bytes;
        const int tail = (head + inflight) % P;
        pending[tail] = {bytes, count, w.discrete && idx + count == w.n};
        submit_chunk(c, w, b, d, idx, count, bytes);
        CK(cudaEventRecord(c.ev[tail], c.stream));
        const int64_t te = now_ns();
        ++inflight;
        idx = w.discrete ? (idx + count) % slots : (idx + 1) % slots;
        if (measured) {
          if (cfg.chunk_latency) submit_start_ns[tail] = ts;
          submit_ns += (double)(te - ts);
          ++r.submitted;
          r.submitted_bytes += bytes;
          r.submitted_blocks += count;
          r.api_calls += w.discrete && b == BK_CE ? count : 1;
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
  r.bw = (double)r.completed_bytes / (double)win_ns;
  std::vector<double> bw_bins(nbins);
  for (int i = 0; i < nbins; ++i) {
    const int64_t width = std::min(bin_ns, win_ns - (int64_t)i * bin_ns);
    bw_bins[i] = bins[i] / (double)width;
  }
  r.p5 = percentile(bw_bins, 0.05);
  r.p95 = percentile(bw_bins, 0.95);
  r.submit_us = r.submitted ? submit_ns / r.submitted / 1e3 : 0;
  if (cfg.chunk_latency && r.chunks)
    r.chunk_latency_mean_us = latency_ns / r.chunks / 1e3;
  return r;
}

// ---------------------------------------------------------------------------
int main(int argc, char** argv) {
  Config cfg = parse_args(argc, argv);
  const std::vector<Workload> points = workloads(cfg);
  if (cfg.dry_run) {
    for (const Workload& w : points)
      printf("# plan layout=%s N=%zu M=%zu q=%zu chunk_bytes=%zu batch_bytes=%zu span_bytes=%zu\n",
             cfg.layout.c_str(), w.n, w.m, w.q, w.chunk_bytes, w.n * w.m, w.span_bytes);
    return 0;
  }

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

  FILE* f = fopen(cfg.out.c_str(), "wx");
  if (!f) die(("cannot create output (existing files are not overwritten): " + cfg.out).c_str());
  fprintf(f, "backend,dir,k,chunk_bytes,chunk,rate_gbps,bw_gbps,bw_p5,bw_p95,chunks,submit_us,"
             "grid_config,grid_cap,grid_actual,block,submitted_chunks,peak_inflight,inflight_at_stop,"
             "drain_us,stop_lag_us,buf_bytes,bucket,warmup_s,duration_s,bin_ms,gpu,core,pci_bus_id,verified,"
             "layout,num_blocks,block_bytes,chunk_blocks,batch_bytes,span_bytes,gap_bytes,order,seed,"
             "tail_chunk_bytes,grid_actual_tail,completed_bytes,completed_blocks,completed_batches,"
             "submitted_bytes,submitted_blocks,copy_api_calls");
  if (cfg.chunk_latency) fputs(",chunk_latency_mean_us", f);
  fputc('\n', f);

  size_t grid_points = 0;
  for (Backend b : cfg.backends) grid_points += b == BK_SM ? cfg.grids.size() : 1;
  const size_t total = grid_points * cfg.dirs.size() * cfg.ks.size() * points.size() * cfg.rates.size();
  size_t done = 0;
  for (const Workload& w : points) {
    prepare(c, w, cfg);
    const size_t s = w.chunk_bytes;
    const size_t tail_bytes = w.discrete && w.q <= w.n ? (w.n % w.q) * w.m : 0;
    printf("# workload layout=%s N=%zu M=%zu q=%zu batch_bytes=%zu chunk_bytes=%zu span_bytes=%zu\n",
           cfg.layout.c_str(), w.n, w.m, w.q, w.n * w.m, s, w.span_bytes);
    for (Backend b : cfg.backends)
      for (int grid : (b == BK_SM ? cfg.grids : std::vector<int>{-1})) {
        c.grid_max = grid > 0 ? grid : prop.multiProcessorCount;
        for (Dir d : cfg.dirs) {
          if (cfg.verify) {
            const bool ok = w.discrete ? verify_blocks(c, w, b, d) : verify(c, b, d);
            printf("# verify %s %s N=%zu M=%zu q=%zu grid=%d: %s\n", backend_name(b),
                   dir_name(d), w.n, w.m, w.q, grid, ok ? "OK" : "FAILED");
            if (!ok) die("correctness check failed");
          }
          for (int K : cfg.ks)
            for (double rate : cfg.rates) {
              const int cap = b == BK_SM ? c.grid_max : 0;
              const int actual = b == BK_SM ? actual_grid(c, s) : 0;
              const int actual_tail = b == BK_SM && tail_bytes ? actual_grid(c, tail_bytes) : 0;
              const int block = b == BK_SM ? c.block : 0;
              Result r = run_point(c, cfg, b, d, w, K, rate);
              ++done;
              printf("[%zu/%zu] %s %s K=%d N=%zu M=%zu q=%zu chunk=%s R=%s grid=%d/%d/%d block=%d  "
                     "bw=%.4f GB/s p5=%.4f p95=%.4f submit=%.2fus peak=%d pending=%d drain=%.2fus\n",
                     done, total, backend_name(b), dir_name(d), K, w.n, w.m, w.q,
                     chunk_label(s).c_str(), rate_label(rate).c_str(), grid, cap, actual, block,
                     r.bw, r.p5, r.p95, r.submit_us, r.peak_inflight, r.inflight_at_stop, r.drain_us);
              fflush(stdout);
              fprintf(f, "%s,%s,%d,%zu,%s,%s,%.9g,%.9g,%.9g,%llu,%.6f,"
                         "%d,%d,%d,%d,%llu,%d,%d,%.6f,%.6f,%zu,%.17g,%.9f,%.9f,%.9f,%d,%d,%s,%d,",
                      backend_name(b), dir_name(d), K, s, chunk_label(s).c_str(),
                      rate_label(rate).c_str(), r.bw, r.p5, r.p95, (unsigned long long)r.chunks,
                      r.submit_us, grid, cap, actual, block, (unsigned long long)r.submitted,
                      r.peak_inflight, r.inflight_at_stop, r.drain_us, r.stop_lag_us, c.buf,
                      cfg.bucket, llround(cfg.warmup * 1e9) / 1e9, llround(cfg.duration * 1e9) / 1e9,
                      llround(cfg.bin_ms * 1e6) / 1e6, cfg.gpu, cfg.core, pci_bus_id, cfg.verify ? 1 : 0);
              fprintf(f, "%s,%zu,%zu,%zu,%zu,%zu,%zu,%s,%llu,%zu,%d,%llu,%llu,%llu,%llu,%llu,%llu",
                      cfg.layout.c_str(), w.n, w.m, w.q, w.n * w.m, w.span_bytes,
                      w.discrete ? cfg.gap : 0, w.discrete ? cfg.order.c_str() : "na",
                      (unsigned long long)(w.discrete ? cfg.seed : 0), tail_bytes, actual_tail,
                      (unsigned long long)r.completed_bytes, (unsigned long long)r.completed_blocks,
                      (unsigned long long)r.completed_batches, (unsigned long long)r.submitted_bytes,
                      (unsigned long long)r.submitted_blocks, (unsigned long long)r.api_calls);
              if (cfg.chunk_latency) {
                if (r.chunks) fprintf(f, ",%.6f", r.chunk_latency_mean_us);
                else fputc(',', f);
              }
              fputc('\n', f);
              if (fflush(f) != 0) die("CSV write failed");
            }
        }
      }
  }
  if (fclose(f) != 0) die("CSV close failed");

  if (c.offsets_dev) CK(cudaFree(c.offsets_dev));
  for (auto& e : c.ev) CK(cudaEventDestroy(e));
  CK(cudaStreamDestroy(c.stream));
  CK(cudaFree(c.dev));
  CK(cudaFreeHost(c.host));
  printf("# wrote %s\n", cfg.out.c_str());
  return 0;
}
