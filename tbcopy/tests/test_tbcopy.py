#!/usr/bin/env python3
"""CPU-only regression tests; mock timings are not GPU measurements."""
import os
import re
import runpy
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TABLE = runpy.run_path(str(ROOT / "scripts/to_table.py"))


def row(n=5, m=16, q=2, **kwargs):
    data = dict(backend="sm", dir="h2d", k="1", layout="discrete",
                num_blocks=str(n), block_bytes=str(m), chunk_blocks=str(q),
                chunk_bytes=str(min(n, q) * m), chunk="test", rate_gbps="inf",
                grid_config="1", grid_cap="1", grid_actual="1", block="512",
                gap_bytes="4096", order="shuffled", seed="42", bw_gbps="11")
    data.update(kwargs)
    return data


class TableTests(unittest.TestCase):
    def test_nm_with_same_chunk_are_separate(self):
        text = TABLE["make_tables"]([row(), row(n=7, bw_gbps="22"), row(m=32, q=1, bw_gbps="33")])
        for value in ("11.00", "22.00", "33.00"):
            self.assertIn(value, text)
        self.assertIn("| 5 | 16 | 2 | 80 | 32 |", text)

    def test_layouts_and_seeds_do_not_mix(self):
        text = TABLE["make_tables"]([row(), row(seed="43"), row(gap_bytes="0")])
        self.assertEqual(sum(line.startswith("## ") for line in text.splitlines()), 3)
        with self.assertRaises(ValueError):
            TABLE["make_tables"]([row(), row(layout="contiguous")])

    def test_duplicates_and_sample_counts(self):
        with self.assertRaises(ValueError):
            TABLE["make_tables"]([row(), row()])
        text = TABLE["make_tables"]([row(), row(bw_gbps="19")], aggregate="median")
        self.assertIn("15.00 (n=2)", text)

    def test_grid_and_rate_tables(self):
        rows = [row(), row(grid_config="2", grid_cap="2", bw_gbps="22")]
        self.assertIn("CTA", TABLE["make_tables"](rows))
        rates = [row(rate_gbps=rate, k=k) for rate in ("0", "8.000001", "8.000002", "inf") for k in ("1", "2")]
        text = TABLE["make_tables"](rates)
        self.assertIn("R=8.000001", text)
        self.assertIn("R=8.000002", text)
        self.assertIn("| 5 | 16 | 2 | 32 | 2 |", text)

    def test_bad_metadata(self):
        for data in (row(chunk_bytes="99"), row(block_bytes="17"), row(num_blocks="0"),
                     row(block=""), row(bw_gbps="nan"), row(rate_gbps="nan")):
            with self.subTest(data=data), self.assertRaises((ValueError, KeyError)):
                TABLE["make_tables"]([data])
        with self.assertRaises(ValueError):
            TABLE["make_tables"]([row(), row(grid_actual="2")], aggregate="median")

    def test_baselines_and_legacy(self):
        for mode in ("block-size", "block-count"):
            self.assertIn("N×M", TABLE["make_tables"]([row()], sweep=mode))
        old = dict(backend="ce", dir="h2d", k="1", chunk_bytes="4096", chunk="4KiB",
                   rate_gbps="inf", bw_gbps="5")
        self.assertIn("5.00", TABLE["make_tables"]([old]))


class BinaryTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.binary = Path(os.environ.get("TBCOPY_BIN", str(ROOT / "build/tbcopy")))
        if not cls.binary.is_file():
            raise unittest.SkipTest("compiled Linux CUDA binary is unavailable")

    def test_positive_plans(self):
        cases = [([], 1), (["--blocks", "5", "--block-bytes", "16", "--chunk-blocks", "2,8"], 2),
                 (["--blocks", "1,3,5", "--chunk-blocks", "all", "--chunk-latency"], 3),
                 (["--chunks", "4K,1M"], 2),
                 (["--layout", "contiguous", "--chunks", "4K"], 1)]
        for args, count in cases:
            p = subprocess.run([str(self.binary), "--dry-run"] + args, capture_output=True, text=True, timeout=3)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertEqual(p.stdout.count("# plan"), count)

    def test_invalid_args_before_cuda(self):
        cases = [["--blocks", x] for x in ("0", "-1", "2oops", "1,", "1048577")]
        cases += [["--block-bytes", x] for x in ("0", "17", "nan", "1e999G")]
        cases += [["--chunk-blocks", x] for x in ("0", "1,,2", "all,2")]
        cases += [["--gap", "17"], ["--gap", "-16"], ["--order", "random"],
                  ["--seed", "-1"], ["--seed", "18446744073709551616"],
                  ["--blocks", "1024", "--block-bytes", "1M", "--buf", "2M"],
                  ["--layout", "discrete", "--chunks", "4K"],
                  ["--chunks", "4K", "--blocks", "1"], ["--layout", "contiguous"],
                  ["--rates", "nan"], ["--k", "0"], ["--duration", "0"],
                  ["--bucket", "0.5"], ["--block", "31"]]
        for args in cases:
            with self.subTest(args=args):
                p = subprocess.run([str(self.binary), "--dry-run"] + args, capture_output=True, text=True, timeout=3)
                self.assertEqual(p.returncode, 1, (p.stdout, p.stderr))
                self.assertTrue(p.stderr.startswith("error:"), p.stderr)


class ExecutorTests(unittest.TestCase):
    def test_production_loop_with_cpu_cuda_mock(self):
        compiler = shutil.which("g++")
        if compiler is None or os.name == "nt":
            self.skipTest("Linux g++ required for POSIX CPU mock")
        source = (ROOT / "src/tbcopy.cu").read_text(encoding="utf-8-sig")
        def section(start, end):
            return source[source.index(start):source.index(end, source.index(start))]
        header = r'''
#include <pthread.h>
#include <sched.h>
#include <algorithm>
#include <cctype>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <numeric>
#include <vector>
#include <cassert>
#define __global__
struct alignas(16) int4 { int x,y,z,w; };
struct Dim { unsigned x=1; };
static Dim gridDim, blockDim, blockIdx{0}, threadIdx{0};
using cudaStream_t=int; using cudaEvent_t=int; using cudaError_t=int;
constexpr int cudaSuccess=0,cudaErrorNotReady=1,cudaMemcpyHostToDevice=0,cudaMemcpyDeviceToHost=1;
struct Event { bool active=false; int64_t due=0; };
static Event events[2]; static int64_t tick=0,tail=0;
static int64_t now_ns(){return tick+=1000;}
static void die(const char* s){fprintf(stderr,"error: %s\n",s);exit(1);}
static int cudaGetLastError(){return 0;}
static int cudaEventQuery(int e){if(tick<events[e].due)return cudaErrorNotReady;events[e].active=false;return 0;}
static int cudaEventRecord(int e,int){assert(!events[e].active);events[e]={true,tail};return 0;}
static int cudaStreamSynchronize(int){tick=std::max(tick,tail);for(auto &e:events)e.active=false;return 0;}
static int cudaMemcpyAsync(void* d,const void* s,size_t n,int,int){memcpy(d,s,n);tail=std::max(tail,tick)+17000;return 0;}
static int cudaMemsetAsync(void* d,int value,size_t n,int){memset(d,value,n);return 0;}
static int cudaMemset(void* d,int value,size_t n){memset(d,value,n);return 0;}
static int cudaMemcpy(void* d,const void* s,size_t n,int){memcpy(d,s,n);return 0;}
#define CK(x) do { assert((x)==0); } while(0)
'''
        parts = [section("enum Backend", "// ---------------------------------------------------------------------------"),
                 section("__global__ void copy_kernel", "// ---------------------------------------------------------------------------"),
                 section("struct BlockOffsets", "struct Ctx"),
                 section("struct Ctx", "static void prepare"),
                 section("static int actual_grid", "int main(")]
        body = "\n".join(parts)
        body, launches = re.subn(r"<<<.*?>>>", "", body)
        self.assertEqual(launches, 2)
        main = r'''
int main(){
  int cases=0;
  for(size_t n:{size_t(1),size_t(5),size_t(17)})
  for(size_t m:{size_t(16),size_t(48),size_t(1024)})
  for(size_t q:{size_t(1),size_t(2),size_t(8),size_t(32)})
  for(int k:{1,2}) for(double rate:{0.0,0.01,1.0,double(INFINITY)})
  for(Backend b:{BK_CE,BK_SM}) for(Dir d:{DIR_H2D,DIR_D2H}) for(bool latency:{false,true}){
    Config cfg;cfg.buf=2<<20;cfg.duration=0.001003;cfg.warmup=0.00001;cfg.bin_ms=0.05;
    cfg.chunk_latency=latency;
    Workload w{true,n,m,q,std::min(n,q)*m,(n-1)*(m+cfg.gap)+m};
    std::vector<char> host(cfg.buf),dev(cfg.buf);
    Ctx c;c.buf=cfg.buf;c.block=512;c.grid_max=64;c.ev={0,1};
    c.host=host.data();c.host_dev=host.data();c.dev=dev.data();
    c.offsets=make_offsets(w,cfg);c.offsets_dev=c.offsets.data();
    const auto second=make_offsets(w,cfg);
    for(size_t i=0;i<n;++i){assert(c.offsets[i].host==second[i].host);assert(c.offsets[i].device==second[i].device);}
    assert(verify_blocks(c,w,b,d));
    tick=tail=0;for(auto &e:events)e={};
    const auto r=run_point(c,cfg,b,d,w,k,rate);
    assert(r.peak_inflight<=k&&r.inflight_at_stop<=k);
    assert(r.chunks<=r.submitted&&r.submitted-r.chunks==uint64_t(r.inflight_at_stop));
    assert(r.completed_bytes==r.completed_blocks*m&&r.submitted_bytes==r.submitted_blocks*m);
    assert(r.completed_batches<=r.completed_blocks/n);
    assert(r.completed_blocks-r.completed_batches*n<n);
    for(auto &e:events)assert(!e.active);
    if(rate==0){assert(r.submitted==0&&r.chunks==0&&r.completed_bytes==0&&r.api_calls==0&&r.bw==0);}
    else{assert(r.submitted>0);if(std::isfinite(rate))assert(double(r.submitted_bytes)<=w.chunk_bytes+rate*1003000+1e-6);}
    assert(r.api_calls==(b==BK_CE?r.submitted_blocks:r.submitted));
    if(latency&&r.chunks>0)assert(r.chunk_latency_mean_us>=2.0);
    else assert(r.chunk_latency_mean_us==0.0);
    ++cases;
  }
  printf("PASS: %d CPU-only discrete executor/verification cases (not GPU bandwidth)\n",cases);
}
'''
        build = ROOT / "build"
        build.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cpu-test-", dir=build) as directory:
            cpp = Path(directory) / "mock.cpp"
            binary = Path(directory) / "mock"
            cpp.write_text(header + body + main, encoding="utf-8")
            subprocess.run([compiler, "-std=c++17", "-O2", str(cpp), "-o", str(binary), "-lpthread"], check=True, timeout=30)
            p = subprocess.run([str(binary)], capture_output=True, text=True, timeout=30)
            self.assertEqual(p.returncode, 0, p.stderr)
            self.assertIn("2304 CPU-only", p.stdout)
            print(p.stdout.strip())


if __name__ == "__main__":
    unittest.main(verbosity=2)
