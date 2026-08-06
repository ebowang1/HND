#!/usr/bin/env bash
# Build the HND extension in place, so that `import hnd` works directly from this directory.
#
# Usage:
#   ./build.sh              # in-place build (development)
#   ./build.sh install      # install into the current environment
#
# Environment:
#   HND_NCCL_ROOT_DIR   override NCCL location (auto-detected from the Python env otherwise)
#   TORCH_CUDA_ARCH_LIST  defaults to "9.0" (H20 / Hopper)
#   HND_USE_RDC=1       enable `-rdc=true` if the linker reports unresolved device symbols
set -euo pipefail

cd "$(dirname "$0")"

MODE="${1:-inplace}"

if [[ "${MODE}" == "install" ]]; then
    python setup.py install
else
    python setup.py build_ext --inplace
fi

echo
echo "Done. Suggested order:"
echo "  torchrun --nproc-per-node=2 tests/test_gin.py   # step 0: rank layout / GIN availability"
echo "  python tests/test_probe.py                      # step 1: topology + host window probe"
echo "  torchrun --nproc-per-node=2 tests/test_correctness.py"
echo "  torchrun --nproc-per-node=2 tests/test_latency.py"
