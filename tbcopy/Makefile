NVCC      ?= nvcc
# H20 is Hopper (sm_90). Only SASS is emitted so that no PTX JIT is needed
# when the driver is older than the toolkit (e.g. driver 535 + CUDA 12.8).
ARCH      ?= -gencode arch=compute_90,code=sm_90
NVCCFLAGS ?= -O3 -std=c++17 -lineinfo $(ARCH) -Xcompiler -Wall,-O3

BIN := build/tbcopy

all: $(BIN)

$(BIN): src/tbcopy.cu
	@mkdir -p build
	$(NVCC) $(NVCCFLAGS) -o $@ $< -lpthread

test:
	python3 tests/test_tbcopy.py

clean:
	rm -rf build

.PHONY: all clean test
