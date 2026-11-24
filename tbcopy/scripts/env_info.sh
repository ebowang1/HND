#!/usr/bin/env bash
# Record the environment of one run. Usage: env_info.sh <gpu>
GPU=${1:-0}
echo "## date";      date
echo "## host";      hostname
echo "## gpu"
nvidia-smi -i "$GPU" --query-gpu=name,driver_version,pci.bus_id,pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max --format=csv
echo "## topo";      nvidia-smi topo -m
echo "## nvcc";      nvcc --version 2>/dev/null | tail -n 2
echo "## numa";      numactl -H 2>/dev/null | head -n 4
echo "## other gpu processes"
nvidia-smi --query-compute-apps=pid,process_name,gpu_bus_id,used_memory --format=csv
