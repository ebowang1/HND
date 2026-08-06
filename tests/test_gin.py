"""
Step 1.5: figure out which rank layout gives a usable GIN backend.

Run this BEFORE the correctness test. It is cheap and answers the question "do I need two
machines?" directly.

    # single node, 2 GPUs -- try this first
    torchrun --nproc-per-node=2 tests/test_gin.py

    # if it fails, force NCCL to set up network transport even within one node
    NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 torchrun --nproc-per-node=2 tests/test_gin.py

    # last resort: two nodes, 1 GPU each
    # node 0: torchrun --nnodes=2 --node-rank=0 --master-addr=<ip> --nproc-per-node=1 tests/test_gin.py
    # node 1: torchrun --nnodes=2 --node-rank=1 --master-addr=<ip> --nproc-per-node=1 tests/test_gin.py

Background: ranks map to GPUs, not to NICs. A single H20 node with 8 GPUs can host 8 ranks,
and NCCL picks the topologically closest CX7 for each. For the loopback use case the second
rank does no work at all -- it only exists so that NCCL bothers to bring up the network, since
GIN rides on the RDMA transport. If every rank lives in one NVLink domain, NCCL may conclude
no network is needed and then `ginType` comes back as NONE.
"""

import argparse
import os
import sys

# Allow running directly from a source tree built with `build.sh` (in-place extension)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch
import torch.distributed as dist

import hnd
from common import dist_print, init_dist

_RELEVANT_ENVS = ('NCCL_P2P_DISABLE', 'NCCL_SHM_DISABLE', 'NCCL_IB_HCA', 'NCCL_IB_DISABLE',
                  'NCCL_NET', 'NCCL_DEBUG', 'HND_HOST_WINDOW_MODE')


def main(args: argparse.Namespace) -> int:
    rank, world_size, group = init_dist()

    dist_print('=' * 78)
    dist_print('HND GIN availability probe')
    dist_print('=' * 78)
    dist_print(f'\nRanks: {world_size} | local rank: {os.environ.get("LOCAL_RANK", 0)} | '
               f'GPU: {torch.cuda.get_device_name()}')
    dist_print('Relevant environment:')
    for name in _RELEVANT_ENVS:
        dist_print(f'  {name} = {os.environ.get(name, "<unset>")}')

    comm_handle, num_ranks, rank_idx = hnd.build_nccl_comm(group)
    try:
        props = hnd.query_gin(comm_handle)
        dist_print(f'\n[1/2] ncclCommQueryProperties:')
        dist_print(f'  gin_type            = {props["gin_type"]} '
                   f'({"available" if props["gin_available"] else "NONE"})')
        dist_print(f'  railed_gin_type     = {props["railed_gin_type"]} '
                   f'({"available" if props["railed_gin_available"] else "NONE"})')

        result = hnd.try_create_gin_dev_comm(comm_handle, num_qps=args.num_qps)
        dist_print(f'\n[2/2] ncclDevCommCreate with {args.num_qps} GIN contexts '
                   f'(NCCL_GIN_CONNECTION_FULL):')
        if result['ok']:
            dist_print(f'  OK | NVLink domain size = {result.get("lsa_size", -1)}, '
                       f'lsa rank = {result.get("lsa_rank", -1)}')
        else:
            dist_print(f'  FAILED | NCCL result code = {result.get("error", -1)}')

        ok = bool(props['gin_available']) and bool(result['ok'])
    finally:
        hnd.destroy_nccl_comm(comm_handle)

    # Agree on the verdict across ranks
    verdict = torch.tensor([1 if ok else 0], device='cuda', dtype=torch.int32)
    dist.all_reduce(verdict, op=dist.ReduceOp.MIN, group=group)
    ok = bool(verdict.item())

    dist_print('\n' + '-' * 78)
    if ok:
        dist_print('VERDICT: this rank layout works. Proceed with:')
        dist_print('  python tests/test_probe.py')
        dist_print('  torchrun --nproc-per-node=%d tests/test_correctness.py' % world_size)
        if world_size == 1:
            dist_print('\nNote: you are on a single rank. Loopback may still work, but if the NIC')
            dist_print('counters stay flat in the correctness test, add a second rank.')
    else:
        dist_print('VERDICT: GIN is NOT usable with this layout. Try, in order:')
        dist_print('  1) NCCL_P2P_DISABLE=1 NCCL_SHM_DISABLE=1 torchrun --nproc-per-node=2 ...')
        dist_print('     (forces NCCL to build network transport inside a single node)')
        dist_print('  2) NCCL_IB_HCA=<device> to pin a specific CX7 port; verify with ibstat')
        dist_print('  3) two nodes with 1 GPU each -- guarantees the RDMA path is set up')
        dist_print('  4) NCCL_DEBUG=INFO to see which transports NCCL selected and why')
        dist_print('  If nothing works, the GIN route is closed; see README route C')
        dist_print('  (self-managed ibverbs loopback QP).')
    dist_print('-' * 78)

    dist.destroy_process_group()
    return 0 if ok else 1


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='HND GIN availability probe')
    parser.add_argument('--num-qps', type=int, default=8,
                        help='number of GIN contexts to request')
    sys.exit(main(parser.parse_args()))
