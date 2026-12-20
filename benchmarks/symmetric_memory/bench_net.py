# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import os

import torch
import torch.distributed as dist
from cuda.bindings import driver as cuda_driver
from cutlass import Int64

from tests.distributed.symmetric_memory.test_net import _exchange_launcher

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.symmetric_memory import _net


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traffic-class", type=int, default=0)
    parser.add_argument("--gid-index", type=int, default=None)
    parser.add_argument("--queues", type=int, default=1)
    parser.add_argument("--max-bytes", type=int, default=64 << 20)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local = int(os.environ["LOCAL_WORLD_SIZE"])
    node_group, _ = dist.new_subgroups(local)
    slot = args.max_bytes
    buf = symm_mem.empty((world_size + 1) * slot, dtype=torch.uint8, device="cuda")
    hdl = symm_mem.rendezvous(buf, node_group)
    spec = _net.NetSpec(
        queues=args.queues, traffic_class=args.traffic_class, gid_index=args.gid_index
    )
    table = symm_mem.connect(hdl, dist.group.WORLD, spec)
    peers = table.topology.num_domains - 1
    abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    error = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    run = _exchange_launcher(peers, table.queues_per_peer)
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    if rank == 0:
        print(f"exchange with {peers} rail peer(s), queue 0 of NIC 0: us/round, GB/s")
    nbytes = 8
    while nbytes <= args.max_bytes:
        iters = max(5, min(200, (256 << 20) // nbytes))
        values = (
            table.ptr,
            table.state_ptr,
            slot,
            rank + 1,
            nbytes,
            iters,
            abort_flag.data_ptr(),
            error.data_ptr(),
        )
        run(*(Int64(v) for v in values), stream)  # type: ignore[operator]
        torch.cuda.synchronize()
        dist.barrier()
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        run(*(Int64(v) for v in values), stream)  # type: ignore[operator]
        end.record()
        end.synchronize()
        sec = start.elapsed_time(end) / 1e3 / iters
        if rank == 0:
            print(
                f"{nbytes:>12} {sec * 1e6:>10.1f} {nbytes / sec / 1e9:>8.2f}",
                flush=True,
            )
        dist.barrier()
        nbytes *= 4
    table.close()
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
