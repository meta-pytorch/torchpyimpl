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
    parser.add_argument("--iters", type=int, default=200)
    args = parser.parse_args()
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    rank, world_size = dist.get_rank(), dist.get_world_size()
    local_size = int(os.environ["LOCAL_WORLD_SIZE"])
    node_group, _ = dist.new_subgroups(local_size)
    sizes = [64, 4096, (1 << 20) + 3, 64 << 20]
    slot = max(sizes)
    buf = symm_mem.empty((world_size + 1) * slot, dtype=torch.uint8, device="cuda")
    hdl = symm_mem.rendezvous(buf, node_group)
    spec = _net.NetSpec(traffic_class=args.traffic_class, gid_index=args.gid_index)
    table = symm_mem.connect(hdl, dist.group.WORLD, spec)
    topo = table.topology
    abort_flag = torch.zeros(1, dtype=torch.int32, pin_memory=True)
    error = torch.zeros(4, dtype=torch.int64, pin_memory=True)
    run = _exchange_launcher(topo.num_domains - 1, table.queues_per_peer)
    stream = torch.cuda.current_stream()
    peers = [topo.rail_peer(d) for d in topo.peer_domains()]
    cases = 0
    for nbytes in sizes:
        for iters in (1, args.iters):
            buf.zero_()
            pattern = torch.arange(nbytes, device="cuda", dtype=torch.int32)
            buf[:nbytes] = ((pattern * 7 + rank * 31) % 251).to(torch.uint8)
            torch.cuda.synchronize()
            dist.barrier()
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
            run(*(Int64(v) for v in values), cuda_driver.CUstream(stream.cuda_stream))  # type: ignore[operator]
            torch.cuda.synchronize()
            if int(error[0]):
                raise RuntimeError(f"rank {rank}: error record {error.tolist()}")
            for peer in peers:
                got = buf[(peer + 1) * slot : (peer + 1) * slot + nbytes]
                want = ((pattern * 7 + peer * 31) % 251).to(torch.uint8)
                if not torch.equal(got, want):
                    raise RuntimeError(
                        f"rank {rank}: wrong data from rank {peer}, {nbytes} bytes"
                    )
            cases += 1
            dist.barrier()
    table.close()
    print(
        f"rank {rank}: {cases} cases pass, domains {topo.num_domains}, "
        f"rail peers {peers}, NICs {table.num_nics}, queues {table.queues_per_peer}"
    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
