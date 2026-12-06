# pyccl RDMA prototype

This directory has the prototype of GPU-initiated RDMA for pyccl. It is not
part of the library yet. The library version will go in
`torchpyimpl/distributed/comms/pyccl/` with tests and documentation.

## What it does

- `gda.py` creates RC queue pairs with the rdma4py verbs bindings and maps the
  mlx5 queues, doorbell records, and doorbell registers into the GPU with
  `cuda.bindings`. CuTe DSL kernels write mlx5 work requests (RDMA write,
  RDMA write with immediate, atomic fetch-add), ring the doorbell from the
  GPU, and poll completions.
- `loopback.py` sends one RDMA write between two NICs of one host.
- `two_host.py` tests correctness, ping-pong latency, and bandwidth between
  two hosts. It also detects flags that go backwards.
- `all_reduce_two_host.py` runs a two-host all-reduce (one GPU per host) with
  three protocols: LL, fetch-add signals, and write-with-immediate signals.
  It checks each result bit for bit.
- `run_pair.sh` starts rank 0 on this host and rank 1 on the peer host.

## Requirements

- Both hosts have the same checkout path and a `.venv` with rdma4py
  (`ibverbs`) installed.
- RoCE settings: hop limit 255 and atomic depth 16. `--tc` sets the traffic
  class (the default is 0).

## Example

```
PYCCL_REMOTE='ssh peer-host' tools/pyccl/rdma_proto/run_pair.sh all_reduce_two_host.py this-host --qps 8
```

## Rules learned

- The network can place RDMA writes out of order. Do not signal with a flag
  that an RDMA write sets after the data. Use LL words (data and flag in one
  8-byte word), RDMA write with immediate, or atomic fetch-add.
- An atomic fetch-add after RDMA writes waits for the acknowledgment of the
  writes. This adds one network round trip.
