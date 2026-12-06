# `nvls`: collectives on NVLink SHARP memory

`torchpyimpl.distributed.backends.nvls` is `pynccl` with three collectives
on multicast (NVLink SHARP) memory: all-reduce, all-gather and
reduce-scatter. These collectives run as CuTeDSL kernels on memory from
`torchpyimpl.distributed.symmetric_memory`, on its CUDA IPC backend or on
its NCCL backend. All other ops run as in [`pynccl`](nccl.md). If the GPUs
have no shared multicast memory, all ops run as in `pynccl`.

## Usage

```python
import torch
import torch.distributed as dist

dist.init_process_group("nvls", device_id=torch.device("cuda", local_rank))
dist.all_reduce(torch.ones(4, device="cuda"))
```

`NVLSOptions` is the `pg_options` type. Its `provider` selects the
symmetric-memory backend of the workspace of the group: `"cuda"` (CUDA VMM
and IPC, the default) or `"nccl"` (NCCL windows on the communicator of the
group):

```python
from torchpyimpl.distributed import NVLSOptions

pg = dist.new_group(backend="nvls", pg_options=NVLSOptions(provider="nccl"))
```

A subgroup without a provider gets the provider of its parent. Other values
raise `ValueError`. The workspace has its own pool, so the provider does
not change the backend that `symm_mem.set_backend` sets.

Put a tensor in symmetric memory, on either backend, and rendezvous it on
the group. Then the backend can reduce it in place at any size, without a
staging copy. The cost model selects this algorithm when it is the
fastest:

```python
from torchpyimpl.distributed import symmetric_memory as symm_mem

grads = symm_mem.empty(n, device="cuda")
symm_mem.rendezvous(grads, dist.group.WORLD)
dist.all_reduce(grads)
```

`rendezvous` is a collective. Call it one time for each allocation and
group. A rendezvous is a promise, as with the `NCCL_WIN_COLL_SYMMETRIC`
windows of NCCL. The promise is that each collective on the group gives
views of the allocation at the same offset on every rank. The backend
does not check this promise.

A cost model selects the algorithm for each op. Its default curves come
from 8 H100s. To calibrate the model on the current machine, call
`torchpyimpl.distributed.backends.nvls.calibrate(group)` on all ranks of
the group. Do this for each group. This takes about 2 s on 4 H100s. To
force an algorithm, set `TORCHPYIMPL_NVLS_ALGOS` to the same value on every
rank, for example `allreduce=two_shot,all_gather=nccl`. The keys are
`allreduce`, `all_gather` and `reduce_scatter`. The backend uses a forced
algorithm only when the op can use it.

## Ops on NVLS

| Op | Algorithms | Conditions |
|---|---|---|
| `all_reduce` | `ll`, `one_shot`, `two_shot` | SUM of f32, bf16 or f16, in whole 16-byte vectors. `ll` needs a tensor that fits an LL slot. The others need a tensor that fits the staging buffer. |
| | `two_shot_symmetric` | The same, with a tensor in symmetric memory that has a rendezvous on the group, at any size. |
| `all_gather_into_tensor` | `ll` | Any dtype. The shard has whole 16-byte vectors and fits an LL slot. |
| `reduce_scatter_tensor` | `staged` | SUM of f32, bf16 or f16. The shard has whole 16-byte vectors, and the input fits the staging buffer. |
| | `symmetric` | The same, with an input in symmetric memory that has a rendezvous on the group, at any size. |

NCCL is always a candidate. Ops in a coalescing batch always run on NCCL.

## Design

**Workspace.** Each group allocates one symmetric buffer on its first op
that can use NVLS. The provider of the group selects its symmetric-memory
backend. The allocation is a collective rendezvous, and it does not occur
during a CUDA graph capture. The ranks agree before the rendezvous, so an
allocation that fails on one rank raises an error on all ranks. The buffer
has a signal pad, with one int32 slot for each rank in each row, a 4 MiB
staging buffer and 4 MiB of LL receive buffers. The backend copies
tensors that are not in symmetric memory through the staging buffer. Kernels get to the buffer of each rank through its
multicast address. A `multimem.st` to this address writes to all ranks, and
a `multimem.ld_reduce` returns the sum over all ranks.

**Synchronization.** A barrier has two steps. First, each block writes its
epoch with one multicast `st.release` into its slot of a pad row on all
ranks. Then the block polls its local row with acquire loads until the
slot of each rank has the epoch. Slot values only increase, so a reset can
not race with a fast peer. The epochs are in device memory, so each replay
of a CUDA graph increases them.

**Kernels.**
- *LL* (all-reduce and all-gather): Each block writes its part of the
  input into the slot of its rank in the LL receive buffer of all ranks,
  with `multimem.st`. Then it sets one flag, waits for the flags of all ranks,
  and adds (or copies) the slots locally. This is one round of
  synchronization. The op parity selects one of two receive buffers, so the
  kernel needs no closing barrier. A rank writes op e only after all peers
  set the flag of op e-1, so all peers have completed op e-2.
- *One-shot*: copy into the staging buffer, barrier, `multimem.ld_reduce`
  of the full input, barrier.
- *Two-shot* (HT): copy into the staging buffer, barrier. Rank r reads the
  sums of slice r with `multimem.ld_reduce` and writes them to all ranks
  with `multimem.st`. Then barrier, and copy out. Each rank moves 1/world of
  the data. In place on symmetric memory, the kernel does not do the two
  copies. The kernel needs no closing barrier: the next staged kernel
  writes to peers only after its first barrier, and LL kernels use their
  own receive buffers.
- *Reduce-scatter*: the first half of two-shot. Rank r keeps the sums of
  slice r locally.

**Routing.** Each op makes a list of the algorithms that it can use, and
the cost model selects the fastest. The decision uses only arguments that
are the same on all ranks, and the symmetric-memory promise. It does not
use local state such as alignment. The backend copies a misaligned tensor
through an aligned buffer.

**Cost model.** For each op and algorithm, a curve gives the device time
for a number of bytes. The curve is piecewise linear through measured
points. `calibrate` measures each algorithm in CUDA graphs and uses the
maximum time over the ranks. Thus all ranks get the same curves and make
the same decisions.

**Failures.** While a kernel waits for peers, it polls an abort flag in
pinned host memory. An abort of the communicator sets this flag, then
waits up to 10 s for the NVLS kernels to stop, and then lets NCCL abort. This occurs
for `abort()`, for an abort by the watchdog, and for
`shrink(SHRINK_ABORT)`. An aborted kernel does not write to the memory of
peers. If a kernel waits for more than two times the op timeout plus one
minute, it traps. This is a last protection.

**Streams and graphs.** NVLS kernels use the same workspace. Thus a kernel
on a different stream from the previous kernel first waits for that
stream. During a CUDA graph capture, the kernel does not wait. A CUDA graph
can capture the kernels. The kernels compile on their first use, also
during a capture.

## Layout

| Module | Contents |
|---|---|
| `_options.py` | `NVLSOptions` and the providers |
| `_buffers.py` | `Workspace`: signal pad, staging buffer, LL receive buffers, counters, abort flag |
| `kernels/_launch.py` | `Launcher`: compiles one time, calls through TVM-FFI if it is installed |
| `kernels/_ptx.py` | PTX helpers for 16-byte vectors: loads, stores, multimem, f32 adds |
| `kernels/_sync.py` | Barriers and flag waits |
| `kernels/ll.py`, `allreduce.py`, `ht.py` | LL, one-shot, two-shot and reduce-scatter kernels |
| `_model.py`, `_calibrate.py` | Cost model and calibration |
| `_backend.py` | `NVLSBackend` and registration |

## Limitations

- The GPUs must have multicast memory (NVLink SHARP), for example H100 or
  B200 NVSwitch systems. On other GPUs, all ops run as in `pynccl`, and the
  backend logs one warning.
- Reductions are SUM over f32, bf16 and f16. bf16 and f16 add in f32. AVG,
  MIN, MAX and other dtypes run on NCCL.
- All-gather shards that are larger than one LL slot run on NCCL. An LL
  slot is the LL receive buffers divided by two times the world size.
- These ops of `pynccl` have no NVLS kernel yet, and run on NCCL:
  `broadcast`, `reduce`, `gather`, `scatter`, `all_to_all`,
  `all_to_all_single`, `send`, `recv`, `barrier`, the list forms of
  `all_gather` and `reduce_scatter`, and the coalesced ops.
- Launch overhead: if you install `apache-tvm-ffi`, the backend calls the
  kernels through TVM-FFI, at about 3 us. If not, it uses the default path
  of CuTeDSL, at 15-50 us.

## Performance

`benchmarks/backends/bench_collectives.py --backends nccl nvls`
compares the backends. `--graph` measures the device time in CUDA graphs,
and `--symmetric` puts the buffers in symmetric memory. The table gives
the time for each op in us, `nccl` / `nvls`, on 8 H100s (NCCL
2.32.3, PyTorch nightly 2026-10-24):

| Op | 4 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
|---|---|---|---|---|---|
| all_reduce, graphs, symmetric | 20.4 / 6.2 | 28.1 / 15.4 | 58.5 / 32.4 | 120.2 / 78.2 | 330.4 / 261.8 |
| all_reduce, graphs | 20.5 / 6.2 | 28.3 / 20.0 | 56.8 / 39.1 | NCCL | NCCL |
| all_gather_into_tensor, graphs | 15.3 / 7.2 | 22.0 / 9.5 | NCCL | NCCL | NCCL |
| reduce_scatter_tensor, graphs, symmetric | 15.2 / 9.2 | 18.7 / 14.6 | 33.4 / 26.3 | 67.0 / 62.4 | 202.8 / 200.1 |

The sizes are the full buffer, as in nccl-tests. "NCCL" means that the
model selects NCCL, and the times are the same. In place, all-reduce
gets to about 450 GB/s of bus bandwidth at 64 MiB, and NCCL gets to about
355 GB/s. In eager mode, all backends are host-bound below about 16 MiB.
`nccl` uses about 30-40 us for each op, and `nvls` uses about
70-105 us. Of this time, the c10d PyBackend dispatch uses about 22 us.

## Testing

Tests live in `tests/distributed/backends/nvls/`. Each test starts its ranks
with `mp.spawn` and a `@dist_worker` worker, and uses every visible GPU as a
rank. The tests that need multicast memory have the `multicast` marker. They
skip on GPUs without multicast memory.

The pynccl tests also run on `nvls`:

```
TORCHPYIMPL_TEST_BACKEND=nvls pytest tests/distributed/backends/nccl
```
