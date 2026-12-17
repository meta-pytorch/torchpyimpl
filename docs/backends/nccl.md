# `pynccl`: a pure-Python NCCL process-group backend

`torchpyimpl.distributed.backends.nccl` is a `torch.distributed` backend
written in Python on [nccl4py](https://pypi.org/project/nccl4py/). It
subclasses `dist.BackendBase` through PyTorch's PyBackend trampoline, so
`torch.distributed` collectives, DDP, FSDP and functional collectives call
into it like any other backend. It needs no C++ build.

## Usage

The package registers `pynccl` through a `torch.distributed.backends` entry
point, so no import is needed:

```python
import torch
import torch.distributed as dist

dist.init_process_group("pynccl", device_id=torch.device("cuda", local_rank))
dist.all_reduce(torch.ones(4, device="cuda"))
```

`NCCLOptions` is the `pg_options` type:

```python
import nccl.core as nccl
from torchpyimpl.distributed import NCCLOptions

opts = NCCLOptions(nccl.NCCLConfig(blocking=False), is_high_priority_stream=True)
pg = dist.new_group(backend="pynccl", pg_options=opts)
```

`pg_options` can also be a `ProcessGroupNCCL.Options`. pynccl copies its
`is_high_priority_stream` and the NCCL config fields that are set. pynccl does
not support `enable_reconfigure` and raises `NotImplementedError` for it.

`dist.get_backend_impl(group)` returns the `NCCLBackend`, whose `comm` is the
`nccl.core.Communicator` and `comm_ptr` the `ncclComm_t` address.
`torchpyimpl.distributed.symmetric_memory` finds the communicator through
`comm_ptr`.

## Layout

| Module | Contents |
|---|---|
| `_types.py` | Tensor checks; c10d `ReduceOp` to NCCL op translation |
| `_options.py` | `NCCLOptions` |
| `_bootstrap.py` | Device resolution, unique-id exchange, communicator creation and destruction |
| `_backend.py` | `NCCLBackend`: communicator lifecycle, op launch, coalescing batches, all ops, and registration |

Two modules in `torchpyimpl/distributed/backends/` do not use NCCL, so other
backends can use them too: `_work.py` (`Work`) and `_watchdog.py` (hang
detection and failure state).

A backend that overrides some collectives, such as one running custom kernels
on symmetric memory, subclasses `NCCLBackend` and falls back to `super()`.
Splits and shrinks construct `type(self)`, so subgroups keep the subclass.

## Semantics

Behavior follows ProcessGroupNCCL unless noted.

- **Tensors.** One dense CUDA tensor per call on the group's device, in any
  dense layout (NCCL moves memory in storage order). Same-size list
  all-gather outputs may also be on other devices. Complex tensors are
  reduced as reals (SUM, AVG and PREMUL_SUM only); bool SUM is a logical OR.
  `float8_e4m3fn` and `float8_e5m2` use NCCL's FP8 types; the other Float8
  formats move as bytes and can not be reduced. NCCL reduces the FP8 types
  only on sm_90 and later GPUs. On older GPUs, these reductions raise
  `DistBackendError`.
- **Streams.** Synchronous ops run on the caller's current stream.
  Asynchronous ops, sends and receives run on an internal stream that first
  waits on the caller's; their tensors are recorded on it, so the caching
  allocator keeps them until the op finishes even if the caller drops them.
- **Work.** `wait()` orders the caller's stream after the op without blocking
  the host, except for `barrier` or when given a timeout. In a CUDA graph
  capture, `barrier` does not block the host. `get_future()` is CUDA-aware:
  it completes at once, and consumers are stream-ordered after the op.
  After a failure, `is_completed()` is true and `wait()` raises
  `DistBackendError`.
- **Failures.** One watchdog thread per process polls the communicators
  every `TORCH_WATCHDOG_POLL_INTERVAL_SECS` (default 1 s). It finds two
  types of failure: an op that misses its timeout (per op, else the
  group's), and an error that NCCL reports through
  `ncclCommGetAsyncError`. The watchdog does not watch ops in CUDA graphs.
  `get_error()` then reports `TIMEOUT`, `COMM_ERROR` or `REMOTE_ERROR`, and
  the work of the failed op and all later ops raise `DistBackendError`.
- **Error handling.** `TORCH_NCCL_ASYNC_ERROR_HANDLING` sets the response to
  a failure that the watchdog finds, as in ProcessGroupNCCL:

  | Value | Response |
  |---|---|
  | 0 | Record the failure only. |
  | 1 | Abort the communicator, then stop the process with `SIGABRT`. |
  | 2 | Abort the communicator. The process continues. |
  | 3 (default) | Stop the process with `SIGABRT` and do not abort. |

  An aborted NCCL kernel stops before it completes. Work that comes after it
  on the same stream then reads incomplete data. The default stops the
  process for this reason. Use 2 when the program recovers from failures,
  for example with `shrink_group`.
- **Abort.** `abort()` aborts the communicator and records the failure. The
  works of pending ops then complete with an error. After a failure,
  `destroy_process_group` aborts the communicator and does not wait for its
  pending ops.
- **Coalescing.** `start_coalescing`/`end_coalescing` (and
  `batch_isend_irecv`, `_coalescing_manager`, `*_coalesced`) launch their ops
  as one NCCL group. Ops in a batch use the same streams as outside one;
  the batch's work completes after all of them. Waiting on an op's own work
  inside the batch is a no-op for synchronous ops and an error for
  asynchronous ones. The `get_future()` of an op in a batch completes when
  the batch launches. A `*_coalesced` op in a batch returns one work for
  all of its tensors. If an op in a batch fails, `end_coalescing` raises
  the error, as in ProcessGroupNCCL. The ops before it run, and the works of
  the batch fail. Only an NCCL error, not an invalid argument, fails the
  communicator. On a failed communicator, an empty batch also raises at
  `end_coalescing`.
- **Subgroups.** `new_group` under a default `pynccl` group with a bound
  device, and `split_group`, use `ncclCommSplit`. `shrink_group` uses
  `ncclCommShrink`; to drop failed ranks, shrink with `SHRINK_ABORT` before
  the watchdog aborts the communicator. Without `SHRINK_ABORT`, a shrink
  while work is pending raises an error, as in ProcessGroupNCCL.

## Differences and limitations

- Not supported: `recv_anysource` (NCCL has no wildcard receive),
  `monitored_barrier`, sparse all-reduce, sequence numbers and the flight
  recorder, `allocate_tensor` and `new_window`, the NaN check, the
  collective time estimator (`dist._time_estimator`), ephemeral timeouts,
  and the reconfigure API of ProcessGroupNCCL2.
- c10d calls the work's `is_completed()` and `result()` overrides only with
  PyTorch #200849 (the 2026-10-24 nightly has it). c10d does not forward
  `Work.is_success()`, `Work.exception()`, `Work.get_future_result()` and
  `Work.timeout` to Python backends. Use `wait()` and `is_completed()` to
  find failures.
- `ProcessGroup.barrier()` without `BarrierOptions.device` fails with "No
  backend type associated with device type cpu". c10d uses a CUDA tensor
  for this call only for its own NCCL backend. `dist.barrier()` gives the
  device, so use it.
- `split_group(pg_options=NCCLOptions(...))` keeps the options' NCCL config
  only with PyTorch #202176; otherwise the child inherits the parent's.
- Differences from the upstream nccl4py backend
  (`torch.distributed._nccl4py`): `comm_ptr`, CUDA-aware futures (upstream
  futures resolve at the watchdog's next poll), timeouts that stay armed
  after `wait()`,
  NCCL config passthrough with non-blocking communicators, grouped
  point-to-point gather/scatter without staging buffers, uneven list
  all-gather and reduce-scatter, coalesced collectives, shrink, and
  suspend/resume.

## Performance

`benchmarks/backends/bench_collectives.py` compares backends. On 8 H100s
(NCCL 2.32.3, PyTorch nightly 2026-10-24), pynccl is within about 7% of
`nccl` from 64 MiB up, and within about 2% at 256 MiB. Smaller messages
are host-bound. pynccl uses about 80-100 us of host time for each op, and
`nccl` uses about 30-40 us, so small messages take 2-3x as long. At 16
MiB, `all_reduce` is within about 3%, but `all_gather_into_tensor` and
`reduce_scatter_tensor` take 1.4-1.6x as long. On one rank, a 1 KiB
`all_reduce` uses about 46 us of host time, and `nccl` uses about 14 us.
Of the 46 us, the c10d PyBackend dispatch uses about 22 us and the
nccl4py call uses about 5 us.

## Testing

Tests live in `tests/distributed/backends/nccl/`. Each test starts its ranks
with `mp.spawn` and a `@dist_worker` worker. The tests need two or more GPUs
and use every visible GPU as a rank.

`test_parity.py` runs each op on pynccl and on ProcessGroupNCCL. It
compares the results with each other and with the exact expected values.
The ops are the collectives, the point-to-point ops, the coalesced ops and
the collectives of subgroups. Each op runs synchronously and
asynchronously, on the dtypes of the c10d API. If both backends reject an
op, the test checks that both raise the same exception type. pynccl also
supports uint32, uint64 and float8_e8m0fnu, and complex `gather` and
`reduce_scatter`. For these, ProcessGroupNCCL raises an error, and the test
compares pynccl only with the expected values. A second set of tests
captures the ops in a CUDA graph and replays the graph with new inputs.

PyTorch's backend-neutral c10d suites also pass on pynccl. These are
`test_c10d_collectives.py`, `test_c10d_p2p.py`, `test_c10d_cuda_graphs.py`,
`test_c10d_object_collectives.py` and the collective tests of
`test_c10d_nccl4py.py`. To run them, add pynccl to `C10D_BACKENDS` in
`test/distributed/c10d_backend_common.py` of a PyTorch checkout that
matches the installed nightly.

The `ProcessGroupNCCLOpTest` tests of `test_c10d_ops_nccl.py` also pass on
pynccl when `backend_str` is `"pynccl"`. The sparse all-reduce test is the
exception. `test_barrier` passes when it gives `BarrierOptions.device`.
