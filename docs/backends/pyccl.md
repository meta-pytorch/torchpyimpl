# `pyccl`: collectives on NVLink SHARP memory

`torchpyimpl.distributed.backends.pyccl` is a process group backend for GPUs
that share multicast memory (NVLink SHARP), for example H100 or B200
NVSwitch systems. Its collectives are CuTeDSL kernels on memory from
`torchpyimpl.distributed.symmetric_memory`: all-reduce, all-gather,
reduce-scatter, broadcast, reduce, gather, scatter, all-to-all, send, recv
and barrier. An op that has no NVLS kernel for its arguments raises
`NotImplementedError` (see [Limitations](#limitations)).

## Usage

```python
import torch
import torch.distributed as dist

dist.init_process_group("pyccl", device_id=torch.device("cuda", local_rank))
dist.all_reduce(torch.ones(4, device="cuda"))
```

`PyCCLOptions` is the `pg_options` type. The workspace of each group is in
the CUDA backend of symmetric memory (CUDA VMM and IPC). The workspace has
its own pool, so it does not change the backend that `symm_mem.set_backend`
sets. A pyccl group has no NCCL communicator, so a rendezvous of NCCL
symmetric memory on it raises `RuntimeError`.

Put a tensor in the CUDA backend of symmetric memory and rendezvous it on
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
does not check this promise. Thus all ranks select the same algorithm
without communication. A view at an offset that is not a multiple of 16
bytes uses a staged algorithm on all ranks.

A cost model selects the algorithm for each op. Its default curves come from
8 H100s. To measure the curves on the current machine, call
`torchpyimpl.distributed.backends.pyccl.calibrate(group)` on all ranks of
the group. This takes about 2 s on 4 H100s. To measure only some ops, give
them in `ops`, for example `calibrate(group, ops=["allreduce"])`.

`calibrate` returns a `PerfModel`. Call its `save(path)` on one rank. This
writes the measured curves to a JSON file, under the GPU name and the world
size. The file keeps the curves of other GPUs, world sizes and ops. For more
world sizes, calibrate groups of those sizes and save each result to the
same file.

A later job loads the file with `PyCCLOptions(cost_model=path)` or
`TORCHPYIMPL_PYCCL_COST_MODEL=path`. Each new group loads the curves for its
GPU and its size. If the file has no curves for them, the group logs a
warning and uses the default curves.

```python
from torchpyimpl.distributed.backends import pyccl

for n in (2, 4, 8):
    sub = dist.new_group(list(range(n)), backend="pyccl")
    if dist.get_rank() < n:
        model = pyccl.calibrate(sub)
        if dist.get_rank() == 0:
            model.save("h100.json")

opts = pyccl.PyCCLOptions(cost_model="h100.json")
dist.init_process_group("pyccl", pg_options=opts, device_id=device)
```

To force an algorithm, set `TORCHPYIMPL_PYCCL_ALGOS` to the same value on
every rank, for example `allreduce=two_shot,reduce_scatter=staged`. The keys
are `allreduce`, `all_gather`, `reduce_scatter`, `broadcast`, `reduce`,
`gather`, `scatter` and `all_to_all`. The backend uses a forced algorithm
only when the op can use it. All ranks of a group must select the same
algorithms. When a group starts, its ranks compare their curves and forced
algorithms. If they are not the same, or if a rank can not read the file,
all ranks raise.

## Ops on NVLS

| Op | Algorithms | Conditions |
|---|---|---|
| `all_reduce` | `ll` | A reduction of `pynccl` (see [Reductions](#reductions)), in whole 16-byte vectors. The tensor fits an LL slot. |
| | `one_shot` | A reduction that multimem can do, in whole 16-byte vectors. The tensor fits the staging buffer. |
| | `two_shot` | The same, at any size. A larger tensor runs in parts of the size of the staging buffer. |
| | `two_shot_symmetric` | A reduction that multimem can do, with a tensor in symmetric memory that has a rendezvous on the group, at any size. |
| `all_gather_into_tensor`, `all_gather` | `ll` | Any dtype. The shard has whole 16-byte vectors and fits an LL slot. For the list form, all outputs are on the device of the group and have the size of the input. |
| | `staged` | The same, at any size. |
| | `symmetric` | `all_gather_into_tensor` with an output in symmetric memory that has a rendezvous on the group, at any size. |
| `reduce_scatter_tensor`, `reduce_scatter` | `ll` | A reduction of `pynccl`. The shard has whole 16-byte vectors, and the full input fits an LL slot. For the list form, all inputs have the size of the output. |
| | `staged` | A reduction that multimem can do, at any size. A larger input runs in parts. |
| | `symmetric` | A reduction that multimem can do, with an input in symmetric memory that has a rendezvous on the group, at any size. |
| `broadcast` | `ll` | Any dtype. The tensor has whole 16-byte vectors and fits an LL slot. |
| | `staged` | The same, at any size. |
| | `symmetric` | The same, with a tensor in symmetric memory that has a rendezvous on the group. |
| `reduce` | `ll` | A reduction of `pynccl`. The tensor has whole 16-byte vectors and fits an LL slot. |
| | `two_shot` | A reduction that multimem can do, at any size. A larger tensor runs in parts. |
| `gather` | `ll` | Any dtype. The input has whole 16-byte vectors and fits an LL slot. |
| | `staged` | The same, at any size. |
| `scatter` | `ll` | Any dtype. The output has whole 16-byte vectors, and the full input fits an LL slot. |
| | `staged` | The same, at any size. |
| `all_to_all_single` | `ll` | Any dtype, with equal splits. Each split has whole 16-byte vectors, and the full input fits an LL slot. |
| | `p2p` | Any dtype, splits and size. With split lists, the op always uses this algorithm. |
| `all_to_all` | `p2p` | Any dtype and sizes. |
| `send`, `recv` | `p2p` | Any dtype and size. |
| `barrier` | | Always. |

An op with empty tensors does not start a kernel. It gives a completed
work. It does not synchronize the ranks, thus it is not a barrier. NCCL does
the same for a count of 0.

## Reductions

The reductions are the same as in `pynccl`: SUM, AVG, MIN, MAX, PRODUCT
and PREMUL_SUM. The dtypes are float32, bfloat16, float16, float64, int8,
uint8, int32, uint32, int64, uint64, bool and the complex dtypes. Complex
dtypes have only SUM, AVG and PREMUL_SUM, on their real view. For bool,
SUM and MAX are a logical OR, and MIN and PRODUCT are a logical AND.
Combinations that `pynccl` does not accept, for example AVG of bool, raise
`NotImplementedError`.

On sm_90, `multimem.ld_reduce` can do these combinations:

| Op | dtypes |
|---|---|
| SUM, AVG, PREMUL_SUM | float32, bfloat16, float16, float64, int32, uint32, int64, uint64, complex |
| MIN, MAX | bfloat16, float16, int32, uint32, int64, uint64 |
| SUM, MIN, MAX, PRODUCT | bool |

The LL kernel reduces the slots locally, so it can do all combinations.
For a tensor that does not fit an LL slot, the other combinations raise
`NotImplementedError`. Examples are MIN of float32, PRODUCT of all dtypes
except bool, and all reductions of int8 and uint8.

AVG and PREMUL_SUM of floats multiply each input by a factor before the sum,
as NCCL does. For AVG, the factor is one divided by the world size. Kernels
that copy the input into the staging buffer or the LL buffers multiply
during the copy. These reductions do not run in place on symmetric memory,
because an in-place kernel can only multiply the sum. The sum can be larger
than the largest float16 value, and the rounding is different from NCCL. The
factor of PREMUL_SUM can be a float or a tensor. The kernel reads a tensor
factor from device memory, so the op does not synchronize with the host.

AVG of integers divides the sum by the world size and rounds toward zero,
as NCCL does. Integer sums and products wrap around, as in NCCL.
bfloat16 and float16 add, multiply and compare in float32, and round one
time at the end.

## Design

**Workspace.** Each group allocates one symmetric buffer when the group is
created, in the CUDA backend of symmetric memory. The group does not exist
yet. Thus the backend makes a gloo group on the store of the group. It gives
the gloo group to `rendezvous` as `rdzv_backend`, and the memory handles go
over it.
The ranks agree before the rendezvous, so an allocation that fails on one rank
raises an error on all ranks. If the GPUs have no multicast memory, the
creation of the group raises `RuntimeError` on all ranks. When the group is
destroyed, the backend releases the peer state of the workspace. Thus the
MemPool can give the block to a new group.

The buffer has a signal pad, a 4 MiB staging buffer and 4 MiB of LL receive
buffers. The signal pad has one int32 slot for each rank in each row. The
backend copies tensors that are not in symmetric memory through the staging
buffer. Kernels get to the buffer of each rank through its multicast
address. A `multimem.st` to this address writes to all ranks, and a
`multimem.ld_reduce` returns the sum over all ranks.

**Synchronization.** A barrier has two steps. First, each block writes its
epoch with one multicast `st.release` into its slot of a pad row on all
ranks. Then the block polls its local row with acquire loads until the
slot of each rank has the epoch. Slot values only increase, so a reset can
not race with a fast peer. The epochs are in device memory, so each replay
of a CUDA graph increases them.

**Kernels.**
- *LL*: Each block writes its part of the input with `multimem.st`. The data
  goes into the slot of its rank in the LL receive buffer of all ranks. Then
  it sets one flag, waits for the flags of all ranks, and reduces (or
  copies) the slots locally. This is one round of synchronization. A mode
  selects the op:
  - all-reduce and reduce: all ranks write, and each rank (or only the
    root) reduces all slots;
  - reduce-scatter: all ranks write all slices, and each rank reduces
    only its slice;
  - all-gather and gather: all ranks write, and each rank (or only the
    root) copies all slots;
  - broadcast and scatter: only the root writes, and each rank copies the
    slot of the root (for scatter, only its slice);
  - all-to-all: all ranks write all slices, and each rank copies its
    slice from the slot of each rank.

  The output of gather and the inputs of scatter are lists of tensors. The
  backend copies them through one flat buffer. The op parity selects one of
  two receive buffers, so the kernel needs no closing barrier. A rank writes
  op e only after all peers set the flag of op e-1, so all peers have
  completed op e-2.
- *One-shot*: copy into the staging buffer, barrier, `multimem.ld_reduce`
  of the full input, barrier.
- *Two-shot* (HT): copy into the staging buffer, barrier. Rank r reads the
  sums of slice r with `multimem.ld_reduce` and writes them to all ranks
  with `multimem.st`. Then barrier, and copy out. Each rank moves 1/world of
  the data. In place on symmetric memory, the kernel does not do the two
  copies. The kernel needs no closing barrier. The next staged kernel writes
  to peers only after its first barrier, and LL kernels use their own
  receive buffers.
- *Reduce*: the staged two-shot kernel. All ranks reduce and write the
  sums to all ranks, as in the all-reduce. Then only the root copies the
  sums to its tensor, so the tensors of the other ranks do not change.
- *Reduce-scatter*: the first half of two-shot. Rank r keeps the sums of
  slice r locally. If the input does not fit the staging buffer, the op
  runs as a series of kernels. Each kernel copies the same part of each
  shard into the staging buffer, at a stride of one shard.
- *Staged copies* (all-gather, gather, broadcast and scatter): barrier,
  then the writers send their data to all ranks with `multimem.st`, then
  barrier. All-gather and gather write the slice of each rank, broadcast
  and scatter write from the root. Then each rank (for gather, only the
  root) copies from the staging buffer to the output. The first barrier
  makes sure that all peers have completed their previous kernel, so the
  staging buffer is free. A larger tensor runs as a series of kernels, one
  for each part that fits the staging buffer. With an output (or, for
  broadcast, a tensor) in symmetric memory, the kernel writes to its
  multicast address, and there is no copy.
- *P2P* (send, recv and all-to-all): in its symmetric memory, each rank
  has receive slots for each peer: 16 channels of 2 slots of 128 KiB. A
  message moves in pieces of one slot, and piece i uses channel i modulo
  16. The sender writes a piece into the next slot of the channel on the
  receiver, with normal stores over NVLink. Then it increases a ready
  counter on the receiver. The receiver waits for this counter, copies the
  piece out and increases an ack counter on the sender. The sender writes
  into a slot only after the receiver has copied the previous piece in
  that slot. The sequence numbers of the channels are in device memory, so
  each replay of a CUDA graph continues them. The kernel moves whole
  16-byte vectors if the tensor is aligned, and single bytes for the
  remainder. The kernel has at most one block for each SM, so that all its
  blocks run at the same time. With fewer blocks than channels, a block
  serves its channels one after the other. A batch can have more than one
  message for a peer. Then each block moves these messages one after the
  other, and the channels of each message from the first to the last. Thus
  a batch on one rank can match separate ops on the peer. For all-to-all, the
  kernel has one group of blocks for each peer and direction, and one group
  that copies the split of the rank locally.
- *Barrier*: one block does one barrier. The host then waits for the
  stream.

**Routing.** Each op makes a list of the algorithms that it can use, and
the cost model selects the fastest. If the list is empty, the op raises
`NotImplementedError`. The decision uses only arguments that are the same
on all ranks, and the symmetric-memory promise. It does not use local state
such as alignment. Thus all ranks raise, or no rank raises. The backend
copies a misaligned tensor through an aligned buffer.

The sizes in the list form of all-to-all and in split lists can be
different on each rank. Thus these ops always use the P2P kernel. Give
split lists to `all_to_all_single` on all ranks or on no rank. If not,
some ranks can use the LL kernel and the other ranks the P2P kernel. Then
the op does not complete.

**Cost model.** For each op and algorithm, a curve gives the device time of
one op in microseconds for a message size in bytes. The size is the size of
the tensor for an op on one tensor, for example allreduce. For an op that
moves one part for each rank, for example all_gather, it is the size of one
part. The curve is piecewise linear through measured points. `Op` and `Algo`
are the string enums of the ops and the algorithms.

`calibrate` measures each algorithm in CUDA graphs and uses the maximum time
over the ranks. Thus all ranks get the same curves and make the same
decisions. When a group starts, its ranks all-gather a digest of their
curves and forced algorithms on the gloo backend. If the digests are not the
same, all ranks raise `ValueError`.

**Work and watchdog.** The backend uses the work and watchdog classes of
`pynccl`. Each op records a CUDA event. If the event does not complete in
the timeout of the op, the watchdog marks the group as failed.

**Failures.** While a kernel waits for peers, it polls an abort flag in
pinned host memory. `abort()`, an abort by the watchdog and
`shrink(SHRINK_ABORT)` set this flag. Then the backend waits up to 10 s for
the kernels to stop. An aborted kernel does not write to the memory of
peers. If a kernel waits for more than two times the op timeout plus one
minute, it traps. This is a last protection.

**Coalescing batches.** An NVLS kernel in a batch starts immediately, on the
stream of the batch. All ranks issue the collectives of a batch in the same
order, so all ranks run the kernels in the same order. If an op in a batch
raises, for example because it has no kernel, the backend keeps the error.
It raises the error at `end_coalescing`, as `pynccl` does.

Send and recv in a batch do not start immediately. The backend keeps them
until `end_coalescing` or the next collective of the batch. Then it starts
one P2P kernel for all of them. In this kernel, each group of blocks serves
one peer in one direction. All sends and recvs of the batch move at the same
time. Thus a ring of large messages in `batch_isend_irecv` does not stop.

**Streams and graphs.** NVLS kernels use the same workspace. Thus a kernel
on a different stream from the previous kernel first waits for the previous
kernel. During a CUDA graph capture, the kernel does not wait. Thus a graph
replay is not ordered with eager pyccl ops on other streams. Replay the graph
on the stream of the eager ops, or synchronize the two streams. A CUDA graph
can capture the kernels. The kernels compile on their first use, also during
a capture.

## Groups that span NVLink domains

A group can have ranks on more than one host, for example two hosts with
two GB200 GPUs each. The ranks on one host form an NVLink domain. On such
a group, only `all_reduce` and `barrier` run. The other ops raise
`NotImplementedError`.

The network part uses `torch.distributed._ibverbs`. It needs a PyTorch with
this module, mlx5 NICs (ConnectX) and DMA-BUF. The GPU drives the NIC: it
writes the work requests, rings the doorbell and polls the completions. No
CPU thread takes part after the group starts.

Each host must have the same number of ranks, in consecutive order. Set
the network options in `PyCCLOptions(net=NetSpec(...))`:

```python
from torchpyimpl.distributed.backends.pyccl import PyCCLOptions
from torchpyimpl.distributed.symmetric_memory import NetSpec

net = NetSpec(traffic_class=tc)
dist.init_process_group("pyccl", pg_options=PyCCLOptions(net=net), device_id=device)
```

`tc` is the traffic class of the RDMA traffic on your network. `NetSpec`
has these fields:

| Field | Default | Meaning |
|---|---|---|
| `queues` | 1 | Queue pairs for each peer and NIC |
| `traffic_class` | 0 | The traffic class of the queue pairs |
| `gid_index` | the best RoCE v2 GID | The GID index of the port |
| `devices` | the NICs nearest to the GPU | The names of the RDMA devices |
| `domain_size` | the ranks of one host | The ranks of one domain. 1 makes each rank a domain, so that two GPUs of one host use the network |

**All-reduce.** The tensor runs in parts of 2 MiB for each rank of a
domain. On a domain of 2 ranks, the domain workspace has 16 MiB, so that
one LL slot holds a full part (see Numerics). For each part:

1. Reduce-scatter in the domain, with the NVLS kernels. Rank r of the
   domain gets the sums of slice r of the domain. A stage kernel copies
   the slice into the next send slot.
2. All-reduce of slice r between the domains, on the rail of rank r. The
   rail of a rank is its index in its domain. A post kernel writes the
   slice to a receive slot of each rail peer with RDMA writes, and the
   last write on each queue pair carries a signal. A wait kernel waits for
   the signals of the peers. Then a reduce kernel adds the slices of all
   domains, in the order of the domains.
3. All-gather in the domain, with the NVLS kernels.

A domain of one rank copies the part in place of the NVLS kernels.

The post and wait kernels run on a second stream. The post kernels go up
to three parts ahead of the wait kernels, so that the network always has
data to send. The steps of the other parts run on the stream of the op at
the same time. The network buffer has four send slots and eight sets of
receive slots. Counters in device memory select the slot and the set of
each part, so the slots continue across ops and across graph replays.

A peer writes part q into the set q modulo 8 only after it received part
q - 4 from this rank. This rank sends part q - 4 only after it added part
q - 8. Thus a write never changes a set that this rank still reads. A
stage kernel writes a send slot only after the sends of the part four
parts earlier are complete.

**Reductions.** SUM, MIN, MAX, PRODUCT and the bool reductions run. AVG
and PREMUL_SUM raise `NotImplementedError`. The steps do not apply a
factor yet. The size of the tensor must be a multiple of 16 bytes times
the ranks of one domain. On a domain of more than 2 ranks, a part that
does not fit an LL slot uses the multicast kernel. Thus the combinations
that `multimem.ld_reduce` can not do (see Reductions) raise
`NotImplementedError` for such a part.

**Numerics.** The steps follow the numerics of NCCL. All ranks get the
same bits, and each run gives the same bits.

| Step | Kernel | Numerics |
|---|---|---|
| 1. Reduce-scatter in the domain | Domain of 2 ranks: the LL kernel for all parts. Larger domain: the LL kernel if the part fits an LL slot, else the multicast kernel | LL: adds in rank order in float32 and rounds one time. Multicast: the NVSwitch adds |
| 2. Sum between the domains | The reduce kernel of the network step | Adds in float32 in the order of the domains and rounds one time |
| 3. All-gather in the domain | The LL kernel or the multicast kernel | Copies the bits |

The choice in step 1 is the choice of NCCL. On 2 GPUs, NCCL adds with
unicast kernels, and the LL kernel is a unicast kernel. From 4 GPUs, NCCL
selects multicast kernels for these sums when NVLS is on. As in NCCL,
16-bit floats stay 16-bit between the steps. NCCL rounds after each step
of its ring.

Thus, on domains of 2 ranks, the result has a fixed form. Let x[d][r] be
the input of rank r of domain d. Then the result is:

```
p[d]   = round(x[d][0] + x[d][1])
result = round(p[0] + p[1] + ... + p[D - 1])
```

The additions are in float32, in this order, and round() rounds to the
dtype of the tensor. A CPU computation in the same order gives the same
bits. The result does not change with the size
of the tensor or the number of parts. The bits are not always the bits
of NCCL, because NCCL adds in the order of its ring.

On a domain of more than 2 ranks, a part that does not fit an LL slot
uses the multicast kernel. A multicast sum of bfloat16 or float16 is not
always the float32 sum rounded to the nearest value. On 2 GB200 GPUs,
about 19% of random values were the other neighbor. The NVSwitch gives
the same bits each time.

**CUDA graphs.** The queue indexes and the part counter are in device
memory, so a graph can capture the steps and replay them.

## Layout

| Module | Contents |
|---|---|
| `_options.py` | `PyCCLOptions` |
| `_buffers.py` | `Workspace`: signal pad, staging buffer, LL receive buffers, P2P receive slots, counters, abort flag |
| `kernels/_launch.py` | `Launcher`: compiles one time, calls through TVM-FFI if it is installed |
| `kernels/_ops.py` | Helpers for 16-byte vectors from CuTeDSL and NVVM operations: loads, stores, multimem stores, block-wide OR |
| `kernels/_reduce.py` | The reductions: `Reduction`, `multimem.ld_reduce` for each kind, local reductions, factors |
| `kernels/_sync.py` | Barriers and flag waits |
| `kernels/ll.py`, `allreduce.py`, `ht.py` | LL, one-shot, two-shot and reduce-scatter kernels |
| `kernels/staged.py` | Staged all-gather, gather, broadcast and scatter. Symmetric all-gather and broadcast |
| `kernels/p2p.py` | P2P kernel for send, recv and all-to-all |
| `_model.py`, `_calibrate.py` | Cost model and calibration |
| `_backend.py` | `PyCCLBackend` and registration |
| `_hybrid.py` | `Hybrid`: the domain workspace, the network buffer and the steps of an all-reduce on a group that spans domains |
| `kernels/net.py` | The network step: exchange of slices with the rail peers, and the sum of the domains |
| `../../symmetric_memory/_net.py`, `_net_device.py` | `connect`, `NetSpec` and `PeerTable`, and the device functions for RDMA writes |
| `../_work.py`, `../_watchdog.py` | Work and watchdog, shared with `pynccl` |

## Performance

`benchmarks/backends/bench_collectives.py --backends nccl pyccl`
compares the backends. `--graph` measures the device time in CUDA graphs,
and `--symmetric` puts the buffers in symmetric memory. The table gives
the time for each op in us, `nccl` / `pyccl`, on 8 H100s (NCCL
2.32.7, PyTorch nightly 2026-12-12):

| Op | 4 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
|---|---|---|---|---|---|
| all_reduce, graphs, symmetric | 20.2 / 6.1 | 28.4 / 15.2 | 58.1 / 30.2 | 118.8 / 76.9 | 328.2 / 260.7 |
| all_reduce, graphs | 20.7 / 6.5 | 28.5 / 20.1 | 59.1 / 38.4 | 122.8 / 154.1 | 330.4 / 672.4 |
| all_gather_into_tensor, graphs | 15.6 / 7.3 | 22.4 / 10.0 | 37.6 / 27.2 | 69.0 / 107.7 | 206.3 / 432.3 |
| all_gather_into_tensor, graphs, symmetric | 15.3 / 7.5 | 22.4 / 9.8 | 37.1 / 25.9 | 66.7 / 62.2 | 205.9 / 194.4 |
| reduce_scatter_tensor, graphs | 15.2 / 7.4 | 19.0 / 16.9 | 34.4 / 33.0 | 71.5 / 137.0 | 201.7 / 540.1 |
| reduce_scatter_tensor, graphs, symmetric | 15.4 / 7.4 | 18.8 / 14.9 | 32.9 / 28.9 | 72.2 / 64.8 | 202.4 / 202.9 |

The sizes are the full buffer, as in nccl-tests. Above the staging buffer,
all-reduce, all-gather and reduce-scatter of tensors that are not in
symmetric memory run in parts. Thus they are slower than in NCCL. In place,
all-reduce gets to about 450 GB/s of bus bandwidth at 64 MiB, and NCCL gets
to about 355 GB/s.

In eager mode, all backends are host-bound below about 1 MiB. `nccl` uses
about 30-45 us for each op, and `pyccl` uses about 80-100 us. Of this time,
the c10d PyBackend dispatch uses about 22 us.

For the LL ops, CUDA graph replays give these device times in us, `nccl` /
`pyccl`. The size is the size of the tensor of one rank (one split for
scatter and all-to-all):

| Op | 1 KiB | 16 KiB | 64 KiB | 256 KiB |
|---|---|---|---|---|
| broadcast | 11.5 / 5.7 | 13.6 / 5.7 | 15.0 / 5.8 | 15.3 / 8.7 |
| reduce | 10.7 / 6.4 | 13.1 / 6.3 | 13.8 / 6.5 | 13.9 / 10.6 |
| gather | 11.7 / 8.8 | 11.6 / 9.2 | 12.2 / 9.3 | 16.6 / 12.0 |
| scatter | 11.8 / 8.6 | 12.2 / 9.0 | 12.9 / - | 17.2 / - |
| all_to_all_single | 12.4 / 8.9 | 14.0 / 10.2 | 15.9 / - | 24.2 / - |

A dash marks a size that does not fit an LL slot. There, scatter uses the
staged kernel, and all-to-all uses the P2P kernel.

For send and recv, CUDA graph replays give these times in us, `nccl` /
`pyccl`. In *pair*, each even rank sends to the next rank. In *ring*, each
rank sends to the next rank and receives from the previous rank in one
`batch_isend_irecv`:

| Pattern | 4 KiB | 1 MiB | 64 MiB |
|---|---|---|---|
| pair | 5.7 / 6.3 | 15.6 / 10.3 | 505 / 330 |
| ring | 6.7 / 13.5 | 24.4 / 21.7 | 820 / 391 |

At 64 MiB, one pair moves 204 GB/s, and NCCL moves 133 GB/s.

For `all_to_all_single`, CUDA graph replays give these times in us,
`nccl` / `pyccl`, at the size of the input of one rank. With unequal
splits, each rank sends one unit to half of the peers and three units to
the other half. At 64 KiB, equal splits use the LL kernel:

| Splits | 64 KiB | 1 MiB | 4 MiB | 16 MiB | 64 MiB |
|---|---|---|---|---|---|
| equal | 7.0 / 9.5 | 13.7 / 18.1 | 24.5 / 28.4 | 70.6 / 78.3 | 212 / 257 |
| unequal | 6.9 / 16.1 | 14.3 / 21.0 | 27.4 / 31.4 | 76.3 / 84.4 | 237 / 277 |

For the send, recv and all-to-all tables, NCCL ran with
`NCCL_GRAPH_MIXING_SUPPORT=0`. With the default value, NCCL adds an
event node after each op in a CUDA graph. Then each op takes 6 to 8 us
more.

With an output in symmetric memory, all-gather takes 37.3 us for a 1 MiB
shard and 101.6 us for a 4 MiB shard. NCCL takes 48.6 us and 124.2 us.

## Limitations

The ops in this list raise `NotImplementedError`. Use the `pynccl` or
`nccl` backend for them, on a second group with the same ranks.

- All ops on GPUs without multicast memory (NVLink SHARP). On these GPUs,
  the creation of the group raises `RuntimeError`.
- Tensors that are not a whole number of 16-byte vectors, for example 3
  float32 elements. The object collectives of `torch.distributed`, for
  example `all_gather_object`, send one int64 size, so they raise too.
- A reduction that multimem can not do, on a tensor that does not fit an
  LL slot. An LL slot is the LL receive buffers divided by two times the
  world size. Reductions of float8 dtypes have no kernel.

Other limitations:

- Reduce on a tensor that does not fit an LL slot uses the staged two-shot
  kernel, so it takes the time of a staged all-reduce. It is slower than in
  NCCL. On 8 H100s, it takes 19.5 us for 1 MiB and 669 us for 64 MiB, and
  NCCL takes 10.3 us and 200 us.
- On 8 H100s, the multicast stores of one GPU reach about 90 GB/s in the
  staged kernels. More blocks, more loads in flight and weak stores did
  not change this. Thus, above the LL range, broadcast, gather and scatter
  are slower than in NCCL. All-gather that is not in symmetric memory is
  slower than in NCCL from shards of about 1 MiB.
- Reduce-scatter that is not in symmetric memory is slower than in NCCL
  from shards of about 1 MiB. Each kernel reduces only one part of each
  shard, 512 KiB on 8 ranks. For a 4 MiB shard on 8 H100s, it takes
  241.5 us. NCCL takes 118.1 us, and pyccl in symmetric memory takes
  107.1 us.
- All-to-all is slower than in NCCL at each size in the table. On 8
  H100s, NCCL is 1.1 to 1.4 times faster with equal splits, and 1.1 to 2.3
  times faster with unequal splits.
- A send completes before the matching recv starts only if the message
  fits the free receive slots of the pair, 4 MiB. A larger send waits for
  the recv. NCCL can keep more data in flight. Thus a program that sends
  large messages on two ranks before they receive can stop on pyccl, but
  not on NCCL. Put such exchanges in `batch_isend_irecv`.
- Launch overhead: if you install `apache-tvm-ffi`, the backend calls the
  kernels through TVM-FFI, at about 3 us. If not, it uses the default path
  of CuTeDSL, at 15-50 us.

## Testing

Tests live in `tests/distributed/backends/pyccl/`. Each test starts its ranks
with `mp.spawn` and a `@dist_worker` worker, and uses every visible GPU as a
rank. The tests that need multicast memory have the `multicast` marker. They
skip on GPUs without multicast memory.

The collective tests of each op run in three modes from `_modes.py`:
synchronous, asynchronous and in a CUDA graph. In the graph mode, a test
captures its ops in one graph. Then it replays the graph four times back to
back, with new inputs and no host synchronization, and checks each result.

`test_pyccl_parity.py` runs each collective of `pynccl` on a pyccl group and
on a pynccl group with the same inputs. The results must be bitwise equal.
The test runs each case with no forced algorithm and with each NVLS
algorithm forced. A case that `covered()` in the test does not include
must raise `NotImplementedError`. Thus `covered()` is the list of the
cases that NVLS can do.
