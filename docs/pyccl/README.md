# pyccl

pyccl is a collective communication library in Python. It uses torchpyimpl
symmetric memory, cuda-python and CuTe DSL. It does not use NCCL. A c10d backend
on pyccl is in `torchpyimpl/distributed/backends/pyccl`.

This page is for maintainers. It gives the design and the reasons for it.
[verification.md](verification.md) tells how we show that pyccl is correct.

## Layout

```
torchpyimpl/distributed/comms/pyccl/
  __init__.py          Communicator
  _communicator.py     setup, kernel loading, chunks, host launch path
  _multinode.py        MultiNodeCommunicator: node groups, levels, network calls
  _one_sided.py        windows, put_signal, signal and wait_signal (host side)
  _ops.py              ReduceOp and the accumulation dtypes
  _streams.py          the order of calls across streams
  _family.py           the members of a group of communicators that share resources
  _jit.py              compile a kernel with TVM-FFI and load it
  algorithms/
    _common.py         dtypes, vector access, reduce ops, debug delays
    one_shot.py        one-shot all-reduce kernel
    two_shot.py        two-shot all-reduce kernel
    two_shot_ws.py     two-shot all-reduce kernel with warp specialization
    reduce_scatter.py  reduce-scatter and reduce kernel
    exchange.py        all-gather, all-to-all, broadcast, gather, scatter
    all_to_allv.py     all-to-all with parts of different sizes
    copy_engine.py     stage and barrier kernels for the copy engine exchanges
    entry.py           entry barrier of a communicator that shares its buffers
    window.py          ready and done kernels and tags of the zero-copy calls
    window_reduce.py   zero-copy all-reduce, reduce-scatter and reduce kernel
    p2p.py             send and receive kernel
    net_p2p.py         send and receive kernel between nodes
    net.py             network kernels: barrier, flush, pipelined and LL all-reduce
    net_pipeline.py    pipelined network reduce-scatter and all-gather
    one_sided.py       put, network put (fetch-add signals) and wait kernels
  device/
    sync.py            flags, block barrier, point-to-point flags, deadlines
    mlx5.py            mlx5 work requests, doorbells and completions from the GPU
  net/
    _nic.py            settings, RDMA device selection, GIDs
    _memory.py         the registered device buffer, host maps, doorbell pages
    _queues.py         queue validation and the GPU view of the queues
    _transport.py      queue pairs to the peer nodes on one rail
    _fields.py         the field indices of the GPU queue table
  testing/             the numerics oracle, the input patterns, virtual ranks
```

## The Communicator

```python
store = dist.TCPStore(host, port, world_size, is_master=(rank == 0))
comm = Communicator(store, rank, world_size, device)
comm.all_reduce(tensor, ReduceOp.AVG)
```

`Communicator` needs a store, not a process group. It allocates one symmetric
buffer from torchpyimpl symmetric memory and does the rendezvous through a
`StoreGroup`. The buffer has two parts:

| Part | Size | Use |
|---|---|---|
| flags | `9 * 512 * world_size` int32 and one 8-byte tag slot for each rank, rounded up to 128 bytes | barriers, point-to-point flags, zero-copy flags and tags, entry flags |
| scratch | `scratch_bytes` (default 256 MiB) | data of the algorithms |

| Method | Semantics |
|---|---|
| `all_reduce(tensor, op, factor=None)` | in place |
| `reduce(tensor, root, op, factor=None)` | in place on the root; other ranks do not change `tensor` |
| `reduce_scatter(output, input, op, factor=None)` | `input` has `W * output.numel()` elements. `output` can be fp32 for a bf16, fp16 or fp8 `input` |
| `all_gather(output, input)` | `output` has `W * input.numel()` elements |
| `all_to_all(output, input)` | equal parts of `numel / W` elements |
| `all_to_allv(output, input, output_splits, input_splits)` | parts of different sizes. Part `q` of `input` (`input_splits[q]` elements) goes to rank `q`. Part `p` of `output` (`output_splits[p]` elements) comes from rank `p`. A part can have 0 elements |
| `all_to_allv_list(outputs, inputs)` | the same with one tensor for each rank: `inputs[q]` goes to rank `q`, and `outputs[p]` comes from rank `p` |
| `broadcast(tensor, root)` | in place |
| `gather(output, input, root)` | `output` only on the root, `None` on the other ranks |
| `scatter(output, input, root)` | `input` on the root. The other ranks give `None`, or a tensor at the same place of the same window for the zero-copy path |
| `barrier()` | a device barrier on the current stream |
| `send(tensor, peer)`, `recv(tensor, peer)` | one transfer |
| `batch_p2p(sends, recvs)` | lists of `(tensor, peer)`; transfers that must occur together |
| `recv_any(tensor)` | a receive from any rank. Gives the source rank, see [Receive from any source](#receive-from-any-source) |
| `abort()` | stops the waiting kernels; any thread can call it |
| `split(color, key=0, share=False)` | a new communicator for each color, see [Groups](#groups) |
| `shrink(exclude, abort=False, share=False)` | a new communicator with no excluded ranks, see [Groups](#groups) |
| `error()`, `check()` | give or raise the `PycclError` of a failure |

All calls are on the current stream and do not block the host. The tensors must
be contiguous and on the device of the communicator. The reductions accept
bf16, fp16, fp32, fp64, fp8 (`float8_e4m3fn` and `float8_e5m2`), int8, uint8,
int32, uint32, int64 and uint64. These are the dtypes of NCCL. The exchange
collectives and point-to-point accept all dtypes, because they copy bytes.

`ReduceOp` has `SUM`, `AVG`, `PRODUCT`, `MIN`, `MAX` and `PREMUL_SUM`.
`PREMUL_SUM` needs a `factor` and a floating-point dtype.

### Kernel loading

A kernel compiles and loads at the first call that uses it. pyccl loads all
kernels of a call before it launches the first one, and synchronizes the device
before a load. A load can wait for a kernel that spins on this device. The
synchronization makes sure that no pyccl kernel of this process spins at the
time of the load. With one process for each GPU, this synchronization cannot
deadlock, because each kernel waits only for calls that the peers make in the
same order.

The communicator loads the `SUM` all-reduce kernels for bf16, fp16 and fp32 at
setup. A load cannot occur in a CUDA graph capture. Thus make the first call
with a new collective, dtype and op before the capture. pyccl gives an error if
you do not.

## Numerics

All algorithms have the same numerics contract: convert to the accumulation
dtype (fp32 for bf16, fp16, fp8 and fp32), combine in rank order from rank 0, apply
the `AVG` or `PREMUL_SUM` scale one time, and round one time to the input dtype.
Thus the selection of an algorithm never changes a result, and all ranks get the
same bits. `MIN`, `MAX` and the integer ops follow the semantics of NCCL. See
[verification.md](verification.md).

### fp8 and unsigned integers

An fp8 reduction adds in fp32 and rounds one time, with the rules of
`Tensor.to`:

- `float8_e4m3fn` has no infinity. A value larger than 448 becomes 448, with
  its sign. An infinite sum also becomes ±448.
- `float8_e5m2` has infinities. A sum of 61440 or more becomes infinity, with
  its sign. 61440 is half way between the largest value (57344) and 65536.
- A NaN stays a NaN.

The GPU conversion (`cvt.rn.satfinite`) always gives a finite value. Thus the
e5m2 kernels set ±inf after the conversion, with one compare.

NCCL adds two fp8 values in fp16 and rounds after each add. Its rounding is
also finite, for e5m2 too. Thus NCCL gives ±57344 where pyccl gives ±inf, also
for `MIN` and `MAX` with an infinite input. With this one difference, the two
are equal bit for bit for `SUM`, `PRODUCT`, `MIN` and `MAX` on 2 GPUs. With
more ranks, NCCL rounds more times. For `AVG`, pyccl is more accurate (0.5 ulp
maximum error, NCCL 1 ulp).

CuTe DSL 4.6.1 converts fp8 vectors of fewer than 4 elements incorrectly. A
vector of 1 element gives zeros, and a vector of 2 elements does not compile.
`algorithms/_common.convert` therefore puts a short fp8 vector into 4 elements
before the conversion.

uint32 and uint64 follow the rules of the signed integers: `SUM` and `PRODUCT`
wrap around, and `AVG` divides the sum after the wrap with truncation. `MIN` and
`MAX` compare without a sign. The c10d NCCL backend of PyTorch does not accept
uint32 and uint64, although NCCL has these types. Thus the parity test with
NCCL has no unsigned case. The contract tests compare them bit for bit.

### A reduce-scatter to fp32

`reduce_scatter` accepts an fp32 `output` for a bf16, fp16 or fp8 `input`. The
ranks send their input in the input dtype. The sum is in fp32, as for a bf16
output, but the result is the fp32 sum with no rounding to bf16. The oracle is
`testing.contract(..., out_dtype=torch.float32)`.

With more than one GPU on each node, the partial sum of a node is a sum of
input values, and it does not fit in the input dtype. The partials therefore
stay in fp32 on the network (`testing.contract_levels(..., out_dtype=...)`).
Inside the node, the GPUs send the input dtype. With one GPU on each node, the
network carries the input dtype. A bf16 partial would lose the small values:
1.0 + 2^-8 is 1.0 in bf16, so the result would change with the number of GPUs
on each node.

With NCCL, the same result needs a cast of the input to fp32 and a reduce-scatter
of fp32, so every transfer is fp32 and the cast reads and writes the full input.
The c10d backend accepts the mixed dtypes in `reduce_scatter_tensor`:

```python
dist.reduce_scatter_tensor(grad_shard_fp32, grads_bf16)
```

Measured (bf16 input, CUDA graphs, time in us; NCCL is a cast and an fp32
reduce-scatter):

| Input bytes | 1 node, 2 GPUs pyccl | NCCL | 1x1 hosts pyccl | NCCL | 2x2 hosts pyccl | NCCL |
|---|---|---|---|---|---|---|
| 1 MiB | 20 | 18 | 93 | 101 | 120 | 151 |
| 16 MiB | 34 | 64 | 181 | 319 | 245 | 300 |
| 64 MiB | 100 | 206 | 453 | 1383 | 611 | 693 |
| 256 MiB | 362 | 736 | 1630 | 3772 | 2187 | 2393 |

With 2 GPUs on each host, the fp32 partials double the network bytes of the
rail. The 2x2 calls are still faster than NCCL, because NCCL sends fp32 on all
links and first casts the full input.

## The scratch layout

The scratch buffer has an IN half and an OUT half. Each half has `world_size`
regions of the same size. Region `s` of each half is written only by rank `s`:

- Before barrier 1 of a collective, a rank writes only region `rank` of the IN
  half of its peers (or its own; the exchange collectives do not use their
  own region). The reductions write it before barrier 0. The exchange kernel
  writes each step before the data signal of that step.
- Two-shot writes its results to region `rank` of the OUT half of its peers,
  after barrier 0. It reads the OUT half after barrier 1. The two-shot with
  warp specialization uses counts for each chunk in place of the barriers,
  with the same rules (see "Two-shot with warp specialization").
- A send writes region `rank` of the IN half of the receiver. An
  `all_to_allv` does the same for each receiver.

A rank writes a region only after the owner has read the previous data in it:

- A collective ends on a rank only after barrier 1, and each peer gives barrier
  1 after it reads its IN half.
- A send ends only when the receiver gives `DONE`, after its copy. A step of
  `all_to_allv` ends only when all its receivers give `DONE`.
- The OUT half is written only after barrier 0 of the next two-shot call. The
  owner gives that barrier after it has read its OUT half in the previous call.

Thus a rank that runs ahead into the next call cannot change data that a slow
peer still reads, for any order of collectives. Each call moves at most one
region of data for each rank. A larger tensor goes in chunks.

## Algorithms

For all-reduce, the communicator selects an algorithm from the size in bytes.
At `ONE_SHOT_MAX_BYTES` (64 KiB) or less it uses one-shot. Above it, it uses
two-shot, or the two-shot with warp specialization when a launch moves
`TWO_SHOT_WS_MIN_BYTES` (24 MiB) or more. A launch moves at most
`scratch_bytes / 2` bytes. The elements after the last full 16-byte vector use
the one-shot kernel with one element in each vector.

All decisions (algorithm, vector width, chunks, grid) come from the sizes only,
never from a pointer. Thus all ranks launch the same kernels with the same
grids. A tensor that is not aligned for the selected vector width goes through
an aligned staging buffer. `all_to_allv` is different, because each rank knows
only its own sizes (see "All-to-all with parts of different sizes").

Each block of a grid works on the vectors `v` where `v mod (blocks * threads)`
is in the range of that block. All ranks use the same grid for the same size.
Thus block `b` on one rank reads only data that block `b` on the other ranks
wrote, and a barrier between the blocks `b` of all ranks is sufficient.

### One-shot

1. Copy the input to IN region `rank` of this rank.
2. Barrier 0.
3. Read IN region `r` of each rank `r`, reduce in rank order, and write the
   output.
4. Barrier 1.

Barrier 1 is necessary. Without it, a rank can start the next call and write its
scratch buffer while a peer still reads it in step 3.

### Two-shot

Each rank owns one segment of `ceil(n / world_size)` vectors.

1. Write segment `q` of the input to IN region `rank` of rank `q`.
2. Barrier 0.
3. Reduce the IN regions in rank order. Write the result to the output and to
   OUT region `rank` of each peer.
4. Barrier 1.
5. Copy the OUT regions to the output.

All remote access is a write. A write to a peer does not wait for the
interconnect, so two-shot does not need the latency hiding that remote reads
need.

### Two-shot with warp specialization

`algorithms/two_shot_ws.py` does the steps of two-shot, but different warps of
a block do different steps at the same time, on different chunks. Each block
has 1024 threads:

| Warps | Role | Work for chunk `c` |
|---|---|---|
| 8 | push | Write chunk `c` of segment `q` to IN region `rank` of each peer `q` |
| 15 | reduce | Wait for chunk `c` from each peer. Reduce in rank order. Write the result to the output and to OUT region `rank` of each peer |
| 8 | copy | Wait for the results of chunk `c` from each peer. Copy them to the output |
| 1 | signal | Send to the peers the number of chunks that the push warps and the reduce warps completed |

The segment of each rank has chunks of at most 4096 vectors (64 KiB). Block `b`
of `G` blocks does the chunks `b`, `b + G`, `b + 2G` and so on. Thus the push of a
chunk, the reduce of an earlier chunk and the copy of a still earlier chunk
occur at the same time. NVLink then has the writes of two roles, and the copy
to the output occurs while NVLink moves data.

`layout()` selects the grid and the chunk from the sizes only. The grid has at
most 148 blocks, one for each SM of a GB200, and each block has 2 chunks or
more. A chunk has at least 1024 vectors, so that each warp of a role has work
in each chunk. A small launch thus gets fewer blocks, and the tests with small
tensors also have 2 chunks in a block. The reduce reads the segment of its own
rank directly from the input, so the push writes only to the peers.

The push and copy loops load 4 vectors before they store, and the reduce loop
loads 2 vectors of each rank. With 4 copy warps and one load in flight, the
copy did not keep up, and a 128 MiB launch took 258 us to 270 us.

Two GB200 GPUs, bf16, CUDA graphs, time for each call in us. The kernels ran
in turns, 5 times each, in one command, and the table gives the medians
(`bench_all_reduce.py --ab two_shot,two_shot_ws,auto --rounds 5 --iters 20`).

| Size | Two-shot | With warp specialization | Selection |
|---|---|---|---|
| 8 MiB | 26.9 | 34.3 | 26.7 |
| 12 MiB | 33.6 | 40.6 | 33.2 |
| 16 MiB | 42.1 | 45.2 | 42.3 |
| 20 MiB | 49.8 | 49.8 | 49.6 |
| 24 MiB | 56.5 | 56.2 | 56.2 |
| 32 MiB | 71.2 | 68.2 | 68.8 |
| 48 MiB | 107.8 | 93.1 | 93.9 |
| 64 MiB | 123.8 | 116.4 | 116.4 |
| 96 MiB | 178.5 | 166.1 | 166.0 |
| 128 MiB | 233.3 | 214.5 | 214.5 |
| 192 MiB | 358.7 | 332.6 | 332.4 |
| 256 MiB | 466.2 | 428.6 | 428.3 |

In three runs, the kernel was faster than two-shot at each size from 24 MiB,
by 0.6% to 1.5% at 24 MiB. Below 24 MiB it was not faster at each size: at
22 MiB it took 54.7 us and two-shot 53.3 us. Thus the selection starts at
24 MiB. The barrier with counters (see "Barriers") made
two-shot faster, so the threshold moved up from 16 MiB. The selection uses
the size of a launch, so a small scratch buffer keeps two-shot also for large
tensors.

#### Counts in place of barriers

The kernel uses the flags of phases 7 and 8 of its block as counts. Flag
`(7, b, s)` of rank `q` is the number of chunks that block `b` of rank `s`
pushed to rank `q`. Flag `(8, b, s)` is the number of chunks that block `b` of
rank `s` reduced and wrote to rank `q`.

1. After a chunk, the push warps (or the reduce warps) meet at a named barrier.
   Then thread 0 adds 1 to a count in shared memory with `red.release.cta`.
2. The signal warp reads the two counts in shared memory with
   `ld.acquire.cta`. When a count increases, the signal warp runs
   `fence.acq_rel.sys` and writes the new value to the flag of each peer.
3. Before chunk `c`, one thread of the reduce warps (or the copy warps) for
   each peer waits until the flag of that peer is `c + 1` or more
   (`ld.acquire.sys`). Then all threads of the role meet at a named barrier.
4. After the wait for the last chunk of the block, the waiting thread sets the
   flag back to 0.

A system-scope fence waits until the earlier NVLink writes of the SM are
complete. With push traffic on NVLink, one fence took 5.3 us. With no traffic
it took 1 us. The signal warp runs one fence for all chunks that completed
since its previous fence, and no data warp waits for it.

#### Why the counts are safe

The flags reset themselves, and a capture records no count. Thus CUDA graphs
work as with the other kernels. These rules keep the counts correct:

- Only this kernel uses phases 7 and 8. A count is a store and a reset is a
  store of 0. On a barrier flag, a reset deletes a barrier signal that came
  early: a rank can leave this kernel, start a broadcast or `barrier()`, and
  signal phase 1 before the peer reset its last reduce count. Thus the counts
  do not use the barrier flags.
- A rank writes a reduce count to peer `q` only after it read the push count of
  `q` in this call. Rank `q` writes that count only after its previous kernel
  ended, thus after it reset its counts of the previous call.
- The reset of the push count of peer `q` comes before the last reduce count to
  `q`. The same thread does the reset, and the fence of the signal warp comes
  after it. Rank `q` starts its next call only after that count, so the reset
  comes before the next write to the flag.
- The reset of the reduce count comes before the end of the kernel. The peer
  writes that flag again only after it read the push count of this rank in the
  next call.

The scratch rules do not change. A rank writes IN region `rank` of a peer only
after its previous call ended. That call ended only after the last reduce
count of the peer, and the peer sends it after it read its IN data. A rank
writes OUT region `rank` of peer `q` only after the push count of `q` in this
call. Rank `q` sends it only after it copied its OUT data of the previous call.

#### Failures

The waits have the deadline and the `ABORT` and `DEAD` checks of all spins.
After its waits, a role uses `bar.red.or` on its own named barrier. If a wait
stopped, all threads of the role exit. The push warps and the reduce warps
read `DEAD` before each chunk, and the signal warp reads it before each send.
The signal warp also reads `ABORT` and `DEAD` while it has nothing to send. A
count tells a peer only about a chunk that is complete with correct data.
Thus a healthy peer gets correct data or an error.

The debug delays apply before the last chunk of the block. Phase 0 delays the
push warps, phase 1 the reduce warps and phase 2 the copy warps. The delay does
not apply to warp 0 of the push and reduce warps. Thus a wait that is too
early, and a count that thread 0 sends before the other warps complete, give
wrong data in the tests. Phase 3 delays the reset of a push count, and phase 4
the reset of a reduce count, after the last wait of the block. A reset that
comes after the last count to the peer then deletes the first count of the
next call of the peer, and the next call stops at the deadline. The test also
calls `barrier()` after the kernel. If the counts used the barrier flags, a
late reset of a reduce count would delete the barrier signal of the peer.

#### What limits the two-shot with warp specialization

The NVLink writes of the SMs move about 690 GB/s in each direction on these
GPUs. A probe got the same rate with normal stores and with TMA bulk stores,
for grids from 74 to 512 blocks. Thus a launch of 128 MiB needs at least
195 us, and the kernel takes about 215 us. A trace of one launch (148 blocks,
chunks of 1024 vectors) showed these items:

- In the middle of the launch, NVLink is full. The push warps and the reduce
  warps each get about 345 GB/s.
- The SMs do not get the same part of NVLink. The fastest block completed its
  pushes at 86 us and the slowest block at 184 us. Each block has a fixed set of
  chunks, so the slowest blocks set the end of the launch.
- The last reduce count waits behind the NVLink writes in the queue. The copy
  of the last chunk starts about 25 us after the last reduce.

### Reduce-scatter and reduce

1. Write part `q` of the input to IN region `rank` of rank `q`. For reduce,
   write the full input to IN region `rank` of the root.
2. Barrier 0.
3. Reduce the IN regions in rank order and write the output. For reduce, only
   the root does this step.
4. Barrier 1.

### Exchange collectives

All-gather, all-to-all, broadcast, gather and scatter use one kernel with a
compile-time pattern. A launch has one or two steps. A step is a range of the
vectors of the launch, and each block does its part of each step:

1. Each sender writes its part for rank `q` to IN region `rank` of rank `q`.
   A rank writes its own part directly to its output, not to its own IN
   region. An in-place broadcast root does not copy at all.
2. Each sender gives a data signal (flag phase 0) to each rank that gets data
   from it. Then all-to-all and scatter copy the own part.
3. Each receiver waits for the data signal of each rank that sends to it.
   Then it copies IN region `p` to part `p` of its output, for each peer `p`.
4. After the last step, barrier 1.

The data signal is not a barrier: a sender does not wait for its receivers.
The IN regions are free at the start of the call, because each rank gives
barrier 1 of the previous call only after it read its IN half. For broadcast
and scatter, only the root gives data signals. For gather, only the root
waits. With one step, all-gather and all-to-all do the same signals and waits
as barrier 0 did before.

A launch has two steps if it has 512 blocks (64 MiB of work or more, see
"Two-shot block count") and it is not an all-gather. Other launches have one
step. With two steps, the receivers copy the first step while the senders
write the second step. The decision uses only the sizes and the pattern, so
all ranks use the same steps. Measured with the SM kernel only (2 GB200, CUDA
graphs, us, the bytes are the larger tensor):

| Op         | Bytes   | 1 step | 2 steps |
|------------|---------|--------|---------|
| broadcast  | 64 MiB  | 133.2  | 122.2   |
| broadcast  | 128 MiB | 265.4  | 246.9   |
| gather     | 128 MiB | 133.1  | 122.5   |
| scatter    | 128 MiB | 133.8  | 127.3   |
| all_to_all | 128 MiB | 148.6  | 140.4   |
| all_gather | 64 MiB  | 84.7   | 94.1    |

More steps were slower. A data signal starts with a system-scope fence, and
the fence waits for all NVLink writes of the block. A broadcast of 16 MiB
took 42 us with 1 step, 50 us with 4 steps and 93 us with 16 steps. An
all-gather was slower with two steps, because each rank sends and receives
with the same threads. Thus its second step does not overlap the copy of its
first step.

The all-gather launch sets `min_blocks_per_mp=4` (`RESIDENT_BLOCKS`), so the
compiler keeps the kernel at 32 registers. Thus all 512 blocks of a large
launch fit on the 152 SMs at one time. Without it, the all-gather kernel used
40 registers, and a 128 MiB all-gather took 146 us in place of 138 us. The
other patterns use 32 registers or fewer without the setting. With the
setting, they were up to 1 us slower at small sizes, so they do not use it.

The rule for the number of blocks stays the same. A sweep of fixed block
counts from 16 to 512 at each size from 256 KiB to 64 MiB found no count that
was faster than the rule by more than the noise.

All-gather and broadcast read each input vector one time and write it to all
targets in the same loop step. The other loads of that vector come from the
L1 cache. Gather writes only to the root, so its loop has one target.

The copy unit is 16, 8, 4, 2 or 1 bytes, from the size of a part. A part that is
not 16-byte aligned on one rank goes through a staging buffer, so that all
ranks use the same unit.

### Exchange collectives on the copy engine

From 192 MiB (`COPY_ENGINE_MIN_BYTES`, the part size times `world_size`),
the exchange collectives move the data with the copy engine of the GPU. Each
rank reads the data from the scratch of its peers (a pull):

1. A stage kernel copies the part of the rank to its own scratch, and then
   does a barrier. The scratch has two halves, and chunk `c` uses half
   `c % 2`. A chunk is at most one half (one half divided by `world_size` for
   all-to-all and scatter). The chunks of a call have the same size, rounded
   up to 16 bytes. A part of 64 MiB or more (`COPY_ENGINE_SPLIT_BYTES`) goes
   in two chunks or more.
2. On a side stream, `cuMemcpyDtoDAsync` copies the chunk of each peer from
   the scratch of the peer to the output.
3. On a third stream, a barrier kernel tells the peers that the rank has
   all of the chunk. The stage of chunk `c + 2` waits for this barrier,
   because it writes the same half.
4. A copy kernel with 128 blocks copies the own part to the output at the
   same time as the copies of the copy engine. With 512 blocks, the kernel
   took memory bandwidth from the copy engine, and a 256 MiB all-gather took
   279 us in place of 260 us. The own part of chunk `c` goes on the current
   stream after the stage of chunk `c + 1`. Thus a stage waits for the own
   copy of one chunk at most.

Only kernels write to memory that a peer reads, because a copy of the copy
engine cannot read the status of the communicator. After a rank stops, its
stage kernel exits at the start and does not change the scratch. The copies
of the copy engine write only to the output of the rank. A pull from a peer
starts only after the stage barrier, and the peer writes the half again only
after the barrier of step 3. The current stream waits for the two other
streams at the end, so CUDA graphs and the stream order stay correct.

Before, the own copy of the full part came after the stage of chunk 1. With
three or more chunks, the stage of chunk 2 waited for it. Now a 512 MiB
all-to-all takes 524 us in place of 620 us, and a 512 MiB scatter 447 us in
place of 534 us (NCCL 796 us and 546 us). With two chunks, the two ways take
the same time.

With two chunks, the stage of chunk 1 occurs at the same time as the pulls of
chunk 0, also when all of the data fits in one half. A smaller part stays in
one chunk, because its stage is short. With one chunk, a late healthy peer can
finish the call with no error when the other rank stops in the barrier after
its pulls. With more chunks, the healthy peer gets an error, never wrong data
(see "Failures and abort"). A 128 MiB broadcast took
218 us in place of 236 us (NCCL 214 us), and a 192 MiB scatter took 193 us in
place of 199 us. The other collectives did not change by more than the noise.

For broadcast, the part is the full tensor. Thus a broadcast on two GPUs uses
the copy engine from 96 MiB, and the other collectives from 192 MiB of the
larger tensor. The SM kernel is a push from the root, and the copy engine
path is a pull by the receivers. A push with the copy engine is not safe,
because a copy of the copy engine cannot see that a rank stopped. A measurement of each collective near the threshold agrees
with this. At 96 MiB, a broadcast took 196 us with the SM kernel and 181 us
with the copy engine. At 128 MiB, a scatter took 127 us with the SM kernel and
137 us with the copy engine, and a gather 122 us and 129 us.

Smaller chunks made the collective slower. A barrier signal across NVLink
waited until the copy engine finished its transfer, so the stage of the next
chunk did not start earlier. A copy of 32 MiB is also less efficient than a
copy of 128 MiB (669 GB/s and 721 GB/s). A 128 MiB broadcast took 228 us with
chunks of 32 MiB, 253 us with 16 MiB and 347 us with 8 MiB.

Two GB200 GPUs, bf16, CUDA graphs, time in us. The bytes are the larger
tensor. NCCL is 2.32.6. Each collective ran in its own process.

| Op         | Bytes   | SM kernel | Copy engine | NCCL  |
|------------|---------|-----------|-------------|-------|
| all_gather | 16 MiB  | 29.8      | 39.8        | 40.6  |
| all_gather | 64 MiB  | 85.7      | 81.8        | 96.9  |
| all_gather | 128 MiB | 146.6     | 144.3       | 172.6 |
| all_gather | 192 MiB | 230.9     | 201.7       | 246.5 |
| all_gather | 256 MiB | 293.2     | 247.4       | 320.6 |
| all_gather | 512 MiB | 584.6     | 461.2       | 610.2 |
| all_to_all | 16 MiB  | 31.3      | 42.8        | 51.6  |
| all_to_all | 64 MiB  | 83.2      | 97.1        | 127.6 |
| all_to_all | 128 MiB | 142.0     | 159.0       | 223.2 |
| all_to_all | 192 MiB | 221.4     | 219.9       | 320.4 |
| all_to_all | 256 MiB | 278.1     | 281.0       | 413.8 |
| all_to_all | 512 MiB | 556.1     | 524.5       | 795.8 |
| broadcast  | 16 MiB  | 43.0      | 50.0        | 40.6  |
| broadcast  | 64 MiB  | 121.2     | 130.5       | 114.2 |
| broadcast  | 128 MiB | 245.9     | 215.3       | 213.8 |
| broadcast  | 192 MiB | 368.0     | 311.3       | 310.7 |
| broadcast  | 256 MiB | 489.9     | 401.7       | 406.7 |
| broadcast  | 512 MiB | 981.1     | 742.3       | 788.9 |
| gather     | 16 MiB  | 28.5      | 37.3        | 27.9  |
| gather     | 64 MiB  | 70.5      | 73.6        | 80.0  |
| gather     | 128 MiB | 121.6     | 128.7       | 145.8 |
| gather     | 192 MiB | 193.2     | 181.4       | 211.4 |
| gather     | 256 MiB | 246.0     | 216.7       | 275.7 |
| gather     | 512 MiB | 489.5     | 401.0       | 531.6 |
| scatter    | 16 MiB  | 28.7      | 42.0        | 27.4  |
| scatter    | 64 MiB  | 74.5      | 90.1        | 76.5  |
| scatter    | 128 MiB | 127.0     | 136.3       | 145.6 |
| scatter    | 192 MiB | 201.4     | 190.3       | 212.1 |
| scatter    | 256 MiB | 251.6     | 237.9       | 279.1 |
| scatter    | 512 MiB | 503.1     | 445.5       | 547.2 |

Below 192 MiB, the SM kernel is faster or takes almost the same time. The
exception is broadcast, which uses the copy engine from 96 MiB. From 192 MiB,
the copy engine is faster for all-gather, broadcast, gather and scatter. For
all-to-all, the two ways take almost the same time at 192 MiB and 256 MiB,
and the copy engine is faster at 512 MiB. The copy engine has a larger fixed
cost (about 10 us more at 16 MiB), but it moves the data faster over NVLink.
The threshold comes from two GPUs. It is not measured with more GPUs.

### Zero-copy collectives from a window

The input of a collective on `Communicator` can be in an open window of the
communicator (see "Windows and one-sided transfers"). If the larger tensor
is also at the threshold of the collective or larger (`WINDOW_MIN_BYTES`),
the peers read the input directly from the window. There is no stage copy to
the scratch, and there are no chunks.

| Collective | Input in the window | Threshold |
|---|---|---|
| `all_gather`, `gather` | `input` on all ranks | 48 MiB |
| `all_to_all` | `input` on all ranks | 48 MiB |
| `broadcast` | `tensor` on all ranks | 24 MiB |
| `scatter` | `input` on all ranks. Only the root input is read | 48 MiB |
| `all_reduce` | `tensor` on all ranks | 16 MiB |
| `reduce_scatter` | `input` on all ranks | 16 MiB |
| `reduce` | `tensor` on all ranks | 8 MiB |

These rules apply to all zero-copy calls:

- All ranks must give the input at the same place: the same window and the
  same byte offset. If not, all ranks get a `PycclError`, for example "rank 1
  gave a tensor in window 0 at byte offset 64, and this rank gave window 0 at
  byte offset 0". No rank reads or writes a window after a mismatch.
- All ranks must give an input in a window, or no rank. A rank with an input
  out of a window does the staged call, with barriers on other flag phases.
  The ranks do not see the flags of the other path. Thus all ranks stop at
  the deadline. The error names flag phase 4 or 5 and "a zero-copy call". The
  output is never wrong with no error.
- Do not deregister a window while a CUDA graph that reads it can replay.
  The graph keeps the addresses of the windows of the peers.
- Only `Communicator` reads windows directly. `MultiNodeCommunicator` does
  the staged calls.
- A reduction with an input of `2**31` elements or more
  (`WINDOW_NUMEL_LIMIT`) does the staged call. The reduction kernel counts
  vectors and elements with 32-bit integers, and the window path has no
  chunks. The decision uses the full input, so all ranks take the same path.

A zero-copy call starts with a ready barrier on flag phase 4 (`WINDOW_READY`)
and ends with a done barrier on flag phase 5 (`WINDOW_DONE`). Before the
ready barrier, each rank writes a tag to each peer: the window index and the
byte offset of the input in the window. After the barrier, each rank compares
the tag of each peer with its own tag. A peer reads the input only after the
ready barrier. Thus the peer sees all writes to the input that come before
the call on the stream. The call ends on the stream only after the done
barrier, thus after all peers read the input. You can then write the input
again on the same stream. CUDA graphs work, and the graph keeps the tag of
the capture.

#### The exchange collectives

The copy engine reads the windows:

1. A ready kernel on the current stream writes the tags, does the ready
   barrier and compares the tags.
2. On the side stream, `cuMemcpyDtoDAsync` copies the part of each source
   from the window of the source to the output. For `broadcast` and
   `scatter`, the root is the only source, and the root does not copy from a
   peer. For `gather`, only the root copies. At the same time, a copy kernel
   with 128 blocks copies the own part (not for `broadcast`, and only on the
   root for `scatter`).
3. On a third stream, a done kernel does the done barrier. It starts after
   the copies of the rank. The current stream waits for the side stream and
   for the done kernel.

A `broadcast` receiver writes its own tensor, and a `scatter` receiver does
not read its own input. No peer reads these tensors in the call, so the
writes cannot change data that a peer reads.

#### The reductions

`all_reduce`, `reduce_scatter` and `reduce` use one SM kernel
(`algorithms/window_reduce.py`). Each block of the kernel does these steps:

1. Write the tags. Do the ready barrier with the same block of each peer.
   Compare the tags. If a tag is different, record the error and exit before
   a read or a write of a window.
2. Read the range of this rank from the window of each rank, and reduce in
   rank order with the numerics contract.
3. Write the result.
4. Do the done barrier with the same block of each peer.

| Collective | Range of rank `q` | Result |
|---|---|---|
| `all_reduce` | segment `q` of the tensor | segment `q` of the tensor of each rank |
| `reduce_scatter` | part `q` of the input | the output of rank `q` |
| `reduce` | the full tensor on the root, nothing on the other ranks | the tensor of the root |

Only rank `q` reads or writes range `q` of a window. Thus a write of the
result cannot change data that a peer still reads in the same call. The
kernel of a rank starts after all earlier work on its stream. Thus after the
ready barrier, the inputs of the peers are complete. The kernel of a rank
ends only after each of its blocks did the done barrier with the same block
of each peer. Thus the reads and writes of all peers to the window of this
rank are complete when the call ends on the stream. All ranks use the same
grid, which comes from the sizes only.

The kernel reads and writes 16-byte vectors. The elements before the first
16-byte boundary of a range (the head) and after the last full vector (the
tail) are scalar, and block 0 does them. The `all_reduce` segments start on
16-byte boundaries: rank 0 also does the head of the tensor, and rank
`W - 1` the tail. Thus a window input can start at any element. The vector
boundaries come from the byte offset in the window, and the tag check makes
sure that the offset is the same on all ranks. The parts of `reduce_scatter`
can start at different alignments. If the output of rank `q` does not have
the alignment of part `q`, the result goes through a staging buffer.

A read over NVLink waits for the interconnect. Thus each thread keeps 16
vector loads in flight: it loads `16 / W` vectors from each window (8 on two
GPUs) before it reduces and stores. With 8 vectors in flight, 1 to 3% less
time was necessary than with 4 (512 MiB `all_reduce`: 808 us and 831 us).
With 8 ranks, 4 vectors from each window need more than 128 registers, and
the kernel spills to local memory. The grid has at most 128 blocks of 512
threads. On two GPUs, the kernel uses about 100 registers, so one block fits
on an SM, and all blocks fit on the 148 SMs at the same time. More blocks
were slower: with 4 vectors in flight, a 512 MiB `reduce_scatter` took
433 us with 128 blocks and 463 us with 512 blocks.

The NVLink bytes are the same as for the staged kernels. For `all_reduce`,
each direction of a link carries the reads of one segment and the writes of
one result segment. The zero-copy kernel does not copy the input to the
scratch, does not copy the results out of the scratch, and has two barriers
in place of two barriers for each chunk of `scratch_bytes / 2`.

#### Measured

Two GB200 GPUs, bf16, CUDA graphs, time in us
(`benchmarks/comms/pyccl/bench_zero_copy.py`). The bytes are the larger
tensor. "Staged" is the path with a stage copy: for the exchanges, the SM
kernel below 192 MiB and the copy engine from 192 MiB; for the reductions,
the one-shot, two-shot, two-shot with warp specialization and reduce-scatter
kernels. NCCL is 2.32.6, with
tensors that are not registered.

| Bytes | all_reduce window | staged | NCCL | reduce_scatter window | staged | NCCL | reduce window | staged | NCCL |
|---|---|---|---|---|---|---|---|---|---|
| 4 MiB | 20 | 19 | 34 | 19 | 17 | 24 | 22 | 22 | 26 |
| 8 MiB | 26 | 27 | 41 | 23 | 22 | 32 | 25 | 28 | 31 |
| 12 MiB | 32 | 33 | 53 | 27 | 26 | 39 | 33 | 37 | 37 |
| 16 MiB | 38 | 42 | 58 | 27 | 30 | 42 | 36 | 42 | 43 |
| 24 MiB | 51 | 57 | 70 | 35 | 38 | 52 | 47 | 58 | 56 |
| 32 MiB | 63 | 69 | 84 | 40 | 47 | 60 | 58 | 75 | 66 |
| 64 MiB | 112 | 116 | 150 | 66 | 87 | 104 | 102 | 141 | 115 |
| 128 MiB | 211 | 215 | 279 | 117 | 158 | 191 | 190 | 280 | 212 |
| 256 MiB | 406 | 428 | 517 | 221 | 315 | 353 | 363 | 561 | 402 |
| 512 MiB | 800 | 856 | 978 | 423 | 629 | 661 | 708 | 1123 | 781 |

| Bytes | all_gather window | staged | NCCL | all_to_all window | staged | NCCL | gather window | staged | NCCL |
|---|---|---|---|---|---|---|---|---|---|
| 16 MiB | 35 | 29 | 43 | 37 | 30 | 53 | 33 | 28 | 29 |
| 24 MiB | 41 | 36 | 50 | 43 | 38 | 58 | 38 | 36 | 38 |
| 32 MiB | 47 | 45 | 59 | 48 | 48 | 77 | 43 | 43 | 43 |
| 48 MiB | 58 | 61 | 80 | 59 | 79 | 105 | 52 | 59 | 61 |
| 64 MiB | 70 | 78 | 99 | 71 | 82 | 129 | 63 | 73 | 78 |
| 128 MiB | 116 | 137 | 175 | 117 | 140 | 225 | 104 | 122 | 143 |
| 256 MiB | 207 | 246 | 323 | 208 | 280 | 418 | 185 | 214 | 273 |
| 512 MiB | 389 | 461 | 607 | 389 | 523 | 797 | 348 | 399 | 528 |

| Bytes | broadcast window | staged | NCCL | scatter window | staged | NCCL |
|---|---|---|---|---|---|---|
| 16 MiB | 44 | 43 | 43 | 30 | 28 | 27 |
| 24 MiB | 56 | 58 | 57 | 42 | 36 | 35 |
| 32 MiB | 68 | 72 | 66 | 43 | 43 | 42 |
| 48 MiB | 85 | 97 | 90 | 56 | 58 | 57 |
| 64 MiB | 105 | 121 | 116 | 68 | 74 | 77 |
| 128 MiB | 189 | 214 | 216 | 105 | 126 | 146 |
| 256 MiB | 351 | 401 | 408 | 190 | 239 | 279 |
| 512 MiB | 673 | 741 | 790 | 350 | 447 | 546 |

A threshold is the smallest size from which the window path is faster than
the staged path by 2% or more at each measured size, in two runs. Below
them, the fixed cost of the two barriers (and of the copy engine, for the
exchanges) is larger than the cost of the stage copy. Near a threshold, the
two paths take almost the same time: `all_to_all`, `gather` and `scatter` at
32 MiB, and `all_reduce` at 8 and 12 MiB (3% faster in one run, 1.5% in the
other). From 48 MiB, all zero-copy calls are faster than NCCL. Below 48 MiB,
NCCL is faster for `broadcast`, `gather` and `scatter`. The thresholds come
from two GPUs. They are not measured with more GPUs.

### Send and receive

One kernel does at most one send and one receive. Each block of the sender
writes its vectors to IN region `rank` of the receiver and sets `READY`. The
block of the receiver waits for `READY`, copies, and sets `DONE`. The sender
block ends after `DONE`. A block sends, then receives, then waits for `DONE`.
Thus two ranks that send to each other in one kernel do not deadlock.

`batch_p2p` puts the transfers in rounds. Round `(j, k)` has the `j`-th send to
rank `rank + k` and the `j`-th receive from rank `rank - k` (modulo
`world_size`). All ranks run the rounds in the same order, and the two sides of
a transfer are in the same round. A round waits only for rounds that come
before it, so the batch does not deadlock if the sends and receives match.

### All-to-all with parts of different sizes

`all_to_allv` and `all_to_allv_list` use one kernel launch for each chunk step,
for all peers. Each rank knows only its own sizes. The size of the part from
rank `s` to rank `d` is `input_splits[d]` on `s` and `output_splits[s]` on `d`.
These two numbers must be equal, so the two ranks of a pair agree on all
decisions that come from the size of the pair. They do not know the sizes of
the other pairs. Thus the kernel cannot use the barriers of the other
collectives, and the ranks can launch different grids.

The kernel uses the point-to-point flags `READY` and `DONE` for each pair:

1. Chunk `k` of a part is bytes `[k * slot, (k + 1) * slot)` of the part. A rank
   launches step `k` for each `k` below its largest chunk count. A pair has its
   chunk `k` in step `k` on both ranks.
2. A chunk of `n` bytes gets `blocks(n)` blocks: one for each 8 KiB, at most
   128 (`MAX_PAIR_BLOCKS`). Block `j` of the pair copies the 16-byte lines `l`
   with `l // 512 mod blocks(n) = j`. The first blocks of the grid do the
   pairs with peers: their count is the largest block count of these pairs in
   the step on this rank. More blocks after them copy the own part from the
   input to the output, with no scratch and no flags.
3. Each block `j` writes its lines of each chunk to IN region `rank` of the
   receiver, and sets `READY` (block `j`, source `rank`) on the receiver.
4. For each sender `p`, block `j` waits for `READY` from `p`, copies its lines
   from IN region `p` to the output, and sets `DONE` (block `j`, source `rank`)
   on `p`.
5. For each receiver, block `j` waits for `DONE`. Then the block ends.

Grid block `j` does block `j` of each pair that has more than `j` blocks. Both
ranks of a pair compute `blocks(n)` from the same `n`, so block `j` of the
sender and block `j` of the receiver copy the same lines. A rank sends to
`rank + 1`, `rank + 2`, ... and receives from `rank - 1`, `rank - 2`, ... in
that order, so that the ranks do not all write to the same peer at the same
time.

The kernel cannot deadlock. Step 3 does not wait: a sender sets `READY` of a
block only after it got `DONE` for the previous chunk with that block, and the
receiver resets `READY` before it gives `DONE`. Step 4 waits only for step 3
of the same chunk step on the sender, and step 5 waits only for step 4 on the
receiver. A rank starts step `k + 1` only after step `k` ends. Thus, by
induction on `k`, each rank that has step `k` completes it. A grid has at
most 128 blocks for the peers and 128 blocks for the own part. The kernel
uses 62 registers, so 2 blocks of 512 threads fit on an SM, and all blocks
of a grid fit on a GB200 (152 SMs) at one time. `batch_p2p` uses
the same flags. A sender resets each `DONE` of a call before the call ends,
and a receiver sets `DONE` only after a `READY` of the same call. Thus a flag
of a previous call never stops a new call.

The scratch rules are the rules of a send. A sender writes only IN region
`rank` of its receivers. A step ends on the sender only after `DONE` from
each receiver, so the next step or the next call writes the region only after
the receiver copied it.

The copy unit is a local decision of each side. A side uses 16 bytes when its
addresses and the chunk size are multiples of 16, else 8, 4, 2 or 1 bytes. The scratch regions are 16-byte aligned. The lines of a block do not
depend on the unit, so the two sides of a pair can use different units, and a
part that is not aligned needs no staging buffer. With 16-byte units, a
thread loads 8 of its lines and then stores them (`UNROLL`). A unit of less
than 16 bytes loads all units of a line and then stores them.

The outputs must not overlap the inputs: block `j` can write an output part
while another block still sends an input part from the same bytes.
`all_to_allv` and `all_to_allv_list` give `ValueError` when an output overlaps
an input. The check sorts the `2 * W` address ranges, so it costs
`O(W log W)` for large nodes too. `input_splits[rank]` must be equal to
`output_splits[rank]`. The own part has its own blocks, because in the blocks
of the peers its copy was on the path between the flags.

Two GB200 GPUs, bf16 rows of 4 KiB, CUDA graphs, time in us, median of 5
rounds (`benchmarks/comms/pyccl/bench_all_to_allv.py --graph --step 2`). The
bytes are the input of each rank. "Uniform" sends equal parts. "Skewed" sends
75% of the rows of each rank to rank 0, as in a mixture of experts with one
busy expert. "Old route" is the route of the backend before `all_to_allv`:
`batch_p2p` with the peers and a local copy. NCCL is `all_to_all_single`
with split sizes, NCCL 2.32.6.

| Bytes | uniform pyccl | old route | NCCL | skewed pyccl | old route | NCCL |
|---|---|---|---|---|---|---|
| 1 MiB | 20.9 | 21.5 | 20.1 | 21.4 | 21.8 | 20.2 |
| 4 MiB | 22.2 | 24.6 | 25.8 | 23.5 | 24.2 | 25.7 |
| 16 MiB | 32.4 | 35.2 | 52.0 | 36.9 | 40.3 | 45.9 |
| 64 MiB | 76.5 | 94.3 | 127.4 | 99.0 | 122.6 | 124.6 |
| 256 MiB | 266 | 368 | 417 | 389 | 525 | 455 |

From 4 MiB, `all_to_allv` is faster than NCCL and than the old route. At 1
and 2 MiB, it takes up to 1.6 us more than NCCL or the old route. Uniform `all_to_allv` is also
faster than the equal-part `all_to_all` of the exchange kernel (94 us at
64 MiB), because its copy loop has 8 loads in flight for each thread.

These changes made the kernel faster:

- A copy loop with 8 loads before 8 stores. With 1 load in flight for each
  thread, the best block count gave 104 us at 64 MiB, and the old route took
  95 us. With 4 loads the kernel took 92 us, and with 8 loads 87 us.
- At most 128 blocks for each pair. With 4 loads in flight, 512 blocks were
  slower at all sizes. 256 blocks were slower up to 64 MiB (31 us in place
  of 25 us at 4 MiB) and 3% faster from 128 MiB. 64 blocks were slower from
  8 MiB.
- Separate blocks for the own part. In the blocks of the peers, a 2 MiB
  skewed call took 23.4 us, and NCCL took 21.3 us. A 256 MiB uniform call
  took 305 us, and with separate blocks it takes 266 us.

### Barriers

The flag of block `b`, phase `p`, from rank `s` is at index
`(p * 512 + b) * world_size + s` in the flag area. Phases 0 and 1 are the
barriers and the data signals of the exchange kernel. Phases 2 and 3 are
`READY` and `DONE` of point-to-point. Phases 4 and 5 are the ready and done
barriers of a zero-copy call. Phase 6 is the entry barrier of a communicator
that shares its buffers (see "Groups that share resources"). Phases 7 and 8
are the chunk counts of the two-shot with warp specialization (see "Counts in
place of barriers"). After the flags, the flag area has one 8-byte slot for
each source rank. A zero-copy call writes its tag there.

A barrier flag is a counter. To signal a peer, one thread of the block does a
system-scope fence (`fence.acq_rel.sys`) and adds 1 to the flag of the peer
(`red.add`, system scope). The add does not return a value, so the thread does
not wait for NVLink. To wait, the thread reads its own flag (load with
acquire, system scope) until the flag is not 0. Then it adds -1 to the flag. A
barrier is a signal to each peer and a wait for each peer.

No signal is lost. If a rank signals two times before the peer waits, the
flag is 2, and the second wait of the peer on that flag passes at once. This is
correct, because the second signal is for the second wait. Each signal has one
wait, so the flags go back to 0.

A count above 1 occurs in normal work. A sender of the exchange kernel can
signal step 1 before the receiver took the signal of step 0. The stage kernel
of copy engine chunk 1 can signal before the peer took the signal of chunk 0.
The memory model permits this. Each signal is a release pattern (the fence,
then the add), and the wait is an acquire load. The adds and the decrements
are atomic read-modify-write operations on the flag, so they continue the
release sequence of each signal. Thus an acquire load that reads the value of
a later add, or of an earlier decrement, still synchronizes with the signal
that the wait takes. The waiter then sees all writes of the sender block that
come before that signal.

Barrier 1 at the end of each call is a full barrier. Thus a rank cannot give a
phase 0 signal of the next call before the peer did its phase 0 waits of the
current call. After a deadline or an abort, a wait stops and does not
decrement, so a count can stay above 0. The communicator is then dead: every
later kernel exits at its start, and `check()` raises before each call. pyccl
does not use these flags again, because `split` and `shrink` make a new
communicator with a new buffer.

Point-to-point and the entry barrier use their flags in a different way. A
rank sets a flag of a peer from 0 to 1 (CAS with release, system scope), and
the peer sets it back to 0 (CAS with acquire). A rank cannot set a flag again
before the peer resets it.

Each phase has one protocol. The two-shot with warp specialization writes its
counts with stores and resets them with a store of 0. A store of 0 to a
barrier flag deletes a signal that came early. Thus the counts have their own
phases 7 and 8, and no barrier uses them.

Before, the barriers also used CAS. The CAS to the peer returns a value, so
the thread waited for a round trip over NVLink before it started to wait. One
kernel with two barriers and no data took this time (CUDA graph, 2 GB200, us):

| Blocks | CAS | Counter |
|---|---|---|
| 1 | 9.4 | 6.0 |
| 16 | 16.1 | 9.2 |
| 128 | 17.8 | 13.0 |
| 512 | 31.0 | 22.0 |

The fence is not the cost. A counter signal with the fence and a relaxed add
took the same time as a signal with `red.release.sys`. Padding that puts the
flags of each block in a different 128-byte line did not change the time.

The wait loop has no separate stop variable: a stop sets the read value to
-1. With a stop variable, the two-shot bf16 kernel used 40 registers in place
of 32 (`cuobjdump -res-usage`). With 40 registers, only 3 blocks of 512
threads fit on an SM, so a launch of 512 blocks does not fit on the GPU at one
time.

The flags reset themselves, and a capture records no sequence number. Thus a
CUDA graph can replay any number of times, also between eager calls. All
collectives use the same barrier flags. This is safe because all ranks make the
same calls in the same order. Point-to-point uses two more flag phases, `READY`
and `DONE`, for each block and each peer.

Each spin has a deadline (`timeout`). The section "Failures and abort" tells
what occurs after the deadline.

## Windows and one-sided transfers

A window is a tensor in symmetric memory that the peers can write. The
one-sided calls follow `ncclCommWindowRegister`, `ncclPutSignal`, `ncclSignal`
and `ncclWaitSignal` of NCCL 2.32. `Communicator` and `MultiNodeCommunicator`
have the same calls.

```python
win = comm.window_empty(numel, torch.bfloat16)
comm.put_signal(src, peer, win, offset_bytes, signal=0)
comm.wait_signal([(peer, 0, 1)])
```

| Method | Semantics |
|---|---|
| `register_window(tensor)` | collective. The tensor must come from `symm_mem.empty()`. Returns a `Window` |
| `window_empty(numel, dtype)` | allocates a zeroed tensor in symmetric memory and registers it |
| `deregister_window(window)` | collective. Waits for the device. All ranks must give the same window |
| `put_signal(src, peer, window, offset, signal=0)` | writes the bytes of `src` to the window of `peer` at byte `offset`, then adds 1 to the counter `(rank, signal)` of `peer` |
| `signal(peer, signal=0)` | adds 1 to the counter `(rank, signal)` of `peer`, with no data |
| `wait_signal([(peer, signal, count), ...])` | waits on the current stream until each counter grew by `count` since the previous waits. If a pair `(peer, signal)` is in the list more than one time, the counts add |

All calls are on the current stream and do not block the host. A call ends on
the stream when `src` can change again. The first `register_window` makes the
signal counters and the network links, so call it before the first `signal`
or `wait_signal`, and outside a CUDA graph capture. The constructor setting
`signals` (default 64) gives the number of signal indices. All ranks must use
the same value, and the first `register_window` raises on all ranks if not.

The windows must be symmetric: the same size and the same offset in the
symmetric segment on all ranks, registered in the same order. Thus allocate
and register the windows in the same order on all ranks. `register_window`
does these steps:

1. It waits for the device. Writes to the tensor that are not complete, on
   any stream, are then in memory before a peer can write the window. This
   includes the zero fill of `window_empty`.
2. The ranks exchange the window index, the size, the offset in the segment
   and the size of the segment. If a value is different on a rank, all ranks
   raise the same `ValueError`.
3. Each rank on the same node writes a random token to the first 8 bytes of
   its window. Each rank reads the tokens of the other ranks of the node
   through its own mapping of their windows. A different token shows that the
   mapping goes to a different segment, for example after a cached
   rendezvous of a different tensor. Then all ranks raise the same
   `ValueError`. Each rank puts back its first 8 bytes before the last
   barrier.

A window of a closed communicator is not open, and a call with it raises
`ValueError`.

A `Window` keeps the address of the window of each rank on the same node, the
size of the window, and for each network peer a device table with
the remote address, the remote key and the local key for each queue pair. It
keeps no state of a call. The zero-copy calls read the windows of the
peers through these addresses (see "Zero-copy collectives from a window").
`Communicator` also keeps a device table of these addresses for each window,
for the zero-copy reductions.

### Signal counters

Each communicator has one int64 array in symmetric memory: one counter for each
source rank, signal index and lane. A rank on the same node uses lane 0. A
network peer uses one lane for each queue pair of its link (8 by default: 4
queue pairs on each of 2 NICs). The expected values are in a second array in
device memory. The wait kernel adds `count` to the expected value, and then
waits until each lane counter is at the expected value or more. No host counter
is on the path, so a CUDA graph can replay a put and a wait any number of
times.

### Ordering on one node

1. Each block of the put kernel copies its part with normal stores to the peer
   window over NVLink. Then thread 0 runs `fence.acq_rel.sys` and adds 1 to a
   done counter with a relaxed atomic at GPU scope.
2. The block that reads `blocks - 1` from the done counter is the last block.
   It runs `fence.acq_rel.sys`, sets the done counter to 0, and adds 1 to the
   peer counter with `atom.release.sys`.
3. In the PTX memory model, the fence of each block synchronizes with the fence
   of the last block through the done counter. The fences are cumulative, so
   all stores of all blocks come before the release add.
4. The wait reads the counter with `ld.acquire.sys`. When it reads the new
   value, all stores of the put are visible. The wait kernel runs
   `fence.acq_rel.sys` before it ends, and the next kernel on the stream starts
   after it.

The put kernels of a communicator share the done counter, the expected values
and the queue pairs of the links. Thus two one-sided kernels of a
communicator must not run at the same time. For eager calls, `StreamOrder`
gives this: when the stream changes, the new stream waits for an event of the
previous stream. `StreamOrder` orders the calls when they are enqueued. It
does not order the replay of a CUDA graph. Thus do not replay a graph with
one-sided calls while one-sided calls of the same communicator run on a
different stream, and do not replay two such graphs at the same time. The
collectives share the scratch buffer and the barrier flags, and have the same
rule.

### Ordering between nodes

This fabric can put the RDMA writes of a queue pair in a different order (see
"The transport"). A plain write of a flag after the data is therefore not a
signal. pyccl uses an RDMA fetch-add instead:

1. The put kernel has one block for each lane. Lane `q` writes stripe `q` of
   the data, and then posts a fetch-add of 1 to the counter
   `(rank, signal, q)` of the peer, on the same queue pair.
2. The receiving NIC runs the requests of one queue pair in order. The
   fetch-add is a read and then a write of GPU memory. A PCIe read cannot pass
   the earlier posted writes of the same NIC, also with relaxed ordering. Thus
   the data of the lane is in GPU memory before the counter changes. The NIC
   also holds the atomic until the earlier writes are acknowledged (measured).
3. The wait waits for every lane counter of the source. A queue pair runs its
   requests in order, so the counter of lane `q` counts the puts whose lane
   `q` is complete, in the order of the puts. When all lane counters are at
   `k` or more, the first `k` puts are complete. This does not need step 4.
   One counter for all lanes is correct only with step 4 and with put kernels
   that do not overlap: else lane 0 of the next put can add to the counter
   before lane 1 of this put. Thus each put uses all lanes, also a put of 0
   bytes and a `signal`.
4. The lane waits for the completion of its fetch-add before the kernel ends.
   Then `src` can change.

The queue pairs of a link have `REMOTE_ATOMIC` access and up to 16 atomics in
flight. All memory regions have `RELAXED_ORDERING`. The counters use the byte
order of the host, as the fetch-add of these NICs does.

### Links and memory registration

The first `register_window` makes one link for each network peer, in the
order of the pair `(min, max)`, so that the link setup cannot deadlock. A link
has 4 queue pairs on each NIC (`rma_qps_per_nic`, 1 to 16, default from the
link plan in "Cost of the links") and no staging buffer. Each
window gets one DMA-BUF memory region for each link and NIC. A put to a network
peer needs a source tensor in a window of the communicator, because the NIC
needs a key for the source. A put to a rank on the same node accepts any
tensor on the device.

An abort or a missing peer stops a wait with the usual status record. The
error names the signal and the rank, for example "rank 0: waited 2 s for
signal 0 from rank 1. Rank 1 did not send it". A put kernel exits at its start
when `DEAD` is set, and a stopped rank adds to no counter.

### Cost of the links

Each network peer can get two links: a point-to-point link at the first
transfer (see "Send and receive between nodes") and a one-sided link at the
first `register_window`. A rank has `P = world_size - local_size` network
peers. Thus the cost grows with `P`. With `N` NICs, each peer costs:

| Item | Point-to-point link | One-sided link |
|---|---|---|
| Queue pairs | `2 * p2p_qps_per_nic * N` | `rma_qps_per_nic * N` |
| Completion queues (256 entries) | two for each queue pair | two for each queue pair |
| Queue and doorbell mappings to the GPU | one for each queue pair | one for each queue pair |
| Device memory | `8 * p2p_chunk_bytes` (4 slots in 2 areas) | none |
| Verbs device contexts and protection domains | `N` | `N` |
| Memory regions | `N`, and `N` for each window | `N`, and `N` for each window |

#### The link plan

Two settings of `MultiNodeCommunicator` are budgets for each rank:
`link_qps` (default 512) for the queue pairs of all links, and `link_bytes`
(default 512 MiB) for the device memory of all point-to-point links. From the
budgets, `P` and `N`, the link plan sets the defaults of `p2p_qps_per_nic`,
`p2p_chunk_bytes` and `rma_qps_per_nic`:

1. `share = link_qps // (P * N)` is the number of queue pairs for each peer
   and NIC. The default demand is 20: 8 for each direction of a point-to-point
   link and 4 for a one-sided link.
2. If `share` is 20 or more, the defaults are 8 and 4. If not, both scale by
   `share / 20`, rounded down, with a minimum of 1.
3. `p2p_chunk_bytes = link_bytes // (8 * P)`, rounded down to 64 KiB, in the
   range from 64 KiB to 4 MiB.
4. A setting that you give explicitly wins.

All ranks get the same `P` and `N`, so both ends of a link use the same plan.
A shared child uses the plan of its root, because it uses the links of the
root. The plan keeps the earlier defaults up to `P = 12` with 2 NICs, for
example 2 hosts of 8 GPUs. The table gives the cost for each rank with 2 NICs:

| `P` | p2p queue pairs for each NIC and direction | one-sided queue pairs for each NIC | `p2p_chunk_bytes` | Queue pairs | Link memory |
|---|---|---|---|---|---|
| 1 (1x1 hosts) | 8 | 4 | 4 MiB | 40 | 32 MiB |
| 2 (2x2 hosts) | 8 | 4 | 4 MiB | 80 | 64 MiB |
| 12 | 8 | 4 | 4 MiB | 480 | 384 MiB |
| 16 | 6 | 3 | 4 MiB | 480 | 512 MiB |
| 120 (16 nodes of 8 GPUs) | 1 | 1 | 512 KiB | 720 | 480 MiB |

Before the plan, 120 peers used 4800 queue pairs and 3.75 GiB. The minimum is
3 queue pairs for each peer and NIC, so the plan can use more than `link_qps`
for very many peers. The rail transport is not in the budget, because it
already has at most 32 queue pairs.

A smaller plan makes a large transfer to one peer slower, because each queue
pair is one CTA (lane) and each window moves less data. `batch_p2p` runs at
most four network sends and four receives at the same time, so with few peers
the bandwidth of each link sets the bandwidth of an `all_to_all`. The
measured effect is in "Tests between nodes".

#### One link for each peer

One link for both kinds of traffic is not done. A link starts at the first
use, so a merged link would make the queue pairs and the memory of both kinds
also for a communicator that uses only one kind. The c10d backend uses only
point-to-point. The one-sided put and the point-to-point kernel also cannot
share queue pairs: both poll the send completion queue, and the receive queue
of a point-to-point lane has only one type of completion. The largest
remaining cost at many peers is the device contexts: `2 * N` for each peer.
One context and protection domain for each NIC and rank needs one registry of
host mappings for all transports, because the queues of one context share
doorbell pages.

### Performance of the one-sided calls

Two GB200 hosts, CUDA graphs. Rank 0 puts the bytes and waits for a signal of
8 bytes back (`put_signal` with an ack). The send column is `send` of the same
bytes and `recv` of 8 bytes back. Time for each round trip in us
(`tools/pyccl/one_sided_check.py --bench`).

| Bytes | NVLink put | NVLink send | Network put | Network send |
|---|---|---|---|---|
| 8 | 15.3 | 19.9 | 170 | 79 |
| 4 KiB | 15.3 | 19.8 | 176 | 85 |
| 1 MiB | 17.3 | 28.8 | 204 | 115 |
| 16 MiB | 39.9 | 55.2 | 375 | 279 |
| 256 MiB | 397 (677 GB/s) | 588 | 2998 (89.5 GB/s) | 2865 |

On NVLink, `put_signal` writes the window directly and has no stage copy, so it
is faster than `send` at all sizes. Between nodes, large puts use the two NICs
like `send`. A small put takes about one round trip more than `send`: the NIC
holds the fetch-add until the data writes are acknowledged. `send` signals
with a write with immediate, which needs a receive queue on the receiver. A
signal with a write with immediate would need the wait kernel to read the
receive queues, and is not done.

## Failures and abort

Each communicator has a status record of eight words in pinned host memory,
and a control block of four words in device memory. The control block holds
the address of the record, a `DEAD` word and a lock word. The kernels get the
address of the control block: the local kernels at `flag_table[world_size]`,
the network kernels as an argument.

A spin reads the `ABORT` word, the `DEAD` word and the clock after each 16
failed polls. A spin on a network completion queue does this after each 64
failed polls, because each poll reads host memory (see "Cost of the status
checks"). Thus a call that does not wait reads no host memory. A spin
stops when `ABORT` or `DEAD` is not zero, or when the deadline of the kernel
is past. Then it sets `DEAD`. A kernel does not trap, so the CUDA context
stays usable after a failure.

When a spin passes its deadline, the kernel writes a record and sets `ABORT`:

| Word | Contents |
|---|---|
| `CODE` | `FLAG_TIMEOUT`, `CQ_TIMEOUT`, `CQE_ERROR` or `LL_TIMEOUT` |
| `WHERE` | the address of the flag, the completion queue or the LL word |
| `A`, `B` | network only: the CQE opcode and syndrome, or the queue index and the last CQE word |

A spin writes the record only if `ABORT` is still zero, so usually the first
failure writes it. A flag spin writes only `WHERE` and `CODE`: the owner of
the flag tells if it was a signal or a wait. A network spin also writes `A`
and `B`, and the lock word lets only the first network failure write them.

After a spin stops, the rank sends nothing more to its peers:

- After a barrier, the block uses `bar.red.or` to find if a spin of the block
  stopped. If one did, all threads of the block execute `exit`.
- Each local kernel first reads `DEAD`. If it is not zero, the kernel exits
  before it writes to a peer.
- A network kernel does not post a write when `DEAD` is not zero.

Without these rules, the later kernels of an aborted rank would skip their
waits but still write and signal. Then a peer that is late, but healthy,
could complete its call with wrong data and no error. With the rules, a
healthy peer gets correct data or an error. Tests check both cases: a peer
that arrives after the abort, and a peer that is slow between two barriers.

A copy engine call has a stage barrier and a barrier after the pulls for each
chunk. If a rank stops in one of these barriers, its later kernels exit at
the start and give no more signals. A late healthy peer then reads only the
chunks that the stopped rank staged and signaled. It stops with an error at
the first barrier that the stopped rank did not reach. It never reads a chunk
that the stopped rank did not stage, because each pull waits for the stage
barrier of its chunk, and a stopped rank does not stage again.

For example, in `test_a_healthy_peer_never_gets_wrong_data_after_an_abort`,
rank 1 is late by 3 s before the barrier after the pulls, and rank 0 has a
deadline of 2 s. Rank 0 signals that barrier for chunk 0 and stops in it.
Rank 1 reads chunk 0 with correct data and passes the barrier of chunk 0.
Then it waits for the signal of rank 0 for chunk 1 (flag phase 1, block 0),
and it stops with "waited 8 s for a signal from rank 0 (flag phase 1, block
0)". With one chunk, the barrier of chunk 0 is the last signal of the call,
so rank 1 finishes with correct data and no error. The case
`all_gather_chunks` sets `_copy_engine_split_bytes = 0`, so that small calls
have two chunks, and it checks that rank 1 gets this error.

The slow path of a flag spin loads the control block address from the flag
table and writes no lock. A first version with the lock made the two-shot
kernel use 38 registers in place of 32. Then only 3 blocks of 512 threads
fit on an SM, and a 256 MiB all-reduce took 8% more time.

The host decodes the record into a `PycclError`. The error tells the rank,
the peer and the cause. For example: `rank 0: waited 2 s for a signal from
rank 1 (flag phase 0, block 3). Rank 1 did not arrive`. A network error tells
the queue row and the CQE syndrome, for example `transport retry count
exceeded`.

- `comm.error()` gives the `PycclError`, or `None`.
- Each call starts with `comm.check()`, which raises the `PycclError`.
- `comm.abort()` sets `ABORT` from any thread, and the waiting kernels stop.
  It frees nothing, so it is safe while another thread starts calls. A
  `MultiNodeCommunicator` also tells the peers that it sends no more data.
- `comm.close()` frees the resources. After a failure, it does not wait for
  the peers.

A `MultiNodeCommunicator` has one status record for the local communicator,
the rail transport and the point-to-point links. Thus one failure or one
`abort()` stops all its kernels. After a failure, make a new communicator with
a new name. The tests make a new communicator in the same process and get
correct results from it.

A call that the host enqueued before the failure also stops, and its output
is not correct. A CUDA graph replay after a failure stops at once. Use
`comm.error()` after a replay if you must know the result is correct.

The LL wait compares the low 32 bits of the call number. Before, it compared
a sign-extended value, and after 2^31 LL calls the wait could never end.

### Cost of the status checks

With the status checks, the 1x1 network `all_gather` of 256 MiB took about
4% more time (1531 us before, 1595 us after). Each CTA of the network kernels
moves the data of one queue pair. Thread 0 of the CTA posts the writes and
polls the completion queues of each window, so the time of this path is a part
of the time of each window.

The table gives the time in one process, with each form of the kernel compiled
and run in turns (1x1, CUDA graphs, three runs of each form in each of two
processes):

| Form of the all-gather kernel | Time (us) |
|---|---|
| Before the status checks | 1587-1597 |
| Status check after each 16 failed polls (as in the first version) | 1595-1601 |
| Status check after each 64 failed polls (now) | 1588-1594 |
| Status check after each 256 failed polls | 1590-1592 |
| No status check in the poll and no `DEAD` check before a post | 1586-1591 |
| The `DEAD` load after the drain, in place of before it | 1596-1600 |

A check reads the address of the record, then the `ABORT` word in host memory,
then the `DEAD` word and the clock. A check after each 64 polls gives the time
of the kernel before the status checks, and keeps all failure rules. A poll
reads host memory, so 64 failed polls take about 64 us, and a network spin
stops at most about 0.1 ms after an abort.

The rest of the difference does not come from the kernels. One process gives
the same time to 3 us, but different processes with the same code can give
different times. The code before the status checks took 1564-1578 us in 12
processes and 1650-1810 us in 6 processes. The first version with the checks
took 1589-1604 us in 14 processes, and more in 2 processes when the fabric was
busy. The code before the checks, with one small device allocation before the
transport (as the status record does), took 1587-1593 us in 4 processes. A
pinned host allocation in the same place had no effect. The address alignment
of the transport buffer and the memory of the input and output tensors
(caching allocator or VMM) also had no effect, and no NIC counter showed drops
or retransmits. Thus the order of the device allocations can change the time
of a process, and pyccl does not control the cause. In the last measurement,
with processes in turns, the code before this change took 1591 us in 2
processes, and the code with the check after each 64 polls took 1637 us and
1671 us.

## Performance

Two GB200 GPUs on NVLink, NCCL 2.32.6, bf16, time for each call in us
(`bench_all_reduce.py --graph`, default scratch of 256 MiB). The bandwidth is
the bus bandwidth.

| Size | pyccl eager | NCCL eager | pyccl graph | NCCL graph | pyccl GB/s | NCCL GB/s |
|---|---|---|---|---|---|---|
| 4 KiB | 15.4 | 73.7 | 8.7 | 18.2 | 0.5 | 0.2 |
| 64 KiB | 14.6 | 74.9 | 11.1 | 19.5 | 5.9 | 3.4 |
| 1 MiB | 16.9 | 66.1 | 14.0 | 21.9 | 75 | 48 |
| 8 MiB | 29.5 | 66.7 | 26.9 | 44.6 | 312 | 188 |
| 16 MiB | 44.7 | 68.3 | 42.0 | 61.7 | 400 | 272 |
| 32 MiB | 71.6 | 86.7 | 68.0 | 87.1 | 494 | 387 |
| 64 MiB | 120 | 148 | 116 | 151 | 580 | 452 |
| 128 MiB | 219 | 277 | 215 | 282 | 626 | 485 |
| 256 MiB | 437 | 515 | 428 | 520 | 627 | 521 |

The selection uses one-shot up to 64 KiB, two-shot below 24 MiB, and the
two-shot with warp specialization from 24 MiB.

The barrier with counters (see "Barriers") changed the graph time of the
two-shot calls (old and new code alternated in one job, best of 2 runs):

| Size | Before | After |
|---|---|---|
| 4 KiB | 12.0 | 8.5 |
| 1 MiB | 21.3 | 13.0 |
| 8 MiB | 30.8 | 26.4 |
| 64 MiB | 136.6 | 123.5 |
| 128 MiB | 253.6 | 233.2 |
| 256 MiB | 507.6 | 466.3 |

From 64 MiB, a two-shot launch has 512 blocks, and each block does two
barriers. The counter barrier costs less with many blocks (see "Barriers"),
and the two-shot kernel stays at 32 registers, so all 512 blocks fit on the
GPU at one time.

### Performance of the exchange collectives

Two GB200 GPUs, NCCL 2.32.6, bf16, CUDA graphs, time for each call in us
(`bench_exchange.py --nccl`). The bytes are the larger tensor. "Before" is
the code before the counter barrier, the data signals, the two steps and the
two chunks of the copy engine. The runs of the old and the new code
alternated in one job, and each value is the median of 6 runs.

| Op         | Bytes   | Before | After | NCCL  |
|------------|---------|--------|-------|-------|
| all_gather | 64 KiB  | 17.1   | 10.2  | 14.2  |
| all_gather | 1 MiB   | 21.9   | 15.0  | 16.5  |
| all_gather | 16 MiB  | 34.1   | 29.5  | 41.7  |
| all_gather | 64 MiB  | 90.0   | 78.7  | 96.9  |
| all_gather | 128 MiB | 150.4  | 136.8 | 173.0 |
| all_gather | 256 MiB | 260.4  | 246.1 | 320.2 |
| all_to_all | 64 KiB  | 17.4   | 10.2  | 15.1  |
| all_to_all | 1 MiB   | 21.9   | 14.8  | 18.7  |
| all_to_all | 16 MiB  | 35.6   | 29.4  | 50.0  |
| all_to_all | 64 MiB  | 95.5   | 81.1  | 125.7 |
| all_to_all | 128 MiB | 164.6  | 139.3 | 221.9 |
| all_to_all | 256 MiB | 289.0  | 280.9 | 414.8 |
| broadcast  | 64 KiB  | 16.6   | 10.9  | 10.8  |
| broadcast  | 1 MiB   | 20.9   | 15.7  | 13.8  |
| broadcast  | 16 MiB  | 46.0   | 43.0  | 41.0  |
| broadcast  | 64 MiB  | 140.5  | 121.3 | 114.1 |
| broadcast  | 128 MiB | 237.9  | 216.1 | 214.8 |
| broadcast  | 256 MiB | 406.5  | 402.2 | 405.0 |
| gather     | 64 KiB  | 16.6   | 10.1  | 12.1  |
| gather     | 1 MiB   | 20.4   | 14.5  | 14.0  |
| gather     | 16 MiB  | 30.9   | 27.6  | 28.6  |
| gather     | 64 MiB  | 80.8   | 70.6  | 78.9  |
| gather     | 128 MiB | 140.1  | 121.3 | 143.6 |
| gather     | 256 MiB | 234.0  | 213.6 | 274.1 |
| scatter    | 64 KiB  | 16.5   | 10.6  | 11.1  |
| scatter    | 1 MiB   | 22.1   | 14.9  | 12.6  |
| scatter    | 16 MiB  | 33.5   | 28.4  | 27.6  |
| scatter    | 64 MiB  | 86.3   | 75.3  | 77.8  |
| scatter    | 128 MiB | 155.3  | 126.4 | 145.9 |
| scatter    | 256 MiB | 244.6  | 239.2 | 279.9 |

NCCL is still faster for small scatters (14.9 us and 12.6 us at 1 MiB), for
small broadcasts and gathers, and for broadcasts from 64 MiB to 96 MiB
(121.3 us and 114.1 us at 64 MiB). In a small scatter, the root of the next
call waits for barrier 1 of the receiver, because the next call writes the
same IN region. A different IN
region for each call needs state on the device, and pyccl does not have it. In
a broadcast of 64 MiB, the receiver copies the second step after the root
writes it, and more steps were slower (see "Exchange collectives").

### Two-shot block count

The number of blocks of a two-shot launch depends on its size:

| Launch size | Blocks | Reason |
|---|---|---|
| less than 64 MiB | at most 128 | Each block does its own barriers. More blocks make the barriers slower than the copies. |
| 64 MiB or more | at most 512 | More blocks give more memory requests in flight on NVLink. |

A launch moves at most `scratch_bytes / 2` bytes. Thus the 512-block launches
need a scratch buffer of 128 MiB or more. With a scratch buffer of 64 MiB, two-shot
gives about 420 GB/s from 64 MiB, and NCCL is faster. The selection uses the
two-shot with warp specialization for a launch of `TWO_SHOT_WS_MIN_BYTES` or
more, so a launch of 512 blocks occurs only when the algorithm is two-shot.

The two-shot with warp specialization uses at most 148 blocks of 1024 threads,
one block for each SM. A block uses 62 registers for each thread with 2 ranks,
so only one block fits on an SM. With 8 ranks it uses 64 registers and puts 120
bytes on the stack. Two blocks of 512 threads on each SM (296 blocks) made a
128 MiB launch take 246 us in place of 230 us. The selection threshold comes
from two GPUs. It is not measured with more GPUs.

### What did not work

A pipelined two-shot, in which each block pushes sub-chunk `c + 1` while it
waits for the data of sub-chunk `c`, was slower: 280 GB/s at 256 MiB, and
slower for each sub-chunk that we added. The same threads do the push, the
reduce and the copy, so the steps of one block do not overlap. Each sub-chunk
adds two barriers, and the system-scope fence in each barrier waits for all
NVLink writes of the block. An overlap needs different warps (or the copy
engines) for the different steps at the same time.

These versions of the two-shot with warp specialization were slower (128 MiB,
two GB200, each in one command with the same kernel without the change):

- No signal warp (16 reduce warps): after each chunk, one thread of the push
  warps and of the reduce warps ran the fence and wrote the flags, and the
  other warps of the role waited for it at the next barrier. With chunks of 1024, 2048 and 4096
  vectors, the launch took 404 us, 243 us and 224 us. With the signal warp it
  took 225 us, 219 us and 215 us.
- A push that waits until the copy warps of its block are at most `D` chunks
  behind: 395 us for `D = 1`, 325 us for `D = 2`, 291 us for `D = 4` and 237 us
  for `D = 8`, against 230 us with no wait. A count goes from the push of a
  rank to the copy of the same rank through the reduce of the peer and two
  fences. Under load this took about 40 us, so a small `D` stops the push for
  most of the time.
- 4 copy warps with one load in flight for each thread: 258 us to 270 us. The
  copy warps did not keep up with the data from the peer.

## Host path

A call costs about 5 us of host time. These decisions keep it low:

- Kernels compile with TVM-FFI (`_jit.compile_and_load`). A launch takes plain
  Python integers. The default CuTe DSL launch path packs each argument with
  ctypes and costs about 100 us.
- A kernel loads at its first use (see "Kernel loading"). `compile_and_load`
  launches it one time with a negative count, and the kernel returns at once.
  This loads the module. CuTe DSL loads a module at the first launch, and a load
  can wait for a kernel that spins.
- `StreamOrder` orders calls on different streams. It records an event only
  when the stream changes, on the previous stream. A capture has its own state.
  It orders the calls when they are enqueued, not when a CUDA graph replays.
  The default stream has the handle 0, so the state starts with -1. Before,
  the state started with 0: the first call on the default stream did not
  record the stream, and a later call on another stream did not wait for it.
- The launch uses pointers, not tensor views.

## Between nodes

`MultiNodeCommunicator` (`_multinode.py`) has the same methods as
`Communicator`. On one node, it sends each call to a `Communicator`. On more
than one node, it uses two levels:

- Inside a node, it uses a `Communicator` on NVLink.
- Between nodes, it uses one RDMA transport for each rail. A rail is the set of
  ranks with the same local index.

The ranks find their node from the host name. The variable `PYCCL_NODE` sets a
different node name. The tests use it to make each GPU a node on one host. The
nodes are in the order of their smallest rank.

The two levels need the same number of ranks on each node. If the nodes have
different numbers of ranks, pyccl logs a warning and makes each rank a node of
its own. Then all transfers use the network, also between two GPUs of one host.
This is slower, but the results follow the same contract. A shrink after the
failure of one GPU gives such a layout.

### The transport

`net/_transport.py` opens the RDMA devices near the GPU and creates RC queue
pairs to each peer node with the rdma4py verbs bindings. Setup is on the host.
After setup, only the GPU uses the queues:

- The mlx5 send, receive and completion queues are in host memory. They are
  mapped into the GPU with `cuMemHostRegister`.
- The doorbell register is mapped into the GPU with `cuMemHostRegister` and
  `CU_MEMHOSTREGISTER_IOMEMORY`. The GPU rings the doorbell. No CPU thread
  is in the data path.
- One device buffer holds all the network areas. It comes from the CUDA VMM
  API and is registered with dma-buf, so the allocator settings have no
  effect on it.

The kernels in `algorithms/net.py` write the work requests, ring the doorbell
and poll the completions (`device/mlx5.py`). A zero-length write has no data
segment, because mlx5 reads a byte count of 0 as 2 GiB.

Two rules come from the hardware:

- Do not use the order of RDMA writes. The network can put a write in memory
  before an earlier write, so a flag write after the data is not a signal.
  pyccl uses two safe signals. An LL word holds 4 bytes of data and a 4-byte
  call number in one 8-byte write. An RDMA write with immediate makes a
  receive completion after all the data of the write is in memory.
- Register the buffer with `IBV_ACCESS_RELAXED_ORDERING`. Without it, on GB200
  the NIC writes into GPU memory wait for each other. The RoCE receive buffer
  is small and has no flow control, so it overflows and drops packets. A lost
  last packet causes a retransmit timeout of some milliseconds. The counter
  `rx_prio0_buf_discard` (`ethtool -S`) shows the drops.

### All-reduce between nodes

An all-reduce on more than one node has three steps:

1. A reduce-scatter inside the node. The local op is `SUM` for `AVG` and
   `PREMUL_SUM`.
2. An all-reduce on the rail, between the nodes.
3. An all-gather inside the node.

The rail all-reduce uses an LL kernel for 256 KiB or less. Above that, it uses
one pipelined kernel. Each CTA owns one queue pair to each peer node. For its
part of each window, the CTA copies the data into the send area, does the
reduce-scatter, reduces, and does the all-gather. Each transfer ends with an
RDMA write with immediate.

The setting `net_lag` (L) lets the reduce of a window start L windows after its
reduce-scatter. Each area has 2L + 2 slots. The receive completions on a queue
pair come in the order of the peer's writes. Thus a completion tells a rank
that the peer is done with an earlier slot, and the kernel needs no other
signals. The defaults are 4 MiB windows and a lag of 4. The test host pair has
a one-way latency of about 30 us, and these values keep the two NICs busy.
With 2 nodes, the buffer of each rail is 143 MiB (87 MiB with a lag of 2).

The copy and reduce loops load 4 vectors before they store. Each CTA does the
memory work of one queue pair, and with one load in flight a CTA moved only
about 30 GB/s.

From 64 MiB, the all-reduce splits the tensor into 2 to 4 parts of at least
32 MiB. The network all-reduce of a part runs on a second stream, at the same
time as the local reduce-scatter of the next part and the local all-gather of
the previous part. The streams use CUDA events, so the overlap also works in a
CUDA graph. Each part is an all-reduce of its own elements, so the parts do not
change the result.

Each level rounds one time: a node reduces in local rank order, then the nodes
reduce in node order. `testing.contract_levels` is the oracle for this rule.
The results are the same on all ranks.

### Other collectives between nodes

- `all_gather`, `reduce_scatter` and `broadcast` use the pipelined kernels in
  `algorithms/net_pipeline.py` on the rail, and the `Communicator` inside the
  node. `barrier` sends one zero-length write with immediate on each queue pair.
- Up to 64 KiB on the rail, these collectives use the LL all-reduce kernel,
  because the final credits of the pipelined kernels cost about 30 us. A
  reduce-scatter takes its part of an LL all-reduce; the order of the sums is
  the same. An all-gather or broadcast is an int32 LL sum of a buffer that has
  zeros outside the part of each node. The nonzero bytes of the nodes do not
  overlap, so the sum has no carries and copies the bytes exactly. In eager
  mode these extra small ops cost CPU time; with CUDA graphs they do not.
- When each node has a contiguous range of ranks (the torchrun order) and the
  large tensor has 32 MiB or more, the local step of `reduce_scatter` and
  `all_gather` is one local call for each node block. Otherwise the ranks copy
  the tensor into rail order first.
- `reduce` is an `all_reduce`. A rank that is not the root uses a copy, so its
  tensor does not change.
- `gather` and `scatter` send only the necessary data, and use all the rails
  of the root node. For `scatter`, the root first scatters in its node, so
  that local rank `l` has the parts of the ranks with local rank `l` on the
  other nodes. Then each rank of the root node sends these parts on its own
  rail, and each other rank receives its part directly into the output.
  `gather` does the same steps in the opposite order. Each rank of the root
  node uses one point-to-point link for each other node, and each other rank
  uses one link. The first `gather` or `scatter` with a root makes the links,
  so do it one time before a CUDA graph capture.
- From 64 MiB (`part_bytes`, default 32 MiB, times 2), `gather` and
  `scatter` split the elements of each rank into 2 to 4 parts, with the same
  cuts on all ranks. On the root node, the local scatter of a part runs at the
  same time as the network sends of the previous part, on a second stream.
  For `gather`, the network receives run first on the second stream, and the
  local gather of a part starts when its receives are done. CUDA events join
  the streams, so this also works in a CUDA graph.
- `reduce_scatter` and `all_gather` do not use parts. A version with 2 to 4
  parts, where the local step of one part ran at the same time as the network
  step of another part, was slower on 2x2. Each network step has a fixed cost
  of about 110 us, and each part pays it again.
- `batch_p2p` sends the transfers to other nodes on links (see the next
  section). The transfers between ranks on the same node use the
  `Communicator` at the same time.
- `all_to_all` is a `batch_p2p` with each peer and a copy of the own part.
- `all_to_allv` and `all_to_allv_list` send the parts for the ranks of the
  same node, and the own part, with one `all_to_allv_list` of the local
  `Communicator`. At the same time, they send the other parts on links, as
  `batch_p2p` does. Parts of 0 elements are not sent. With one rank on each
  node, the own part is a local copy.

The pipelined reduce-scatter and all-gather have the same windows, lag and
slots as the all-reduce, but no second phase. Thus they send a credit (a
zero-length write with immediate) after they use a window, and a rank writes a
slot again only after the credit for its last use. Both kernels end only after
they receive the last credits. Thus the next kernel cannot write into a slot
that a peer still reads. They use the send and receive areas of the
reduce-scatter phase, not the all-gather area, because a peer can still copy
from its all-gather area after the all-reduce kernel of this rank ends.

The exchange kernel that these collectives used before had no credits. A rank
could write the next chunk into a peer area while the peer still reduced the
previous chunk. A full test run found this race one time.

### Send and receive between nodes

A link connects two ranks on different nodes directly. The two ranks can be on
different rails, because the test fabric routes between rails at full speed.
A rank makes a link at its first transfer with that peer. The two ranks make
their links in the order of the peer rank, so two ranks never wait for each
other in a cycle. A link cannot start in a CUDA graph capture. Do one transfer
with each peer before the capture.

Each link has 8 queue pairs for each NIC and direction (`p2p_qps_per_nic`).
Each direction uses its own queue pairs, so that a receive completion is always
of one type. The link buffer has a send area and a receive area. Each area has
4 slots of 4 MiB (`p2p_chunk_bytes`), so each peer uses 32 MiB of device memory.
These are the defaults for up to 12 network peers. With more peers, the link
plan makes them smaller (see "Cost of the links").

The kernel `algorithms/net_p2p.py` does up to 4 sends and up to 4 receives
(`SIDES`) in one launch. Each queue pair is a lane. The kernel has one CTA for
each lane of the sends and one CTA for each lane of the receives. Thus a CTA
moves its lane of all the sends, or of all the receives, of the launch:

1. The sender waits until fewer than 4 windows are not yet freed. Then it
   copies its part of the window into a free slot of the send area.
2. The sender writes the part into the same slot of the peer's receive area
   with an RDMA write with immediate.
3. The receiver waits for the receive completion and copies the part into the
   tensor.
4. The receiver sends a zero-length write with immediate back on the same
   queue pair. This credit tells the sender that the slot is free in both
   areas.

A CTA does the windows in order. In window `w`, it does the transfers in the
order of the launch. The send of window `w` waits only for the credit of
window `w - 4` of the same transfer. The receive of window `w` waits only for
the data of window `w`. Thus when all ranks completed all windows before `w`,
all sends of window `w` can complete, and then all receives of window `w`. By
induction, the launch completes. A CTA that does all windows of one transfer
before the next transfer can deadlock: in a ring where each rank sends to the
next two ranks, each sender waits for a credit that its receiver cannot send.

The copy unit of each transfer (16, 8, 4, 2 or 1 bytes, from its size) is an
argument of the kernel. Thus one kernel does all transfers, and a new size
never needs a new kernel in a CUDA graph capture.

The window counts stay in the link state between calls. Thus a send ends when
its last window is in the network, and the next call can start at once.

`batch_p2p` puts the transfers to other nodes in rounds. The key of a transfer
is `(j, d // 4)`. `j` counts the earlier transfers of the batch with the same
peer in the same direction. `d` is the distance from the sender to the
receiver in node and local rank. Both ranks of a transfer find the same key. A
round has at most 4 sends and 4 receives, each with a different peer, and the
ranks run the rounds in the order of the keys. A round can wait only for
rounds with smaller keys, thus the batch cannot deadlock. In an all-to-all on
2 nodes of 2 GPUs, each rank has 2 network peers, so all network transfers are
in one round.

When a batch also has transfers in the node, the network kernels run on the
network stream, and the `Communicator` transfers run on the current stream at
the same time. `all_to_all` also copies the own part on the current stream
while the network kernels run. The network stream first waits for the current
stream, and at the end the current stream waits for the network stream. CUDA
events join the streams, so this also works in a CUDA graph.

pyccl does no zero-copy transfer between nodes. A send from a window could
post the RDMA writes directly from the window, with no stage copy. But then the
source can change only after the network acknowledges the writes, so the send
must wait for its send completions. A staged send ends when its last window is
in the network. A receive into a window needs the address of the receive
tensor at the sender, thus one more message before the data, which costs one
network latency (about 30 us). A probe kernel measured the limits on 1x1
(CUDA graphs, time for each call in us). "No copies" skips both stage copies
and sends wrong data, so it is the best case of any zero-copy protocol.
"Window send" skips the send copy and waits for the send completions.

| Bytes | Exchange staged | Exchange no copies | Exchange window send | Send stream staged | Send stream no copies | Send stream window send |
|---|---|---|---|---|---|---|
| 1 MiB | 79 | 74 | 94 | 23 | 22 | 94 |
| 16 MiB | 244 | 235 | 253 | 172 | 170 | 251 |
| 256 MiB | 2832 | 2818 | 2840 | 2757 | 2752 | 2834 |

The stage copies overlap with the network, so they cost at most 9 us. The wait
for the send completions costs more. In a stream of sends, the staged sends
overlap, and the window sends do not.

`close` (and the backend `shutdown`) waits until the network acknowledges all
writes and credits, then waits for all ranks, then destroys the queue pairs.

### Settings

| Setting | Use |
|---|---|
| `PYCCL_NODE` | The node name. The default is the host name. |
| `PYCCL_NET_DEVICES`, then `NCCL_IB_HCA` | The RDMA devices to use or not use. |
| `PYCCL_NET_TC`, then `NCCL_IB_TC` | The traffic class of the queue pairs. |
| `PYCCL_NET_GID_INDEX`, then `NCCL_IB_GID_INDEX` | The GID index. The default is the RoCE v2 GID that is not link-local. |
| `PYCCL_NET_QPS_PER_NIC` | The queue pairs for each NIC and peer node. |
| `net_chunk_bytes`, `net_lag`, `ll_bytes` | Arguments of `MultiNodeCommunicator` for the collectives. |
| `p2p_chunk_bytes`, `p2p_qps_per_nic` | Arguments of `MultiNodeCommunicator` for the links. The default comes from the link plan. |
| `link_qps`, `link_bytes` | Arguments of `MultiNodeCommunicator`: the budgets of the link plan for each rank (default 512 queue pairs and 512 MiB). |
| `part_bytes` | Argument of `MultiNodeCommunicator`: the minimum size of a part of `all_reduce`, `gather` and `scatter` (default 32 MiB). |
| `signals`, `rma_qps_per_nic` | Arguments of `MultiNodeCommunicator` for the one-sided calls: the signal indices (default 64) and the queue pairs for each NIC and network peer (1 to 16, default from the link plan). |

pyccl reads the NCCL names from the environment and then from
`/etc/nccl.conf`. The c10d backend takes the arguments in
`PycclBackend.Options` (see "Backend options").

### Tests between nodes

- `test_multinode.py` runs the network path on one host, with each GPU as a
  node.
- `tools/pyccl/multinode_check.py` runs with torchrun on more than one host.
  It compares each collective with `testing.contract_levels` and checks that
  all ranks have the same result. It also checks `gather` and `scatter` with
  each root, `all_to_all`, random `batch_p2p` sets, `all_to_allv` with random
  split sizes, and an `all_to_all` and an `all_to_allv` in a CUDA graph. With `--interleave`, rank `r` of node `m` gets the label
  `r * nodes + m`, so that no node has a contiguous range of ranks.
- `tools/pyccl/multinode_training.py` trains a model with DDP and with FSDP2 on
  pyccl and on NCCL, with torchrun on more than one host.
- `benchmarks/comms/pyccl/bench_multinode.py` compares the time of
  `all_reduce`, `reduce_scatter`, `all_gather`, `all_to_all`, a skewed
  `all_to_allv` and a send and receive (`--op`) with NCCL.
- A unit test simulates the rounds of random transfer sets and checks that no
  rank waits forever.
- `test_net_p2p_with_many_network_peers` runs four ranks on two GPUs, each rank
  a node, so that a round has more than one send and more than one receive.
  Two ranks on one GPU share it in time slices, so this test is slow but it
  finds deadlocks and wrong slots.

Measured between 2 hosts with GB200 (bf16, CUDA graphs, time in us):

All-reduce:

| Bytes | 1x1 pyccl | 1x1 NCCL | 2x2 pyccl | 2x2 NCCL |
|---|---|---|---|---|
| 4 KiB | 45 | 100 | 67 | 138 |
| 1 MiB | 117 | 288 | 152 | 191 |
| 16 MiB | 236 | 327 | 245 | 300 |
| 64 MiB | 757 | 980 | 614 | 710 |
| 256 MiB | 2825 | 3401 | 1995 | 2251 |

Reduce-scatter and all-gather (the bytes are the larger tensor):

| Bytes | RS 1x1 pyccl | NCCL | RS 2x2 pyccl | NCCL | AG 1x1 pyccl | NCCL | AG 2x2 pyccl | NCCL |
|---|---|---|---|---|---|---|---|---|
| 4 KiB | 45 | 65 | 57 | 97 | 49 | 65 | 61 | 97 |
| 1 MiB | 93 | 162 | 117 | 132 | 94 | 164 | 114 | 133 |
| 16 MiB | 179 | 195 | 193 | 249 | 192 | 269 | 180 | 251 |
| 64 MiB | 447 | 610 | 388 | 421 | 472 | 831 | 384 | 412 |
| 256 MiB | 1560 | 2112 | 1256 | 1202 | 1629 | 3056 | 1251 | 1265 |

The 2x2 reduce-scatter and all-gather in parts, with the overlap of the
local and network steps, took 452 us and 451 us at 64 MiB, and 1345 us and
1284 us at 256 MiB. So pyccl does not use parts for them.

Gather and scatter between nodes (bf16, CUDA graphs, time in us; the bytes are
the larger tensor; root 0):

| Bytes | gather 2x2 pyccl | NCCL | scatter 2x2 pyccl | NCCL |
|---|---|---|---|---|
| 16 MiB | 54 | 192 | 51 | 121 |
| 64 MiB | 182 | 482 | 175 | 263 |
| 256 MiB | 738 | 1541 | 765 | 811 |

Send and receive with a peer on the other host (each rank sends and receives
the given bytes), and `all_to_all` (bf16, CUDA graphs, time in us):

| Bytes | 1x1 send/recv pyccl | NCCL | 1x1 all_to_all pyccl | NCCL | 2x2 all_to_all pyccl | NCCL |
|---|---|---|---|---|---|---|
| 4 KiB | 51 | 107 | 50 | 99 | 62 | 129 |
| 1 MiB | 79 | 131 | 67 | 121 | 78 | 155 |
| 16 MiB | 244 | 429 | 158 | 263 | 177 | 265 |
| 64 MiB | 764 | 1553 | 422 | 828 | 455 | 602 |
| 256 MiB | 2832 | 5998 | 1470 | 3071 | 1546 | 1755 |

`batch_p2p` with random transfers (`bench_multinode.py --op batch_p2p`: 2 x W
transfers of `bytes / W`, each between a random pair of ranks; NCCL with
`batch_isend_irecv`; bf16, CUDA graphs, time in us):

| Bytes | 1x1 pyccl | NCCL | 2x2 pyccl | NCCL |
|---|---|---|---|---|
| 4 KiB | 99 | 191 | 102 | 137 |
| 1 MiB | 135 | 236 | 134 | 216 |
| 16 MiB | 409 | 743 | 182 | 440 |
| 64 MiB | 844 | 1635 | 694 | 981 |
| 256 MiB | 2901 | 6089 | 2183 | 2118 |

A send and receive of 256 MiB moves 94 GB/s in each direction on the two NICs.

The effect of the link plan (`bench_multinode.py --graph --against QPS BYTES`,
which runs the two communicators in turns and gives the best of 3 rounds).
"Default" is the default plan of these hosts: 8 queue pairs for each NIC and
direction and 4 MiB chunks, the same values as before the plan. "Minimum" is
the plan of 120 or more peers: 1 queue pair for each NIC and direction and
512 KiB chunks (`--against 8 4194304` on 1x1, `--against 16 8388608` on 2x2).
Time in us:

| Bytes | 1x1 send/recv default | minimum | 1x1 all_to_all default | minimum | 2x2 send/recv default | minimum | 2x2 all_to_all default | minimum |
|---|---|---|---|---|---|---|---|---|
| 4 KiB | 51 | 48 | 49 | 46 | 51 | 48 | 61 | 57 |
| 1 MiB | 76 | 88 | 68 | 77 | 77 | 89 | 77 | 85 |
| 16 MiB | 242 | 829 | 157 | 418 | 245 | 828 | 175 | 290 |
| 256 MiB | 2834 | 13180 | 1463 | 6677 | 2835 | 13280 | 1517 | 3752 |

With the default plan, the times are the same as in the table above. The
minimum plan has 2 lanes in each direction in place of 16, so one large
transfer moves about 20 GB/s in place of 94 GB/s. Small transfers cost the
same. In a 2x2 `all_to_all`, the transfers to the two ranks of the other host
move at the same time, so the minimum plan adds less time there (256 MiB:
3752 us with the minimum plan, 1517 us with the default plan).

`all_to_allv` on 2x2 hosts, with 13/16 of the input of each rank to rank 0
and 1/16 to each other rank (bf16, CUDA graphs, time in us; the bytes are the
input of each rank):

| Bytes | pyccl | NCCL |
|---|---|---|
| 1 MiB | 79 | 162 |
| 4 MiB | 118 | 201 |
| 16 MiB | 287 | 398 |
| 64 MiB | 1126 | 1287 |
| 256 MiB | 4482 | 4813 |

The network parts take most of the time. They use the links of `batch_p2p`:
rank 0 receives from the two ranks of the other host at the same time, and
the parts on the node move at the same time as the network parts.

## The c10d backend

`torchpyimpl/distributed/backends/pyccl` is a c10d backend with the name
`pyccl`. The package registers it with the entry point
`torch.distributed.backends`, so you do not import it:

```python
torch.cuda.set_device(local_rank)
dist.init_process_group("pyccl", device_id=torch.device("cuda", local_rank))
```

Each process group gets its own `MultiNodeCommunicator`. On one node, it is a
`Communicator`. The backend maps the c10d calls to the communicator:

| c10d call | pyccl |
|---|---|
| `all_reduce`, `reduce`, `broadcast` | the same collective |
| `all_gather_single`, `reduce_scatter_single`, `gather_single` | the same collective |
| `all_gather`, `gather`, `reduce_scatter`, `scatter` with lists | the collective on a flat buffer, and a copy to or from the list |
| `all_gather` with parts of different sizes | `batch_p2p` |
| `all_to_all_single` with equal parts | `all_to_all` |
| `all_to_all_single` with split sizes | `all_to_allv`. The split sizes count rows, so the backend multiplies them by the elements of a row |
| `all_to_all` with lists | `all_to_allv_list` on byte views of the tensors, so the tensors can have different dtypes |
| `send`, `recv`, `batch_isend_irecv` | `batch_p2p`. In a coalescing window, the backend keeps the transfers and starts them at `end_coalescing` |
| `recv` and `irecv` with no source (`recv_anysource`) | `recv_any`, see "Receive from any source" |
| `barrier` | `barrier`, and the host waits for it |

- A bool reduction uses `MAX` (for `SUM` and `MAX`) or `MIN` (for `PRODUCT`
  and `MIN`) on the bytes. A complex reduction uses the real view.
- `PREMUL_SUM` takes a Python float or a tensor. A tensor factor needs a read
  from the device, so it cannot occur in a CUDA graph capture.
- An op with `async_op=True` runs on an internal stream that waits for the
  current stream. `Work.wait()` makes the current stream wait for the op.
- A watchdog thread reads the status record each 100 ms. After a kernel
  failure, it logs the `PycclError` and stops the process with `os.abort()`.
  This is the same as the default of `ProcessGroupNCCL`. Set
  `PYCCL_ASYNC_ERROR_HANDLING=0` to keep the process. Then the next call
  raises the `PycclError`.
- `abort()` (for example from `_abort_process_group`) stops the watchdog and
  the waiting kernels. It does not free the resources, because another
  process group can still use the GPU. `shutdown()` frees them.
- The backend has the method names of the torch 2.17 nightly
  (`all_gather_single`, `reduce_scatter_single`, `all_to_all_single`) and also
  the older names.

The tests compare each c10d call with the numerics contract, and train a small
model with DDP and with FSDP2 on pyccl and on NCCL. They run on one node and on
two nodes (each GPU as a node). After eight AdamW steps, the parameters are
equal bit for bit. Between 2 hosts with 2 GPUs each, the order of the sums is
different from NCCL, and the parameters differ by at most 5.2e-7 (DDP) and
4.3e-7 (FSDP2).

### Backend options

```python
from torchpyimpl.distributed.backends.pyccl import PycclBackend

options = PycclBackend.Options(scratch_bytes=64 << 20, net_lag=2)
dist.init_process_group("pyccl", device_id=device, pg_options=options)
```

`PycclBackend.Options` (also `PycclOptions`) is a subclass of
`Backend.Options`. It holds the settings of the communicator. The section
"Settings" tells what each setting does.

| Field | Default | Valid values |
|---|---|---|
| `scratch_bytes` | 256 MiB | 32 to 1 GiB. The communicator also needs `32 * world_size` or more |
| `net_chunk_bytes` | 4 MiB | 1 or more |
| `net_lag` | 4 | 1 or more |
| `ll_bytes` | 256 KiB | a multiple of 16, 16 or more |
| `p2p_chunk_bytes` | 4 MiB | 1 or more |
| `p2p_qps_per_nic` | 8 | 1 or more |
| `part_bytes` | 32 MiB | 1 or more |
| `signals` | 64 | 1 or more |
| `rma_qps_per_nic` | 4 | 1 to 16 |
| `node` | `None` | a node name. `None` uses `PYCCL_NODE` or the host name |

- A bad value raises `TypeError` or `ValueError` with the name of the field.
  The constructor checks the values. The backend checks them again when a
  group uses the options, because a field can change after the constructor.
- All ranks of a group must give the same settings. Only `node` can be
  different. Before the backend makes the communicator, the ranks compare
  their settings through the store. If a value is different, all ranks raise
  the same `ValueError`, for example "scratch_bytes by rank: [1048576,
  2097152]". Without this check, two ranks with a different `net_lag` would
  use different layouts of the network buffer.
- The timeout comes from the `timeout` argument of `init_process_group`,
  `new_group` and `split_group`, as for NCCL. The backend writes it to
  `options._timeout`. The communicator uses it as the deadline of each spin.
- `backend.options` gives the options of the group. It is a copy of the
  given options, with `_timeout`, `group_name` and `global_ranks_in_group`.

The options of a new group come from these sources:

| Call | Options of the new group |
|---|---|
| `init_process_group(pg_options=o)` | `o` |
| `split_group(parent, ..., pg_options=o)` | `o`. All fields come from `o`, not from the parent |
| `split_group(parent, ...)` | the options of the parent. c10d gives the backend a copy of `parent.options` |
| `new_group(ranks, pg_options=o)` | `o` |
| `new_group(ranks)` after `init_process_group(device_id=...)` | the options of the default group, as for a split |
| `new_group(ranks)` with no device | the defaults |
| `merge_remote_group(store, size)` | the options of the group that calls it |
| `shrink_group(..., pg_options=o)` | the options of the parent. `o` must have the same settings, else `ValueError` |

A plain `Backend.Options` has no pyccl fields, so it counts as no options.
Other types, for example `ProcessGroupNCCL.Options`, raise `TypeError`.
`MultiNodeCommunicator.shrink` makes the new communicator with the settings
of its parent. Thus a shrink cannot change the settings.

### Receive from any source

```python
source = dist.recv(tensor)
work = dist.irecv(tensor)
work.wait()
source = work._source_rank()
```

NCCL has no receive from any source. pyccl has one when all ranks of the
group are on one node: `Communicator.recv_any(tensor)` and
`MultiNodeCommunicator.recv_any(tensor)` give the source rank. The c10d call
`recv_anysource` uses it. The sender uses a usual `send`.

A send writes its first chunk into IN region `rank` of the receiver and sets
`READY` for each block. It does this before the receiver does a step (see
"Send and receive"). The receive from any source uses this:

1. It waits on the host until the earlier calls of the communicator on this
   rank are complete. The stream order makes the current stream wait for
   the previous stream, so a synchronization of the current stream is
   sufficient. After it, no earlier receive of this rank can take a `READY`
   flag.
2. It reads the `READY` flags of block 0 from all peers to the host, on the
   side stream, each 100 us (`ANY_SOURCE_POLL_S`). A set flag shows a
   pending send: a send that wrote its first chunk, and that no receive took.
3. It selects one pending sender with the matching rule.
4. It enqueues a usual `recv(tensor, source)` and gives the source rank.

The matching rule: the receive takes the first pending sender after the
source of the previous receive from any source, in cyclic rank order. The
first receive starts after the rank itself. Thus if ranks 1, 2 and 3 always
have a send pending, rank 0 gets 1, 2, 3, 1, 2, 3. A fast sender cannot
block the other senders.

These are the limits:

- All ranks of the group must be on one node. With more nodes, `recv_any`
  raises `NotImplementedError`. A network send writes into a link, and a
  link starts only when both ranks make it. A receiver that does not know
  the source cannot make the link.
- The host waits, first for the earlier calls and then for a send. Thus
  `irecv` with no source also blocks the host. The host step cannot occur in
  a CUDA graph capture, and pyccl raises `RuntimeError` in a capture.
- The receive takes any pending send to this rank. This includes a send that
  the program sends for a later receive with a given source.
- The tensor must have the same bytes as the send, as for `recv`. A send of
  0 bytes starts no kernel, so a receive of 0 bytes raises `ValueError`.
- c10d tags have no effect, as for the other point-to-point calls.
- If an earlier call needs a later host step of the same process, the wait
  for the earlier calls cannot end. The kernel deadline stops it.

The poll has the deadline of the communicator (`timeout`). After the
deadline, it raises `PycclError`, for example "rank 0: waited 2 s for a send
from any rank". No kernel started, so the communicator can do more work. The
poll also reads the status record. After `abort()` or a kernel failure, it
raises the `PycclError` of the communicator. The poll writes nothing to a
peer, so it cannot change the data of a sender.

### Windows and symmetric memory in c10d

c10d has a one-sided API: `dist._new_window(tensor, group)` gives a `Window`
with `put`, `signal` and `wait_signal`. `Window` is a C++ class with no Python
constructor and no Python trampoline. Thus `ProcessGroup.new_window` cannot
give a window of a Python backend: pybind cannot convert the Python object
to the C++ type. For pyccl, `dist._supports_window(group)` is `False`, and
`dist._new_window` raises "Backend pyccl does not support new_window".
`PycclBackend` has no `new_window` method. With one, c10d would call it,
register the window on all ranks, and then fail.

The backend package gives the same interface:

```python
from torchpyimpl.distributed.backends.pyccl import new_window

backend = group._get_backend(device)
buf = backend.allocate_tensor(numel, dtype=torch.bfloat16, device=device)
win = new_window(buf, group)
win.put(src, dst_rank, offset_nelems, async_op=False)
win.wait_signal(peer_rank, async_op=False)
```

| c10d | pyccl |
|---|---|
| `Backend.supports_tensor_alloc(device)` | `True` for the device of the group |
| `Backend.allocate_tensor(size, dtype=, device=)` | `symm_mem.empty`: a tensor in symmetric memory. It is not a window |
| `new_window(tensor=None, group=None)` (pyccl) | a `PycclWindow`. With a tensor, it calls `tensor_register` |
| `Window.tensor_register(tensor, owning=True)` | `register_window`. Collective. The window always keeps the tensor |
| `Window.tensor_deregister()` | `deregister_window`. Collective |
| `Window.put(tensor, dst_rank, target_offset_nelems, async_op, opts)` | `put_signal(tensor, dst_rank, window, target_offset_nelems * element_size, signal=0)` |
| `Window.signal(peer_rank, async_op, opts)` | `signal(peer_rank, 0)` |
| `Window.wait_signal(peer_rank, async_op, opts)` | `wait_signal([(peer_rank, 0, 1)])`: one put or signal of the peer |
| `Window.map_remote_tensor(rank)` | the window of a rank on the same node, through NVLink. A rank on a different node raises `ValueError` |
| `Window.get_attr(peer_rank)` | `WindowAccessType.UNIFIED` |

- The calls use signal index 0. Puts and signals of all windows of the group
  add to the same counter, as with NCCL. A program that also calls
  `communicator.put_signal(..., signal=0)` shares this counter.
- With `async_op=True`, the call runs on the internal stream of the backend,
  as for the collectives. `Work.wait()` makes the current stream wait.
- The tensor of `put` must have the dtype of the window. A put to a rank on a
  different node needs a source in a window of the group (see "Links and
  memory registration"). A put to the rank itself raises `ValueError`.
- The options of a call (`PutOptions`, `SignalOptions`,
  `WaitSignalOptions`) take no hints. Their timeout must be unset or equal
  to the timeout of the group, because the kernel deadline comes from the
  communicator. Else the call raises `ValueError`.
- FSDP2 calls `allocate_tensor` after
  `set_allocate_memory_from_process_group_for_comm(True)`. The buffers are
  then in symmetric memory, but they are not windows, so the collectives use
  the staged path. A tensor in a window can use the zero-copy exchange (see
  "Zero-copy exchange from a window").

## Groups

`split(color, key=0)` has the semantics of `ncclCommSplit`. All ranks of the
communicator must call it. The ranks with the same color get a new
communicator. Their new ranks are in the order of `key`, and then of the old
rank. A rank with the color `None` gets `None`. The ranks exchange the colors
and keys through the store, in one `multi_get` for each rank.

`shrink(exclude, abort=False)` has the semantics of `ncclCommShrink`. Only the
ranks that stay call it, so a failed rank does not have to take part. The ranks
keep their order. With `abort=True`, the communicator first stops its waiting
kernels, as `abort()` does. After the new communicator exists, the device is
idle, so the shrink also frees the old one. Use this when a peer failed.
Without it, the old communicator stays usable, also with the excluded ranks.

A new communicator gets its own scratch buffer, network transport and links.
It does not share them with its parent, so the two can run at the same time on
different streams. This is like `ncclCommSplit` with `splitShare=0`. It uses
the settings of its parent: the node name, the buffer sizes, the network
settings and the timeout. With `share=True`, the child uses the buffers of its
parent (see "Groups that share resources").

Each split uses a store prefix with a split counter of the parent. All ranks
call a split, so this counter has the same value on all ranks. A shrink uses a
separate counter and a hash of the list of ranks that stay. Thus a split after
a shrink without abort, and two shrinks that keep different ranks, use
different keys. A rank that gives a negative color gets an error. It first
writes "no color" to the store, so the other ranks do not wait for it.

The c10d backend supports these calls:

| c10d call | pyccl |
|---|---|
| `split_group(parent, split_ranks)` | `PycclBackend.split`, a new communicator for the ranks of this rank. The group rank is the position in the list, as in c10d |
| `new_group(ranks)` after `init_process_group(device_id=...)` | the same split. A rank out of the group does nothing (`perform_nocolor_split`) |
| `shrink_group(ranks_to_exclude, group, shrink_flags)` | `shrink`. `SHRINK_ABORT` stops the watchdog and the waiting kernels first |
| `ProcessGroup.merge_remote_group(store, size)` | `PycclBackend.merge`, a new communicator on the given store |

`merge_remote_group` is the c10d form of `ncclCommGrow`: processes that join
make a larger group with the processes that were in a group before.

The backend counts the calls of `split` on all ranks, also on the ranks out of
the new group, so `comm_split_count()` is the same on all ranks. The name of a
new communicator starts with the name of its parent. After a shrink of the
default group, c10d gives the new groups the old group names again. The
parent name is different, so the new communicators do not read the old store
keys. `split_group` and `merge_remote_group` give their timeout to the new
communicator. `merge` uses the store of the caller with a fixed name, so both
sides use the same keys.

With `SHRINK_DEFAULT`, c10d destroys the old group, and `close()` waits for all
its ranks, also the excluded ranks. Thus a dead rank needs `SHRINK_ABORT`.

For a shrink after a failure, set `PYCCL_ASYNC_ERROR_HANDLING=0`. Otherwise the
watchdog stops the process at the first kernel failure. The store must stay
available. Rank 0 of the default group usually has the `TCPStore` server, so a
failure of rank 0 stops the store too.

### Groups that share resources

`split(color, key, share=True)` makes a child that uses the buffers of its
parent. This is like `ncclCommSplit` with `splitShare=1`. A shared child
allocates no scratch buffer, no rail transport and no links, so many groups
use the memory of one communicator. All ranks of the parent must give the same
`share`. If not, all ranks get a `ValueError`.

```python
world = Communicator(store, rank, world_size, device)
pairs = world.split(rank // 2, share=True)
evens = world.split(rank % 2, share=True)
```

The parent and its shared children (and their shared children) are a family.
The first communicator of the family is the root.

| Item | Shared in the family | Reason |
|---|---|---|
| scratch buffer | yes, the buffer of the root | it is the large item (256 MiB by default) |
| flag area | no. Each member has its own flag area in a symmetric segment of 2 MiB | the flag index uses the world size and the rank. With its own flags, each flag has one meaning |
| `StreamOrder` | yes, one for the node level and one for the network level | the calls of the family run one after the other on each rank |
| status record | yes | one failure or `abort()` stops all members |
| rail transport | yes, if the child has the same rail in the same node order | the layout of the transport uses the node index and the number of nodes |
| point-to-point and one-sided links | yes, keyed by the ranks of the root | a link connects two processes and keeps its state between calls |
| windows and signal counters | no | they belong to one member |

#### The entry barrier

The scratch layout depends on the world size. Region `s` of each half is
written only by rank `s` of the communicator, and a region has
`scratch_bytes / 2 / world_size` bytes. A child has other ranks and other
regions in the same memory. Thus the rule of "The scratch layout" (a rank
writes a region only after the owner has read the previous data in it) does
not hold for the family. For example, rank 0 runs its child of one rank, and
the child uses the full IN half. Rank 1 starts the next all-reduce of the
parent and writes region 1 of the IN half of rank 0 before barrier 0. This
write changes the data of the child on rank 0. The test
`test_shared_parent_waits_for_the_child` makes this occur.

Thus a call of a shared communicator that writes to a peer before its first
barrier starts with an entry barrier on flag phase 6. These calls are the
two-shot all-reduce (also with warp specialization), `reduce`,
`reduce_scatter` and the exchange kernel. In `batch_p2p` and `all_to_allv`,
each receiver signals its senders, and each sender waits for the signals of
its receivers. A rank thus writes to a peer only after the peer
started the same call. On each rank, the calls of the family run one after the
other, so the peer completed all its earlier calls of the family. Two layouts
thus never overlap in time, and the child can use the full scratch buffer with
its own region size.

The other calls do not need the entry barrier. The one-shot all-reduce and the
copy engine exchanges write only to the own scratch before their first
barrier, and the peers read it only after a barrier. The zero-copy calls and
`barrier` do not use the scratch. The network kernels do not use the scratch
either: a link connects two ranks, and only members with the same rail share a
rail transport, so the calls on it are in the same order on all its ranks.

After the first shared split, the parent also uses the entry barrier, because
a child can run on a peer. A communicator with no shared split has no entry
barrier, and its calls cost the same as before.

#### The order of the calls

On each rank, the calls of the family run in the order that the host enqueued
them. The family has one `StreamOrder` for the node level and one for the
network level. When a call of any member uses a new stream, the new stream
waits for an event of the previous stream. Thus you can use the parent and a
child on different streams, but they do not run at the same time. Each pair
of ranks must make their calls of the family in the same order, as for the
calls of one communicator.

`StreamOrder` does not order the replay of a CUDA graph. Thus do not replay a
graph with calls of a member while calls of a member of the same family run
on a different stream. Do not replay two such graphs at the same time.

#### Status, abort and close

The family has one status record. A failure or an `abort()` of any member
stops all members, because the shared buffers and links are then in an
unknown state. The error tells the member that failed. After a failure, make a
new communicator. A child from a split without `share` has its own status
record and continues to work.

The shared resources of a `MultiNodeCommunicator` family stay until the last
member on the rank closes. `close()` of a member that is not the last one only
marks the member closed. Its windows close, and it frees nothing. The last
`close()` on a rank waits for the network, then waits until all ranks of the
root closed their last member, and then frees the rail transport, the links and
the memory regions of all windows. Thus you can close the parent and the
children in any order. Close all children: a child that is not closed keeps
the resources of the family. A `Communicator` frees its memory when Python
frees it, and a child keeps a reference to the buffer of its parent.

#### Shrink

`shrink(exclude, share=True)` makes a shared child only if the communicator
already uses the entry barrier: a shared child, or a communicator after a
shared split. The excluded ranks do not call `shrink`, so they cannot start to
use the entry barrier at that time. With `abort=True`, `share=True` gives an
error. The abort stops the status record of the family, and a shared child
uses that record.

#### Between nodes

A shared child of a `MultiNodeCommunicator` shares these items:

- The `Communicator` of its node is a shared child of the `Communicator` of the
  node of the parent.
- The rail transport, if the rail of each rank in the child is its rail in the
  parent, in the same node order. Then the layout, the node index and the order
  of the sums are the same. A split by local rank has this property. A split
  by node has one node and no rail transport.
- All links. The family keeps the links by the ranks of the root, so a child
  and its parent use the same link between two processes. The link plan of the
  root applies (see "Cost of the links").

If a rank of the child cannot share the rail transport, or if the child needs a
`Communicator` on the node and the parent has none, all ranks get a
`ValueError` that names the rank and the cause. The ranks exchange the cause
through the store before they allocate memory. For such a child, use
`share=False`.

#### Cost

Two GB200 GPUs, bf16, CUDA graphs, time in us
(`benchmarks/comms/pyccl/bench_share.py`). "Own" is a child from `split(0)`,
with its own buffer. "Shared" is a child from `split(0, share=True)`. The
script runs the two in turns and gives the best of 3 rounds.

| Call | Bytes | Own | Shared |
|---|---|---|---|
| all_reduce | 4 KiB | 8.9 | 9.0 |
| all_reduce | 256 KiB | 11.8 | 18.0 |
| all_reduce | 16 MiB | 41.9 | 45.9 |
| all_reduce | 256 MiB | 428 | 434 |
| all_gather | 4 KiB | 8.2 | 13.0 |
| all_gather | 16 MiB | 28.7 | 32.2 |
| all_gather | 256 MiB | 244 | 245 |
| reduce_scatter | 4 KiB | 8.4 | 13.6 |
| reduce_scatter | 256 MiB | 316 | 320 |
| send and receive | 4 KiB | 13.1 | 18.7 |
| send and receive | 16 MiB | 48.2 | 53.5 |
| send and receive | 256 MiB | 657 | 660 |

The entry barrier costs about 5 us for each call that has it. The one-shot
all-reduce (64 KiB or less) and the copy engine exchanges (from 192 MiB) have
no entry barrier and cost the same. The own child allocates 256 MiB of
symmetric memory, and the shared child allocates 2 MiB. Between nodes, a
shared child also allocates no rail transport (143 MiB with 2 nodes) and no
links. A `MultiNodeCommunicator` call that uses the `Communicator` of the node
two times (for example the local reduce-scatter and all-gather of an
all-reduce) has two entry barriers.

## Not yet in pyccl

- `all_to_allv` on the copy engine. Large parts use the SM kernel. A pull
  is possible: a sender stages part `q` in region `q` of its own scratch, and
  rank `q` pulls it, with `READY` and `DONE` for each pair.
- A check that the two ranks of a pair give the same part size to
  `all_to_allv`. As with `send` and `recv`, different sizes can give a
  timeout or wrong data.
- Links for many peers: the link plan limits the queue pairs and the memory,
  but each link still opens one device context and protection domain for each
  NIC. One context for each NIC and rank needs one registry of host mappings
  for all transports (see "Cost of the links").
- A dynamic assignment of chunks to blocks in the two-shot with warp
  specialization. The SMs do not get the same part of NVLink, so the blocks
  with a fixed set of chunks end at different times (see "What limits the
  two-shot with warp specialization"). A dynamic assignment needs a flag for
  each chunk, not for each block.
- More than one CTA (lane) for each queue pair of a point-to-point link. A small
  link plan then keeps the bandwidth of one large transfer.
- Zero-copy between nodes. Only `Communicator` reads a window directly.
  Between nodes, a zero-copy send or receive is slower than the stage copies
  (see "Send and receive between nodes").
- A receive from any source between nodes, and in a CUDA graph capture. A
  network receive with no source needs links to all peers before the
  first send.
- Backend: `shrink_group` with settings that are different from the parent.
- `dist._new_window` for pyccl. c10d has no Python trampoline for `Window`, so
  a Python backend cannot give a window to `ProcessGroup.new_window`. Use
  `new_window` of the pyccl backend package.
- Shared groups: a child with a subset of the nodes of its parent, or with
  other rail peers, cannot share the rail transport, because the transport
  layout uses the node index and the number of nodes. `shrink` with `abort`
  cannot share. The c10d backend has no option for `share`.
- One-sided calls between nodes: a small put takes one round trip more than
  `send`, because the signal is a fetch-add. A put needs a source tensor in a
  window. Each network peer gets its own link (see "Cost of the links").
- A host-side timeout for the setup of a point-to-point link. The setup uses
  the store, and waits until the store timeout if the peer is not there.
