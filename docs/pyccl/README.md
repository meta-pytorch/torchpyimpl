# pyccl

pyccl is a collective communication library in Python. It uses torchpyimpl
symmetric memory, cuda-python and CuTe DSL. It does not use NCCL. A c10d backend
on pyccl will be in `torchpyimpl/distributed/backends/pyccl`.

This page is for maintainers. It gives the design and the reasons for it.
[verification.md](verification.md) tells how we show that pyccl is correct.

## Layout

```
torchpyimpl/distributed/comms/pyccl/
  __init__.py          Communicator
  _communicator.py     setup, algorithm selection, host launch path
  _streams.py          the order of calls across streams
  _jit.py              compile a kernel with TVM-FFI and load it
  algorithms/
    _common.py         dtypes, vector access, launch constants
    one_shot.py        one-shot all-reduce kernel
    two_shot.py        two-shot all-reduce kernel
  device/
    sync.py            flags, block barrier, deadlines
  testing/             the numerics oracle and the input patterns
```

## The Communicator

```python
store = dist.TCPStore(host, port, world_size, is_master=(rank == 0))
comm = Communicator(store, rank, world_size, device)
comm.all_reduce(tensor)
```

`Communicator` needs a store, not a process group. It allocates one symmetric
buffer from torchpyimpl symmetric memory and does the rendezvous through a
`StoreGroup`. The buffer has two parts:

| Part | Size | Use |
|---|---|---|
| flags | `2 * 128 * world_size` int32, rounded up to 128 bytes | block barriers |
| scratch | `scratch_bytes` (default 32 MiB) | data of the algorithms |

`all_reduce(tensor)` is a sum in place, on the current stream. It accepts
contiguous bf16, fp16 and fp32 tensors on the device of the communicator.

## Numerics

All algorithms have the same numerics contract: convert to fp32, add in rank
order from rank 0, and round one time to the input dtype. Thus the selection of
an algorithm never changes a result, and all ranks get the same bits. See
[verification.md](verification.md).

## Algorithms

The communicator selects an algorithm from the size in bytes. At
`ONE_SHOT_MAX_BYTES` or less it uses one-shot, and above it uses two-shot. A
tensor larger than the scratch buffer goes in chunks. The elements after the last
full 16-byte vector, and tensors that are not 16-byte aligned, use the one-shot
kernel with one element in each vector.

Each block of a grid works on the vectors `v` where `v mod (blocks * threads)`
is in the range of that block. All ranks use the same grid for the same size.
Thus block `b` on one rank reads only data that block `b` on the other ranks
wrote, and a barrier between the blocks `b` of all ranks is sufficient.

### One-shot

1. Copy the input to the scratch buffer of this rank.
2. Barrier 0.
3. Read the same part from the scratch buffer of each rank, add in rank order,
   and write the output.
4. Barrier 1.

Barrier 1 is necessary. Without it, a rank can start the next call and write its
scratch buffer while a peer still reads it in step 3.

### Two-shot

Each rank owns one segment of `ceil(n / world_size)` vectors. The scratch buffer
has an area for the inputs (one slot for each rank) and an area for the results
(one slot for each rank).

1. Write segment `q` of the input to slot `rank` of the input area of rank `q`.
2. Barrier 0.
3. Add the slots of the input area in rank order. Write the result to the output
   and to slot `rank` of the result area of each peer.
4. Barrier 1.
5. Copy the result area to the output.

All remote access is a write. A write to a peer does not wait for the
interconnect, so two-shot does not need the latency hiding that remote reads
need. Two barriers are sufficient:

- Step 1 of the next call writes the input area of a peer before a barrier. The
  current call ends on this rank only after barrier 1 of each block. Each peer
  gives barrier 1 after it reads its input area in step 3.
- Step 3 of the next call writes the result area of a peer after barrier 0 of the
  next call. The peer gives that barrier only after the current call ended on
  that peer, which includes step 5.

### Barriers

The flag of block `b`, phase `p`, from rank `s` is at index
`(p * 128 + b) * world_size + s` in the flag area. A rank sets a flag of a peer
from 0 to 1 (CAS with release, system scope). The peer sets it back to 0 (CAS
with acquire). Each flag has one writer for each value. A rank cannot set a flag
again before the peer resets it, so no signal is lost.

The flags reset themselves, and a capture records no sequence number. Thus a
CUDA graph can replay any number of times, also between eager calls. Both
algorithms use the same flags. This is safe because all ranks select the same
algorithm for the same call.

Each spin has a deadline (`timeout`). After the deadline the kernel stops with a
trap, and CUDA reports an error on the next synchronization.

## Host path

A call costs about 5 us of host time. These decisions keep it low:

- Kernels compile with TVM-FFI (`_jit.compile_and_load`). A launch takes plain
  Python integers. The default CuTe DSL launch path packs each argument with
  ctypes and costs about 100 us.
- The communicator compiles all kernels before the first call, and launches each
  one time with `n_vec = -1` (the kernel returns at once). This loads the module.
  CuTe DSL loads a module at the first launch, and a load can wait for a kernel
  that spins on other ranks. Do not compile or load a kernel while a pyccl kernel
  can spin.
- `StreamOrder` orders calls on different streams. It records an event only
  when the stream changes, on the previous stream. A capture has its own state.
- The launch uses pointers, not tensor views.

## Not yet in pyccl

- Reduce operations other than sum.
- Other collectives.
- RDMA between nodes.
- The c10d backend.
