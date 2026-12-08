# How we verify pyccl

pyccl must give correct results first and fast results second. This page
describes the tests that show that pyccl is correct, and the checks that show
that the tests can find errors.

## The numerics contract

Each collective has an exact numerics specification. The tests compare the
output with this specification bit for bit. They do not use a tolerance.

The reductions (`all_reduce`, `reduce`, `reduce_scatter`) use one contract:

1. Convert each input to the accumulation dtype: fp32 for bf16, fp16, fp8 and
   fp32; fp64 for fp64; the input dtype for integers.
2. Combine the inputs in rank order 0, 1, ..., W-1, starting from the input of
   rank 0.
3. For `AVG`, divide by W. For `PREMUL_SUM`, multiply by the factor, converted
   to the accumulation dtype. Do this one time, after step 2.
4. Round to the input dtype one time, with the rules of `Tensor.to`. For fp8,
   `float8_e4m3fn` saturates at ±448 and `float8_e5m2` rounds a value of 61440
   or more to ±inf.

| Op | Combine | Notes |
|---|---|---|
| `SUM` | `a + b` | Integers wrap around. |
| `AVG` | `a + b`, then `/ W` | Integers divide with truncation toward zero, after a sum that wraps around. |
| `PRODUCT` | `a * b` | Integers wrap around. |
| `MIN`, `MAX` | `fmin`, `fmax` | A NaN input is ignored, unless all inputs are NaN. `-0.0 < +0.0`. uint32 and uint64 compare without a sign. |
| `PREMUL_SUM` | `a + b`, then `* factor` | Floating-point dtypes only. |

`MIN`, `MAX` and the integer semantics are the semantics of NCCL 2.32.6. We
measured them with a probe.

`AVG` and `PREMUL_SUM` add first and scale one time. NCCL scales each input
first. Our order is more accurate, but the sum can overflow when the scaled
result does not. This occurs only when the sum of the inputs is larger than the
largest value of the accumulation dtype, for example bf16 values near the bf16
maximum. `testing.sum_overflows()` finds these elements.

The exchange collectives (`all_gather`, `all_to_all`, `broadcast`, `gather`,
`scatter`) and point-to-point (`batch_p2p`, `send`, `recv`) copy bytes. Their
contract is the copy, with no change to a bit.

All algorithms of a collective have the same contract. Thus the selection of an
algorithm never changes a result, and all ranks get the same bits.

`testing.contract()` computes the specification on the CPU. These properties
follow from it:

- All ranks compute the same operations in the same order. Thus all ranks get
  the same bits, and every call gets the same bits.
- The result has one rounding to the input dtype. A ring all-reduce in the input
  dtype rounds after each step, W-1 times.
- A sum starts from the input of rank 0, not from +0. Thus a sum of -0.0 values
  is -0.0.

The tests also measure the error against a float64 reference, as a second and
independent check:

- `error_bound()` is the error bound of the contract for each op: recursive
  summation in the accumulation dtype, gamma(W-1) * sum(|x|), plus the scale
  step, plus one rounding to the output dtype. No element can be outside the
  bound.
- `error_stats()` gives the maximum and mean error in ulps, and the fraction of
  elements that are correctly rounded.

## The oracle

`torchpyimpl/distributed/comms/pyccl/testing/` is the oracle. Every test uses
it, so `tests/distributed/comms/pyccl/test_numerics.py` checks the oracle
first. These tests run on the CPU.

- `round_to()` rounds float64 to a dtype correctly. The tests compare it with a
  brute-force search over all finite bf16 and fp16 values. For fp8, `round_to()`
  searches a table of all 128 magnitudes. The tests compare it with the fp32 to
  fp8 conversion of torch, on all midpoints, values near the midpoints and the
  overflow edges. Thus the rounding of the contract is correct for fp8 too.
- torch has no add or division for uint32 and uint64. The oracle does this
  arithmetic in int64, with an unsigned compare for `MIN` and `MAX` and a long
  division for a uint64 `AVG`. A check against Python integers found no error.
- The sum bound holds for fp32 accumulation and fails for rounding after each
  add.
- The contract is in the error bound for each op, dtype, pattern and W = 2, 3
  and 8.
- Hand examples fix the semantics of `MIN` and `MAX` with NaN and signed zeros,
  of integer `AVG`, and of integer wrap-around. The values come from the NCCL
  probe.

## Input patterns

`testing.make_input()` gives deterministic inputs for each rank. Each rank can
make the inputs of all ranks, so it can compute the reference with no
communication.

| Pattern | What it finds |
|---|---|
| `EXACT` | Small integers, so that all partial sums are exact. The result does not depend on the order. A wrong offset, a lost chunk or a stale buffer gives a wrong value. |
| `NORMAL` | The usual case. For integer dtypes, random values in the full range. |
| `CANCEL` | Large values that cancel across ranks. The result depends on the accumulation precision and the order. |
| `NEG_ZERO` | The sign of zero. |
| `SPECIAL` | NaN, +inf, -inf, inf - inf, overflow to inf, subnormals, and +0.0 on some ranks with -0.0 on the other ranks. |

The tests use sizes that are not a multiple of the vector width, tensors that
are larger than the scratch buffer, and tensors that are not 16-byte aligned.
The alignment is different on even and odd ranks. pyccl selects the vector
width and the chunks from the sizes only, so all ranks launch the same kernels.
A tensor that is not aligned goes through an aligned staging buffer.

Each test tensor is in a larger buffer, with 256 elements of guard bytes
(`0x5A`) before and after it. The tests check that the guard bytes do not
change, so a write outside the tensor fails a test.

## One table of cases

`tests/distributed/comms/pyccl/_cases.py` describes each case: the collective,
dtype, size, op, pattern, root and alignment. It has three functions:
`prepare()` makes the buffers, `run()` calls the communicator, and `check()`
compares the result with the contract and checks the guard bands. The tests on
two GPUs and the tests with virtual ranks use the same table.

## Synchronization tests

A missing or wrong barrier gives a race. A race can stay hidden for a long
time, because the time window is small. These tests make the window large.

- **Fault injection.** Each kernel has a debug variant with a delay at a
  phase. The phase and the length are kernel arguments, so ranks can use
  different phases in one call. The production variant has no delay code. Set
  the delay with `Communicator._debug_delay = (phase, ns)`. In the two-shot
  with warp specialization, phases 0, 1 and 2 delay the push, reduce and copy
  warps before the last chunk of each block. The delay does not apply to warp
  0 of the push and reduce warps, so a count that thread 0 sends too early
  gives wrong data. Phases 3 and 4 delay the reset of the push and reduce
  counts. `test_two_shot_ws_resets_the_counts_before_a_peer_runs_ahead` delays
  only rank 0 before its resets, and makes five calls with no host
  synchronization: the two-shot with warp specialization, then a one-shot, a
  two-shot, another two-shot with warp specialization or a `barrier()`, in
  turns. All results must be exact. The `barrier()` signals phase 1 before it
  waits, so a count on a barrier flag would lose that signal at the late reset.
- **Mixed collectives back to back.** The tests make 300 random calls of all
  collectives with no host synchronization, with random delays, and check all
  outputs at the end. A rank that runs ahead into the next call must not change
  data that a slow peer still reads.
- **Steps.** `test_exchange_steps_with_injected_delays` sets one block and
  three steps for the exchange kernel, so that small calls have more than one
  step. On each call, one rank is late before each step that it sends.
- **Streams and communicators.** Calls on two streams must not overlap. Two
  communicators on one store must not share state.
- **Network send and receive.** `test_net_p2p_overlap_orders_the_streams`
  delays one side of an `all_to_all` with a long kernel on the current stream.
  When a rank writes its input after the long kernel, the peers must get the
  new data. When the peer is late, a copy of the output right after the call
  must have the data of the peer. `test_net_p2p_with_many_network_peers` runs
  four ranks on two GPUs, each rank a node, so that a round has more than one
  send and receive. It sends in a ring where each rank sends to the next two
  ranks, and random transfer sets. `test_net_rounds_pair_every_transfer`
  simulates the rounds of random transfer sets and checks that no rank waits
  forever.

## Virtual ranks on one GPU

The order of the reduction is not visible with two ranks, because
`x0 + x1 == x1 + x0`. `testing.virtual_world(W)` makes W communicators on one
GPU, with one buffer for each rank. The tests run each rank on its own stream.
This tests the protocol, the reduction order and the host logic for W = 2, 3,
4, 5 and 8.

These rules apply only to virtual ranks:

- The kernels of all virtual ranks must be on the GPU at the same time. Keep
  the scratch buffer small, so that the grids are small.
- Rank 0 must be the first rank that uses a kernel. A kernel loads with a device
  synchronization. With virtual ranks, that synchronization waits for the
  kernels of the other ranks of the same process, and these kernels wait for
  rank 0. Thus all ranks must use the same kernels, and a debug delay must use
  the debug variant on all ranks.

## CUDA graphs

The flags reset themselves: a barrier adds 1 to a flag of a peer, and the peer
subtracts 1 after its wait. Point-to-point sets a flag of a peer from 0 to 1,
and the peer sets it back to 0. A capture does not record a sequence number.
Thus a graph can replay any number of times, and you can mix replays with
eager calls.
The tests capture eleven calls of all collectives, replay the graph with new
inputs, and make eager calls between some of the replays.

A kernel loads at the first call that uses it. The load cannot occur in a
capture, so the first call with a new collective, dtype and op must occur
before the capture. A test checks that pyccl gives a clear error in that case.

## Groups

`test_groups.py` runs the communicator tests in three ways: `Communicator`,
`MultiNodeCommunicator` on one node, and one node for each GPU.

- Split: a split with the key `-rank` puts the ranks in the reverse order.
  A split with the color `rank` gives groups of one rank. A rank with the
  color `None` gets `None`, and a negative color raises `ValueError`. Each
  child and the parent then do an all-reduce, and the result must be
  bitwise equal to the contract. All ranks must count 4 splits.
- Shrink: rank 0 leaves out rank 1, and rank 1 does not call `shrink`. With
  `abort=True`, the parent is busy first and must report the abort after
  the shrink. With `abort=False`, the parent and a later split must still
  work on both ranks. A shrink that leaves out the calling rank raises.
- The host functions: `split_members` with six ranks, colors and keys,
  `survivors` with bad lists, and `discover` with nodes of different sizes
  (one node for each rank).

`test_backend.py` checks `split_group`, `new_group` and
`merge_remote_group` through `torch.distributed`, with one node and with
one node for each GPU. `test_backend_failures.py` checks `shrink_group`
with `SHRINK_DEFAULT` and `SHRINK_ABORT`.

`tools/pyccl/multinode_check.py` splits the world by rail and by node
between two hosts, and checks all-reduce, all-gather, reduce-scatter and a
ring of `batch_p2p` in each child. With more than two ranks, it also leaves
out the last rank with `shrink` and checks the child. `--groups-only` runs
only these checks. `--share` makes the two splits with `share=True`.

### Groups that share resources

`test_groups.py` also checks the shared splits:

- Contract: a shared child with the key `-rank` (`key=rank` between nodes),
  a shared child of that child, a shared child of one rank, and the parent do
  all-reduce (one-shot and two-shot, more than the scratch buffer),
  all-gather, reduce-scatter, a ring of `batch_p2p` and a `put_signal`. All
  results must be bitwise equal to the contract. On one node, the child must
  have only a flag area of 2 MiB, and its scratch bases must be the bases of
  the parent in the order of the child. Between nodes, the child must use the
  rail transport of the parent, and the family must have one point-to-point
  link and one one-sided link.
- Entry barrier: rank 0 runs its child of one rank with an injected delay of
  300 ms before its writes, and then the parent call. Rank 1 starts an
  all-reduce, or a send to rank 0, of the parent 50 ms after rank 0. The writes
  of both go to the same bytes of the scratch of rank 0. The results of the
  child and of the parent must be correct, and no rank may report an error.
  Without the entry barrier, the child writes over the data of rank 1, and the
  parent result on rank 0 is wrong. The check uses the parent result, because
  the parent reads after a barrier with a system fence. A child of one rank
  has no barrier fence, and its reads can show its own earlier writes.
- Stream order: rank 0 enqueues the parent call on the default stream, with
  an injected delay of 300 ms before its reads, and then the child on a
  second stream, with a delay of 100 ms before its writes. Rank 1 starts the
  parent call 50 ms later. The child must wait for the parent, and the parent
  result must be correct. In the case `side`, the earlier call of the child
  was on the second stream: with one `StreamOrder` for each member, the child
  does not wait. In the case `fresh`, the first call of the family was on the
  default stream: with a `StreamOrder` that does not record the default
  stream, the child does not wait. Then the child writes while the parent
  waits, and the parent result is wrong.
- Close order: the parent closes first, or the child closes first. The other
  one must still give correct results. After the last close, the family has no
  links and no transport.
- Abort: an abort of the child stops the parent, and an abort of the parent
  stops the child. Both report the abort, and a call raises `PycclError`. A
  child from a split without `share` and a new communicator still give
  correct results.
- Errors: different values of `share` on the ranks, a shrink with `share`
  of a communicator that does not share, a shrink with `share` and `abort`,
  a child between nodes with a reversed node order, and a child of one rank
  between nodes (no communicator on the node). Each one raises `ValueError`
  on all ranks, and the parent and the other children still work. A shrink
  with `share` of a shared parent gives a correct child.

### Link plan

- `test_link_plan_*` checks the plan: the defaults for up to 12 peers with
  2 NICs, the scaled values for 13, 20 and 120 peers (within the budget), the
  minimum of one queue pair and 64 KiB, and that an explicit setting wins.
- `test_net_p2p_delivers_bytes[budget]` makes a communicator with a budget of
  8 queue pairs and 1 MiB. The plan gives 1 queue pair for each NIC and
  direction and a chunk of 128 KiB. All sizes and dtypes of the point-to-point
  test must arrive bitwise equal, and the link must have the planned lanes and
  chunk.

## Windows and signals

`test_one_sided.py` runs each test in three ways: on one node
(`Communicator`), on one node through `MultiNodeCommunicator`, and with one
node for each GPU, so that the transfers use the network of one host.

- `put_signal` in a ring and to all peers, from 1 byte to 9 MiB, at the
  offsets 0 and 3. The receiver copies the window right after the wait, on the
  same stream. Thus a signal that comes before the data gives a wrong copy.
- A slow writer: the put kernel waits 1 ms before its copy (an injected
  delay). Between nodes, lane 1 waits 1 ms before its writes. One rank puts
  and the next rank waits, so the wait is on the device before the data
  comes. A put and a wait with no delay load the kernels before. The
  receiver must still get all the data.
- A busy receiver: rank 0 queues a kernel of about 1 s and then calls
  `window_empty`, or fills a new tensor on a second stream after the same
  kernel and then calls `register_window`. Rank 1 puts at once. Rank 0 must
  get the data, not zeros. The test loads the fill kernel before, because the
  first launch of a kernel loads its module, and the load waits for the
  running kernel. That wait would hide a register that does not wait.
- A source that changes: a put of 16 MiB, then a fill of the source on the
  same stream at once, with lane 1 late by 1 ms. The receiver must get the
  old data. The fill kernel is loaded before the first put. After `close()`,
  a put with a window raises `ValueError`.
- A wait with the same `(peer, signal)` three times adds the counts on the
  host: the wait gets one descriptor with the count 3, and the expected value
  is 3 after the wait. A sum of counts that is too large raises `ValueError`.
- Symmetry: windows of different sizes, and a cached rendezvous that maps
  a different tensor of the peer, raise `ValueError` on all ranks. A
  deregister of different windows raises on all ranks. Then correct
  windows work.
- 64 puts in flight on 8 signal indices, 12 signal indices with 2 signals
  each, and waits with more than 8 entries (more than one wait kernel).
- A CUDA graph with a put and a wait, replayed 5 times with new data.
- `abort()` from a second thread stops a waiting `wait_signal` before half of
  the timeout. A missing signal gives a `PycclError` that names the signal
  and the rank.
- Errors: a tensor that is not in symmetric memory, a window of another
  communicator, a closed window, an offset out of the window, a signal index
  out of range, a bad peer and a bad count.

`tools/pyccl/one_sided_check.py` does the data tests between two hosts (1x1
and 2x2, local and network peers, with a CUDA graph) and measures the time
with `--bench`.

## Zero-copy collectives

`test_zero_copy.py` sets all thresholds to 0, so that small inputs in a window
also use the zero-copy path. A counter on the pull function and on the
reduction function shows that each call used the path.

- `all_gather`, `all_to_all`, `gather`, `broadcast` and `scatter` (each root)
  for four dtype and size cases, with parts from 4 bytes to 6 MiB, at the
  element offsets 0 and 2 in the window. The output must be bitwise equal to
  the expected output. A rank that is not the root and gives a `scatter`
  input of the wrong size gets a `ValueError`.
- The reductions use the table of cases of the staged tests: `all_reduce`,
  `reduce` (each root), `reduce_scatter` and `reduce_scatter` to fp32, all
  dtypes, ops and patterns, 1 to 70001 elements. The input is in one window
  with guard bytes around it, at the same element offset on all ranks. The
  result must be bitwise equal to the contract, and the guard bytes of the
  window and of the output must not change. Thus a write to a wrong place of
  a peer window fails the test.
- Each alignment: fp8, bf16, fp32 and fp64 at each element offset in a
  16-byte vector, with sizes around the vector size and the segment size.
  These cases have a scalar head, a scalar tail, both, or no vector. The
  parts of `reduce_scatter` start at different alignments on different ranks,
  and the output goes through a staging buffer when its alignment does not
  fit.
- A host test checks the segments of `all_reduce`: they cover the tensor,
  and each segment after the first starts on a 16-byte boundary.
- A host test checks that a reduction with `2**31` elements does the staged
  call, and one with `2**31 - 1` elements the zero-copy call. The tensors are
  on the meta device, so the test needs no memory.
- A CUDA graph with `all_gather`, `all_reduce` (`AVG`), `reduce_scatter`,
  `reduce`, `broadcast` and `scatter`, replayed 3 times with new data in the
  window.
- A late writer: one rank queues a kernel of about 0.1 s, then fills its
  window and makes the call. For `all_gather` it is rank 1; for `broadcast`
  and `scatter` it is the root; for the reductions it is rank 1. The peers
  must get the new data. This fails if the pulls or the reduction kernel do
  not wait for the ready barrier.
- An early overwrite: each rank fills its window right after the call, on
  the same stream. The peers must get the old data. The delay is where the
  reads occur: for `all_gather`, a long kernel on rank 0, on the side stream
  on odd steps; for `broadcast` and `scatter`, a long kernel on the side
  stream of the receiver, before its pulls; for the reductions, an injected
  delay of 2 ms in the kernel of rank 1, after the ready barrier and before
  its reads. For `all_reduce`, rank 0 also copies its tensor right after the
  call, and the copy must have the segment of rank 1. This fails if the done
  barrier does not wait for the reads and the writes of the peers.
- Ranks that disagree, for the exchanges and the reductions: one rank gives a
  tensor out of the window, or a different offset. Both ranks must get an
  error. The error names the zero-copy call, or the two byte offsets. The
  window must not change out of the tensor of the rank. For the reductions,
  the window must not change at all, because each block exits before it reads
  or writes a window.

## All-to-all with parts of different sizes

`test_all_to_allv.py` checks `all_to_allv` and `all_to_allv_list`. The
contract is the copy of each part, bit for bit. The inputs are random bytes,
so every bit pattern of each dtype occurs, also NaN patterns.

- Six split patterns: equal parts, skewed parts (random weights to the third
  power), random parts with zeros (rank 0 sends nothing and rank `W - 1`
  receives nothing), only the own part, all parts empty, and parts up to two
  scratch regions, so that the pairs need 0 to 3 chunk steps and the ranks
  launch different numbers of steps. The scratch is 256 KiB.
- Five dtypes (bf16, uint8, fp32, int64, fp8), and tensors at element offsets
  0 to 3 that are different on each rank. The list form puts each part in its
  own tensor at its own offset. Thus the two sides of a pair often use
  different copy units.
- Guard bands around each tensor.
- Three ways: `Communicator`, `MultiNodeCommunicator` on one node, and one
  node for each GPU (the network parts and the own copy).
- Virtual ranks with W = 3, 5 and 8.
- A slow sender and a slow receiver: one rank waits 2 ms before its writes
  (debug phase 0), or after `READY` and before each copy (debug phase 1),
  in six calls of four steps with no host synchronization. On 2 GPUs and on
  3 virtual ranks. A receiver that copies before `READY` copies the
  previous chunk. A receiver that gives `DONE` before its copy lets the
  sender write the next chunk over the chunk that it did not copy yet. A
  rank that does not wait for a flag at all does not reset it, so the next
  signal of the peer stops at the deadline.
- 60 random calls on 3 and 4 virtual ranks, with random delays at the three
  debug phases. One call in three is a `batch_p2p` ring, which uses the same
  flags.
- A CUDA graph with four `all_to_allv` calls (one in the list form, one with
  several steps) and an `all_reduce`, replayed four times with new inputs,
  with eager calls between the replays. In the three ways.
- The block count of a pair, and the errors for bad split sizes, a different
  own part, different dtypes and an output that overlaps the input. For the
  list form: the same tensor in both lists, and an input at one peer index
  that overlaps the output at another index (3 virtual ranks). A CPU test
  checks the sort of the address ranges with W = 72: adjacent ranges and
  empty tensors do not overlap, and outputs that overlap only each other are
  not an error.

The backend tests check `all_to_all_single` with split sizes (rows of 4
elements, and 1-D tensors with parts of 0 elements) and `all_to_all` with
lists of tensors of different sizes. `tools/pyccl/multinode_check.py` checks
`all_to_allv` between two hosts, where the parts on the same host use the
new kernel. `--uneven-only` runs only these checks.

## The c10d backend API

`test_options.py`:

- The defaults of `PycclOptions` are the defaults of the library. A copy
  keeps the type and all fields.
- Each bad value raises `TypeError` or `ValueError` with the name of the
  field, from the constructor and from `settings()` after a change.
- With one node and with one node for each GPU, these groups have the
  expected settings: the default group, `split_group` with and without
  `pg_options`, a split of a split, and `new_group` with and without
  `pg_options`. The communicator uses the settings, and an all-reduce in
  each group is correct. A `ProcessGroupNCCL.Options` raises `TypeError`.
- Ranks with different `scratch_bytes` get the same `ValueError` on all
  ranks.

`test_backend_failures.py` checks that `shrink_group` with a different
`scratch_bytes` raises `ValueError`, and that the same settings work.

`test_any_source.py`:

- Virtual ranks, W = 4: ranks 1, 2 and 3 each send two tensors. Before each
  receive, the test waits until each sender with a tensor left has a pending
  send. The sources must be 1, 2, 3, 1, 2, 3, and each tensor must be the
  next tensor of its source.
- Virtual ranks, W = 3: rank 0 queues a kernel of about 0.5 s and then a
  `recv` from rank 1. Ranks 1 and 2 send. The test waits until both sends
  are pending, and then calls `recv_any`. It must give rank 2, because the
  send of rank 1 belongs to the earlier `recv`. This fails if `recv_any`
  does not wait for the earlier calls.
- A missing sender: `recv_any` raises `PycclError` after the deadline of
  1 s. `comm.error()` stays `None`, and a later send and `recv_any` work.
- `abort()` from a second thread stops a waiting `recv_any` before the
  safety timer. The next call raises at once.
- A tensor of 0 bytes and a call in a CUDA graph capture raise.
- Through c10d with two processes: `dist.recv(t)` gives the source and the
  data, and `irecv` gives `work._source_rank()`. In a split group with the
  reverse order, `dist.recv(t, group=...)` gives the global rank. With one
  node for each GPU, the call raises `NotImplementedError`. A receive in a
  coalescing window raises.

`test_backend_failures.py` also checks that a receive with no sender raises
after 2 s, and that an all-reduce works after it.

`test_windows.py` runs with one node and with one node for each GPU:

- `supports_tensor_alloc`, `allocate_tensor` (the tensor is in symmetric
  memory), `_supports_window` is `False`, and `dist._new_window` raises.
- Each rank puts 4096 float32 values at element offset 100 into the window
  of the next rank, eager and with `async_op=True`. Rank 0 waits about
  0.14 s (an injected `torch.cuda._sleep`) before its put, so the wait of
  rank 1 is on the device before the data comes. The receiver copies the
  window right after `wait_signal`, so a wait that does not wait gives a
  wrong copy.
- `signal` and `wait_signal`, `map_remote_tensor` (a mapping through NVLink
  on one node, `ValueError` between nodes), `get_attr`, and the errors: a
  second register, a wrong dtype, hints, a timeout, a put to the rank
  itself, and a put after `tensor_deregister`.

## Failures

Each spin has a deadline. `test_failures.py` leaves out one rank and checks
these items on the other rank:

- The kernel stops, and `comm.error()` names the missing rank and the cause.
- The next call raises the same `PycclError`.
- A CUDA kernel after the failure gives a correct result.
- All ranks make a new communicator in the same process and get a correct
  all-reduce.

The tests do this for a one-shot all-reduce, a two-shot all-reduce with and
without warp specialization, a reduce-scatter and a receive. They also do it on virtual ranks, so that one GPU is
sufficient. Between nodes, the tests do it for an LL all-reduce, a large
all-reduce and a receive. Then `close()` must return before the deadline.

Other tests make rank 0 fail and then check that rank 1, which is healthy,
gets correct data or an error, and never wrong data with no error. In one
test rank 1 arrives after the failure. In the other, rank 1 is slow between
two barriers (an injected delay), so rank 0 fails at its last barrier and
rank 1 must get the exact result. The case `all_gather_chunks` sets
`_copy_engine_split_bytes = 0`, so that a small copy engine call has two
chunks. Rank 0 then stops before its last signal of the call, and rank 1 must
report an error for a signal from rank 0.

Other tests call `abort()` from a second thread while a kernel waits for a
missing rank. The kernel must stop before half of the timeout. The backend
tests check `_abort_process_group`, the watchdog that stops the process
(`SIGABRT` and the log message), and the next call that raises when
`PYCCL_ASYNC_ERROR_HANDLING=0`.

## Mutation checks

A test that cannot fail does not prove anything. `tools/pyccl/mutation_check.py`
changes the code in ways that a real error would, runs the tests that must find
the error, and puts the code back. It fails if a test does not find a change.
A run with no tests is an error, not a find. A hang counts as a find, because
the kernel deadline makes it a test failure.

```
python tools/pyccl/mutation_check.py           # all changes
python tools/pyccl/mutation_check.py -k p2p
```

| Change | Test that fails |
|---|---|
| Each kernel: remove a barrier | the tests with injected delays |
| One-shot: copy the input to region 0 | the contract tests |
| One-shot: reduce in the reverse rank order | virtual ranks, W >= 3 |
| Two-shot: the result area in the IN half | the tests with injected delays |
| Two-shot: segments do not stop at the end of the data | the guard bands |
| Two-shot ws: the reduce does not wait for the push | the tests with injected delays |
| Two-shot ws: the reduce waits for one chunk less | the tests with injected delays |
| Two-shot ws: the copy waits for one chunk less | the tests with injected delays |
| Two-shot ws: the reduce does not reset the push count | the tests with injected delays |
| Two-shot ws: the copy does not reset the reduce count | the tests with injected delays |
| Two-shot ws: the copy resets the push count after the last reduce count | `test_two_shot_ws_resets_the_counts_before_a_peer_runs_ahead[3-two_shot_ws]` (deadline) |
| Two-shot ws: the counts use the barrier flags | `test_two_shot_ws_resets_the_counts_before_a_peer_runs_ahead[4-barrier]` (deadline) |
| Two-shot ws: the push count goes up before all push warps end | the tests with injected delays |
| Two-shot ws: the reduce count goes up before all reduce warps end | the tests with injected delays |
| Two-shot ws: the signal warp sends the counts before the warps end | the tests with injected delays |
| Two-shot ws: the reduce reads its own segment from the IN half | virtual ranks |
| Two-shot ws: the signal warp ignores a stop | the missing-peer test on virtual ranks (hang) |
| Reduce: each rank writes the result | the contract tests |
| Exchange: the own part is not written | virtual ranks |
| Exchange: copy the own IN region too | virtual ranks |
| Gather: each rank receives | the contract tests |
| Broadcast and scatter: read the slot of rank 0 | the contract tests (root W-1) |
| p2p: the sender does not wait for DONE | the tests with injected delays |
| p2p: the receiver does not wait for READY | the tests with injected delays |
| p2p rounds: receives use the send distance | virtual ranks, W >= 3 (deadlock) |
| `MIN`, `MAX`: no rule for signed zeros | the contract tests (`SPECIAL`) |
| `AVG`: multiply by the rounded reciprocal | virtual ranks, W = 3 |
| Integer `AVG`: floor division | the contract tests |
| `PREMUL_SUM`: ignore the factor | the contract tests |
| Barrier: the wait does not wait | the tests with injected delays |
| Barrier: the wait does not decrement | the tests with injected delays |
| Barrier: the signal has no fence before the add | `test_large_launches_use_all_flag_blocks` (wrong data at 64 MiB) |
| p2p flag: the wait does not wait | the tests with injected delays |
| Exchange: the receivers do not wait for the data | the tests with injected delays |
| Exchange: wait only in the first step | `test_exchange_steps_with_injected_delays` |
| Exchange: signal a step before its data | `test_exchange_steps_with_injected_delays` |
| Copy engine: no own copy of the last chunk | the copy engine contract test |
| Copy engine: a stopped rank still stages and signals | the healthy-peer test, `all_gather_chunks` |
| Copy engine: the own copy of a chunk uses the next offset | the copy engine contract test |
| Communicator: drop the elements after the last full vector | the contract tests |
| Status: ignore the abort word | the abort test on virtual ranks |
| Status: no record of the failure | the missing-peer test on virtual ranks |
| Communicator: no status check before a call | the failure tests on virtual ranks |
| Network poll: do not stop after an abort | `test_abort_stops_a_waiting_network_kernel` (hang) |
| Kernel start: ignore the `DEAD` word | the healthy-peer test with a slow peer |
| Barrier: go on after a stopped spin | the healthy-peer test with a late peer |
| Network post: post after a stop | the network healthy-peer test |
| Network p2p: the receiver reads the next slot | `test_net_p2p_*` |
| Network p2p: the sender uses a slot one credit early | `test_net_p2p_*` |
| Network p2p: the receiver sends no credit | `test_net_p2p_delivers_bytes` (deadline) |
| Network p2p: copy all transfers with the 16-byte unit | `test_net_p2p_delivers_bytes` |
| Network p2p: a receive CTA does all windows of one transfer first | `test_net_p2p_with_many_network_peers` (deadlock) |
| Network p2p: a send CTA does all windows of one transfer first | `test_net_p2p_with_many_network_peers` (deadlock) |
| Network p2p rounds: receives use the send distance | `test_net_rounds_pair_every_transfer` |
| Network p2p rounds: a round has two transfers with the same peer | `test_net_rounds_pair_every_transfer` |
| Network p2p: the network part does not wait for the current stream | `test_net_p2p_overlap_orders_the_streams` |
| Network p2p: the current stream does not wait for the network part | `test_net_p2p_overlap_orders_the_streams` |
| Network reduce-scatter: reduce before the data arrives | network reduce-scatter and mixed tests |
| Network reduce-scatter: no credit after the reduce | network reduce-scatter and mixed tests |
| Network reduce-scatter: round an fp32 output to the input dtype | `test_net_reduce_scatter_to_float32` |
| Network all-gather: copy before the data arrives | network all-gather and mixed tests |
| Network all-reduce: reduce before the data arrives | `test_net_all_reduce_matches_contract` |
| Network LL: no check of the call number | `test_net_all_reduce_matches_contract` |
| Oracle: the fold starts from +0 | `test_numerics.py` |
| Oracle: a `MIN` or `MAX` tie keeps the first operand | `test_numerics.py` |
| fp8: convert a short vector with no padding | virtual-rank contract tests |
| e5m2: an overflow gives the largest finite value | virtual-rank contract tests |
| Oracle: unsigned 64-bit `MIN`/`MAX` with a signed compare | virtual-rank contract tests |
| Oracle: unsigned 64-bit `AVG` with a signed division | virtual-rank contract tests |
| Oracle: an fp8 tie rounds up | `test_numerics.py` fp8 tests |
| Groups: split orders the ranks by the old rank only | `test_split_members_groups_by_color_and_orders_by_key` |
| Groups: shrink with abort does not stop the parent | `test_shrink_leaves_out_a_missing_peer[network-True]` |
| Groups: backend split orders the ranks by number | `test_split_group_and_new_group_split_the_communicator` |
| Groups: backend split counts only on members | `test_split_group_and_new_group_split_the_communicator` (hang) |
| Groups: shrink uses the split counter | `test_shrink_leaves_out_a_missing_peer[network-False]` |
| Groups: nodes of different sizes keep their layout | `test_nodes_of_different_sizes_use_one_node_for_each_rank` |
| One-sided: the last block signals before the copy | `test_put_signal_with_a_slow_writer` |
| One-sided: the network fetch-add comes before the data | `test_put_signal_moves_the_bytes[network]` |
| One-sided: the wait does not update the expected value | `test_put_signal_moves_the_bytes[local]` |
| One-sided: the wait ignores the abort word | `test_abort_stops_a_waiting_wait_signal[local]` |
| One-sided: a put on the node ignores the offset | `test_put_signal_moves_the_bytes[local]` |
| One-sided: a network put ignores the offset | `test_put_signal_moves_the_bytes[network]` |
| One-sided: every block adds to the counter | `test_put_signal_moves_the_bytes[local]` |
| One-sided: register does not wait for the device | `test_register_waits_for_pending_writes` |
| One-sided: register does not check the mappings of the peers | `test_register_checks_that_the_windows_match` |
| One-sided: close leaves the windows open | `test_reuse_the_source_after_a_put[one_node]` |
| One-sided: the wait does not merge repeated pairs | `test_wait_signal_merges_repeated_pairs` |
| One-sided: the wait reads only lane 0 | `test_put_signal_with_a_slow_writer[network]` |
| One-sided: all lanes add to the counter of lane 0, and the wait reads only it | `test_put_signal_with_a_slow_writer[network]` |
| One-sided: a network put does not wait for its fetch-adds | `test_reuse_the_source_after_a_put[network]` |
| Zero-copy: the pulls do not wait for the ready barrier | `test_window_barriers_order_the_pulls` |
| Zero-copy: the done barrier does not wait for the pulls | `test_window_barriers_order_the_pulls` |
| Zero-copy: return before the peers end their pulls | `test_window_barriers_order_the_pulls` |
| Zero-copy: no check of the window and the offset | `test_ranks_that_disagree_get_an_error[*-offset]` |
| Zero-copy: `all_to_all` and `scatter` pull the piece of rank 0 | `test_window_inputs_match_the_contract` |
| Zero-copy: `broadcast` and `scatter` pull from rank 0 | `test_window_inputs_match_the_contract` (root 1) |
| Zero-copy: a block goes on after a tag mismatch | `test_ranks_that_disagree_get_an_error[all_reduce-offset]` (the window changes) |
| Zero-copy reduce: no ready barrier and no tag check | `test_window_barriers_order_the_reductions` (without the barrier, the tag check alone also fails at the first call) |
| Zero-copy reduce: no done barrier | `test_window_barriers_order_the_reductions` |
| Zero-copy reduce: no tag check | `test_ranks_that_disagree_get_an_error[*-offset]` |
| Zero-copy reduce: `all_reduce` writes only its own window | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: no scalar tail | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: no scalar head before the vectors | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: each rank reduces part 0 of `reduce_scatter` | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: each rank writes the result of `reduce` | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: the output alignment ignores the head | `test_window_reductions_at_each_alignment` |
| Zero-copy reduce: the segments start after no head | `test_segments_cover_the_tensor_and_start_aligned` |
| Zero-copy reduce: no limit on the number of elements | `test_window_path_needs_fewer_than_2_31_elements` |
| All-to-allv: the receiver does not wait for `READY` | `test_all_to_allv_flags_order_the_copies*[sender]` (deadline) |
| All-to-allv: the sender does not wait for `DONE` | `test_all_to_allv_flags_order_the_copies*[receiver]` (deadline) |
| All-to-allv: the receiver copies before it waits for `READY` | `test_all_to_allv_flags_order_the_copies*[sender]` |
| All-to-allv: the receiver gives `DONE` before its copy | `test_all_to_allv_flags_order_the_copies*[receiver]` |
| All-to-allv: the receiver reads the region of rank 0 | `test_all_to_allv_on_virtual_ranks` |
| All-to-allv: the sender writes region 0 | `test_all_to_allv_on_virtual_ranks` |
| All-to-allv: the own part is not copied | `test_all_to_allv_matches_the_inputs[local]` |
| All-to-allv: the copy unit ignores the size | `test_all_to_allv_matches_the_inputs[local]` |
| All-to-allv: the last line writes one unit too many | `test_all_to_allv_matches_the_inputs[local]` (guard bands) |
| All-to-allv: each step sends the first chunk | `test_all_to_allv_matches_the_inputs[local]` |
| All-to-allv: the receive blocks come from the slot size | `test_all_to_allv_matches_the_inputs[local]` (deadline) |
| All-to-allv: one rank on each node does not copy the own part | `test_all_to_allv_matches_the_inputs[network]` |
| All-to-allv: the backend counts split sizes in elements, not rows | `test_data_movement_matches_the_inputs` |
| Any source: no wait for the earlier calls | `test_recv_any_waits_for_the_earlier_receives` |
| Any source: take the lowest pending rank | `test_recv_any_takes_the_senders_in_turn` |
| Any source: the poll ignores the abort word | `test_abort_stops_a_waiting_recv_any` |
| Any source: the poll has no deadline | `test_recv_any_stops_at_the_deadline` |
| Any source: the work keeps no source rank | `test_c10d_recv_from_any_source` |
| Options: `new_group` does not inherit the options of the parent | `test_groups_use_and_inherit_the_options` |
| Options: `split_group` ignores `pg_options` | `test_groups_use_and_inherit_the_options` |
| Options: the ranks do not compare the options | `test_ranks_with_different_options_get_an_error` |
| Window: `put` ignores the element size | `test_c10d_window_calls_map_to_pyccl_windows` |
| Window: `wait_signal` waits for no signal | `test_c10d_window_calls_map_to_pyccl_windows` |
| Streams: the first call on the default stream is not recorded | `test_shared_parent_waits_for_the_child[...-fresh]` |
| Shared: no entry barrier | `test_shared_parent_waits_for_the_child[...-same]` |
| Shared: the parent keeps no entry barrier after a shared split | `test_shared_parent_waits_for_the_child[...-same]` |
| Shared: a sender does not wait for its receivers | `test_shared_parent_waits_for_the_child[...-send-same]` |
| Shared: each member has its own `StreamOrder` | `test_shared_parent_waits_for_the_child[...-side]` |
| Shared: a child `Communicator` has its own status record | `test_abort_stops_all_shared_communicators[local-...]` |
| Shared: a child `MultiNodeCommunicator` has its own status record | `test_abort_stops_all_shared_communicators[one_node-...]` |
| Shared: the first close frees the family | `test_shared_resources_live_until_the_last_close` |
| Shared: a child with another node order uses the rail transport | `test_shared_split_matches_the_contract[network]` |
| Link plan: an explicit setting does not win | `test_link_plan_keeps_explicit_settings` |
| Link plan: the plan ignores the number of peers | `test_link_plan_scales_with_the_peers` |

Run the mutation check when you change a kernel, the communicator or the oracle.
Add a change to the list when you add a kernel.

## Comparison with NCCL

`test_nccl_parity.py` runs pyccl and NCCL on the same inputs and compares them.
Run it with `-s` to print the table.

- For floating-point reductions, it measures both against the float64
  reference. pyccl must be as accurate as NCCL or better: the maximum and mean
  error in ulps must not be larger, and the fraction of correctly rounded
  elements must not be smaller.
- For `MIN`, `MAX`, all integer reductions and all exchange collectives, the
  outputs must be equal bit for bit.

Results on two GB200 GPUs with NCCL 2.32.6:

| Collective and op | Result |
|---|---|
| `SUM`, `PRODUCT`, all float dtypes | equal to NCCL bit for bit (e5m2: after NCCL's ±inf to ±57344) |
| fp8 `PREMUL_SUM` | not compared: the c10d NCCL backend does not accept it |
| uint32, uint64 | not compared: the c10d NCCL backend does not accept them |
| `MIN`, `MAX`, all integer ops | equal to NCCL bit for bit |
| `AVG`, `NORMAL` inputs | equal to NCCL bit for bit |
| `AVG`, `SPECIAL` inputs | pyccl maximum error 0.5 ulp, NCCL 1 ulp |
| `PREMUL_SUM` | pyccl maximum error 0.5 ulp (bf16, fp16), NCCL thousands of ulps near cancellation |
| reduce-scatter (`SUM`, `AVG`, `MAX`) | equal to NCCL bit for bit |
| reduce | as accurate as NCCL |
| all-gather, all-to-all, broadcast, gather, scatter, send and receive | equal to NCCL bit for bit |

NCCL multiplies each input by the factor before the sum. When the inputs
cancel, the errors of these products are large compared with the result.

`benchmarks/comms/pyccl/bench_all_reduce.py` measures the time of pyccl and
NCCL on the same tensors, eager and in a CUDA graph. Before it measures a size,
it checks the pyccl result against the contract.

```
python benchmarks/comms/pyccl/bench_all_reduce.py --graph
```

`benchmarks/comms/pyccl/bench_exchange.py` measures the exchange collectives
in CUDA graphs. Before it measures a size, it checks that the pyccl output and
the NCCL output are equal bit for bit. Each `--variant` sets attributes of the
communicator for one column, and the runs of the columns alternate in one
process. Thus a slow period of the fabric changes all columns the same.

```
python benchmarks/comms/pyccl/bench_exchange.py --nccl --bytes 1M 64M \
    --variant "sm:_copy_engine_bytes=1099511627776" --variant "ce:_copy_engine_bytes=0"
```

## Not yet verified

- Real ranks on more than two GPUs on one node. The test hosts have two GPUs
  each. The virtual ranks test larger W on one GPU.
- More than two hosts. On two hosts, `--node-per-rank` makes four network
  nodes.
- The rank order of the zero-copy reductions with more than two ranks.
  Virtual ranks have no windows, so no test can see the order. The kernel
  uses the same `reduce_vectors` and `finish` as the staged kernels, which
  the virtual ranks test.
