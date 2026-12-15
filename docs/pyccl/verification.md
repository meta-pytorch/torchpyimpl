# How we verify pyccl

pyccl must give correct results first and fast results second. This page
describes the tests that show that pyccl is correct, and the checks that show
that the tests can find errors.

## The numerics contract

Each collective has an exact numerics specification. The tests compare the
output with this specification bit for bit. They do not use a tolerance.

| Collective | Specification |
|---|---|
| `all_reduce` (sum), bf16, fp16, fp32 | Convert each input to fp32. Add the inputs in rank order 0, 1, ..., W-1, starting from the input of rank 0. Round the fp32 sum to the input dtype one time. |

The one-shot and two-shot algorithms have the same contract. The contract tests
run each algorithm, and also the automatic selection.

`testing.fp32_accumulated_sum()` computes the specification on the CPU. The
specification has these properties:

- All ranks compute the same operations in the same order. Thus all ranks get
  the same bits, and every call gets the same bits.
- The result has one rounding to the input dtype. A ring all-reduce in the input
  dtype rounds after each step, W-1 times.
- The sum starts from the input of rank 0, not from +0. Thus a sum of -0.0
  values is -0.0.
- NaN, inf and overflow follow IEEE fp32 arithmetic.

The tests also measure the error against a float64 reference, as a second and
independent check:

- `sum_error_bound()` is the error bound of recursive summation in fp32,
  gamma(W-1) * sum(|x|), plus one rounding to the output dtype. No element can
  be outside the bound.
- `error_stats()` gives the maximum and mean error in ulps, and the fraction of
  elements that are correctly rounded.

## The oracle

`torchpyimpl/distributed/comms/pyccl/testing/` is the oracle. Every test uses
it, so `tests/distributed/comms/pyccl/test_numerics.py` checks the oracle
first. These tests run on the CPU.

- `round_to()` rounds float64 to a dtype correctly. The tests compare it with a
  brute-force search over all finite bf16 and fp16 values. Do not use the torch
  conversion from float64 to bf16 or fp16 as a reference. It converts through
  fp32 and rounds two times.
- The bound holds for fp32 accumulation and fails for rounding after each add.

## Input patterns

`testing.make_input()` gives deterministic inputs for each rank. Each rank can
make the inputs of all ranks, so it can compute the reference with no
communication.

| Pattern | What it finds |
|---|---|
| `EXACT` | Small integers, so that all partial sums are exact. The result does not depend on the order. A wrong offset, a lost chunk or a stale buffer gives a wrong value. |
| `NORMAL` | The usual case. |
| `CANCEL` | Large values that cancel across ranks. The result depends on the accumulation precision and the order. |
| `NEG_ZERO` | The sign of zero. |
| `SPECIAL` | NaN, +inf, -inf, inf - inf, overflow to inf, subnormals. |

The tests use sizes that are not a multiple of the vector width, tensors that
are not 16-byte aligned, and tensors that are larger than the scratch buffer.

Each test tensor is in a larger buffer, with 256 elements of guard bytes
(`0x5A`) before and after it. The tests check that the guard bytes do not
change, so a write outside the tensor fails a test.

## Synchronization tests

A missing or wrong barrier gives a race. A race can stay hidden for a long
time, because the time window is small. These tests make the window large.

- **Fault injection.** The one-shot kernel has a compile-time `delay_phase`.
  With `delay_phase = -1` (the default) the delay code is not in the kernel. The
  tests set a random delay before the copy-in phase or before the reduce phase,
  on random ranks, for each call. Set it with `Communicator._debug_delay`.
- **Back-to-back calls.** The tests make many calls with no host
  synchronization, with different sizes, and check all outputs at the end.
- **Streams and communicators.** Calls on two streams must not overlap. Two
  communicators on one store must not share state.

## Virtual ranks on one GPU

The order of the reduction is not visible with two ranks, because
`x0 + x1 == x1 + x0`. `test_one_shot_virtual.py` runs W ranks on W streams of
one GPU. The scratch and flag tables point to W buffers on that GPU. This tests
the protocol and the reduction order for W = 2, 3, 4, 5 and 8 on one GPU.

The kernels of all virtual ranks must be on the GPU at the same time. The test
checks that the blocks fit. Compile all kernel variants before the first
concurrent launch. A compile or a module load that occurs while a kernel spins
can wait for that kernel, and the kernel waits for the other ranks.

## CUDA graphs

The flags of the barriers reset themselves: a rank sets a flag of a peer from 0
to 1, and the peer sets it back to 0. A capture does not record a sequence
number. Thus a graph can replay any number of times, and you can mix replays
with eager calls. The tests capture three calls, replay the graph 20 times with
new inputs, and make eager calls between some of the replays.

## Failures

Each spin has a deadline. If a peer does not arrive before the timeout, the
kernel stops with a trap and CUDA reports an error. The test leaves out one
rank and checks that the other rank gets the error.

## Mutation checks

A test that cannot fail does not prove anything. `tools/pyccl/mutation_check.py`
changes the code in ways that a real error would, runs the tests that must find
the error, and puts the code back. It fails if a test does not find a change.
A run with no tests is an error, not a find.

```
python tools/pyccl/mutation_check.py           # all changes
python tools/pyccl/mutation_check.py -k two-shot
```

| Change | Test that fails |
|---|---|
| One-shot or two-shot: remove a barrier | the tests with injected delays |
| One-shot: add the input of this rank first | virtual ranks, W >= 3 |
| One-shot or two-shot: round after each add | virtual ranks, W >= 3 |
| Two-shot: segments do not stop at the end of the data | the guard bands |
| Barrier: the wait does not wait | the tests with injected delays (timeout) |
| Communicator: drop the elements after the last full vector | the contract test |
| Oracle: the reference starts from +0 | `test_numerics.py` (`NEG_ZERO`) |

`test_numerics.py` also fails if `round_to()` uses the torch conversion, or if
the bound has no final rounding or is 1000 times too large.

Run the mutation check when you change a kernel, the communicator or the oracle.
Add a change to the list when you add a kernel.

## Comparison with NCCL

`test_nccl_parity.py` runs pyccl and NCCL on the same inputs, for each dtype
and each pattern, and measures both against the float64 reference. pyccl must
be as accurate as NCCL or better: the maximum and mean error in ulps must not
be larger, and the fraction of correctly rounded elements must not be smaller.
Run it with `-s` to print the table.

On two GB200 GPUs with NCCL 2.32.6, the pyccl output is equal to the NCCL
output bit for bit, for all dtypes and patterns. With two ranks both add once in
fp32 and round once. With more ranks, a ring all-reduce rounds after each step,
and pyccl rounds once.

`benchmarks/comms/pyccl/bench_all_reduce.py` measures the time of pyccl and
NCCL on the same tensors, eager and in a CUDA graph. Before it measures a size,
it checks the pyccl result against the contract.

```
python benchmarks/comms/pyccl/bench_all_reduce.py --graph
```

## Not yet verified

- Real ranks on more than two GPUs. This machine has two GPUs. The virtual
  ranks test larger W on one GPU.
- More than one node.
