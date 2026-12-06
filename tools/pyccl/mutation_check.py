# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import dataclasses
import pathlib
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = "torchpyimpl/distributed/comms/pyccl"
TESTS = "tests/distributed/comms/pyccl"
ALGO = f"{PKG}/algorithms"
ONE = f"{ALGO}/one_shot.py"
TWO = f"{ALGO}/two_shot.py"
RS = f"{ALGO}/reduce_scatter.py"
EXCH = f"{ALGO}/exchange.py"
P2P = f"{ALGO}/p2p.py"
COMMON = f"{ALGO}/_common.py"
SYNC = f"{PKG}/device/sync.py"
COMM = f"{PKG}/_communicator.py"
NUMERICS = f"{PKG}/testing/numerics.py"
BARRIER_0 = (
    "        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)\n"
)
BARRIER_1 = (
    "        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)\n"
)
DELAYS = "injected_delays"
VIRTUAL = "virtual_ranks_match"


@dataclasses.dataclass(frozen=True)
class Mutant:
    name: str
    path: str
    old: str
    new: str
    tests: str


MUTANTS: tuple[Mutant, ...] = (
    Mutant("one-shot: no barrier before the reduce", ONE, BARRIER_0, "", DELAYS),
    Mutant("one-shot: no barrier after the reduce", ONE, BARRIER_1, "", DELAYS),
    Mutant(
        "one-shot: copy the input to region 0",
        ONE,
        "vec_tensor(mine, rank * slot + v, dtype, vec)",
        "vec_tensor(mine, v, dtype, vec)",
        VIRTUAL,
    ),
    Mutant(
        "one-shot: reduce in the reverse rank order",
        ONE,
        "                    for r in range(world_size)\n",
        "                    for r in reversed(range(world_size))\n",
        VIRTUAL,
    ),
    Mutant("two-shot: no barrier before the reduce", TWO, BARRIER_0, "", DELAYS),
    Mutant("two-shot: no barrier before the result copy", TWO, BARRIER_1, "", DELAYS),
    Mutant(
        "two-shot: result area in the IN half",
        TWO,
        "        result = world_size * slot\n",
        "        result = world_size * seg\n",
        f"{DELAYS} or {VIRTUAL}",
    ),
    Mutant(
        "two-shot: segments ignore the end of the data",
        TWO,
        "    return cutlass.min(cutlass.max(n_vec - q * seg, Int32(0)), seg)",
        "    return seg",
        VIRTUAL,
    ),
    Mutant("reduce-scatter: no barrier before the reduce", RS, BARRIER_0, "", DELAYS),
    Mutant("reduce-scatter: no barrier after the reduce", RS, BARRIER_1, "", DELAYS),
    Mutant(
        "reduce: each rank writes the result",
        RS,
        "        if (root < Int32(0)) | (root == rank):\n",
        "        if True:\n",
        VIRTUAL,
    ),
    Mutant("exchange: no barrier before the copy", EXCH, BARRIER_0, "", DELAYS),
    Mutant("exchange: no barrier after the copy", EXCH, BARRIER_1, "", DELAYS),
    Mutant(
        "gather: each rank receives",
        EXCH,
        "    if cutlass.const_expr(pattern == Pattern.GATHER):\n        return rank == root",
        "    if cutlass.const_expr(pattern == Pattern.GATHER):\n        return True",
        VIRTUAL,
    ),
    Mutant(
        "broadcast and scatter: read the slot of rank 0",
        EXCH,
        "        return root == Int32(p)",
        "        return Int32(0) == Int32(p)",
        VIRTUAL,
    ),
    Mutant(
        "p2p: the sender does not wait for DONE",
        P2P,
        "        if sends:\n            block_wait(",
        "        if False:\n            block_wait(",
        DELAYS,
    ),
    Mutant(
        "p2p: the receiver does not wait for READY",
        P2P,
        "            block_wait(\n                flag_table, rank, P2P_READY, recv_peer,"
        " deadline, world_size, bounded\n            )\n",
        "",
        f"{DELAYS} or {VIRTUAL}",
    ),
    Mutant(
        "p2p rounds: receives use the send distance",
        COMM,
        "((sends, 0, 1), (recvs, 1, -1))",
        "((sends, 0, 1), (recvs, 1, 1))",
        f"{VIRTUAL} and p2p",
    ),
    Mutant(
        "max: no tie rule for signed zeros",
        COMMON,
        "            return cute.where(a == b, tie, cute.math.max(a, b))",
        "            return cute.math.max(a, b)",
        VIRTUAL,
    ),
    Mutant(
        "min: no tie rule for signed zeros",
        COMMON,
        "        return cute.where(a == b, tie, cute.math.min(a, b))",
        "        return cute.math.min(a, b)",
        VIRTUAL,
    ),
    Mutant(
        "avg: multiply by the rounded reciprocal",
        COMMON,
        "            acc = acc / acc_t(world_size)",
        "            acc = acc * acc_t(1.0 / world_size)",
        VIRTUAL,
    ),
    Mutant(
        "integer avg: floor division",
        COMMON,
        "        return cute.where(inexact & (x < acc_t(0)), q + acc_t(1), q)",
        "        return q",
        VIRTUAL,
    ),
    Mutant(
        "premul: ignore the factor",
        COMMON,
        "        acc = acc * acc_t(scale)",
        "        acc = acc",
        VIRTUAL,
    ),
    Mutant(
        "barrier: wait does not wait",
        SYNC,
        '    _spin_cas(flag, 1, 0, "acquire", deadline, bounded)',
        "    pass",
        DELAYS,
    ),
    Mutant(
        "communicator: drop the all-reduce tail",
        COMM,
        "        if tail:\n            tail_ptr",
        "        if False:\n            tail_ptr",
        "contract",
    ),
    Mutant(
        "oracle: fold starts from +0",
        NUMERICS,
        "    acc = inputs[0].to(dtype)\n    for x in inputs[1:]:",
        "    acc = torch.zeros_like(inputs[0], dtype=dtype)\n    for x in inputs:",
        "neg_zero or min_max or contract_is_within",
    ),
    Mutant(
        "oracle: a min/max tie keeps the first operand",
        NUMERICS,
        "        tie, pick = bits(a) & bits(b), torch.fmax(a, b)",
        "        tie, pick = bits(a), torch.fmax(a, b)",
        "min_max",
    ),
)


def _run(mutant: Mutant, timeout: int) -> tuple[bool, str]:
    path = ROOT / mutant.path
    original = path.read_text()
    if original.count(mutant.old) != 1:
        return False, "mutation text not found exactly once"
    path.write_text(original.replace(mutant.old, mutant.new))
    try:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "pytest",
                "-q",
                "-x",
                "-p",
                "no:cacheprovider",
                TESTS,
                "-k",
                mutant.tests,
            ],
            cwd=ROOT,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        summary = proc.stdout.strip().splitlines()[-1] if proc.stdout.strip() else ""
        if proc.returncode not in (0, 1):
            return False, f"pytest exit code {proc.returncode}: {summary}"
        caught = proc.returncode == 1
    except subprocess.TimeoutExpired:
        caught, summary = True, "timed out (a hang counts as caught)"
    finally:
        path.write_text(original)
    return caught, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that pyccl tests catch bugs")
    parser.add_argument("-k", default="", help="run only mutants with this text")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    survivors = 0
    for mutant in MUTANTS:
        if args.k not in mutant.name:
            continue
        caught, summary = _run(mutant, args.timeout)
        survivors += not caught
        print(f"{'caught  ' if caught else 'SURVIVED'} {mutant.name}: {summary}")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
