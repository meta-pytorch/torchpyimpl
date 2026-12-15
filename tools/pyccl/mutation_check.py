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
ONE = f"{PKG}/algorithms/one_shot.py"
TWO = f"{PKG}/algorithms/two_shot.py"
SYNC = f"{PKG}/device/sync.py"
COMM = f"{PKG}/_communicator.py"
NUMERICS = f"{PKG}/testing/numerics.py"


@dataclasses.dataclass(frozen=True)
class Mutant:
    name: str
    path: str
    old: str
    new: str
    tests: str


MUTANTS: tuple[Mutant, ...] = (
    Mutant(
        "one-shot: no barrier before the reduce",
        ONE,
        "        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)\n",
        "",
        "delays",
    ),
    Mutant(
        "one-shot: no barrier after the reduce",
        ONE,
        "        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)\n",
        "",
        "delays",
    ),
    Mutant(
        "one-shot: add the own input first",
        ONE,
        "acc = vec_tensor(peers[0], v, dtype, vec).load().to(Float32)",
        "acc = vec_tensor(mine, v, dtype, vec).load().to(Float32) * 0.0 + "
        "vec_tensor(peers[0], v, dtype, vec).load().to(Float32) * 0.0 + "
        "vec_tensor(mine, v, dtype, vec).load().to(Float32)",
        "virtual_ranks_match",
    ),
    Mutant(
        "one-shot: round after each add",
        ONE,
        "acc = acc + vec_tensor(peers[r], v, dtype, vec).load().to(Float32)",
        "acc = (acc + vec_tensor(peers[r], v, dtype, vec).load().to(Float32))"
        ".to(dtype).to(Float32)",
        "virtual_ranks_match",
    ),
    Mutant(
        "two-shot: no barrier before the reduce",
        TWO,
        "        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)\n",
        "",
        "delays",
    ),
    Mutant(
        "two-shot: no barrier before the gather copy",
        TWO,
        "        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)\n",
        "",
        "delays",
    ),
    Mutant(
        "two-shot: round after each add",
        TWO,
        "acc = acc + vec_tensor(mine, r * seg + i, dtype, vec).load().to(Float32)",
        "acc = (acc + vec_tensor(mine, r * seg + i, dtype, vec).load().to(Float32))"
        ".to(dtype).to(Float32)",
        "virtual_ranks_match",
    ),
    Mutant(
        "two-shot: segments ignore the end of the data",
        TWO,
        "    return cutlass.min(cutlass.max(n_vec - q * seg, Int32(0)), seg)",
        "    return seg",
        "virtual_ranks_match",
    ),
    Mutant(
        "barrier: wait does not wait",
        SYNC,
        '    _spin_cas(flag, 1, 0, "acquire", deadline, bounded)',
        "    pass",
        "delays",
    ),
    Mutant(
        "communicator: drop the tail",
        COMM,
        "        if tail:\n",
        "        if False:\n",
        "contract and fp32",
    ),
    Mutant(
        "oracle: reference starts from +0",
        NUMERICS,
        "    acc = inputs[0].to(torch.float64).clone()\n    for x in inputs[1:]:",
        "    acc = torch.zeros_like(inputs[0], dtype=torch.float64)\n    for x in inputs:",
        "neg_zero",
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
