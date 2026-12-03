# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pathlib
import subprocess
import sys

import pytest


_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "benchmarks"
    / "symmetric_memory"
    / "bench_signal.py"
)
_SMALL = ("--batch", "2", "--iters", "1", "--warmup", "1")
_CONFIGS = (("on", "one"), ("off", "one"), ("on", "two"))


def _rows(backend: str, *args: str) -> set[tuple[str, ...]]:
    proc = subprocess.run(
        [sys.executable, str(_SCRIPT), "--backend", backend, *_SMALL, *args],
        capture_output=True,
        text=True,
        timeout=100,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr[-4000:]
    return {tuple(line.split()[:3]) for line in proc.stdout.splitlines()}


@pytest.mark.gpu
@pytest.mark.parametrize("backend", ["CUDA", "NCCL"])
def test_bench_signal_runs_on_one_gpu(backend: str) -> None:
    rows = _rows(backend, "--world-size", "1")
    assert {("put_wait", guard, streams) for guard, streams in _CONFIGS} <= rows


@pytest.mark.multi_gpu
@pytest.mark.peer_access
@pytest.mark.parametrize("backend", ["CUDA", "NCCL"])
def test_bench_signal_runs_on_all_gpus(backend: str) -> None:
    rows = _rows(backend)
    expected = {
        (op, guard, streams)
        for op in ("barrier", "barrier_cas", "put_wait")
        for guard, streams in _CONFIGS
    }
    assert expected <= rows
