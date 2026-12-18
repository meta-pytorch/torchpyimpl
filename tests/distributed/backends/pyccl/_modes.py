# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import torch


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import torch.distributed as dist


MODES = ["sync", "async", "graph"]
REPLAYS = 4


def run(
    mode: str, ops: Callable[[bool], Sequence[dist.Work | None]]
) -> torch.cuda.CUDAGraph | None:
    if mode == "graph":
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            ops(False)
        graph.replay()
        return graph
    for work in ops(mode == "async"):
        if work is not None:
            work.wait()
    return None


def replay(
    graph: torch.cuda.CUDAGraph,
    inputs: Sequence[Sequence[torch.Tensor]],
    targets: Sequence[torch.Tensor],
    outputs: Sequence[torch.Tensor],
) -> list[list[torch.Tensor]]:
    results = []
    for sources in inputs:
        for target, source in zip(targets, sources, strict=True):
            target.copy_(source)
        graph.replay()
        results.append([out.clone() for out in outputs])
    return results
