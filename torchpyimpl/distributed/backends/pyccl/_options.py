# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import json
from typing import Any, TYPE_CHECKING

from torchpyimpl.distributed.backends._compat import BackendBase
from torchpyimpl.distributed.comms.pyccl._communicator import (
    DEFAULT_SCRATCH_BYTES,
    MAX_SCRATCH_BYTES,
)
from torchpyimpl.distributed.comms.pyccl._multinode import (
    DEFAULT_LL_BYTES,
    DEFAULT_NET_CHUNK_BYTES,
    DEFAULT_NET_LAG,
    DEFAULT_P2P_CHUNK_BYTES,
    DEFAULT_P2P_QPS_PER_NIC,
    PART_BYTES,
)
from torchpyimpl.distributed.comms.pyccl._one_sided import (
    DEFAULT_RMA_QPS_PER_NIC,
    DEFAULT_SIGNALS,
    MAX_RMA_QPS_PER_NIC,
)
from torchpyimpl.distributed.comms.pyccl.algorithms._common import VEC_BYTES


if TYPE_CHECKING:
    import torch.distributed as dist


BACKEND_NAME: str = "pyccl"

_LIMITS: dict[str, tuple[int, int | None, int]] = {
    "scratch_bytes": (2 * VEC_BYTES, MAX_SCRATCH_BYTES, 1),
    "net_chunk_bytes": (1, None, 1),
    "net_lag": (1, None, 1),
    "ll_bytes": (VEC_BYTES, None, VEC_BYTES),
    "p2p_chunk_bytes": (1, None, 1),
    "p2p_qps_per_nic": (1, None, 1),
    "part_bytes": (1, None, 1),
    "signals": (1, None, 1),
    "rma_qps_per_nic": (1, MAX_RMA_QPS_PER_NIC, 1),
}
SETTINGS: tuple[str, ...] = tuple(_LIMITS)


class PycclOptions(BackendBase.Options):
    def __init__(
        self,
        *,
        scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
        net_chunk_bytes: int = DEFAULT_NET_CHUNK_BYTES,
        net_lag: int = DEFAULT_NET_LAG,
        ll_bytes: int = DEFAULT_LL_BYTES,
        p2p_chunk_bytes: int = DEFAULT_P2P_CHUNK_BYTES,
        p2p_qps_per_nic: int = DEFAULT_P2P_QPS_PER_NIC,
        part_bytes: int = PART_BYTES,
        signals: int = DEFAULT_SIGNALS,
        rma_qps_per_nic: int = DEFAULT_RMA_QPS_PER_NIC,
        node: str | None = None,
    ) -> None:
        super().__init__(BACKEND_NAME)
        self.scratch_bytes = scratch_bytes
        self.net_chunk_bytes = net_chunk_bytes
        self.net_lag = net_lag
        self.ll_bytes = ll_bytes
        self.p2p_chunk_bytes = p2p_chunk_bytes
        self.p2p_qps_per_nic = p2p_qps_per_nic
        self.part_bytes = part_bytes
        self.signals = signals
        self.rma_qps_per_nic = rma_qps_per_nic
        self.node = node
        check(self)

    def settings(self) -> dict[str, Any]:
        check(self)
        return {name: getattr(self, name) for name in (*SETTINGS, "node")}

    def __repr__(self) -> str:
        fields = ", ".join(
            f"{name}={getattr(self, name, None)!r}" for name in (*SETTINGS, "node")
        )
        return f"PycclOptions({fields})"


def check(options: PycclOptions) -> None:
    for name, (low, high, multiple) in _LIMITS.items():
        value = getattr(options, name)
        if not isinstance(value, int) or isinstance(value, bool):
            raise TypeError(f"PycclOptions.{name} must be an int, got {value!r}")
        if value < low or (high is not None and value > high):
            limit = f"in the range [{low}, {high}]" if high else f"{low} or more"
            raise ValueError(f"PycclOptions.{name} must be {limit}, got {value}")
        if value % multiple:
            raise ValueError(
                f"PycclOptions.{name} must be a multiple of {multiple}, got {value}"
            )
    node = options.node
    if node is not None and (not isinstance(node, str) or not node):
        raise ValueError(f"PycclOptions.node must be None or a node name, got {node!r}")


def agree(
    store: dist.Store, prefix: str, rank: int, world_size: int, options: PycclOptions
) -> None:
    mine = options.settings()
    store.set(f"{prefix}/{rank}", json.dumps([mine[name] for name in SETTINGS]))
    keys = [f"{prefix}/{r}" for r in range(world_size)]
    values = [json.loads(v) for v in store.multi_get(keys)]
    differ = [
        f"{name} by rank: {[v[i] for v in values]}"
        for i, name in enumerate(SETTINGS)
        if any(v[i] != values[0][i] for v in values)
    ]
    if differ:
        raise ValueError(
            f"pyccl: the ranks gave different pg_options. Give the same options on "
            f"all ranks. {'; '.join(differ)}"
        )
