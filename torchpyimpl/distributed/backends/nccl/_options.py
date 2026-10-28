# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import Any, TYPE_CHECKING

import nccl.core as nccl
import torch.distributed as dist
from torch.distributed.constants import default_pg_nccl_timeout

from torchpyimpl.distributed.backends._compat import BackendBase


if TYPE_CHECKING:
    from datetime import timedelta


BACKEND_NAME = "pynccl"

_UNSET_INT = -2147483648
_INT_FIELDS: dict[str, Any] = {
    "blocking": bool,
    "cga_cluster_size": int,
    "min_ctas": int,
    "max_ctas": int,
    "split_share": bool,
    "traffic_class": int,
    "collnet_enable": bool,
    "cta_policy": nccl.CTAPolicy,
    "nvls_ctas": int,
    "max_p2p_peers": int,
    "host_cft_mode": nccl.NcclHostCftMode,
    "nvls_host_mode": nccl.NcclNvlsHostMode,
}
_STR_FIELDS = ("net_name", "comm_name")


def nccl_config(config: object) -> nccl.NCCLConfig | None:
    if config is None or isinstance(config, nccl.NCCLConfig):
        return config
    if not isinstance(config, dist.ProcessGroupNCCL.NCCLConfig):
        raise TypeError(
            "pynccl config must be an nccl.core.NCCLConfig or a "
            f"ProcessGroupNCCL.NCCLConfig, got {type(config).__name__}"
        )
    fields = {
        name: convert(value)
        for name, convert in _INT_FIELDS.items()
        if (value := getattr(config, name, _UNSET_INT)) != _UNSET_INT
    }
    fields.update(
        {name: value for name in _STR_FIELDS if (value := getattr(config, name))}
    )
    return nccl.NCCLConfig(**fields)


class NCCLOptions(BackendBase.Options):
    def __init__(
        self,
        config: nccl.NCCLConfig | None = None,
        *,
        is_high_priority_stream: bool = False,
        timeout: timedelta | None = None,
    ) -> None:
        super().__init__(BACKEND_NAME, timeout or default_pg_nccl_timeout)
        self.config = config
        self.is_high_priority_stream = is_high_priority_stream

    def __copy__(self) -> NCCLOptions:
        other = NCCLOptions(
            self.config,
            is_high_priority_stream=self.is_high_priority_stream,
            timeout=self._timeout,
        )
        other.global_ranks_in_group = list(self.global_ranks_in_group)
        other.group_name = self.group_name
        return other

    def __repr__(self) -> str:
        return (
            f"NCCLOptions(config={self.config!r}, "
            f"is_high_priority_stream={self.is_high_priority_stream}, "
            f"timeout={self._timeout})"
        )
