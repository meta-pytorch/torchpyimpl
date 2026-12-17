# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

from torch.distributed.constants import default_pg_nccl_timeout

from torchpyimpl.distributed.backends._compat import BackendBase


if TYPE_CHECKING:
    import os
    from datetime import timedelta


BACKEND_NAME = "pyccl"


class PyCCLOptions(BackendBase.Options):
    """Options of a pyccl process group.

    ``cost_model`` is a JSON file from PerfModel.save(). The group loads the
    curves for its GPU and its size from it. If it is None, the group uses the
    file in TORCHPYIMPL_PYCCL_COST_MODEL, or the default curves.
    """

    def __init__(
        self,
        *,
        is_high_priority_stream: bool = False,
        timeout: timedelta | None = None,
        cost_model: str | os.PathLike[str] | None = None,
    ) -> None:
        super().__init__(BACKEND_NAME, timeout or default_pg_nccl_timeout)
        self.is_high_priority_stream = is_high_priority_stream
        self.cost_model = cost_model

    def derive(
        self,
        ranks: list[int],
        opts: BackendBase.Options | None,
    ) -> PyCCLOptions:
        child = PyCCLOptions(
            is_high_priority_stream=getattr(
                opts, "is_high_priority_stream", self.is_high_priority_stream
            ),
            timeout=opts._timeout if opts is not None else self._timeout,
            cost_model=getattr(opts, "cost_model", self.cost_model),
        )
        parent = self.global_ranks_in_group
        child.global_ranks_in_group = [parent[r] for r in ranks] if parent else ranks
        child.group_name = opts.group_name if opts is not None else self.group_name
        return child

    def __copy__(self) -> PyCCLOptions:
        other = PyCCLOptions(
            is_high_priority_stream=self.is_high_priority_stream,
            timeout=self._timeout,
            cost_model=self.cost_model,
        )
        other.global_ranks_in_group = list(self.global_ranks_in_group)
        other.group_name = self.group_name
        return other

    def __repr__(self) -> str:
        return (
            f"PyCCLOptions(is_high_priority_stream={self.is_high_priority_stream}, "
            f"timeout={self._timeout}, cost_model={self.cost_model!r})"
        )
