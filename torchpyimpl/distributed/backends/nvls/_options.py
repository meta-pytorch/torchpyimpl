# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

from typing import TYPE_CHECKING

from torchpyimpl.distributed.backends.nccl._options import NCCLOptions


if TYPE_CHECKING:
    from datetime import timedelta

    import nccl.core as nccl


PROVIDERS: dict[str, str] = {"cuda": "CUDA", "nccl": "NCCL"}


def check_provider(provider: str) -> str:
    if provider not in PROVIDERS:
        raise ValueError(
            f"nvls: provider must be one of {sorted(PROVIDERS)}, got {provider!r}"
        )
    return provider


class NVLSOptions(NCCLOptions):
    def __init__(
        self,
        config: nccl.NCCLConfig | None = None,
        *,
        provider: str | None = None,
        is_high_priority_stream: bool = False,
        timeout: timedelta | None = None,
    ) -> None:
        super().__init__(
            config, is_high_priority_stream=is_high_priority_stream, timeout=timeout
        )
        self.provider = None if provider is None else check_provider(provider)

    @classmethod
    def of(cls, options: NCCLOptions, provider: str | None) -> NVLSOptions:
        other = cls(
            options.config,
            provider=provider,
            is_high_priority_stream=options.is_high_priority_stream,
            timeout=options._timeout,
        )
        other.global_ranks_in_group = list(options.global_ranks_in_group)
        other.group_name = options.group_name
        return other

    def __copy__(self) -> NVLSOptions:
        return NVLSOptions.of(self, self.provider)

    def __repr__(self) -> str:
        return (
            f"NVLSOptions(config={self.config!r}, provider={self.provider!r}, "
            f"is_high_priority_stream={self.is_high_priority_stream}, "
            f"timeout={self._timeout})"
        )
