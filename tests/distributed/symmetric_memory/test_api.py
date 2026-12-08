# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
import torch

import torchpyimpl.distributed.symmetric_memory as symm
import torchpyimpl.distributed.symmetric_memory._symm_mem as sm
from torchpyimpl.distributed.symmetric_memory import _api


if TYPE_CHECKING:
    from collections.abc import Callable


def _handle_with_peer_outside_lsa_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> sm.SymmMemHandle:
    handle = sm.SymmMemHandle(
        buffer_ptr=0x200000,
        signal_pad_ptr=0x100000,
        buffer_ptrs=[0x200000, 0],
        signal_pad_ptrs=[0x100000, 0],
        buffer_ptrs_dev=0,
        signal_pad_ptrs_dev=0,
        signal_pad_ptrs_tensor=torch.empty(0, dtype=torch.int64),
        multicast_ptr=0,
        multicast_signal_pad_ptr=0,
        size=1024,
        offset=0,
        rank=0,
        world_size=2,
        comm_ptr=1,
        data_ptr=0x200000,
    )
    monkeypatch.setattr(sm, "get_cached_handle", lambda *_args: handle)
    return handle


PEER_CALLS: dict[str, Callable[[sm.SymmMemHandle], object]] = {
    "get_buffer": lambda h: _api.get_buffer(h, 1, (4,), torch.float32),
    "get_remote_tensor": lambda h: _api.get_remote_tensor(h, 1, (4,), torch.float32),
    "get_signal_pad": lambda h: _api.get_signal_pad(h, 1),
    "put_signal": lambda h: _api.put_signal(h, 1),
    "wait_signal": lambda h: _api.wait_signal(h, 1),
}


def test_set_backend_validation() -> None:
    assert sm.get_active_backend() == "CUDA"
    symm.set_backend("CUDA")
    with pytest.raises(ValueError):
        symm.set_backend("NVSHMEM")
    assert sm.get_active_backend() == "CUDA"


def test_default_signal_pad_size_matches_torch() -> None:
    assert symm.get_signal_pad_size() == 32 * 72 * 4


def test_set_signal_pad_size_rejects_nonpositive() -> None:
    with pytest.raises(ValueError):
        symm.set_signal_pad_size(0)
    with pytest.raises(ValueError):
        symm.set_signal_pad_size(-16)


def test_empty_rejects_non_cuda_device() -> None:
    with pytest.raises(ValueError, match="CUDA device"):
        symm.empty(4, device=torch.device("cpu"))


@pytest.mark.parametrize("name", list(PEER_CALLS))
def test_peer_outside_lsa_domain_is_rejected(
    monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    handle = _handle_with_peer_outside_lsa_domain(monkeypatch)
    with pytest.raises(RuntimeError, match="peer rank 1 is not in the NVLink"):
        PEER_CALLS[name](handle)


def test_barrier_rejects_a_group_outside_the_lsa_domain(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    handle = _handle_with_peer_outside_lsa_domain(monkeypatch)
    with pytest.raises(RuntimeError, match="ranks outside the NVLink"):
        _api.barrier(handle)
