# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from datetime import timedelta

import _backend_world as _world
import pytest
import torch
import torch.distributed as dist
from torch._C._distributed_c10d import PutOptions, WaitSignalOptions, WindowAccessType

from torchpyimpl.distributed.backends.pyccl import new_window, PycclBackend
from torchpyimpl.distributed.symmetric_memory import _symm_mem


pytestmark = [pytest.mark.gpu, pytest.mark.multi_gpu]

N = 4096
OFFSET = 100
SLEEP_CYCLES = 1 << 28


def _data(rank: int, step: int) -> torch.Tensor:
    return torch.arange(N, dtype=torch.float32) + 10000 * rank + 100000 * step


def _expected(source: int, step: int) -> torch.Tensor:
    want = torch.zeros(N)
    want[OFFSET:] = _data(source, step)[: N - OFFSET]
    return want


@_world.pyccl_worker
def _window_worker(rank: int, size: int) -> None:
    dev = torch.device("cuda", rank)
    backend = dist.group.WORLD._get_backend(dev)
    assert isinstance(backend, PycclBackend)
    assert backend.supports_tensor_alloc(dev)
    assert backend.supports_tensor_alloc(rank)
    assert not backend.supports_tensor_alloc(torch.device("cpu"))
    assert not dist.distributed_c10d._supports_window()
    with pytest.raises(RuntimeError, match="does not support new_window"):
        dist.distributed_c10d._new_window()
    with pytest.raises(ValueError, match="allocate_tensor: the device is cpu"):
        backend.allocate_tensor(N, dtype=torch.float32, device=torch.device("cpu"))

    dst = backend.allocate_tensor(N, dtype=torch.float32, device=dev)
    src = backend.allocate_tensor(N, dtype=torch.float32, device=dev)
    assert _symm_mem.find_covering(dst.data_ptr())[0] is not None
    dst.zero_()
    win = new_window(dst)
    src_win = new_window(src)
    peer, source = (rank + 1) % size, (rank - 1) % size

    for step, async_op in enumerate((False, True)):
        src.copy_(_data(rank, step))
        if rank == 0:
            torch.cuda._sleep(SLEEP_CYCLES)
        win.put(src[: N - OFFSET], peer, OFFSET, async_op).wait()
        win.wait_signal(source, async_op).wait()
        got = dst.clone()
        assert torch.equal(got.cpu(), _expected(source, step)), step
        dist.barrier()

    win.signal(peer, False).wait()
    win.wait_signal(source, False, WaitSignalOptions()).wait()
    torch.cuda.synchronize()

    assert win.map_remote_tensor(rank).data_ptr() == dst.data_ptr()
    if backend.communicator.nodes == 1:
        remote = win.map_remote_tensor(peer)
        assert torch.equal(remote.cpu(), _expected(rank, 1))
    else:
        with pytest.raises(ValueError, match="is on a different node"):
            win.map_remote_tensor(peer)
    assert win.get_attr(peer).access_type == WindowAccessType.UNIFIED
    with pytest.raises(ValueError, match=f"rank {size} is not in a group of {size}"):
        win.get_attr(size)

    with pytest.raises(RuntimeError, match="the window has a tensor"):
        win.tensor_register(dst)
    with pytest.raises(TypeError, match="has dtype torch.int32"):
        win.put(src.view(torch.int32), peer, 0, False)
    hinted = PutOptions()
    hinted.hints = {"fast": "1"}
    with pytest.raises(ValueError, match="pyccl takes no hints"):
        win.put(src, peer, 0, False, hinted)
    timed = PutOptions()
    timed.timeout = timedelta(seconds=1)
    with pytest.raises(ValueError, match="use the timeout of the group"):
        win.put(src, peer, 0, False, timed)
    with pytest.raises(ValueError, match="is not a valid peer"):
        win.put(src, rank, 0, False)

    dist.barrier()
    win.tensor_deregister()
    with pytest.raises(RuntimeError, match="the window has no tensor"):
        win.put(src, peer, 0, False)
    win.tensor_register(dst)
    win.tensor_deregister()
    src_win.tensor_deregister()


@pytest.mark.parametrize("nodes", _world.NODE_COUNTS)
def test_c10d_window_calls_map_to_pyccl_windows(nodes: int) -> None:
    _world.spawn(_window_worker, nodes=nodes, timeout=_world.SHORT)
