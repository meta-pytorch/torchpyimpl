# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.backends.pyccl._buffers import MAX_BLOCKS, Workspace
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import ld_v4, st_v4, VEC_BYTES
from torchpyimpl.distributed.backends.pyccl.kernels._reduce import (
    Kind,
    load_factor,
    mc_ld_reduce_v4,
    Reduction,
    scale_in,
    scale_out,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import (
    block_barrier,
    deadline_after,
)


_THREADS = 512


@cute.kernel
def _one_shot_kernel(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
) -> None:
    """One-shot all-reduce: each rank reduces the whole tensor.

    The reduction must be a multimem kind (Reduction.multimem).

    Algorithm:
        1. Each block copies its part of ``inp`` to the staging buffer of
           this rank (``data``). For a MUL scale, the copy multiplies each
           value by the factor (scale_in).
        2. block_barrier: the staging buffers of all ranks have the data.
        3. For each 16-byte vector of the part, one multimem.ld_reduce on
           ``mc_data`` reads the reduction over all ranks. For a DIV scale,
           the thread divides it by world_size (scale_out). The thread stores
           the result to ``out``.
        4. block_barrier: no rank writes its staging buffer again before all
           peers read it.
        After an abort, the kernel does not do steps 3 and 4.

    Tiling:
        The data is ``n_vec`` vectors of 16 bytes. The grid has up to
        MAX_BLOCKS blocks of 512 threads. Block ``b`` owns the vectors
        ``[b * per_block, (b + 1) * per_block)``. Each thread takes every
        512th vector of that range. All ranks use the same grid, because
        block_barrier pairs block ``b`` of each rank.

    Args:
        inp, out: addresses of the input and the output, 16-byte aligned.
            They can be the same address.
        data, mc_data: local and multicast addresses of the staging buffer.
        counters, mc_pad, pad, abort_flag, rank: see block_barrier.
        n_vec: number of 16-byte vectors.
        per_block: number of vectors of each block.
        timeout_ns: time in ns after which the kernel traps, or 0.
        scale, scale_ptr: the factor of PREMUL_SUM or of a float AVG. If
            ``scale_ptr`` is 0, ``scale`` holds the bits of the factor. Else
            the kernel reads the factor from ``scale_ptr``. See load_factor.
        world_size: number of ranks in the group.
        kind: the Kind of the reduction: the data type, the op and the
            scale.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        Small tensors that fit the staging buffer. Each GPU reads the data
        of all ranks, so the time increases quickly with the size.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    start = bidx * per_block
    end = start + per_block
    if end > n_vec:
        end = n_vec
    factor = load_factor(scale, scale_ptr, kind)
    i = start + tidx
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        st_v4(data + offset, scale_in(ld_v4(inp + offset), kind, factor))
        i = i + Int32(_THREADS)
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        i = start + tidx
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            total = mc_ld_reduce_v4(mc_data + offset, kind)
            st_v4(out + offset, scale_out(total, kind, factor, world_size, True))
            i = i + Int32(_THREADS)
        block_barrier(counters, mc_pad, pad, abort_flag, rank, deadline, world_size)


@cute.jit
def _launch_one_shot(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
    stream: cuda_driver.CUstream,
) -> None:
    _one_shot_kernel(
        inp, out, data, mc_data, counters, mc_pad, pad, abort_flag, rank, n_vec,
        per_block, timeout_ns, scale, scale_ptr, world_size, kind,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _one_shot(world_size: int, kind: Kind, device: int) -> Launcher:
    types = (Int64,) * 8 + (Int32,) * 3 + (Int64,) * 3 + (Int32,)
    return Launcher(_launch_one_shot, types, world_size, kind)


def one_shot_all_reduce(
    inp: int,
    out: int,
    nbytes: int,
    red: Reduction,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the one-shot kernel on ``stream`` for ``nbytes`` at ``inp``.

    ``nbytes`` must be a multiple of 16 and fit the staging buffer of ``ws``.
    All ranks of the group must call it with the same ``nbytes``.
    """
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    scale, scale_ptr, _keep = red.scale_args(device)
    _one_shot(world_size, red.kind, device)(
        stream, inp, out, ws.data, ws.mc_data, ws.counters.data_ptr(), ws.mc_pad,
        ws.pad, ws.abort_flag.data_ptr(), rank, n_vec, per_block, timeout_ns, scale,
        scale_ptr, blocks,
    )  # fmt: skip
