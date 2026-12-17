# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Staged and symmetric copy kernels for pyccl.

The staged kernels run all-gather, gather, broadcast and scatter. The symmetric
kernels run all-gather and broadcast. They take data of any size. A staged
kernel copies each part into the staging buffer of every rank with multicast
stores, and then from the local staging buffer to the output. A symmetric
kernel writes directly to a tensor in symmetric memory, through its multicast
address.
"""

from __future__ import annotations

import functools

import cutlass
import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver  # noqa: TC002
from cutlass import Int32, Int64

from torchpyimpl.distributed.backends.pyccl._buffers import MAX_BLOCKS, Workspace
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    ld_v4,
    mc_st_v4,
    st_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import (
    block_barrier,
    deadline_after,
)


_THREADS = 512
_UNROLL = 4

ALL_GATHER, GATHER, BROADCAST, SCATTER = range(4)


@cute.jit
def _copy(
    dst: Int64,
    src: Int64,
    start: Int32,
    end: Int32,
    multicast: cutlass.Constexpr[bool],
) -> None:
    """Copy the vectors ``[start, end)`` from ``src`` to ``dst``, with all threads.

    With ``multicast``, the stores go to the memory of every rank.
    """
    tidx, _, _ = cute.arch.thread_idx()
    i = start + tidx
    while i + Int32((_UNROLL - 1) * _THREADS) < end:
        offsets = [
            Int64(i + Int32(u * _THREADS)) * Int64(VEC_BYTES) for u in range(_UNROLL)
        ]
        vals = [ld_v4(src + offset) for offset in offsets]
        for offset, v in zip(offsets, vals, strict=True):
            if cutlass.const_expr(multicast):
                mc_st_v4(dst + offset, v)
            else:
                st_v4(dst + offset, v)
        i = i + Int32(_UNROLL * _THREADS)
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        if cutlass.const_expr(multicast):
            mc_st_v4(dst + offset, ld_v4(src + offset))
        else:
            st_v4(dst + offset, ld_v4(src + offset))
        i = i + Int32(_THREADS)


@cute.kernel
def _staged_kernel(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    per_block: Int32,
    stride: Int64,
    in_stride: Int64,
    out_stride: Int64,
    timeout_ns: Int64,
    world_size: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
    staged: cutlass.Constexpr[bool],
) -> None:
    """Staged or symmetric all-gather, gather, broadcast or scatter.

    Algorithm:
        1. block_barrier: no rank writes the buffer before all peers read the
           data of the last op.
        2. Each block writes its vectors to the buffer of every rank with
           multicast stores (multimem.st). ALL_GATHER and GATHER: each rank
           writes its input to part ``rank``. BROADCAST: only the root writes
           its input. SCATTER: only the root writes part ``p`` of its input to
           part ``p``.
        3. block_barrier: the buffers of all ranks have the data.
        4. If ``staged``, each block copies its vectors from the local staging
           buffer (``data``) to ``out``: ALL_GATHER copies all parts, GATHER
           copies all parts on the root only, BROADCAST copies the buffer on
           the other ranks and SCATTER copies part ``rank``. Without
           ``staged``, the buffer is the output in symmetric memory, and there
           is no copy.
        After an abort, the kernel does not do the next steps.

    Tiling:
        Each part is ``n_vec`` vectors of 16 bytes. The grid has up to
        MAX_BLOCKS blocks of 512 threads. Block ``b`` owns the vectors
        ``[b * per_block, (b + 1) * per_block)`` of each part. Each thread
        takes every 512th vector, four vectors at a time. All ranks use the
        same grid, because block_barrier pairs block ``b`` of each rank.

    Args:
        inp: address of the input of this rank.
        out: address of the output of this rank.
        data: address of the staging buffer of this rank.
        mc_data: multicast address of the buffer: the staging buffer, or
            the output in symmetric memory.
        counters: device address of the per-block epoch counters.
        mc_pad: multicast address of the pad of the group.
        pad: address of the pad of this rank.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        root: the root rank for GATHER, BROADCAST and SCATTER, else -1.
        n_vec: number of 16-byte vectors of each part.
        per_block: number of vectors of each block in each part.
        stride: bytes between two parts in the buffer.
        in_stride: bytes between two parts in the input of the root, for
            SCATTER.
        out_stride: bytes between two parts in ``out``.
        timeout_ns: time in ns after which the kernel traps, or 0.
        world_size: number of ranks in the group.
        mode: ALL_GATHER, GATHER, BROADCAST or SCATTER.
        staged: true to copy through the staging buffer, false for an output
            in symmetric memory. Only ALL_GATHER and BROADCAST have the
            symmetric form.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        Any size. For the staged form, the host splits a large input into
        chunks of the staging buffer. The symmetric form takes a tensor in
        symmetric memory of any size, in one launch.
    """
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    start = bidx * per_block
    end = start + per_block
    if end > n_vec:
        end = n_vec
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        if cutlass.const_expr(mode in (ALL_GATHER, GATHER)):
            _copy(mc_data + Int64(rank) * stride, inp, start, end, True)
        if cutlass.const_expr(mode == BROADCAST):
            if rank == root:
                _copy(mc_data, inp, start, end, True)
        if cutlass.const_expr(mode == SCATTER):
            if rank == root:
                for p in cutlass.range_constexpr(world_size):
                    dst = mc_data + Int64(p) * stride
                    _copy(dst, inp + Int64(p) * in_stride, start, end, True)
        aborted = block_barrier(
            counters, mc_pad, pad, abort_flag, rank, deadline, world_size
        )
        if cutlass.const_expr(staged):
            keep = aborted == Int32(0)
            if cutlass.const_expr(mode == GATHER):
                keep = keep & (rank == root)
            if cutlass.const_expr(mode == BROADCAST):
                keep = keep & (rank != root)
            if keep:
                if cutlass.const_expr(mode in (ALL_GATHER, GATHER)):
                    for p in cutlass.range_constexpr(world_size):
                        dst = out + Int64(p) * out_stride
                        _copy(dst, data + Int64(p) * stride, start, end, False)
                if cutlass.const_expr(mode == BROADCAST):
                    _copy(out, data, start, end, False)
                if cutlass.const_expr(mode == SCATTER):
                    _copy(out, data + Int64(rank) * stride, start, end, False)


@cute.jit
def _launch_staged(
    inp: Int64,
    out: Int64,
    data: Int64,
    mc_data: Int64,
    counters: Int64,
    mc_pad: Int64,
    pad: Int64,
    abort_flag: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    per_block: Int32,
    stride: Int64,
    in_stride: Int64,
    out_stride: Int64,
    timeout_ns: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    mode: cutlass.Constexpr[int],
    staged: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _staged_kernel(
        inp, out, data, mc_data, counters, mc_pad, pad, abort_flag, rank, root,
        n_vec, per_block, stride, in_stride, out_stride, timeout_ns, world_size,
        mode, staged,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _staged(world_size: int, mode: int, staged: bool, device: int) -> Launcher:
    types = (Int64,) * 8 + (Int32,) * 4 + (Int64,) * 4 + (Int32,)
    return Launcher(_launch_staged, types, world_size, mode, staged)


def _run(
    mode: int,
    staged: bool,
    inp: int,
    out: int,
    data: int,
    mc_data: int,
    nbytes: int,
    stride: int,
    in_stride: int,
    out_stride: int,
    ws: Workspace,
    root: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the kernel in ``mode`` on ``nbytes`` in each part."""
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    _staged(world_size, mode, staged, device)(
        stream, inp, out, data, mc_data, ws.counters.data_ptr(), ws.mc_pad, ws.pad,
        ws.abort_flag.data_ptr(), rank, root, n_vec, per_block, stride, in_stride,
        out_stride, timeout_ns, blocks,
    )  # fmt: skip


def _chunk(ws: Workspace, world_size: int) -> int:
    """Return the bytes of one part that fit the staging buffer."""
    return ws.nbytes // world_size // VEC_BYTES * VEC_BYTES


def staged_all_gather(
    inp: int,
    out: int,
    nbytes: int,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
    root: int = -1,
) -> None:
    """All-gather ``nbytes`` from each rank through the staging buffer.

    The host splits a large input into chunks of the staging buffer. With a
    ``root``, it is a gather: only the root copies the parts to ``out``.
    """
    mode = ALL_GATHER if root < 0 else GATHER
    chunk = _chunk(ws, world_size)
    for off in range(0, nbytes, chunk):
        n = min(chunk, nbytes - off)
        _run(
            mode, True, inp + off, out + off, ws.data, ws.mc_data, n, n, 0, nbytes,
            ws, root, rank, world_size, device, stream, timeout_ns,
        )  # fmt: skip


def symmetric_all_gather(
    inp: int,
    mc_out: int,
    nbytes: int,
    ws: Workspace,
    *,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """All-gather ``nbytes`` from each rank into an output in symmetric memory.

    ``mc_out`` is the multicast address of the output. Each rank writes its
    part directly, in one launch of any size.
    """
    _run(
        ALL_GATHER, False, inp, 0, 0, mc_out, nbytes, nbytes, 0, 0, ws, -1, rank,
        world_size, device, stream, timeout_ns,
    )  # fmt: skip


def staged_broadcast(
    ptr: int,
    nbytes: int,
    ws: Workspace,
    *,
    root: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Broadcast ``nbytes`` at ``ptr`` from ``root``, through the staging buffer."""
    chunk = ws.nbytes // VEC_BYTES * VEC_BYTES
    for off in range(0, nbytes, chunk):
        n = min(chunk, nbytes - off)
        _run(
            BROADCAST, True, ptr + off, ptr + off, ws.data, ws.mc_data, n, 0, 0, 0,
            ws, root, rank, world_size, device, stream, timeout_ns,
        )  # fmt: skip


def symmetric_broadcast(
    ptr: int,
    mc_ptr: int,
    nbytes: int,
    ws: Workspace,
    *,
    root: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Broadcast ``nbytes`` at ``ptr`` from ``root``, in place in symmetric memory.

    ``mc_ptr`` is the multicast address of the tensor. The root writes it
    directly to all ranks, in one launch of any size.
    """
    _run(
        BROADCAST, False, ptr, ptr, ptr, mc_ptr, nbytes, 0, 0, 0, ws, root, rank,
        world_size, device, stream, timeout_ns,
    )  # fmt: skip


def staged_scatter(
    inp: int,
    out: int,
    nbytes: int,
    ws: Workspace,
    *,
    root: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Scatter ``nbytes`` to each rank from ``root``, through the staging buffer."""
    chunk = _chunk(ws, world_size)
    for off in range(0, nbytes, chunk):
        n = min(chunk, nbytes - off)
        _run(
            SCATTER, True, inp + off, out + off, ws.data, ws.mc_data, n, n, nbytes,
            0, ws, root, rank, world_size, device, stream, timeout_ns,
        )  # fmt: skip
