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
from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    ld_v4,
    mc_st_v4,
    st_v4,
    VEC_BYTES,
)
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


@cute.jit
def _copy(
    dst: Int64,
    src: Int64,
    start: Int32,
    end: Int32,
    shift: Int64,
    factor: Int64,
    kind: cutlass.Constexpr[Kind | None],
) -> None:
    """Copy the vectors ``[start, end)`` from ``src`` to ``dst``, with all threads.

    The source of vector ``i`` is at ``src + shift + 16 * i``. The copy
    applies scale_in of ``kind`` with ``factor``. If ``kind`` is None, the
    copy does not scale.
    """
    tidx, _, _ = cute.arch.thread_idx()
    i = start + tidx
    while i < end:
        offset = Int64(i) * Int64(VEC_BYTES)
        st_v4(dst + offset, scale_in(ld_v4(src + shift + offset), kind, factor))
        i = i + Int32(_THREADS)


@cute.jit
def _part(
    s: Int32, per_rank: Int32, per_block: Int32, n_vec: Int32
) -> tuple[Int32, Int32]:
    """Return the vector range of this block in the part of rank ``s``."""
    bidx, _, _ = cute.arch.block_idx()
    start = s * per_rank + bidx * per_block
    end = start + per_block
    if end > (s + Int32(1)) * per_rank:
        end = (s + Int32(1)) * per_rank
    if end > n_vec:
        end = n_vec
    return start, end


@cute.jit
def _copy_parts(
    dst: Int64,
    src: Int64,
    per_rank: Int32,
    per_block: Int32,
    n_vec: Int32,
    in_stride: Int32,
    factor: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind | None],
) -> None:
    """Copy the vectors of this block in each rank part from ``src`` to ``dst``.

    In ``src``, part ``s`` starts ``s * in_stride`` vectors after ``src``. In
    ``dst``, the parts have no gaps.
    """
    for s in cutlass.range_constexpr(world_size):
        start, end = _part(Int32(s), per_rank, per_block, n_vec)
        shift = Int64(s) * Int64(in_stride - per_rank) * Int64(VEC_BYTES)
        _copy(dst, src, start, end, shift, factor, kind)


@cute.kernel
def _two_shot_kernel(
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
    per_rank: Int32,
    per_block: Int32,
    in_stride: Int32,
    write_out: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
    staged: cutlass.Constexpr[bool],
    scatter: cutlass.Constexpr[bool],
) -> None:
    """Two-shot (HT) all-reduce, reduce or reduce-scatter.

    The reduction must be a multimem kind (Reduction.multimem).

    Algorithm:
        1. If ``staged``, each block copies its vectors of all rank parts of
           ``inp`` to the staging buffer of this rank (``data``). Without
           ``staged``, ``data`` is the input in symmetric memory and the
           kernel reads it directly. An all-reduce then works in place. For
           a MUL scale, the staged copy multiplies each value by the factor
           (scale_in).
        2. block_barrier: the buffers of all ranks have the data.
        3. Rank ``r`` owns part ``r``. For each vector of its part, a thread
           reads the reduction over all ranks with multimem.ld_reduce, and
           applies scale_out. For an all-reduce, it writes the result to every
           rank with multimem.st. For a reduce-scatter (``scatter``), it
           writes the result only to ``out`` of this rank, at the offset of
           the vector in part ``r``.
        4. block_barrier. Then, if ``staged``, not ``scatter`` and
           ``write_out`` is not 0, each block copies its vectors of all rank
           parts from ``data`` to ``out``. For a reduce, only the root has a
           ``write_out`` that is not 0, so the tensors of the other ranks do
           not change.
        After an abort, the kernel does not do the next steps.

    Tiling:
        The data is ``n_vec`` vectors of 16 bytes, in ``world_size`` parts of
        ``per_rank`` vectors. The grid has up to MAX_BLOCKS blocks of 512
        threads. In each part, block ``b`` owns the vectors ``[b * per_block,
        (b + 1) * per_block)``. Each thread takes every 512th vector of its
        range. All ranks use the same grid, because block_barrier pairs block
        ``b`` of each rank.

    Args:
        inp, out: addresses of the input and the output, 16-byte aligned.
        data, mc_data: local and multicast addresses of the buffer that the
            ranks reduce.
        counters, mc_pad, pad, abort_flag, rank: see block_barrier.
        n_vec: number of 16-byte vectors.
        per_rank: number of vectors in the part of each rank.
        per_block: number of vectors of each block in each part.
        in_stride: vectors from the start of one part of ``inp`` to the start
            of the next part, for the staged copy. ``per_rank`` for a dense
            input.
        write_out: 1 to copy the result from the staging buffer to ``out``
            in step 4, 0 to not copy it.
        timeout_ns: time in ns after which the kernel traps, or 0.
        scale, scale_ptr: the factor of PREMUL_SUM or of a float AVG. If
            ``scale_ptr`` is 0, ``scale`` holds the bits of the factor. Else
            the kernel reads the factor from ``scale_ptr``. See load_factor.
        world_size: number of ranks in the group.
        kind: the Kind of the reduction: the data type, the op and the
            scale.
        staged: true to copy through the staging buffer, false to work in
            place on a tensor in symmetric memory.
        scatter: true for a reduce-scatter, false for an all-reduce.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        All-reduce: messages above the one-shot limit. The staged form takes
        any size: the host splits a large tensor into chunks of the staging
        buffer. The in-place form takes a tensor in symmetric memory of any
        size, in one launch and without copies. Reduce-scatter: staged at any
        size, in chunks. Each launch takes the same slice of each rank part,
        so ``in_stride`` is the size of a full part. Or in place on an input
        in symmetric memory, in one launch. Reduce: staged at any size, in
        chunks, as the staged all-reduce.
    """
    deadline = deadline_after(timeout_ns)
    factor = load_factor(scale, scale_ptr, kind)
    if cutlass.const_expr(staged):
        _copy_parts(
            data, inp, per_rank, per_block, n_vec, in_stride, factor, world_size, kind
        )
    aborted = block_barrier(
        counters, mc_pad, pad, abort_flag, rank, deadline, world_size
    )
    if aborted == Int32(0):
        start, end = _part(rank, per_rank, per_block, n_vec)
        i = start + cute.arch.thread_idx()[0]
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            sums = mc_ld_reduce_v4(mc_data + offset, kind)
            sums = scale_out(sums, kind, factor, world_size, staged)
            if cutlass.const_expr(scatter):
                st_v4(out + Int64(i - rank * per_rank) * Int64(VEC_BYTES), sums)
            else:
                mc_st_v4(mc_data + offset, sums)
            i = i + Int32(_THREADS)
        aborted = block_barrier(
            counters, mc_pad, pad, abort_flag, rank, deadline, world_size
        )
        if (
            cutlass.const_expr(staged and not scatter)
            and aborted == Int32(0)
            and (write_out != Int32(0))
        ):
            _copy_parts(
                out, data, per_rank, per_block, n_vec, per_rank, factor, world_size,
                None,
            )  # fmt: skip


@cute.jit
def _launch_two_shot(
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
    per_rank: Int32,
    per_block: Int32,
    in_stride: Int32,
    write_out: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind],
    staged: cutlass.Constexpr[bool],
    scatter: cutlass.Constexpr[bool],
    stream: cuda_driver.CUstream,
) -> None:
    _two_shot_kernel(
        inp, out, data, mc_data, counters, mc_pad, pad, abort_flag, rank, n_vec,
        per_rank, per_block, in_stride, write_out, timeout_ns, scale, scale_ptr,
        world_size, kind, staged, scatter,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _two_shot(
    world_size: int, kind: Kind, staged: bool, scatter: bool, device: int
) -> Launcher:
    types = (Int64,) * 8 + (Int32,) * 6 + (Int64,) * 3 + (Int32,)
    return Launcher(_launch_two_shot, types, world_size, kind, staged, scatter)


def _launch(
    launch: Launcher,
    inp: int,
    out: int,
    data: int,
    mc_data: int,
    n_vec: int,
    scale: tuple[int, int],
    ws: Workspace,
    rank: int,
    world_size: int,
    stream: int,
    timeout_ns: int,
    in_stride: int = 0,
    write_out: bool = True,
) -> None:
    """Compute the tiling, then launch one two-shot kernel on ``n_vec`` vectors.

    An ``in_stride`` of 0 means a dense input.
    """
    per_rank = -(-n_vec // world_size)
    blocks = min(MAX_BLOCKS, -(-per_rank // _THREADS))
    per_block = -(-per_rank // blocks)
    launch(
        stream, inp, out, data, mc_data, ws.counters.data_ptr(), ws.mc_pad, ws.pad,
        ws.abort_flag.data_ptr(), rank, n_vec, per_rank, per_block,
        in_stride or per_rank, int(write_out), timeout_ns, *scale, blocks,
    )  # fmt: skip


def two_shot_all_reduce(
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
    """Launch the two-shot kernel through the staging buffer, in chunks.

    ``nbytes`` must be a multiple of 16. All ranks must call it with the same
    ``nbytes``.
    """
    launch = _two_shot(world_size, red.kind, True, False, device)
    scale, scale_ptr, _keep = red.scale_args(device)
    chunk = ws.nbytes // VEC_BYTES * VEC_BYTES
    for offset in range(0, nbytes, chunk):
        n_vec = min(chunk, nbytes - offset) // VEC_BYTES
        _launch(
            launch, inp + offset, out + offset, ws.data, ws.mc_data, n_vec,
            (scale, scale_ptr), ws, rank, world_size, stream, timeout_ns,
        )  # fmt: skip


def two_shot_reduce(
    inp: int,
    out: int,
    nbytes: int,
    red: Reduction,
    ws: Workspace,
    *,
    root: int,
    rank: int,
    world_size: int,
    device: int,
    stream: int,
    timeout_ns: int,
) -> None:
    """Launch the two-shot kernel for a reduce, through the staging buffer.

    All ranks reduce as in the staged all-reduce, in chunks of the staging
    buffer. Only the rank ``root`` copies the result to ``out``. ``nbytes``
    must be a multiple of 16. All ranks must call it with the same ``nbytes``
    and ``root``.
    """
    launch = _two_shot(world_size, red.kind, True, False, device)
    scale, scale_ptr, _keep = red.scale_args(device)
    chunk = ws.nbytes // VEC_BYTES * VEC_BYTES
    for offset in range(0, nbytes, chunk):
        n_vec = min(chunk, nbytes - offset) // VEC_BYTES
        _launch(
            launch, inp + offset, out + offset, ws.data, ws.mc_data, n_vec,
            (scale, scale_ptr), ws, rank, world_size, stream, timeout_ns,
            write_out=rank == root,
        )  # fmt: skip


def two_shot_all_reduce_symmetric(
    ptr: int,
    mc_ptr: int,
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
    """Launch the two-shot kernel in place on a tensor in symmetric memory.

    ``ptr`` and ``mc_ptr`` are the local and multicast addresses of the tensor.
    All ranks must use views at the same offset of the allocation.
    """
    launch = _two_shot(world_size, red.kind, False, False, device)
    scale, scale_ptr, _keep = red.scale_args(device)
    _launch(
        launch, ptr, ptr, ptr, mc_ptr, nbytes // VEC_BYTES, (scale, scale_ptr), ws,
        rank, world_size, stream, timeout_ns,
    )  # fmt: skip


def reduce_scatter(
    inp: int,
    mc_inp: int,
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
    """Launch the two-shot kernel for a reduce-scatter.

    ``inp`` holds ``world_size`` parts of ``nbytes``, and ``out`` gets the sum of
    part ``rank``. If ``mc_inp`` is 0, the kernel copies ``inp`` through the
    staging buffer, in chunks. Else ``mc_inp`` is the multicast address of
    ``inp`` in symmetric memory, and one launch reads it directly.
    """
    staged = mc_inp == 0
    launch = _two_shot(world_size, red.kind, staged, True, device)
    scale, scale_ptr, _keep = red.scale_args(device)
    if not staged:
        _launch(
            launch, inp, out, inp, mc_inp, world_size * nbytes // VEC_BYTES,
            (scale, scale_ptr), ws, rank, world_size, stream, timeout_ns,
        )  # fmt: skip
        return
    chunk = ws.nbytes // world_size // VEC_BYTES * VEC_BYTES
    for offset in range(0, nbytes, chunk):
        n_vec = world_size * min(chunk, nbytes - offset) // VEC_BYTES
        _launch(
            launch, inp + offset, out + offset, ws.data, ws.mc_data, n_vec,
            (scale, scale_ptr), ws, rank, world_size, stream, timeout_ns,
            nbytes // VEC_BYTES,
        )  # fmt: skip
