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

from torchpyimpl.distributed.backends.pyccl._buffers import (
    BARRIER_ROWS,
    MAX_BLOCKS,
    Workspace,
)
from torchpyimpl.distributed.backends.pyccl.kernels._launch import Launcher
from torchpyimpl.distributed.backends.pyccl.kernels._ops import (
    GMEM,
    ld_v4,
    mc_st_release,
    mc_st_v4,
    st_v4,
    VEC_BYTES,
)
from torchpyimpl.distributed.backends.pyccl.kernels._reduce import (
    combine_v4,
    Kind,
    load_factor,
    pack_v4,
    Reduction,
    scale_in,
    scale_out,
    unpack_v4,
)
from torchpyimpl.distributed.backends.pyccl.kernels._sync import (
    deadline_after,
    wait_row,
)


_THREADS = 512

REDUCE, REDUCE_SCATTER, GATHER, BROADCAST, SCATTER, ALL_TO_ALL = range(6)
_CHUNKED = (REDUCE_SCATTER, SCATTER, ALL_TO_ALL)
_FROM_ROOT = (BROADCAST, SCATTER)
_TO_ROOT = (REDUCE, GATHER)


@cute.jit
def _push(
    dst: Int64,
    src: Int64,
    base: Int64,
    start: Int32,
    end: Int32,
    factor: Int64,
    kind: cutlass.Constexpr[Kind | None],
) -> None:
    """Copy the vectors ``[start, end)`` after ``base`` to the multicast ``dst``.

    All threads of the block copy, and the copy applies scale_in.
    """
    tidx, _, _ = cute.arch.thread_idx()
    i = start + tidx
    while i < end:
        offset = base + Int64(i) * Int64(VEC_BYTES)
        mc_st_v4(dst + offset, scale_in(ld_v4(src + offset), kind, factor))
        i = i + Int32(_THREADS)


def _reduction(kind: Kind | None) -> Kind:
    """Return ``kind`` for a mode with a reduction. Raise if it is None."""
    if kind is None:
        raise ValueError("An LL mode with a reduction must have a Kind.")
    return kind


@cute.kernel
def _ll_kernel(
    inp: Int64,
    out: Int64,
    bufs: Int64,
    mc_bufs: Int64,
    slot_bytes: Int64,
    pad: Int64,
    mc_pad: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind | None],
    mode: cutlass.Constexpr[int],
) -> None:
    """LL kernel: one flag round with two buffers, for many collectives.

    ``mode`` selects the collective. The LL kernel does all reduction kinds on
    the GPU, also the kinds that multimem.ld_reduce can not do.

    Algorithm:
        1. Thread 0 increments the LL epoch of the block. The parity of the
           epoch selects one of the two LL buffers. Thread 0 also writes the
           epoch to the slots of blocks ``b + grid``, ``b + 2 * grid``, ...,
           so that a later launch with more blocks starts from the same
           epoch.
        2. Each thread copies its vectors of ``inp`` to slot ``rank`` of the
           selected buffer on every rank, with multicast stores. For
           REDUCE_SCATTER, SCATTER and ALL_TO_ALL, ``inp`` has ``world_size``
           parts of ``n_vec`` vectors. The thread copies its vectors of each
           part, at the same offsets in the slot. For BROADCAST and SCATTER,
           only the root copies. For a "mul" scale, the copy multiplies each
           value by the factor.
        3. Thread 0 writes the epoch to the flag row of the block on every
           rank (release) and waits for the flags of all peers (wait_row).
           All ranks write the flag, also the ranks that copy no data.
        4. Each thread reads its vectors from the slots in the local buffer:
           REDUCE: it combines the slots of all ranks in rank order with
           combine_v4 (in float32 for 16-bit floats), applies scale_out and
           stores the result to ``out``. All ranks combine in the same order,
           so all ranks get the same result.
           REDUCE_SCATTER: the same, with part ``rank`` of each slot.
           GATHER: it copies the slot of rank ``r`` to part ``r`` of ``out``.
           ALL_TO_ALL: it copies part ``rank`` of the slot of rank ``r`` to
           part ``r`` of ``out``.
           BROADCAST: each rank, but not the root, copies the slot of the
           root to ``out``.
           SCATTER: it copies part ``rank`` of the slot of the root to
           ``out``.
           For REDUCE and GATHER with ``root`` of 0 or more, only the root
           does this step.
        The kernel has no second barrier. The next op uses the other buffer,
        and a rank can start the op after the next only when all peers have
        ended this op. After an abort, the kernel does not do step 4. The
        kernel writes to the peers before it reads the abort flag.

    Tiling:
        The data is ``n_vec`` vectors of 16 bytes in each part. The grid has
        up to MAX_BLOCKS blocks of 512 threads. Block ``b`` owns the vectors
        ``[b * per_block, (b + 1) * per_block)`` of each part and uses flag
        row ``BARRIER_ROWS + b``. Each thread takes every 512th vector of its
        block.

    Args:
        inp, out: addresses of the input and the output, 16-byte aligned.
            For GATHER and ALL_TO_ALL, ``out`` has ``world_size`` parts.
        bufs, mc_bufs: local and multicast addresses of the LL region: two
            buffers of ``world_size`` slots.
        slot_bytes: bytes of one slot.
        pad, mc_pad: local and multicast addresses of the pad.
        counters: device address of the counters. The status words start at
            MAX_BLOCKS, and the LL epochs start at 2 * MAX_BLOCKS.
        abort_flag: address of the abort flag, in pinned host memory.
        rank: rank of this process in the group.
        root: rank of the root for BROADCAST and SCATTER, and for REDUCE and
            GATHER to one rank. -1 for REDUCE and GATHER to all ranks.
        n_vec: number of 16-byte vectors in each part.
        per_block: number of vectors of each block in each part.
        timeout_ns: time in ns after which the kernel traps, or 0.
        scale, scale_ptr: the factor of PREMUL_SUM or of a float AVG. If
            ``scale_ptr`` is 0, ``scale`` holds the bits of the factor. Else
            the kernel reads the factor from ``scale_ptr``. See load_factor.
        world_size: number of ranks in the group.
        kind: the Kind of the reduction, or None for the modes without a
            reduction.
        mode: REDUCE, REDUCE_SCATTER, GATHER, BROADCAST, SCATTER or
            ALL_TO_ALL.

    Topology:
        All GPUs of the group are in one NVLink domain with multicast
        (NVLS), for example H100 or GB200 with NVSwitch.

    Sizes:
        Small messages. The data that one rank copies must fit one slot
        (ll_slot_bytes). For REDUCE_SCATTER, SCATTER and ALL_TO_ALL, this is
        all ``world_size`` parts. Each op has only one flag round, so this
        kernel has the lowest latency.
    """
    tidx, _, _ = cute.arch.thread_idx()
    bidx, _, _ = cute.arch.block_idx()
    deadline = deadline_after(timeout_ns)
    status = cute.make_ptr(Int32, counters, GMEM) + (Int32(MAX_BLOCKS) + bidx)
    if tidx == 0:
        blocks, _, _ = cute.arch.grid_dim()
        epochs = cute.make_ptr(Int32, counters, GMEM) + Int32(2 * MAX_BLOCKS)
        epoch = cute.arch.load((epochs + bidx).llvm_ptr, Int32) + Int32(1)
        j = bidx
        while j < Int32(MAX_BLOCKS):
            cute.arch.store((epochs + j).llvm_ptr, epoch)
            j = j + blocks
        cute.arch.store(status.llvm_ptr, epoch)
    cute.arch.sync_threads()
    epoch = cute.arch.load(status.llvm_ptr, Int32)
    buf = Int64(epoch & Int32(1)) * Int64(world_size) * slot_bytes
    start = bidx * per_block
    end = start + per_block
    if end > n_vec:
        end = n_vec
    mine = mc_bufs + buf + Int64(rank) * slot_bytes
    factor = load_factor(scale, scale_ptr, kind)
    chunk = Int64(n_vec) * Int64(VEC_BYTES)
    for c in cutlass.range_constexpr(world_size):
        if cutlass.const_expr(c == 0 or mode in _CHUNKED):
            base = Int64(c) * chunk
            if cutlass.const_expr(mode in _FROM_ROOT):
                if rank == root:
                    _push(mine, inp, base, start, end, factor, kind)
            else:
                _push(mine, inp, base, start, end, factor, kind)
    cute.arch.sync_threads()
    row = Int64((Int32(BARRIER_ROWS) + bidx) * world_size)
    if tidx == 0:
        mc_st_release(mc_pad + (row + Int64(rank)) * Int64(4), epoch)
        aborted = wait_row(
            pad + row * Int64(4), epoch, abort_flag, deadline, world_size
        )
        cute.arch.store(status.llvm_ptr, aborted)
    cute.arch.sync_threads()
    active = cute.arch.load(status.llvm_ptr, Int32) == Int32(0)
    if cutlass.const_expr(mode in _TO_ROOT):
        active = active & ((root < Int32(0)) | (rank == root))
    if cutlass.const_expr(mode == BROADCAST):
        active = active & (rank != root)
    if active:
        i = start + tidx
        while i < end:
            offset = Int64(i) * Int64(VEC_BYTES)
            slots = bufs + buf + offset
            if cutlass.const_expr(mode in (GATHER, ALL_TO_ALL)):
                if cutlass.const_expr(mode == ALL_TO_ALL):
                    slots = slots + Int64(rank) * chunk
                for peer in cutlass.range_constexpr(world_size):
                    peer_out = out + Int64(peer) * chunk + offset
                    st_v4(peer_out, ld_v4(slots + Int64(peer) * slot_bytes))
            if cutlass.const_expr(mode in _FROM_ROOT):
                if cutlass.const_expr(mode == SCATTER):
                    slots = slots + Int64(rank) * chunk
                st_v4(out + offset, ld_v4(slots + Int64(root) * slot_bytes))
            if cutlass.const_expr(mode in (REDUCE, REDUCE_SCATTER)):
                if cutlass.const_expr(mode == REDUCE_SCATTER):
                    slots = slots + Int64(rank) * chunk
                red_kind = _reduction(kind)
                acc = unpack_v4(ld_v4(slots), red_kind)
                for peer in cutlass.range_constexpr(1, world_size):
                    peer_slot = slots + Int64(peer) * slot_bytes
                    acc = combine_v4(acc, ld_v4(peer_slot), red_kind)
                total = scale_out(
                    pack_v4(acc, red_kind), red_kind, factor, world_size, True
                )
                st_v4(out + offset, total)
            i = i + Int32(_THREADS)


@cute.jit
def _launch_ll(
    inp: Int64,
    out: Int64,
    bufs: Int64,
    mc_bufs: Int64,
    slot_bytes: Int64,
    pad: Int64,
    mc_pad: Int64,
    counters: Int64,
    abort_flag: Int64,
    rank: Int32,
    root: Int32,
    n_vec: Int32,
    per_block: Int32,
    timeout_ns: Int64,
    scale: Int64,
    scale_ptr: Int64,
    blocks: Int32,
    world_size: cutlass.Constexpr[int],
    kind: cutlass.Constexpr[Kind | None],
    mode: cutlass.Constexpr[int],
    stream: cuda_driver.CUstream,
) -> None:
    _ll_kernel(
        inp, out, bufs, mc_bufs, slot_bytes, pad, mc_pad, counters, abort_flag,
        rank, root, n_vec, per_block, timeout_ns, scale, scale_ptr, world_size,
        kind, mode,
    ).launch(grid=[blocks, 1, 1], block=[_THREADS, 1, 1], stream=stream)  # fmt: skip


@functools.cache
def _ll(world_size: int, kind: Kind | None, mode: int, device: int) -> Launcher:
    types = (Int64,) * 9 + (Int32,) * 4 + (Int64,) * 3 + (Int32,)
    return Launcher(_launch_ll, types, world_size, kind, mode)


def ll_slot_bytes(ws: Workspace, world_size: int) -> int:
    """Return the bytes of one LL slot: half the LL region for each rank."""
    return ws.nbytes // (2 * world_size) // VEC_BYTES * VEC_BYTES


def ll_run(
    mode: int,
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
    red: Reduction | None = None,
    root: int = -1,
) -> None:
    """Launch the LL kernel in ``mode`` on ``nbytes`` in each part.

    ``red`` is None for the modes without a reduction. ``nbytes`` must be a
    multiple of 16. All ranks of the group must use the same ``mode``,
    ``nbytes`` and ``root``.
    """
    kind = None if red is None else red.kind
    scale, scale_ptr, _keep = (0, 0, None) if red is None else red.scale_args(device)
    n_vec = nbytes // VEC_BYTES
    blocks = min(MAX_BLOCKS, -(-n_vec // _THREADS))
    per_block = -(-n_vec // blocks)
    _ll(world_size, kind, mode, device)(
        stream, inp, out, ws.ll, ws.mc_ll, ll_slot_bytes(ws, world_size),
        ws.pad, ws.mc_pad, ws.counters.data_ptr(), ws.abort_flag.data_ptr(), rank,
        root, n_vec, per_block, timeout_ns, scale, scale_ptr, blocks,
    )  # fmt: skip


def ll_all_reduce(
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
    """Launch the LL kernel for an all-reduce of ``nbytes`` at ``inp``.

    ``nbytes`` must be a multiple of 16 and at most ll_slot_bytes. All ranks of
    the group must call it with the same ``nbytes``.
    """
    ll_run(
        REDUCE, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, red=red,
    )  # fmt: skip


def ll_reduce_scatter(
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
    """Launch the LL kernel for a reduce-scatter.

    ``inp`` holds ``world_size`` parts of ``nbytes``, and ``out`` gets the
    reduction of part ``rank``. ``world_size * nbytes`` must fit one LL slot.
    """
    ll_run(
        REDUCE_SCATTER, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, red=red,
    )  # fmt: skip


def ll_all_gather(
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
) -> None:
    """Launch the LL kernel for an all-gather of ``nbytes`` from each rank.

    ``out`` gets the part of rank ``r`` at ``out + r * nbytes``. ``nbytes`` must
    be a multiple of 16 and at most ll_slot_bytes.
    """
    ll_run(
        GATHER, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns,
    )  # fmt: skip


def ll_reduce(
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
    """Launch the LL kernel for a reduce to ``root``. Only the root writes ``out``."""
    ll_run(
        REDUCE, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, red=red, root=root,
    )  # fmt: skip


def ll_broadcast(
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
    """Launch the LL kernel for an in-place broadcast of ``nbytes`` at ``ptr`` from ``root``."""
    ll_run(
        BROADCAST, ptr, ptr, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, root=root,
    )  # fmt: skip


def ll_gather(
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
    """Launch the LL kernel for a gather to ``root``.

    The root gets the part of rank ``r`` at ``out + r * nbytes``.
    """
    ll_run(
        GATHER, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, root=root,
    )  # fmt: skip


def ll_scatter(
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
    """Launch the LL kernel for a scatter from ``root``.

    ``inp`` on the root holds ``world_size`` parts of ``nbytes``, and rank
    ``r`` gets part ``r`` in ``out``. ``world_size * nbytes`` must fit one LL
    slot.
    """
    ll_run(
        SCATTER, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns, root=root,
    )  # fmt: skip


def ll_all_to_all(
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
) -> None:
    """Launch the LL kernel for an all-to-all.

    ``inp`` holds ``world_size`` parts of ``nbytes``. ``out`` gets part
    ``rank`` of rank ``p`` at ``out + p * nbytes``. ``world_size * nbytes``
    must fit one LL slot.
    """
    ll_run(
        ALL_TO_ALL, inp, out, nbytes, ws, rank=rank, world_size=world_size,
        device=device, stream=stream, timeout_ns=timeout_ns,
    )  # fmt: skip
