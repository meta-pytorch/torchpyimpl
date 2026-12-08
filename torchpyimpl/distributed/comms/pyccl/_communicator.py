# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import time
from datetime import timedelta
from typing import Any, NamedTuple, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence
    from types import ModuleType

import torch
import torch.distributed as dist

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl import _ops
from torchpyimpl.distributed.comms.pyccl._family import Family, family_parts
from torchpyimpl.distributed.comms.pyccl._groups import (
    check_color,
    check_shrink_share,
    shrink_tag,
    split_members,
    survivors,
)
from torchpyimpl.distributed.comms.pyccl._one_sided import (
    DEFAULT_SIGNALS,
    OneSided,
    Window,
)
from torchpyimpl.distributed.comms.pyccl._ops import ReduceOp
from torchpyimpl.distributed.comms.pyccl._status import (
    Finding,
    Part,
    PycclError,
    Record,
    Status,
)
from torchpyimpl.distributed.comms.pyccl._streams import StreamOrder
from torchpyimpl.distributed.comms.pyccl.algorithms import (
    all_to_allv as uneven,
    copy_engine,
    entry,
    exchange,
    one_shot,
    p2p,
    reduce_scatter,
    two_shot,
    two_shot_ws,
    window as zero_copy,
    window_reduce,
)
from torchpyimpl.distributed.comms.pyccl.algorithms._common import (
    copy_unit,
    NO_DELAY,
    SMALL_LAUNCH_BLOCKS,
    VEC_BYTES,
)
from torchpyimpl.distributed.comms.pyccl.algorithms.exchange import Pattern
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.device.sync import (
    ENTRY,
    FLAG_BLOCKS,
    flag_slots,
    P2P_READY,
    WINDOW_DONE,
    WINDOW_READY,
    WS_PUSHED,
    WS_REDUCED,
)


DEFAULT_SCRATCH_BYTES: int = 256 << 20
MAX_SCRATCH_BYTES: int = 1 << 30
SHARED_FLAG_BYTES: int = 2 << 20
DEFAULT_TIMEOUT: timedelta = timedelta(minutes=10)
ONE_SHOT_MAX_BYTES: int = 64 << 10
COPY_ENGINE_MIN_BYTES: int = 192 << 20
COPY_ENGINE_SPLIT_BYTES: int = 64 << 20
WINDOW_MIN_BYTES: dict[str, int] = {
    "all_gather": 48 << 20,
    "all_to_all": 48 << 20,
    "gather": 48 << 20,
    "broadcast": 24 << 20,
    "scatter": 48 << 20,
    "all_reduce": 16 << 20,
    "reduce_scatter": 16 << 20,
    "reduce": 8 << 20,
}
WINDOW_NUMEL_LIMIT: int = 1 << 31
ANY_SOURCE_POLL_S: float = 1e-4
TWO_SHOT_WS_MIN_BYTES: int = 24 << 20
ALGORITHMS: tuple[str, ...] = ("one_shot", "two_shot", "two_shot_ws")
PRELOADED: tuple[torch.dtype, ...] = (torch.bfloat16, torch.float16, torch.float32)
_ALIGN: int = 128
_ALL: int = -1
_PIECES: tuple[Pattern, ...] = (Pattern.ALL_TO_ALL, Pattern.SCATTER)
_FROM_ROOT: tuple[Pattern, ...] = (Pattern.BROADCAST, Pattern.SCATTER)
_LOADED: dict[tuple[Any, ...], Callable[..., None]] = {}


def _round_up(n: int, alignment: int) -> int:
    return (n + alignment - 1) // alignment * alignment


def flag_area_bytes(world_size: int) -> int:
    return _round_up(4 * flag_slots(world_size) + 8 * world_size, _ALIGN)


def _slot_bytes(scratch_bytes: int, world_size: int) -> int:
    slot_bytes = scratch_bytes // 2 // world_size // VEC_BYTES * VEC_BYTES
    if slot_bytes < VEC_BYTES or scratch_bytes > MAX_SCRATCH_BYTES:
        raise ValueError(
            f"Communicator: scratch_bytes must be in the range "
            f"[{2 * world_size * VEC_BYTES}, {MAX_SCRATCH_BYTES}], got {scratch_bytes}"
        )
    return slot_bytes


def _device_index(device: torch.device | int) -> int:
    index = device if isinstance(device, int) else device.index
    if index is None:
        raise ValueError(f"Communicator: device needs an index, got {device}")
    return index


class _Transfer(NamedTuple):
    tensor: torch.Tensor
    peer: int


class Share(NamedTuple):
    parent: Communicator
    members: list[int]


def p2p_rounds(
    rank: int,
    world_size: int,
    sends: Sequence[tuple[torch.Tensor, int]],
    recvs: Sequence[tuple[torch.Tensor, int]],
    distance: Callable[[int, int], int] | None = None,
) -> list[tuple[_Transfer | None, _Transfer | None]]:
    def ring(src: int, dst: int) -> int:
        return (dst - src) % world_size

    measure = distance or ring
    rounds: dict[tuple[int, int], list[_Transfer | None]] = {}
    for transfers, side in ((sends, 0), (recvs, 1)):
        count = [0] * world_size
        for tensor, peer in transfers:
            d = measure(rank, peer) if side == 0 else measure(peer, rank)
            rounds.setdefault((count[peer], d), [None, None])[side] = _Transfer(
                tensor, peer
            )
            count[peer] += 1
    return [(s, r) for _, (s, r) in sorted(rounds.items())]


class Communicator:
    _group: symm_mem.StoreGroup | None

    def __init__(
        self,
        store: dist.Store,
        rank: int,
        world_size: int,
        device: torch.device | int,
        *,
        name: str = "pyccl",
        scratch_bytes: int = DEFAULT_SCRATCH_BYTES,
        timeout: timedelta = DEFAULT_TIMEOUT,
        status: Status | None = None,
        rank_names: Sequence[int] | None = None,
        signals: int = DEFAULT_SIGNALS,
        share: Share | None = None,
    ) -> None:
        index = _device_index(device)
        if share is not None:
            scratch_bytes = share.parent._scratch_bytes
        _slot_bytes(scratch_bytes, world_size)
        timeout_ms = int(timeout.total_seconds() * 1000)
        group = symm_mem.StoreGroup(store, rank, world_size, name, timeout_ms)
        flag_bytes = flag_area_bytes(world_size)
        size = flag_bytes + scratch_bytes
        if share is not None:
            size = _round_up(flag_bytes, SHARED_FLAG_BYTES)
        with torch.cuda.device(index):
            buffer = symm_mem.empty(
                size, dtype=torch.uint8, device=torch.device("cuda", index)
            )
            buffer[:flag_bytes].zero_()
            torch.cuda.synchronize()
            handle = symm_mem.rendezvous(buffer, group)
        offsets = group.all_gather_object(handle.offset)
        if any(o != offsets[0] for o in offsets):
            raise ValueError(
                f"Communicator: the buffers are at different offsets in the "
                f"symmetric segments of the ranks (offset by rank: {offsets}). "
                f"Allocate symmetric memory in the same order on all ranks"
            )
        self._buffer = buffer
        self._handle = handle
        self._keep: tuple[Any, ...] = ()
        self._store: dist.Store | None = store
        self._scratch_bytes = scratch_bytes
        self._timeout = timeout
        bases = [p + handle.offset for p in handle.buffer_ptrs]
        scratch = None
        if share is not None:
            parent = share.parent
            scratch = [parent._scratch_bases[m] for m in share.members]
            status = status or parent._status
            self._keep = (parent._buffer, parent._handle, *parent._keep)
        self._setup(
            name,
            rank,
            world_size,
            index,
            bases,
            scratch_bytes,
            timeout,
            status,
            scratch,
            share,
        )
        self._group = group
        self._signal_count = signals
        if rank_names is not None:
            self._rank_names = list(rank_names)
        group.barrier()

    @classmethod
    def _over_buffers(
        cls,
        buffers: torch.Tensor,
        rank: int,
        *,
        scratch_bytes: int,
        timeout: timedelta,
    ) -> Communicator:
        world_size = buffers.shape[0]
        self = cls.__new__(cls)
        self._buffer = buffers
        self._keep = ()
        self._store = None
        bases = [int(b.data_ptr()) for b in buffers]
        index = _device_index(buffers.device)
        self._setup(
            "virtual", rank, world_size, index, bases, scratch_bytes, timeout, None
        )
        return self

    def _setup(
        self,
        name: str,
        rank: int,
        world_size: int,
        index: int,
        bases: list[int],
        scratch_bytes: int,
        timeout: timedelta,
        status: Status | None,
        scratch_bases: list[int] | None = None,
        share: Share | None = None,
    ) -> None:
        if any(b % _ALIGN for b in bases):
            raise RuntimeError(f"Communicator: unaligned buffer bases {bases}")
        self.name = name
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", index)
        self.splits = 0
        self.shrinks = 0
        self.timeout_ms = int(timeout.total_seconds() * 1000)
        self._index = index
        self._timeout_ns = self.timeout_ms * 1_000_000
        self._bounded = self.timeout_ms > 0
        self._slot_bytes = _slot_bytes(scratch_bytes, world_size)
        self._debug_delay = NO_DELAY
        self._algorithm: str | None = None
        self._copy_engine_bytes = COPY_ENGINE_MIN_BYTES
        self._copy_engine_split_bytes = COPY_ENGINE_SPLIT_BYTES
        self._window_bytes = dict(WINDOW_MIN_BYTES)
        self._window_blocks: int | None = None
        self._window_tables: dict[int, torch.Tensor] = {}
        self._two_shot_blocks: int | None = None
        self._exchange_blocks: int | None = None
        self._exchange_steps: int | None = None
        self._loaded: dict[tuple[Any, ...], Callable[..., None]] = {}
        self._order = StreamOrder(index) if share is None else share.parent._order
        self._family = Family() if share is None else share.parent._family
        self._family.add(self)
        self._entry = share is not None
        self._bases = list(bases)
        self._rank_names = list(range(world_size))
        self._status = status or Status(self.device)
        self._group = None
        self._signal_count = DEFAULT_SIGNALS
        self._one_sided: OneSided | None = None
        self._last_source = rank
        self.error_parts: Callable[[], Sequence[Part]] = lambda: family_parts(
            self, [self], self._family.members()
        )
        flag_bytes = flag_area_bytes(world_size)
        with torch.cuda.device(index):
            self._flag_table = torch.tensor(
                [*bases, self._status.ptr], dtype=torch.int64, device=self.device
            )
            self._scratch_bases = (
                [b + flag_bytes for b in bases]
                if scratch_bases is None
                else list(scratch_bases)
            )
            self._scratch_table = torch.tensor(
                self._scratch_bases, dtype=torch.int64, device=self.device
            )
            self._side = torch.cuda.Stream(device=self.device)
            self._done = torch.cuda.Stream(device=self.device)
            torch.cuda.synchronize()
            self._flag_ptr = int(self._flag_table.data_ptr())
            self._scratch_ptr = int(self._scratch_table.data_ptr())
            for dtype in PRELOADED:
                self._all_reduce_kernels(dtype, ReduceOp.SUM)
            if self._entry:
                self._kernel(entry)

    def __repr__(self) -> str:
        return (
            f"Communicator(name={self.name!r}, rank={self.rank}, "
            f"world_size={self.world_size}, device={self.device})"
        )

    def all_reduce(
        self,
        tensor: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        self._check_reduction("all_reduce", op, factor, tensor)
        if tensor.numel() and not self._zero_copy(
            "all_reduce", tensor, None, 0, op, factor
        ):
            self._run(self._all_reduce, tensor, op, factor or 1.0)

    def reduce(
        self,
        tensor: torch.Tensor,
        root: int,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        self._check_reduction("reduce", op, factor, tensor)
        self._check_peer("reduce", root, allow_self=True)
        if tensor.numel() and not self._zero_copy(
            "reduce", tensor, None, root, op, factor
        ):
            self._run(self._reduce, tensor, root, op, factor or 1.0)

    def reduce_scatter(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        op: ReduceOp = ReduceOp.SUM,
        *,
        factor: float | None = None,
    ) -> None:
        self._check_reduction("reduce_scatter", op, factor, input)
        self._check("reduce_scatter", output)
        _ops.check_output("reduce_scatter", input.dtype, output.dtype)
        self._check_sizes(
            "reduce_scatter", input, output, self.world_size, same_dtype=False
        )
        if output.numel() and not self._zero_copy(
            "reduce_scatter", input, output, 0, op, factor
        ):
            self._run(self._reduce_scatter, output, input, op, factor or 1.0)

    def all_gather(self, output: torch.Tensor, input: torch.Tensor) -> None:
        self._check("all_gather", output, input)
        self._check_sizes("all_gather", output, input, self.world_size)
        nbytes = _nbytes(input)
        self._run(self._exchange, Pattern.ALL_GATHER, 0, input, output, nbytes, 0, 1)

    def all_to_all(self, output: torch.Tensor, input: torch.Tensor) -> None:
        self._check("all_to_all", output, input)
        self._check_sizes("all_to_all", output, input, 1)
        if input.numel() % self.world_size:
            raise ValueError(
                f"all_to_all: the number of elements ({input.numel()}) must be "
                f"a multiple of the world size ({self.world_size})"
            )
        nbytes = _nbytes(input) // self.world_size
        self._run(self._exchange, Pattern.ALL_TO_ALL, 0, input, output, nbytes, 1, 1)

    def all_to_allv(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        output_splits: Sequence[int],
        input_splits: Sequence[int],
    ) -> None:
        self._check("all_to_allv", output, input)
        if output.dtype != input.dtype:
            raise TypeError("all_to_allv: the tensors must have the same dtype")
        w, rank = self.world_size, self.rank
        recv = part_bytes("all_to_allv", "output", output, output_splits, w)
        send = part_bytes("all_to_allv", "input", input, input_splits, w)
        check_own_part("all_to_allv", rank, input_splits[rank], output_splits[rank])
        if overlaps([output], [input]):
            raise ValueError("all_to_allv: the output must not overlap the input")
        self._run(
            self._all_to_allv,
            starts(input.data_ptr(), send),
            send,
            starts(output.data_ptr(), recv),
            recv,
        )

    def all_to_allv_list(
        self, outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]
    ) -> None:
        check_part_lists("all_to_allv_list", outputs, inputs, self.world_size)
        self._check("all_to_allv_list", *outputs, *inputs)
        rank = self.rank
        check_own_part(
            "all_to_allv_list", rank, inputs[rank].numel(), outputs[rank].numel()
        )
        if overlaps(outputs, inputs):
            raise ValueError(
                "all_to_allv_list: the outputs must not overlap the inputs"
            )
        self._run(
            self._all_to_allv,
            [t.data_ptr() for t in inputs],
            [_nbytes(t) for t in inputs],
            [t.data_ptr() for t in outputs],
            [_nbytes(t) for t in outputs],
        )

    def broadcast(self, tensor: torch.Tensor, root: int) -> None:
        self._check("broadcast", tensor)
        self._check_peer("broadcast", root, allow_self=True)
        nbytes = _nbytes(tensor)
        self._run(self._exchange, Pattern.BROADCAST, root, tensor, tensor, nbytes, 0, 0)

    def gather(
        self, output: torch.Tensor | None, input: torch.Tensor, root: int
    ) -> None:
        self._check_peer("gather", root, allow_self=True)
        if self.rank == root:
            if output is None:
                raise ValueError("gather: the root needs an output tensor")
            self._check("gather", output, input)
            self._check_sizes("gather", output, input, self.world_size)
        else:
            self._check("gather", input)
            output = None
        nbytes = _nbytes(input)
        self._run(self._exchange, Pattern.GATHER, root, input, output, nbytes, 0, 1)

    def scatter(
        self, output: torch.Tensor, input: torch.Tensor | None, root: int
    ) -> None:
        self._check_peer("scatter", root, allow_self=True)
        if self.rank == root:
            if input is None:
                raise ValueError("scatter: the root needs an input tensor")
            self._check("scatter", output, input)
            self._check_sizes("scatter", input, output, self.world_size)
        else:
            self._check("scatter", output)
            if input is not None:
                self._check("scatter", input)
                self._check_sizes("scatter", input, output, self.world_size)
        nbytes = _nbytes(output)
        self._run(self._exchange, Pattern.SCATTER, root, input, output, nbytes, 1, 0)

    def barrier(self) -> None:
        self._run(self._barrier)

    def send(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([(tensor, peer)], [])

    def recv(self, tensor: torch.Tensor, peer: int) -> None:
        self.batch_p2p([], [(tensor, peer)])

    def recv_any(self, tensor: torch.Tensor) -> int:
        self._check("recv_any", tensor)
        if not _nbytes(tensor):
            raise ValueError("recv_any: the tensor must have one byte or more")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "recv_any: a receive from any source selects the source on the host. "
                "Do not use it in a CUDA graph capture"
            )
        if self._entry:
            raise NotImplementedError(
                f"pyccl {self.name}: a receive from any source does not work on a "
                f"communicator that shares its buffers. A send waits for its "
                f"receiver before it writes, so no send is pending"
            )
        self.check()
        with torch.cuda.device(self._index):
            self._stream()
            torch.cuda.current_stream(self._index).synchronize()
            source = self._next_sender()
            self._last_source = source
            self.recv(tensor, source)
        return source

    def _next_sender(self) -> int:
        w = self.world_size
        order = [(self._last_source + k) % w for k in range(1, w + 1)]
        order.remove(self.rank)
        deadline = time.monotonic() + self.timeout_ms / 1000
        while True:
            pending = self._pending_senders()
            for source in order:
                if source in pending:
                    return source
            self.check()
            if self._bounded and time.monotonic() > deadline:
                raise PycclError(
                    f"pyccl {self.name}: rank {self._rank_names[self.rank]}: waited "
                    f"{self.timeout_ms / 1000:g} s for a send from any rank. No rank "
                    f"sent a tensor to this rank. No kernel started, so the "
                    f"communicator can do more work"
                )
            time.sleep(ANY_SOURCE_POLL_S)

    def _pending_senders(self) -> set[int]:
        own = self._buffer if self._buffer.dim() == 1 else self._buffer[self.rank]
        start = 4 * P2P_READY * FLAG_BLOCKS * self.world_size
        flags = own[start : start + 4 * self.world_size].view(torch.int32)
        with torch.cuda.stream(self._side):
            return {s for s, flag in enumerate(flags.tolist()) if flag}

    def batch_p2p(
        self,
        sends: Sequence[tuple[torch.Tensor, int]],
        recvs: Sequence[tuple[torch.Tensor, int]],
    ) -> None:
        for tensor, peer in (*sends, *recvs):
            self._check("batch_p2p", tensor)
            self._check_peer("batch_p2p", peer, allow_self=False)
        rounds = p2p_rounds(self.rank, self.world_size, sends, recvs)
        if rounds:
            self._run(self._batch_p2p, rounds)

    def split(
        self, color: int | None, key: int = 0, *, share: bool = False
    ) -> Communicator | None:
        store = self._own_store("split")
        if share:
            self._check_share("split")
        child = self.splits
        self.splits += 1
        prefix = f"{self.name}/split{child}"
        negative = color is not None and color < 0
        members = split_members(
            store,
            prefix,
            self.rank,
            self.world_size,
            None if negative else color,
            key,
            share=share,
        )
        if share:
            self._share_mode()
        check_color(color)
        if color is None:
            return None
        return self._child(
            dist.PrefixStore(f"{prefix}/{color}", store),
            members.index(self.rank),
            len(members),
            f"{self.name}.split{child}.{color}",
            members if share else None,
        )

    def shrink(
        self, exclude: Sequence[int], *, abort: bool = False, share: bool = False
    ) -> Communicator:
        store = self._own_store("shrink")
        ranks = survivors(self.world_size, self.rank, exclude)
        if share:
            check_shrink_share(abort, self._entry)
        if abort:
            self.abort()
        child = f"shrink{self.shrinks}.{shrink_tag(ranks)}"
        self.shrinks += 1
        return self._child(
            dist.PrefixStore(f"{self.name}/{child}", store),
            ranks.index(self.rank),
            len(ranks),
            f"{self.name}.{child}",
            ranks if share else None,
        )

    def _check_share(self, op: str) -> None:
        if self.world_size > entry.MAX_RANKS:
            raise ValueError(
                f"{op}: share=True accepts at most {entry.MAX_RANKS} ranks on one "
                f"node, got {self.world_size}"
            )

    def _share_mode(self) -> None:
        self._check_share("split")
        if not self._entry:
            with torch.cuda.device(self._index):
                self._kernel(entry)
            self._entry = True

    def own_parts(self) -> list[Part]:
        return [self]

    def _own_store(self, op: str) -> dist.Store:
        if self._store is None:
            raise RuntimeError(f"{op}: a communicator on virtual ranks has no store")
        return self._store

    def _child(
        self,
        store: dist.Store,
        rank: int,
        world_size: int,
        name: str,
        members: list[int] | None = None,
    ) -> Communicator:
        return Communicator(
            store,
            rank,
            world_size,
            self._index,
            name=name,
            scratch_bytes=self._scratch_bytes,
            timeout=self._timeout,
            signals=self._signal_count,
            share=None if members is None else Share(self, members),
        )

    def register_window(self, tensor: torch.Tensor) -> Window:
        self.check()
        with torch.cuda.device(self._index):
            window = self._engine().register(tensor)
            self._window_tables[window.index] = torch.tensor(
                window.ptrs, dtype=torch.int64, device=self.device
            )
        return window

    def window_empty(self, numel: int, dtype: torch.dtype = torch.float32) -> Window:
        with torch.cuda.device(self._index):
            tensor = symm_mem.empty(numel, dtype=dtype, device=self.device)
            tensor.zero_()
        return self.register_window(tensor)

    def deregister_window(self, window: Window) -> None:
        self._run(self._engine().deregister, window)
        self._window_tables.pop(window.index, None)

    def put_signal(
        self,
        src: torch.Tensor,
        peer: int,
        window: Window,
        offset: int = 0,
        signal: int = 0,
    ) -> None:
        self._run(self._engine().put_signal, src, peer, window, offset, signal)

    def signal(self, peer: int, signal: int = 0) -> None:
        self._run(self._engine().signal, peer, signal)

    def wait_signal(self, waits: Sequence[tuple[int, int, int]]) -> None:
        self._run(self._engine().wait_signal, list(waits))

    def _engine(self) -> OneSided:
        if self._one_sided is None:
            if self._group is None:
                raise RuntimeError(
                    "pyccl: a communicator on virtual ranks has no windows"
                )
            self._one_sided = OneSided(
                name=self.name,
                rank=self.rank,
                world_size=self.world_size,
                device=self._index,
                status=self._status,
                timeout_ns=self._timeout_ns,
                signals=self._signal_count,
                store=self._group.store,
                local_ranks=range(self.world_size),
                group=self._group,
                stream=self._stream,
                rank_name=lambda r: self._rank_names[r],
            )
        return self._one_sided

    def abort(self) -> None:
        self._status.abort()

    def error(self) -> PycclError | None:
        return self._status.error(
            self.name,
            self._rank_names[self.rank],
            self.timeout_ms / 1000,
            list(self.error_parts()),
        )

    def check(self) -> None:
        error = self.error()
        if error is not None:
            raise error

    def describe(self, record: Record, timeout: str) -> Finding | None:
        if record.code == S.WINDOW_MISMATCH:
            peer = self._rank_names[record.where]
            theirs, mine = _window_place(record.a), _window_place(record.b)
            return Finding(
                f"rank {peer} gave a tensor in window {theirs[0]} at byte offset "
                f"{theirs[1]}, and this rank gave window {mine[0]} at byte offset "
                f"{mine[1]}. Give tensors at the same place of the same window on "
                "all ranks",
                peer,
            )
        if record.code != S.FLAG_TIMEOUT:
            return None
        if self._one_sided is not None:
            found = self._one_sided.describe(record, timeout)
            if found is not None:
                return found
        w = self.world_size
        for owner, base in enumerate(self._bases):
            index, rest = divmod(record.where - base, 4)
            if rest or not 0 <= index < flag_slots(w):
                continue
            phase, src = divmod(index, w)
            phase, block = divmod(phase, FLAG_BLOCKS)
            where = f"flag phase {phase}, block {block}"
            if phase in (WINDOW_READY, WINDOW_DONE):
                where += (
                    ", a zero-copy call: a rank with a tensor out of a window uses "
                    "the other path"
                )
            if phase == ENTRY:
                where += ", the entry barrier of a shared communicator"
            if phase in (WS_PUSHED, WS_REDUCED):
                where += ", the chunk counts of the two-shot with warp specialization"
            if owner == self.rank:
                peer = self._rank_names[src]
                return Finding(
                    f"waited {timeout} for a signal from rank {peer} ({where}). "
                    f"Rank {peer} did not arrive",
                    peer,
                )
            peer = self._rank_names[owner]
            return Finding(
                f"could not signal rank {peer} in {timeout} ({where}). "
                f"Rank {peer} did not take the previous signal",
                peer,
            )
        return None

    def _run(self, fn: Callable[..., None], *args: Any) -> None:
        self.check()
        if torch.cuda.current_device() == self._index:
            fn(*args)
        else:
            with torch.cuda.device(self._index):
                fn(*args)

    def _stream(self) -> int:
        stream = torch._C._cuda_getCurrentRawStream(self._index)
        self._order.enter(stream)
        return stream

    def _enter(
        self,
        stream: int,
        notify: tuple[int, int] = entry.ALL,
        wait: tuple[int, int] = entry.ALL,
    ) -> None:
        if not self._entry or self.world_size == 1:
            return
        self._kernel(entry)(
            self._flag_ptr,
            self.rank,
            *notify,
            *wait,
            self._timeout_ns,
            *self._debug_delay,
            stream,
        )

    def _kernel(self, module: ModuleType, *key: Any) -> Callable[..., None]:
        debug = self._debug_delay[0] >= 0
        kernel = self._loaded.get((module, *key, debug))
        if kernel is None:
            args = (self.world_size, *key, self._bounded, debug, self._index)
            kernel = _LOADED.get((module, *args))
            if kernel is None:
                kernel = _load(module, args)
            self._loaded[(module, *key, debug)] = kernel
        return kernel

    def _all_reduce_kernels(
        self, dtype: torch.dtype, op: ReduceOp
    ) -> tuple[Callable[..., None], ...]:
        vec = VEC_BYTES // dtype.itemsize
        return (
            self._kernel(one_shot, dtype, vec, op),
            self._kernel(one_shot, dtype, 1, op),
            self._kernel(two_shot, dtype, vec, op),
            self._kernel(two_shot_ws, dtype, vec, op),
        )

    def _all_reduce(self, tensor: torch.Tensor, op: ReduceOp, scale: float) -> None:
        work = _staged(tensor, VEC_BYTES)
        stream = self._stream()
        vec_kernel, scalar_kernel, two_shot_kernel, ws_kernel = (
            self._all_reduce_kernels(tensor.dtype, op)
        )
        ptr = work.data_ptr()
        itemsize = tensor.element_size()
        n = tensor.numel()
        n_vec = n * itemsize // VEC_BYTES
        if n_vec:
            algorithm = self._select(n_vec * VEC_BYTES)
            if algorithm == "one_shot":
                self._one_shot(vec_kernel, ptr, n_vec, VEC_BYTES, scale, stream)
            elif algorithm == "two_shot_ws":
                self._enter(stream)
                self._two_shot_ws(ws_kernel, ptr, n_vec, scale, stream)
            else:
                self._enter(stream)
                self._two_shot(two_shot_kernel, ptr, n_vec, scale, stream)
        tail = n - n_vec * VEC_BYTES // itemsize
        if tail:
            tail_ptr = ptr + n_vec * VEC_BYTES
            self._one_shot(scalar_kernel, tail_ptr, tail, itemsize, scale, stream)
        if work is not tensor:
            tensor.copy_(work)

    def _select(self, nbytes: int) -> str:
        if self._algorithm is not None:
            return self._algorithm
        if nbytes <= ONE_SHOT_MAX_BYTES:
            return "one_shot"
        launch = min(nbytes, self.world_size * self._slot_bytes)
        return "two_shot_ws" if launch >= TWO_SHOT_WS_MIN_BYTES else "two_shot"

    def _one_shot(
        self,
        kernel: Callable[..., None],
        ptr: int,
        count: int,
        unit: int,
        scale: float,
        stream: int,
    ) -> None:
        slot = self._slot_bytes // unit
        for start in range(0, count, slot):
            n = min(slot, count - start)
            p = ptr + start * unit
            kernel(
                p,
                p,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                n,
                slot,
                scale,
                self._timeout_ns,
                *self._debug_delay,
                one_shot.blocks(n),
                stream,
            )

    def _two_shot(
        self,
        kernel: Callable[..., None],
        ptr: int,
        n_vec: int,
        scale: float,
        stream: int,
    ) -> None:
        w = self.world_size
        slot = self._slot_bytes // VEC_BYTES
        for start in range(0, n_vec, w * slot):
            n = min(w * slot, n_vec - start)
            p = ptr + start * VEC_BYTES
            kernel(
                p,
                p,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                n,
                two_shot.segment(n, w),
                slot,
                scale,
                self._timeout_ns,
                *self._debug_delay,
                two_shot.blocks(n, w, self._two_shot_blocks),
                stream,
            )

    def _two_shot_ws(
        self,
        kernel: Callable[..., None],
        ptr: int,
        n_vec: int,
        scale: float,
        stream: int,
    ) -> None:
        w = self.world_size
        slot = self._slot_bytes // VEC_BYTES
        for start in range(0, n_vec, w * slot):
            n = min(w * slot, n_vec - start)
            p = ptr + start * VEC_BYTES
            blocks, chunk = two_shot_ws.layout(n, w)
            kernel(
                p,
                p,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                n,
                two_shot.segment(n, w),
                slot,
                chunk,
                scale,
                self._timeout_ns,
                *self._debug_delay,
                blocks,
                stream,
            )

    def _reduce(
        self, tensor: torch.Tensor, root: int, op: ReduceOp, scale: float
    ) -> None:
        itemsize = tensor.element_size()
        vec_kernel = self._kernel(
            reduce_scatter, tensor.dtype, VEC_BYTES // itemsize, op, tensor.dtype
        )
        scalar_kernel = self._kernel(reduce_scatter, tensor.dtype, 1, op, tensor.dtype)
        work = _staged(tensor, VEC_BYTES)
        stream = self._stream()
        n = tensor.numel()
        n_vec = n * itemsize // VEC_BYTES
        ptr = work.data_ptr()
        self._enter(stream)
        if n_vec:
            self._reduce_launch(
                vec_kernel, root, ptr, ptr, n_vec, 0, VEC_BYTES, scale, stream
            )
        tail = n - n_vec * VEC_BYTES // itemsize
        if tail:
            p = ptr + n_vec * VEC_BYTES
            self._reduce_launch(
                scalar_kernel, root, p, p, tail, 0, itemsize, scale, stream
            )
        if work is not tensor and self.rank == root:
            tensor.copy_(work)

    def _reduce_scatter(
        self,
        output: torch.Tensor,
        input: torch.Tensor,
        op: ReduceOp,
        scale: float,
    ) -> None:
        itemsize = input.element_size()
        n = output.numel()
        unit = VEC_BYTES if n * itemsize % VEC_BYTES == 0 else itemsize
        out_unit = unit // itemsize * output.element_size()
        src = _staged(input, unit)
        dst = _staged(output, out_unit)
        stream = self._stream()
        kernel = self._kernel(
            reduce_scatter, input.dtype, unit // itemsize, op, output.dtype
        )
        count = n * itemsize // unit
        self._enter(stream)
        self._reduce_launch(
            kernel,
            _ALL,
            src.data_ptr(),
            dst.data_ptr(),
            count,
            count,
            unit,
            scale,
            stream,
            out_unit,
        )
        if dst is not output:
            output.copy_(dst)

    def _reduce_launch(
        self,
        kernel: Callable[..., None],
        root: int,
        src: int,
        dst: int,
        count: int,
        src_stride: int,
        unit: int,
        scale: float,
        stream: int,
        out_unit: int | None = None,
    ) -> None:
        slot = self._slot_bytes // unit
        for start in range(0, count, slot):
            n = min(slot, count - start)
            kernel(
                src + start * unit,
                dst + start * (out_unit or unit),
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                root,
                n,
                src_stride,
                slot,
                scale,
                self._timeout_ns,
                *self._debug_delay,
                reduce_scatter.blocks(n, self.world_size),
                stream,
            )

    def _exchange(
        self,
        pattern: Pattern,
        root: int,
        input: torch.Tensor | None,
        output: torch.Tensor | None,
        nbytes: int,
        src_slots: int,
        dst_slots: int,
    ) -> None:
        if nbytes == 0:
            return
        unit = copy_unit(nbytes)
        total = nbytes if pattern == Pattern.BROADCAST else nbytes * self.world_size
        found = self._window(pattern.name.lower(), input, total)
        if found is not None:
            self._pull_window(pattern, root, found, input, output, nbytes, unit)
            return
        if pattern == Pattern.SCATTER and self.rank != root:
            input = None
        src = None if input is None else _staged(input, unit)
        if self.world_size > 1 and nbytes * self.world_size >= self._copy_engine_bytes:
            self._pull(pattern, root, src, output, nbytes, unit)
            return
        dst = None if output is None else _staged(output, unit, copy=False)
        stream = self._stream()
        kernel = self._kernel(exchange, unit, pattern)
        self._enter(stream)
        count = nbytes // unit
        slot = self._slot_bytes // unit
        src_ptr = 0 if src is None else src.data_ptr()
        dst_ptr = 0 if dst is None else dst.data_ptr()
        for start in range(0, count, slot):
            n = min(slot, count - start)
            blocks = exchange.blocks(n, self.world_size, self._exchange_blocks)
            steps = self._exchange_steps or exchange.steps(pattern, n, self.world_size)
            kernel(
                src_ptr + start * unit,
                dst_ptr + start * unit,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                root,
                n,
                count * src_slots,
                count * dst_slots,
                slot,
                exchange.step(n, blocks, steps),
                self._timeout_ns,
                *self._debug_delay,
                blocks,
                stream,
            )
        if output is not None and dst is not None and dst is not output:
            output.copy_(dst)

    def _pull(
        self,
        pattern: Pattern,
        root: int,
        src: torch.Tensor | None,
        output: torch.Tensor | None,
        nbytes: int,
        unit: int,
    ) -> None:
        w, rank = self.world_size, self.rank
        pieces = w if pattern in _PIECES else 1
        half = self._slot_bytes * w
        count = -(-nbytes * pieces // half)
        if nbytes >= self._copy_engine_split_bytes:
            count = max(2, count)
        chunk = -(-nbytes // count // VEC_BYTES) * VEC_BYTES
        if pattern in _FROM_ROOT:
            stages = rank == root
            peers = [] if rank == root else [root]
        elif pattern == Pattern.GATHER:
            stages = rank != root
            peers = [q for q in range(w) if q != rank] if rank == root else []
        else:
            stages = True
            peers = [q for q in range(w) if q != rank]
        own = output is not None and src is not None and pattern != Pattern.BROADCAST
        main = torch.cuda.current_stream(self._index)
        stream = self._stream()
        side, done = self._side, self._done
        staged = self._kernel(copy_engine, unit, copy_engine.STAGED)
        pulled = self._kernel(copy_engine, VEC_BYTES, copy_engine.PULLED)
        copied = self._kernel(copy_engine, unit, copy_engine.OWN)
        free: list[torch.cuda.Event | None] = [None, None]
        mine = self._scratch_bases[rank]
        starts = range(0, nbytes, chunk)
        try:
            for c, start in enumerate(starts):
                n = min(chunk, nbytes - start)
                h = c % 2
                ready = free[h]
                if ready is not None:
                    main.wait_event(ready)
                staged(
                    0 if src is None else src.data_ptr() + start,
                    mine + h * half,
                    self._flag_ptr,
                    rank,
                    n // unit if stages and src is not None else 0,
                    pieces,
                    nbytes // unit,
                    chunk // unit,
                    self._timeout_ns,
                    *self._debug_delay,
                    copy_engine.blocks(n * pieces),
                    stream,
                )
                side.wait_stream(main)
                if self._debug_delay[0] >= 0:
                    copied(
                        0,
                        0,
                        self._flag_ptr,
                        rank,
                        0,
                        1,
                        0,
                        0,
                        self._timeout_ns,
                        *self._debug_delay,
                        1,
                        side.cuda_stream,
                    )
                if output is not None:
                    piece = rank * chunk if pattern in _PIECES else 0
                    for q in peers:
                        to = q * nbytes if pattern not in _FROM_ROOT else 0
                        copy_engine.copy(
                            output.data_ptr() + to + start,
                            self._scratch_bases[q] + h * half + piece,
                            n,
                            side.cuda_stream,
                        )
                done.wait_stream(side)
                pulled(
                    0,
                    0,
                    self._flag_ptr,
                    rank,
                    0,
                    0,
                    0,
                    0,
                    self._timeout_ns,
                    *self._debug_delay,
                    1,
                    done.cuda_stream,
                )
                event = torch.cuda.Event()
                event.record(done)
                free[h] = event
                if own and c > 0:
                    self._own_copy(
                        copied,
                        pattern,
                        src,
                        output,
                        nbytes,
                        unit,
                        stream,
                        start - chunk,
                        chunk,
                    )
                if own and c == len(starts) - 1:
                    self._own_copy(
                        copied, pattern, src, output, nbytes, unit, stream, start, n
                    )
        finally:
            main.wait_stream(side)
            main.wait_stream(done)

    def _window(
        self, name: str, tensor: torch.Tensor | None, nbytes: int
    ) -> tuple[Window, int] | None:
        if (
            tensor is None
            or self._one_sided is None
            or self.world_size == 1
            or nbytes < self._window_bytes[name]
        ):
            return None
        return self._one_sided.covering(tensor)

    def _zero_copy(
        self,
        kind: str,
        input: torch.Tensor,
        output: torch.Tensor | None,
        root: int,
        op: ReduceOp,
        factor: float | None,
    ) -> bool:
        if input.numel() >= WINDOW_NUMEL_LIMIT:
            return False
        found = self._window(kind, input, _nbytes(input))
        if found is not None:
            self._run(self._reduce_window, kind, found, input, output, root, op, factor)
        return found is not None

    def _pull_window(
        self,
        pattern: Pattern,
        root: int,
        found: tuple[Window, int],
        input: torch.Tensor,
        output: torch.Tensor | None,
        nbytes: int,
        unit: int,
    ) -> None:
        window, offset = found
        w, rank = self.world_size, self.rank
        piece = rank * nbytes if pattern in _PIECES else 0
        if pattern in _FROM_ROOT:
            sources = [] if rank == root else [root]
        else:
            sources = [q for q in range(w) if q != rank]
        own = pattern not in _FROM_ROOT or (pattern == Pattern.SCATTER and rank == root)
        main = torch.cuda.current_stream(self._index)
        stream = self._stream()
        side, done = self._side, self._done
        ready = self._kernel(zero_copy, zero_copy.READY)
        finish = self._kernel(zero_copy, zero_copy.DONE)
        copied = self._kernel(copy_engine, unit, copy_engine.OWN)
        try:
            ready(
                self._flag_ptr,
                rank,
                zero_copy.tag(window.index, offset),
                self._timeout_ns,
                *self._debug_delay,
                stream,
            )
            side.wait_stream(main)
            if output is not None:
                for q in sources:
                    to = 0 if pattern in _FROM_ROOT else q * nbytes
                    copy_engine.copy(
                        output.data_ptr() + to,
                        window.ptrs[q] + offset + piece,
                        nbytes,
                        side.cuda_stream,
                    )
                if own:
                    self._own_copy(copied, pattern, input, output, nbytes, unit, stream)
            done.wait_stream(side)
            done.wait_stream(main)
            finish(
                self._flag_ptr,
                rank,
                0,
                self._timeout_ns,
                *self._debug_delay,
                done.cuda_stream,
            )
        finally:
            main.wait_stream(side)
            main.wait_stream(done)

    def _reduce_window(
        self,
        kind: str,
        found: tuple[Window, int],
        input: torch.Tensor,
        output: torch.Tensor | None,
        root: int,
        op: ReduceOp,
        factor: float | None,
    ) -> None:
        window, offset = found
        w, rank = self.world_size, self.rank
        itemsize = input.element_size()
        vec = VEC_BYTES // itemsize
        n = input.numel() if output is None else output.numel()
        vectors = -(-n * itemsize // VEC_BYTES)
        if kind == "all_reduce":
            lo, hi = _segment(n, itemsize, offset, rank, w)
            vectors = -(-vectors // w)
        elif kind == "reduce_scatter":
            lo, hi = rank * n, (rank + 1) * n
        else:
            lo, hi = (0, n) if rank == root else (0, 0)
        start = offset + lo * itemsize
        head = min(-start % VEC_BYTES // itemsize, hi - lo)
        n_vec = (hi - lo - head) // vec
        tail = hi - lo - head - n_vec * vec
        dst = None
        dst_ptr = window.ptr + start
        if output is not None:
            size = output.element_size()
            dst = _congruent(output, head * size, vec * size)
            dst_ptr = dst.data_ptr()
        kernel = self._kernel(
            window_reduce,
            input.dtype,
            vec,
            op,
            input.dtype if output is None else output.dtype,
            kind == "all_reduce",
        )
        kernel(
            self._window_tables[window.index].data_ptr(),
            start,
            dst_ptr,
            self._flag_ptr,
            rank,
            zero_copy.tag(window.index, offset),
            head,
            n_vec,
            tail,
            factor or 1.0,
            self._timeout_ns,
            *self._debug_delay,
            window_reduce.blocks(vectors, self._window_blocks),
            self._stream(),
        )
        if output is not None and dst is not None and dst is not output:
            output.copy_(dst)

    def _own_copy(
        self,
        kernel: Callable[..., None],
        pattern: Pattern,
        src: torch.Tensor | None,
        output: torch.Tensor | None,
        nbytes: int,
        unit: int,
        stream: int,
        at: int = 0,
        size: int | None = None,
    ) -> None:
        if src is None or output is None:
            return
        rank = self.rank
        size = nbytes if size is None else size
        dst = output.data_ptr() + (rank * nbytes if pattern not in _FROM_ROOT else 0)
        first = src.data_ptr() + (rank * nbytes if pattern in _PIECES else 0)
        dst, first = dst + at, first + at
        if dst % unit or first % unit:
            copy_engine.copy(dst, first, size, stream)
            return
        kernel(
            first,
            dst,
            self._flag_ptr,
            rank,
            size // unit,
            1,
            0,
            0,
            self._timeout_ns,
            *self._debug_delay,
            SMALL_LAUNCH_BLOCKS,
            stream,
        )

    def _all_to_allv(
        self, src: list[int], send: list[int], dst: list[int], recv: list[int]
    ) -> None:
        kernel = self._kernel(uneven)
        rank, slot = self.rank, self._slot_bytes
        steps = -(-max(*send, *recv) // slot)
        if not steps:
            return
        stream = self._stream()
        self._enter(
            stream,
            entry.mask({p for p, n in enumerate(recv) if n and p != rank}),
            entry.mask({q for q, n in enumerate(send) if n and q != rank}),
        )
        for k in range(steps):
            start = k * slot
            send_now = [min(slot, max(0, n - start)) for n in send]
            recv_now = [min(slot, max(0, n - start)) for n in recv]
            send_blocks = [uneven.blocks(n) for n in send_now]
            recv_blocks = [uneven.blocks(n) for n in recv_now]
            own = send_blocks[rank]
            send_blocks[rank] = recv_blocks[rank] = 0
            own_first = max(*send_blocks, *recv_blocks)
            send_blocks[rank] = recv_blocks[rank] = own
            kernel(
                tuple(p + start for p in src),
                tuple(send_now),
                tuple(send_blocks),
                tuple(p + start for p in dst),
                tuple(recv_now),
                tuple(recv_blocks),
                self._scratch_ptr,
                self._flag_ptr,
                rank,
                slot,
                own_first,
                self._timeout_ns,
                *self._debug_delay,
                max(1, own_first + own),
                stream,
            )

    def _barrier(self) -> None:
        stream = self._stream()
        kernel = self._kernel(exchange, VEC_BYTES, Pattern.ALL_GATHER)
        kernel(
            0,
            0,
            self._scratch_ptr,
            self._flag_ptr,
            self.rank,
            0,
            0,
            0,
            0,
            0,
            exchange.step(0, 1, 1),
            self._timeout_ns,
            *self._debug_delay,
            1,
            stream,
        )

    def _batch_p2p(
        self, rounds: list[tuple[_Transfer | None, _Transfer | None]]
    ) -> None:
        units = [(_unit(send), _unit(recv)) for send, recv in rounds]
        kernels = [self._kernel(p2p, *u) for u in units]
        self._enter(
            self._stream(),
            entry.mask({r.peer for _, r in rounds if r is not None}),
            entry.mask({s.peer for s, _ in rounds if s is not None}),
        )
        for (send, recv), (send_unit, recv_unit), kernel in zip(rounds, units, kernels):
            self._p2p_round(kernel, send, recv, send_unit, recv_unit)

    def _p2p_round(
        self,
        kernel: Callable[..., None],
        send: _Transfer | None,
        recv: _Transfer | None,
        send_unit: int,
        recv_unit: int,
    ) -> None:
        send_bytes = 0 if send is None else _nbytes(send.tensor)
        recv_bytes = 0 if recv is None else _nbytes(recv.tensor)
        src = None if send is None else _staged(send.tensor, send_unit)
        dst = None if recv is None else _staged(recv.tensor, recv_unit, copy=False)
        stream = self._stream()
        slot_bytes = self._slot_bytes
        for start in range(0, max(send_bytes, recv_bytes), slot_bytes):
            s = _piece(send, src, start, slot_bytes, send_bytes, send_unit)
            r = _piece(recv, dst, start, slot_bytes, recv_bytes, recv_unit)
            kernel(
                *s,
                *r,
                self._scratch_ptr,
                self._flag_ptr,
                self.rank,
                slot_bytes // send_unit,
                slot_bytes // recv_unit,
                self._timeout_ns,
                *self._debug_delay,
                max(s[3], r[3]),
                stream,
            )
        if recv is not None and dst is not None and dst is not recv.tensor:
            recv.tensor.copy_(dst)

    def _check(self, name: str, *tensors: torch.Tensor) -> None:
        for t in tensors:
            if t.device != self.device:
                raise ValueError(
                    f"{name}: the tensor is on {t.device}, but the communicator "
                    f"uses {self.device}"
                )
            if not t.is_contiguous():
                raise ValueError(f"{name}: the tensor must be contiguous")

    def _check_reduction(
        self,
        name: str,
        op: ReduceOp,
        factor: float | None,
        *tensors: torch.Tensor,
    ) -> None:
        self._check(name, *tensors)
        _ops.check(name, op, tensors[0].dtype, factor)
        if any(t.dtype != tensors[0].dtype for t in tensors):
            raise TypeError(f"{name}: the tensors must have the same dtype")

    def _check_sizes(
        self,
        name: str,
        big: torch.Tensor,
        small: torch.Tensor,
        ratio: int,
        *,
        same_dtype: bool = True,
    ) -> None:
        if same_dtype and big.dtype != small.dtype:
            raise TypeError(f"{name}: the tensors must have the same dtype")
        if big.numel() != ratio * small.numel():
            raise ValueError(
                f"{name}: the tensor sizes must have the ratio {ratio}, got "
                f"{big.numel()} and {small.numel()} elements"
            )

    def _check_peer(self, name: str, peer: int, *, allow_self: bool) -> None:
        if not 0 <= peer < self.world_size or (peer == self.rank and not allow_self):
            raise ValueError(
                f"{name}: rank {peer} is not a valid peer of rank {self.rank} "
                f"in a world of {self.world_size}"
            )


def _load(module: ModuleType, args: tuple[Any, ...]) -> Callable[..., None]:
    if torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"pyccl: the first call with {module.__name__.rsplit('.', 1)[-1]} "
            f"{args[1:-3]} is in a CUDA graph capture. Do the same call one time "
            f"before the capture"
        )
    torch.cuda.synchronize(args[-1])
    kernel = module.kernel(*args)
    _LOADED[(module, *args)] = kernel
    return kernel


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


def part_bytes(
    name: str, which: str, tensor: torch.Tensor, splits: Sequence[int], world_size: int
) -> list[int]:
    if len(splits) != world_size or any(n < 0 for n in splits):
        raise ValueError(
            f"{name}: {which}_splits must have {world_size} sizes of 0 or more "
            f"elements, got {list(splits)}"
        )
    if sum(splits) != tensor.numel():
        raise ValueError(
            f"{name}: {which}_splits add up to {sum(splits)} elements, but the "
            f"{which} has {tensor.numel()}"
        )
    return [int(n) * tensor.element_size() for n in splits]


def starts(base: int, sizes: list[int]) -> list[int]:
    out = []
    for n in sizes:
        out.append(base)
        base += n
    return out


def check_own_part(name: str, rank: int, sent: int, received: int) -> None:
    if sent != received:
        raise ValueError(
            f"{name}: rank {rank} sends {sent} elements to itself, but expects "
            f"{received} elements from itself"
        )


def check_part_lists(
    name: str,
    outputs: Sequence[torch.Tensor],
    inputs: Sequence[torch.Tensor],
    world_size: int,
) -> None:
    if len(outputs) != world_size or len(inputs) != world_size:
        raise ValueError(
            f"{name}: give {world_size} outputs and {world_size} inputs, got "
            f"{len(outputs)} and {len(inputs)}"
        )
    if len({t.dtype for t in (*outputs, *inputs)}) > 1:
        raise TypeError(f"{name}: the tensors must have the same dtype")


def overlaps(outputs: Sequence[torch.Tensor], inputs: Sequence[torch.Tensor]) -> bool:
    spans = sorted(
        (t.data_ptr(), t.data_ptr() + _nbytes(t), side)
        for side, tensors in enumerate((outputs, inputs))
        for t in tensors
        if t.numel()
    )
    reach = [0, 0]
    for start, end, side in spans:
        if start < reach[1 - side]:
            return True
        reach[side] = max(reach[side], end)
    return False


def _unit(transfer: _Transfer | None) -> int:
    return copy_unit(0 if transfer is None else _nbytes(transfer.tensor))


def _window_place(tag: int) -> tuple[int, int]:
    return tag >> zero_copy.TAG_SHIFT, tag & ((1 << zero_copy.TAG_SHIFT) - 1)


def _segment(n: int, itemsize: int, offset: int, rank: int, w: int) -> tuple[int, int]:
    vec = VEC_BYTES // itemsize
    head = min(-offset % VEC_BYTES // itemsize, n)
    body = (n - head) // vec
    seg = -(-body // w)
    cuts = [0, *(head + min(q * seg, body) * vec for q in range(1, w)), n]
    return cuts[rank], cuts[rank + 1]


def _congruent(t: torch.Tensor, lead: int, align: int) -> torch.Tensor:
    if (t.data_ptr() + lead) % align == 0:
        return t
    nbytes = _nbytes(t)
    buf = torch.empty(nbytes + align, dtype=torch.uint8, device=t.device)
    shift = -(buf.data_ptr() + lead) % align
    return buf[shift : shift + nbytes].view(t.dtype)


def _staged(t: torch.Tensor, unit: int, *, copy: bool = True) -> torch.Tensor:
    if t.data_ptr() % unit == 0:
        return t
    staging = torch.empty_like(t)
    if copy:
        staging.copy_(t)
    return staging


def _piece(
    transfer: _Transfer | None,
    work: torch.Tensor | None,
    start: int,
    slot_bytes: int,
    nbytes: int,
    unit: int,
) -> tuple[int, int, int, int]:
    if transfer is None or work is None or start >= nbytes:
        return 0, p2p.NO_PEER, 0, 0
    n = min(slot_bytes, nbytes - start) // unit
    return work.data_ptr() + start, transfer.peer, n, p2p.blocks(n)
