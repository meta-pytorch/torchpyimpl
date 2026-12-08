# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import dataclasses
import itertools
import os
from typing import Any, cast, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

import torch
from cuda.bindings import driver

from torchpyimpl.distributed import symmetric_memory as symm_mem
from torchpyimpl.distributed.comms.pyccl._status import Finding, Record, Status
from torchpyimpl.distributed.comms.pyccl.algorithms import one_sided
from torchpyimpl.distributed.comms.pyccl.algorithms._common import copy_unit, THREADS
from torchpyimpl.distributed.comms.pyccl.device import status as S
from torchpyimpl.distributed.comms.pyccl.net._memory import check
from torchpyimpl.distributed.symmetric_memory import _symm_mem


DEFAULT_SIGNALS: int = 64
DEFAULT_RMA_QPS_PER_NIC: int = 4
MAX_RMA_QPS_PER_NIC: int = 16
MAX_COUNT: int = (1 << 31) - 1
MAX_UNITS: int = (1 << 31) - 1 - one_sided.MAX_BLOCKS * THREADS
PROBE_BYTES: int = 8
NO_LANE_DELAY: tuple[int, int] = (-1, 0)
_KERNELS: dict[tuple[Any, ...], Callable[..., None]] = {}
_TOKENS = itertools.count(1)


@dataclasses.dataclass(eq=False)
class Window:
    tensor: torch.Tensor
    nbytes: int
    ptrs: tuple[int, ...]
    sizes: tuple[int, ...]
    index: int
    owner: int
    net: dict[int, torch.Tensor]
    mrs: list[Any] = dataclasses.field(default_factory=list, repr=False)
    open: bool = True

    @property
    def ptr(self) -> int:
        return int(self.tensor.data_ptr())


def _nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()


class OneSided:
    def __init__(
        self,
        *,
        name: str,
        rank: int,
        world_size: int,
        device: int,
        status: Status,
        timeout_ns: int,
        signals: int,
        store: Any,
        local_ranks: Sequence[int],
        group: symm_mem.StoreGroup | None,
        stream: Callable[[], int],
        make_link: Callable[[int], Any] | None = None,
        rank_name: Callable[[int], int] = lambda r: r,
    ) -> None:
        if signals <= 0:
            raise ValueError(f"pyccl: signals must be positive, got {signals}")
        if world_size * signals >= 1 << one_sided.INDEX_BITS:
            raise ValueError(
                f"pyccl: world_size * signals must be less than "
                f"{1 << one_sided.INDEX_BITS}, got {world_size * signals}"
            )
        self.name = name
        self.rank = rank
        self.world_size = world_size
        self.device = torch.device("cuda", device)
        self.signals = signals
        self._index = device
        self._status = status
        self._timeout_ns = timeout_ns
        self._bounded = timeout_ns > 0
        self._store = store
        self._local = list(local_ranks)
        self._local_set = set(self._local)
        self._group = group
        self._stream = stream
        self._make_link = make_link
        self._rank_name = rank_name
        self._token = next(_TOKENS)
        self._world = symm_mem.StoreGroup(
            store, rank, world_size, f"{name}/one_sided", 0
        )
        self.net_peers = [r for r in range(world_size) if r not in self._local_set]
        self.links: dict[int, Any] = {}
        self.lanes = 1
        self._next = itertools.count()
        self._windows: list[Window] = []
        self._signal_window: Window | None = None
        self._expected: torch.Tensor | None = None
        self._done: torch.Tensor | None = None
        self._debug_delay_ns = 0
        self._debug_lane_delay = NO_LANE_DELAY

    @property
    def ready(self) -> bool:
        return self._signal_window is not None

    def register(self, tensor: torch.Tensor) -> Window:
        self._check_tensor("register_window", tensor)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "register_window: do not register a window in a CUDA graph capture"
            )
        self._prepare()
        window = self._register(tensor)
        self._windows.append(window)
        return window

    def deregister(self, window: Window) -> None:
        self._check_window("deregister_window", window)
        torch.cuda.synchronize(self._index)
        indices = self._world.all_gather_object(window.index)
        if any(i != indices[0] for i in indices):
            raise ValueError(
                f"deregister_window: the ranks gave different windows (window "
                f"index by rank: {indices}). Deregister the windows in the same "
                f"order on all ranks"
            )
        window.open = False
        self._windows.remove(window)
        for mr in window.mrs:
            mr.close()
        window.mrs = []

    def put_signal(
        self,
        src: torch.Tensor,
        peer: int,
        window: Window,
        offset: int,
        signal: int,
    ) -> None:
        self._check_tensor("put_signal", src)
        self._check_window("put_signal", window)
        self._check_peer("put_signal", peer)
        self._check_signal("put_signal", signal)
        nbytes = _nbytes(src)
        if offset < 0 or offset + nbytes > window.sizes[peer]:
            raise ValueError(
                f"put_signal: {nbytes} bytes at offset {offset} do not fit in the "
                f"window of rank {peer}, which has {window.sizes[peer]} bytes"
            )
        if peer in self._local_set:
            self._put_local(
                int(src.data_ptr()), window.ptrs[peer] + offset, nbytes, peer, signal
            )
            return
        source, src_offset = self._source(src)
        self._put_net(source, src_offset, nbytes, peer, window, offset, signal)

    def signal(self, peer: int, signal: int) -> None:
        self._check_ready("signal")
        self._check_peer("signal", peer)
        self._check_signal("signal", signal)
        if peer in self._local_set:
            self._put_local(0, 0, 0, peer, signal)
            return
        sig = self._signals()
        self._put_net(sig, 0, 0, peer, sig, 0, signal)

    def wait_signal(self, waits: Sequence[tuple[int, int, int]]) -> None:
        self._check_ready("wait_signal")
        merged: dict[tuple[int, int], int] = {}
        for peer, signal, count in waits:
            self._check_peer("wait_signal", peer)
            self._check_signal("wait_signal", signal)
            total = merged.get((peer, signal), 0) + count
            if count < 0 or total > MAX_COUNT:
                raise ValueError(
                    f"wait_signal: count must be in the range [0, {MAX_COUNT}] for "
                    f"each (peer, signal), got {count} (total {total})"
                )
            merged[(peer, signal)] = total
        descs = []
        for (peer, signal), count in merged.items():
            lanes = 1 if peer in self._local_set else self.lanes
            descs.append(one_sided.describe(peer * self.signals + signal, lanes, count))
        if not descs:
            return
        kernel = self._kernel(one_sided.wait_kernel, self._bounded)
        stream = self._stream()
        sig = self._signals()
        expected = self._state(self._expected)
        for start in range(0, len(descs), one_sided.WAITS):
            chunk = descs[start : start + one_sided.WAITS]
            kernel(
                sig.ptr,
                int(expected.data_ptr()),
                self._status.ptr,
                self._timeout_ns,
                self.lanes,
                *chunk,
                *[0] * (one_sided.WAITS - len(chunk)),
                len(chunk),
                stream,
            )

    def describe(self, record: Record, timeout: str) -> Finding | None:
        sig = self._signal_window
        if record.code != S.FLAG_TIMEOUT or sig is None:
            return None
        index, rest = divmod(record.where - sig.ptr, 8)
        if rest or not 0 <= index < self.world_size * self.signals * self.lanes:
            return None
        src, remainder = divmod(index, self.signals * self.lanes)
        signal = remainder // self.lanes
        peer = self._rank_name(src)
        return Finding(
            f"waited {timeout} for signal {signal} from rank {peer}. Rank {peer} "
            f"did not send it",
            peer,
        )

    def parts(self) -> list[Any]:
        return [self, *self.links.values()]

    def close(self) -> None:
        for window in [*self._windows, self._signal_window]:
            if window is None:
                continue
            window.open = False
            for mr in window.mrs:
                mr.close()
            window.mrs = []
        self._windows = []
        for link in self.links.values():
            link.close()
        self.links = {}

    def _prepare(self) -> None:
        if self._signal_window is not None:
            return
        for peer in sorted(self.net_peers, key=lambda p: sorted((self.rank, p))):
            if self._make_link is None:
                raise RuntimeError("pyccl: this communicator has no network")
            self.links[peer] = self._make_link(peer)
        lanes = {link.qps_per_peer for link in self.links.values()} or {1}
        settings = self._world.all_gather_object((sorted(lanes), self.signals))
        problem = ""
        if any(x != settings[0] for x in settings) or len(lanes) != 1:
            problem = (
                f"pyccl: the ranks must use the same number of queue pairs for each "
                f"network peer and the same number of signals. (queue pairs, "
                f"signals) by rank: {settings}"
            )
        elif max(lanes) >= 1 << one_sided.LANE_BITS:
            problem = (
                f"pyccl: a network peer has {max(lanes)} queue pairs. Use fewer "
                f"than {1 << one_sided.LANE_BITS} (rma_qps_per_nic times the NICs)"
            )
        if problem:
            for link in self.links.values():
                link.close()
            self.links = {}
            raise ValueError(problem)
        self.lanes = lanes.pop()
        count = self.world_size * self.signals * self.lanes
        counters = symm_mem.empty(count, dtype=torch.int64, device=self.device)
        counters.zero_()
        self._expected = torch.zeros(
            self.world_size * self.signals, dtype=torch.int64, device=self.device
        )
        self._done = torch.zeros(1, dtype=torch.int64, device=self.device)
        torch.cuda.synchronize(self._index)
        self._signal_window = self._register(counters)

    def _register(self, tensor: torch.Tensor) -> Window:
        torch.cuda.synchronize(self._index)
        ptr = int(tensor.data_ptr())
        nbytes = _nbytes(tensor)
        record, seg_offset = _symm_mem.find_covering(ptr)
        seg_bytes = 0 if record is None else record.buffer_size
        index = next(self._next)
        shape = (index, nbytes, seg_offset, seg_bytes)
        shapes = cast(
            "list[tuple[int, int, int, int]]", self._world.all_gather_object(shape)
        )
        missing = [r for r, x in enumerate(shapes) if x[3] == 0]
        if missing:
            raise ValueError(
                f"register_window: the tensor of rank {missing[0]} is not in "
                f"symmetric memory. Allocate it with symm_mem.empty() or "
                f"comm.window_empty()"
            )
        if any(x != shape for x in shapes):
            raise ValueError(
                f"register_window: the windows are not symmetric. (window index, "
                f"bytes, offset in the symmetric segment, segment bytes) by rank: "
                f"{shapes}. Allocate and register the windows in the same order "
                f"and with the same size on all ranks"
            )
        handle = None
        group = self._group
        if group is not None and group.world_size > 1:
            handle = symm_mem.rendezvous(tensor, group)
        mrs: list[Any] = []
        keys: dict[int, tuple[list[int], list[int]]] = {}
        for peer, link in self.links.items():
            registered = link.register(ptr, nbytes)
            mrs += registered
            keys[peer] = (
                [mr.rkey for mr in registered],
                [mr.lkey for mr in registered],
            )
        flat = tensor.reshape(-1).view(torch.uint8)
        probe = min(PROBE_BYTES, nbytes) if handle is not None else 0
        saved = flat[:probe].clone()
        token = os.urandom(probe)
        stream = torch.cuda.current_stream(self.device)
        if probe:
            flat[:probe].copy_(torch.frombuffer(bytearray(token), dtype=torch.uint8))
            stream.synchronize()
        gathered = cast(
            "list[dict[str, Any]]",
            self._world.all_gather_object(
                {
                    "ptr": ptr,
                    "token": token,
                    "rkeys": {p: k[0] for p, k in keys.items()},
                }
            ),
        )
        ptrs = [0] * self.world_size
        ptrs[self.rank] = ptr
        if handle is not None:
            for local, rank in enumerate(self._local):
                ptrs[rank] = handle.buffer_ptrs[local] + seg_offset
        verdicts = self._world.all_gather_object(self._probe(ptrs, probe, gathered))
        if probe:
            flat[:probe].copy_(saved)
            stream.synchronize()
        self._world.barrier()
        bad = [(r, v) for r, v in enumerate(verdicts) if v]
        if bad:
            for mr in mrs:
                mr.close()
            rank, text = bad[0]
            raise ValueError(f"register_window: rank {rank} found that {text}")
        net: dict[int, torch.Tensor] = {}
        for peer, link in self.links.items():
            rkeys = cast("dict[int, list[int]]", gathered[peer]["rkeys"])[self.rank]
            lkeys = keys[peer][1]
            rows = []
            for lane in range(self.lanes):
                nic = link.nic_of(lane)
                rows.append([int(gathered[peer]["ptr"]), rkeys[nic], lkeys[nic], ptr])
            net[peer] = torch.tensor(rows, dtype=torch.int64, device=self.device)
        sizes = tuple(nbytes for _ in range(self.world_size))
        return Window(tensor, nbytes, tuple(ptrs), sizes, index, self._token, net, mrs)

    def _probe(
        self, ptrs: list[int], probe: int, gathered: list[dict[str, Any]]
    ) -> str:
        for rank in self._local:
            if rank == self.rank or not probe:
                continue
            seen = bytearray(probe)
            with torch.cuda.device(self._index):
                check(driver.cuMemcpyDtoH(seen, ptrs[rank], probe), "cuMemcpyDtoH")
            if bytes(seen) != gathered[rank]["token"]:
                return (
                    f"its mapping of the window of rank {rank} shows other memory. "
                    f"The symmetric segments of the ranks do not correspond"
                )
        return ""

    def _put_local(
        self, src: int, dst: int, nbytes: int, peer: int, signal: int
    ) -> None:
        unit = copy_unit(src, dst, nbytes)
        n = nbytes // unit
        if n > MAX_UNITS:
            raise ValueError(f"put_signal: {nbytes} bytes is too large for one put")
        kernel = self._kernel(one_sided.put_kernel, unit)
        stream = self._stream()
        sig = self._signals()
        done = self._state(self._done)
        counter = sig.ptrs[peer] + self._counter_offset(signal)
        kernel(
            src,
            dst,
            n,
            counter,
            int(done.data_ptr()),
            self._status.ptr,
            self._debug_delay_ns,
            one_sided.put_blocks(n),
            stream,
        )

    def _put_net(
        self,
        source: Window,
        src_offset: int,
        nbytes: int,
        peer: int,
        window: Window,
        offset: int,
        signal: int,
    ) -> None:
        kernel = self._kernel(one_sided.net_put_kernel, self._bounded)
        stream = self._stream()
        link = self.links[peer]
        sig = self._signals()
        delay_lane, delay_ns = self._debug_lane_delay
        kernel(
            link.table_ptr,
            link.state_ptr,
            self._status.ptr,
            source.ptr + src_offset,
            int(source.net[peer].data_ptr()),
            int(window.net[peer].data_ptr()),
            offset,
            int(sig.net[peer].data_ptr()),
            self._counter_offset(signal),
            nbytes,
            self._timeout_ns,
            delay_ns,
            self.lanes,
            delay_lane,
            stream,
        )

    def _counter_offset(self, signal: int) -> int:
        return (self.rank * self.signals + signal) * self.lanes * 8

    def covering(self, tensor: torch.Tensor) -> tuple[Window, int] | None:
        ptr = int(tensor.data_ptr())
        end = ptr + _nbytes(tensor)
        for window in self._windows:
            if window.open and window.ptr <= ptr and end <= window.ptr + window.nbytes:
                return window, ptr - window.ptr
        return None

    def _source(self, src: torch.Tensor) -> tuple[Window, int]:
        found = self.covering(src)
        if found is not None:
            return found
        raise ValueError(
            "put_signal: a put to a rank on another node needs a source tensor in "
            "a window of this communicator. Register the source with "
            "register_window()"
        )

    def _signals(self) -> Window:
        if self._signal_window is None:
            raise ValueError(
                "pyccl: register a window before the first signal. "
                "register_window() makes the signal counters"
            )
        return self._signal_window

    @staticmethod
    def _state(t: torch.Tensor | None) -> torch.Tensor:
        if t is None:
            raise RuntimeError("pyccl: the one-sided state is missing")
        return t

    def _kernel(
        self, fn: Callable[..., Callable[..., None]], *key: Any
    ) -> Callable[..., None]:
        k = (fn, *key, self._index)
        kernel = _KERNELS.get(k)
        if kernel is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    f"pyccl: the first {fn.__name__.removesuffix('_kernel')} call "
                    f"is in a CUDA graph capture. Do the same call one time before "
                    f"the capture"
                )
            torch.cuda.synchronize(self._index)
            kernel = fn(*key, self._index)
            _KERNELS[k] = kernel
        return kernel

    def _check_ready(self, name: str) -> None:
        if self._signal_window is None:
            raise ValueError(
                f"{name}: register a window first. register_window() makes the "
                f"signal counters"
            )

    def _check_tensor(self, name: str, t: torch.Tensor) -> None:
        if t.device != self.device:
            raise ValueError(
                f"{name}: the tensor is on {t.device}, but the communicator uses "
                f"{self.device}"
            )
        if not t.is_contiguous():
            raise ValueError(f"{name}: the tensor must be contiguous")

    def _check_window(self, name: str, window: Window) -> None:
        if window.owner != self._token or not window.open:
            raise ValueError(
                f"{name}: the window is not an open window of this communicator"
            )

    def _check_peer(self, name: str, peer: int) -> None:
        if not 0 <= peer < self.world_size or peer == self.rank:
            raise ValueError(
                f"{name}: rank {peer} is not a valid peer of rank {self.rank} in a "
                f"world of {self.world_size}"
            )

    def _check_signal(self, name: str, signal: int) -> None:
        if not 0 <= signal < self.signals:
            raise ValueError(
                f"{name}: signal {signal} is not in the range [0, {self.signals})"
            )
