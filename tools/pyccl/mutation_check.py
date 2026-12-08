# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import argparse
import dataclasses
import os
import pathlib
import signal
import subprocess
import sys


ROOT = pathlib.Path(__file__).resolve().parents[2]
PKG = "torchpyimpl/distributed/comms/pyccl"
TESTS = "tests/distributed/comms/pyccl"
BACKEND_TESTS = "tests/distributed/backends/pyccl"
ALGO = f"{PKG}/algorithms"
ONE = f"{ALGO}/one_shot.py"
TWO = f"{ALGO}/two_shot.py"
TWO_WS = f"{ALGO}/two_shot_ws.py"
RS = f"{ALGO}/reduce_scatter.py"
EXCH = f"{ALGO}/exchange.py"
STAGE = f"{ALGO}/copy_engine.py"
P2P = f"{ALGO}/p2p.py"
A2AV = f"{ALGO}/all_to_allv.py"
COMMON = f"{ALGO}/_common.py"
SYNC = f"{PKG}/device/sync.py"
COMM = f"{PKG}/_communicator.py"
NUMERICS = f"{PKG}/testing/numerics.py"
NET = f"{ALGO}/net.py"
NET_P2P = f"{ALGO}/net_p2p.py"
NET_PIPE = f"{ALGO}/net_pipeline.py"
MLX5 = f"{PKG}/device/mlx5.py"
STATUS = f"{PKG}/device/status.py"
GROUPS = f"{PKG}/_groups.py"
WINDOW_KERNEL = f"{ALGO}/window.py"
WINDOW_REDUCE = f"{ALGO}/window_reduce.py"
BACKEND = "torchpyimpl/distributed/backends/pyccl/_backend.py"
BACKEND_OPTIONS = "torchpyimpl/distributed/backends/pyccl/_options.py"
BACKEND_WINDOW = "torchpyimpl/distributed/backends/pyccl/_window.py"
MULTI = f"{PKG}/_multinode.py"
BARRIER_0 = (
    "        block_barrier(flag_table, rank, 0, deadline, world_size, bounded)\n"
)
BARRIER_1 = (
    "        block_barrier(flag_table, rank, 1, deadline, world_size, bounded)\n"
)
DELAYS = "injected_delays"
A2AV_SLOW_SENDER = "flags_order_the_copies and sender"
A2AV_SLOW_RECEIVER = "flags_order_the_copies and receiver"
A2AV_LOCAL = "all_to_allv_matches and local"
STEPS = "exchange_steps"
EXCH_WAIT = (
    "            if tidx < world_size and tidx != rank:\n"
    "                if _link(tidx, rank, root, pattern):\n"
)
EXCH_NOTIFY = (
    "            cute.arch.sync_threads()\n"
    "            if tidx < world_size and tidx != rank:\n"
    "                if _link(rank, tidx, root, pattern):\n"
    "                    notify_peer(flag_table, tidx, 0, rank, world_size)\n"
)
EXCH_STEP = "            hi = lo + step\n"
FAILURES = "virtual_rank_reports or stops_a_waiting_virtual"
VIRTUAL = "virtual_ranks_match"
VIRTUAL_WS = "each_all_reduce_algorithm and two_shot_ws"
FAILURES_WS = "virtual_rank_reports and two_shot_ws"
RUN_AHEAD = "resets_the_counts_before_a_peer_runs_ahead and 3"
NET_RS = "net_reduce_scatter or net_mixed"
COPY_ENGINE = "copy_engine"
ONE_SIDED = f"{ALGO}/one_sided.py"
ONE_SIDED_HOST = f"{PKG}/_one_sided.py"
PUTS_LOCAL = "moves_the_bytes and local"
PUTS_NET = "moves_the_bytes and network"
SLOW_NET = "slow_writer and network"
WAIT_ALL_LANES = "    for q in cutlass.range(Int32(lanes)):\n"
WAIT_LANE_ZERO = "    for q in cutlass.range(Int32(1)):\n"
NET_WRITES = (
    "        for c in cutlass.range(chunks):\n"
    "            off = Int64(c) * Int64(M.MAX_WQE_BYTES)\n"
    "            M.post_write(\n"
    "                sq,\n"
    "                sq_mask,\n"
    "                pi,\n"
    "                qpn,\n"
    "                M.OP_RDMA_WRITE,\n"
    "                Int64(0),\n"
    "                remote + off,\n"
    "                rkey,\n"
    "                local + off,\n"
    "                lkey,\n"
    "                _clamp(length - off, Int64(M.MAX_WQE_BYTES)),\n"
    "            )\n"
    "            pi = pi + Int64(1)\n"
)
P2P_WINDOWS_FIRST = (
    "    for it in cutlass.range(Int32(_windows(sides, sides_n))):\n"
    "        w = Int64(it)\n"
    "        for t in cutlass.range(used):\n"
    "            link = _pick(t, [s[0] for s in sides])\n"
)
P2P_TRANSFERS_FIRST = (
    "    for t in cutlass.range(used):\n"
    "        for it in cutlass.range(Int32(_windows(sides, sides_n))):\n"
    "            w = Int64(it)\n"
    "            link = _pick(t, [s[0] for s in sides])\n"
)
NET_FETCH_ADD = (
    "        M.post_fetch_add(\n"
    "            sq,\n"
    "            sq_mask,\n"
    "            pi,\n"
    "            qpn,\n"
    "            Int64(M.CQ_UPDATE),\n"
    "            _cell(sig_table, row, REMOTE) + sig_off + row * Int64(8),\n"
    "            _cell(sig_table, row, RKEY),\n"
    "            M.field(table, row, F.LOCAL) + row * Int64(M.ATOMIC_BYTES),\n"
    "            M.field(table, row, F.LKEY),\n"
    "            Int64(1),\n"
    "        )\n"
    "        pi = pi + Int64(1)\n"
)


@dataclasses.dataclass(frozen=True)
class Mutant:
    name: str
    path: str
    old: str
    new: str
    tests: str
    _: dataclasses.KW_ONLY
    where: str = TESTS
    extra: tuple[tuple[str, str], ...] = ()


MUTANTS: tuple[Mutant, ...] = (
    Mutant("one-shot: no barrier before the reduce", ONE, BARRIER_0, "", DELAYS),
    Mutant("one-shot: no barrier after the reduce", ONE, BARRIER_1, "", DELAYS),
    Mutant(
        "one-shot: copy the input to region 0",
        ONE,
        "vec_tensor(mine, rank * slot + v, dtype, vec)",
        "vec_tensor(mine, v, dtype, vec)",
        VIRTUAL,
    ),
    Mutant(
        "one-shot: reduce in the reverse rank order",
        ONE,
        "                    for r in range(world_size)\n",
        "                    for r in reversed(range(world_size))\n",
        VIRTUAL,
    ),
    Mutant("two-shot: no barrier before the reduce", TWO, BARRIER_0, "", DELAYS),
    Mutant("two-shot: no barrier before the result copy", TWO, BARRIER_1, "", DELAYS),
    Mutant(
        "two-shot: result area in the IN half",
        TWO,
        "        result = world_size * slot\n",
        "        result = world_size * seg\n",
        f"{DELAYS} or {VIRTUAL}",
    ),
    Mutant(
        "two-shot: segments ignore the end of the data",
        TWO,
        "    return cutlass.min(cutlass.max(n_vec - q * seg, Int32(0)), seg)",
        "    return seg",
        VIRTUAL,
    ),
    Mutant(
        "two-shot ws: the reduce does not wait for the push",
        TWO_WS,
        "        stop = _wait_peers(\n            0,\n            c + 1,\n",
        "        stop = _wait_peers(\n            0,\n            Int32(0),\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the reduce waits for one chunk less",
        TWO_WS,
        "            0,\n            c + 1,\n",
        "            0,\n            c,\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the copy waits for one chunk less",
        TWO_WS,
        "            1,\n            c + 1,\n",
        "            1,\n            c,\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the reduce does not reset the push count",
        TWO_WS,
        "            0,\n            c + 1,\n            c + 1 == count,\n",
        "            0,\n            c + 1,\n            False,\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the copy does not reset the reduce count",
        TWO_WS,
        "            1,\n            c + 1,\n            c + 1 == count,\n",
        "            1,\n            c + 1,\n            False,\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the copy resets the push count after the last reduce count",
        TWO_WS,
        "            0,\n            c + 1,\n            c + 1 == count,\n",
        "            0,\n            c + 1,\n            False,\n",
        RUN_AHEAD,
        extra=(
            (
                "        _leave_group_if(stop, COPY_BARRIER, threads)\n",
                "        if c + 1 == count and t < world_size and t != rank:\n"
                "            _delay(3, True, delay_phase, delay_ns, debug)\n"
                "            _store_count(\n"
                "                flag_addr(\n"
                "                    peer_base(flag_table, rank), WS_PUSHED, bidx, t, world_size\n"
                "                ),\n"
                "                Int32(0),\n"
                "            )\n"
                "        _leave_group_if(stop, COPY_BARRIER, threads)\n",
            ),
        ),
    ),
    Mutant(
        "two-shot ws: the counts use the barrier flags",
        SYNC,
        "WS_PUSHED: int = 7\nWS_REDUCED: int = 8\n",
        "WS_PUSHED: int = 0\nWS_REDUCED: int = 1\n",
        "resets_the_counts_before_a_peer_runs_ahead and barrier and 4",
    ),
    Mutant(
        "two-shot ws: the push count goes up before all push warps end",
        TWO_WS,
        "        cute.arch.barrier(barrier_id=PUSH_BARRIER, number_of_threads=threads)\n",
        "",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the reduce count goes up before all reduce warps end",
        TWO_WS,
        "        cute.arch.barrier(barrier_id=REDUCE_BARRIER, number_of_threads=threads)\n",
        "",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the signal warp sends the counts before the warps end",
        TWO_WS,
        "        p = _smem_load_acquire(done + PUSHED)\n",
        "        p = count\n",
        DELAYS,
    ),
    Mutant(
        "two-shot ws: the reduce reads its own segment from the IN half",
        TWO_WS,
        "            held = src + Int64(rank * seg) * nbytes\n",
        "            held = mine + Int64(rank * slot) * nbytes\n",
        VIRTUAL_WS,
    ),
    Mutant(
        "two-shot ws: the signal warp ignores a stop",
        TWO_WS,
        "                if S.stopped(control):\n                    S.exit_block()\n",
        "                pass\n",
        FAILURES_WS,
    ),
    Mutant("reduce-scatter: no barrier before the reduce", RS, BARRIER_0, "", DELAYS),
    Mutant("reduce-scatter: no barrier after the reduce", RS, BARRIER_1, "", DELAYS),
    Mutant(
        "reduce: each rank writes the result",
        RS,
        "        if (root < Int32(0)) | (root == rank):\n",
        "        if True:\n",
        VIRTUAL,
    ),
    Mutant(
        "exchange: the receivers do not wait for the data",
        EXCH,
        EXCH_WAIT + "                    stop = wait_peer(",
        "            if False:\n"
        "                if _link(tidx, rank, root, pattern):\n"
        "                    stop = wait_peer(",
        DELAYS,
    ),
    Mutant(
        "exchange: wait only in the first step",
        EXCH,
        EXCH_WAIT,
        "            if tidx < world_size and tidx != rank and lo == 0:\n"
        "                if _link(tidx, rank, root, pattern):\n",
        STEPS,
    ),
    Mutant(
        "exchange: signal a step before its data",
        EXCH,
        EXCH_NOTIFY,
        "",
        STEPS,
        extra=((EXCH_STEP, EXCH_NOTIFY + EXCH_STEP),),
    ),
    Mutant("exchange: no barrier after the copy", EXCH, BARRIER_1, "", DELAYS),
    Mutant(
        "exchange: the own part is not written",
        EXCH,
        "        copy_own = own_src != own_dst\n",
        "        copy_own = own_src == own_dst\n",
        VIRTUAL,
    ),
    Mutant(
        "exchange: copy the own IN region too",
        EXCH,
        "                    if Int32(p) != rank:\n",
        "                    if True:\n",
        VIRTUAL,
    ),
    Mutant(
        "copy engine: stage over a half that the peers still read",
        COMM,
        "                if ready is not None:\n                    main.wait_event(ready)\n",
        "",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: pull before the peers stage",
        COMM,
        "                side.wait_stream(main)\n                if self._debug_delay",
        "                if self._debug_delay",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: say the half is free before the pulls end",
        COMM,
        "                done.wait_stream(side)\n",
        "",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: return before the peers end their pulls",
        COMM,
        "                    )\n        finally:\n"
        "            main.wait_stream(side)\n            main.wait_stream(done)\n",
        "                    )\n        finally:\n            main.wait_stream(side)\n",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: a stopped rank still stages and signals",
        STAGE,
        "        enter(flag_table, world_size)\n        start = bidx * bdim + tidx\n",
        "        start = bidx * bdim + tidx\n",
        "healthy_peer_never and chunks",
    ),
    Mutant(
        "copy engine: no own copy of the last chunk",
        COMM,
        "                if own and c == len(starts) - 1:\n",
        "                if False:\n",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: the own copy of a chunk uses the next offset",
        COMM,
        "                        start - chunk,\n",
        "                        start,\n",
        COPY_ENGINE,
    ),
    Mutant(
        "copy engine: pull the piece of rank 0",
        COMM,
        "                    piece = rank * chunk if pattern in _PIECES else 0\n",
        "                    piece = 0\n",
        COPY_ENGINE,
    ),
    Mutant(
        "gather: each rank receives",
        EXCH,
        "    if cutlass.const_expr(pattern == Pattern.GATHER):\n        return rank == root",
        "    if cutlass.const_expr(pattern == Pattern.GATHER):\n        return True",
        VIRTUAL,
    ),
    Mutant(
        "broadcast and scatter: read the slot of rank 0",
        EXCH,
        "        return root == Int32(p)",
        "        return Int32(0) == Int32(p)",
        VIRTUAL,
    ),
    Mutant(
        "p2p: the sender does not wait for DONE",
        P2P,
        "        if sends:\n            block_wait(",
        "        if False:\n            block_wait(",
        DELAYS,
    ),
    Mutant(
        "p2p: the receiver does not wait for READY",
        P2P,
        "            block_wait(\n                flag_table, rank, P2P_READY, recv_peer,"
        " deadline, world_size, bounded\n            )\n",
        "",
        f"{DELAYS} or {VIRTUAL}",
    ),
    Mutant(
        "p2p rounds: receives use the send distance",
        COMM,
        "measure(rank, peer) if side == 0 else measure(peer, rank)",
        "measure(rank, peer) if side == 0 else measure(rank, peer)",
        f"{VIRTUAL} and p2p",
    ),
    Mutant(
        "all-to-allv: the receiver does not wait for READY",
        A2AV,
        "                    block_wait(\n"
        "                        flag_table, rank, P2P_READY, p, deadline, world_size, bounded\n"
        "                    )\n",
        "",
        A2AV_SLOW_SENDER,
    ),
    Mutant(
        "all-to-allv: the sender does not wait for DONE",
        A2AV,
        "                if bidx < sb[q]:\n"
        "                    block_wait(\n"
        "                        flag_table, rank, P2P_DONE,",
        "                if False:\n"
        "                    block_wait(\n"
        "                        flag_table, rank, P2P_DONE,",
        A2AV_SLOW_RECEIVER,
    ),
    Mutant(
        "all-to-allv: the receiver copies before it waits for READY",
        A2AV,
        "                    block_wait(\n"
        "                        flag_table, rank, P2P_READY, p, deadline, world_size, bounded\n"
        "                    )\n"
        "                    source = mine + Int64(p) * Int64(slot)\n"
        "                    debug_delay(1, delay_phase, delay_ns, debug)\n"
        "                    _copy(rp[p], source, rn[p], first, rb[p] * THREADS)\n",
        "                    source = mine + Int64(p) * Int64(slot)\n"
        "                    debug_delay(1, delay_phase, delay_ns, debug)\n"
        "                    _copy(rp[p], source, rn[p], first, rb[p] * THREADS)\n"
        "                    block_wait(\n"
        "                        flag_table, rank, P2P_READY, p, deadline, world_size, bounded\n"
        "                    )\n",
        A2AV_SLOW_SENDER,
    ),
    Mutant(
        "all-to-allv: the receiver gives DONE before its copy",
        A2AV,
        "                    source = mine + Int64(p) * Int64(slot)\n"
        "                    debug_delay(1, delay_phase, delay_ns, debug)\n"
        "                    _copy(rp[p], source, rn[p], first, rb[p] * THREADS)\n"
        "                    block_notify(\n"
        "                        flag_table, p, P2P_DONE, rank, deadline, world_size, bounded\n"
        "                    )\n",
        "                    block_notify(\n"
        "                        flag_table, p, P2P_DONE, rank, deadline, world_size, bounded\n"
        "                    )\n"
        "                    source = mine + Int64(p) * Int64(slot)\n"
        "                    debug_delay(1, delay_phase, delay_ns, debug)\n"
        "                    _copy(rp[p], source, rn[p], first, rb[p] * THREADS)\n",
        A2AV_SLOW_RECEIVER,
    ),
    Mutant(
        "all-to-allv: the receiver reads the region of rank 0",
        A2AV,
        "                source = mine + Int64(p) * Int64(slot)\n",
        "                source = mine\n",
        "all_to_allv_on_virtual_ranks",
    ),
    Mutant(
        "all-to-allv: the sender writes region 0",
        A2AV,
        "        here = Int64(rank) * Int64(slot)\n",
        "        here = Int64(0)\n",
        "all_to_allv_on_virtual_ranks",
    ),
    Mutant(
        "all-to-allv: the own part is not copied",
        A2AV,
        "            _copy(rp[rank], sp[rank], sn[rank], first, sb[rank] * THREADS)\n",
        "            pass\n",
        A2AV_LOCAL,
    ),
    Mutant(
        "all-to-allv: the copy unit ignores the size",
        A2AV,
        "    low = (dst | src | Int64(nbytes)) & Int64(VEC_BYTES - 1)\n",
        "    low = (dst | src) & Int64(VEC_BYTES - 1)\n",
        A2AV_LOCAL,
    ),
    Mutant(
        "all-to-allv: the last line writes one unit too many",
        A2AV,
        "                    if k * unit < nbytes:\n",
        "                    if k * unit <= nbytes:\n",
        A2AV_LOCAL,
    ),
    Mutant(
        "all-to-allv: each step sends the first chunk",
        COMM,
        "                tuple(p + start for p in src),\n",
        "                tuple(src),\n",
        A2AV_LOCAL,
    ),
    Mutant(
        "all-to-allv: the receive blocks come from the slot size",
        COMM,
        "            recv_blocks = [uneven.blocks(n) for n in recv_now]\n",
        "            recv_blocks = [uneven.blocks(slot) if n else 0 for n in recv_now]\n",
        A2AV_LOCAL,
    ),
    Mutant(
        "all-to-allv: one rank on each node does not copy the own part",
        MULTI,
        "            elif outs[rank].numel():\n                outs[rank].copy_(ins[rank])\n",
        "",
        "all_to_allv_matches and network",
    ),
    Mutant(
        "all-to-allv: the backend counts split sizes in elements, not rows",
        BACKEND,
        "    per_row = flat(tensor).numel() // rows if rows else 0\n",
        "    per_row = 1\n",
        "data_movement",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "max: no tie rule for signed zeros",
        COMMON,
        "            return cute.where(a == b, tie, cute.math.max(a, b))",
        "            return cute.math.max(a, b)",
        VIRTUAL,
    ),
    Mutant(
        "min: no tie rule for signed zeros",
        COMMON,
        "        return cute.where(a == b, tie, cute.math.min(a, b))",
        "        return cute.math.min(a, b)",
        VIRTUAL,
    ),
    Mutant(
        "avg: multiply by the rounded reciprocal",
        COMMON,
        "            acc = acc / acc_t(world_size)",
        "            acc = acc * acc_t(1.0 / world_size)",
        VIRTUAL,
    ),
    Mutant(
        "integer avg: floor division",
        COMMON,
        "        return cute.where(inexact & (x < acc_t(0)), q + acc_t(1), q)",
        "        return q",
        VIRTUAL,
    ),
    Mutant(
        "premul: ignore the factor",
        COMMON,
        "        acc = acc * acc_t(scale)",
        "        acc = acc",
        VIRTUAL,
    ),
    Mutant(
        "p2p flag: the wait does not wait",
        SYNC,
        '    return _spin_cas(addr, 1, 0, "acquire", deadline, flag_table, world_size, bounded)',
        "    return Int32(0)",
        DELAYS,
    ),
    Mutant(
        "barrier: the wait does not wait",
        SYNC,
        "    seen = Int32(0)\n    spins = Int32(0)\n",
        "    seen = Int32(1)\n    spins = Int32(0)\n",
        DELAYS,
    ),
    Mutant(
        "barrier: the wait does not decrement",
        SYNC,
        "flag.llvm_ptr, Int32(-1), op=",
        "flag.llvm_ptr, Int32(0), op=",
        DELAYS,
    ),
    Mutant(
        "barrier: the signal has no fence before the add",
        SYNC,
        "    cute.arch.fence_acq_rel_sys()\n    cute.arch.red(\n",
        "    cute.arch.red(\n",
        f"{DELAYS} or large_launches",
    ),
    Mutant(
        "status: ignore the abort word",
        STATUS,
        "    stop = stopped(control)\n",
        "    stop = cutlass.Boolean(False)\n",
        FAILURES,
    ),
    Mutant(
        "status: no record of the failure",
        STATUS,
        "    _store(record, CODE, Int64(code))\n",
        "    _store(record, WHERE, Int64(code))\n",
        FAILURES,
    ),
    Mutant(
        "communicator: no status check before a call",
        COMM,
        "    def _run(self, fn: Callable[..., None], *args: Any) -> None:\n"
        "        self.check()\n",
        "    def _run(self, fn: Callable[..., None], *args: Any) -> None:\n",
        FAILURES,
    ),
    Mutant(
        "net poll: do not stop",
        MLX5,
        "            tail = Int64(S.STOPPED)\n            op_own = owner\n",
        "            tail = tail\n",
        "abort_stops_a_waiting_network",
    ),
    Mutant(
        "kernel start: ignore the dead word",
        SYNC,
        "    leave_if(Int32(S.dead(control) != Int64(0)))\n",
        "    leave_if(Int32(0))\n",
        "healthy_peer_never and all_reduce-1",
    ),
    Mutant(
        "barrier: go on after a stopped spin",
        SYNC,
        "world_size, bounded)\n    leave_if(stop)\n\n\n@cute.jit\ndef block_notify(",
        "world_size, bounded)\n    leave_if(Int32(0))\n\n\n@cute.jit\ndef block_notify(",
        "healthy_peer_never and all_reduce-0",
    ),
    Mutant(
        "net post: post after a stop",
        NET,
        "        if dead == Int64(0):\n            M.ring(",
        "        if True:\n            M.ring(",
        "healthy_network_peer_never",
    ),
    Mutant(
        "communicator: drop the all-reduce tail",
        COMM,
        "        if tail:\n            tail_ptr",
        "        if False:\n            tail_ptr",
        "contract",
    ),
    Mutant(
        "net p2p: the receiver reads the next slot",
        NET_P2P,
        "                p = (received + w) % Int64(slots)",
        "                p = (received + w + Int64(1)) % Int64(slots)",
        "net_p2p",
    ),
    Mutant(
        "net p2p: the sender uses a slot one credit early",
        NET_P2P,
        "                    while sent + w - credited >= Int64(slots):",
        "                    while sent + w - credited >= Int64(slots + 1):",
        "net_p2p",
    ),
    Mutant(
        "net p2p: the receiver sends no credit",
        NET_P2P,
        "                if tidx == 0:\n                    _post(\n"
        "                        table,\n                        state,\n"
        "                        row,\n                        Int64(0),",
        "                if tidx < 0:\n                    _post(\n"
        "                        table,\n                        state,\n"
        "                        row,\n                        Int64(0),",
        "net_p2p_delivers",
    ),
    Mutant(
        "net p2p: copy all transfers with the 16-byte unit",
        NET_P2P,
        "    if unit == Int32(16):\n",
        "    if unit > Int32(0):\n",
        "net_p2p_delivers",
    ),
    Mutant(
        "net p2p: a receive CTA does all windows of one transfer first",
        NET_P2P,
        P2P_WINDOWS_FIRST + "            dst = _pick(",
        P2P_TRANSFERS_FIRST + "            dst = _pick(",
        "many_network_peers",
    ),
    Mutant(
        "net p2p: a send CTA does all windows of one transfer first",
        NET_P2P,
        P2P_WINDOWS_FIRST + "            src = _pick(",
        P2P_TRANSFERS_FIRST + "            src = _pick(",
        "many_network_peers",
    ),
    Mutant(
        "net p2p rounds: receives use the send distance",
        MULTI,
        "d = distance(rank, peer) if side == 0 else distance(peer, rank)",
        "d = distance(rank, peer) if side == 0 else distance(rank, peer)",
        "net_rounds_pair",
    ),
    Mutant(
        "net p2p rounds: a round has two transfers with the same peer",
        MULTI,
        "rounds.setdefault((count[peer], d // width), ([], []))",
        "rounds.setdefault((0, d // width), ([], []))",
        "net_rounds_pair",
    ),
    Mutant(
        "net p2p overlap: the network part does not wait for the current stream",
        MULTI,
        "        _follow(self._fork, main, self._side)\n",
        "",
        "overlap_orders",
    ),
    Mutant(
        "net p2p overlap: the current stream does not wait for the network part",
        MULTI,
        "            _follow(self._join, self._side, main)\n",
        "            pass\n",
        "overlap_orders",
    ),
    Mutant(
        "net reduce-scatter: reduce before the data arrives",
        NET_PIPE,
        "                    _receive_all(\n                        table, state, status, k, "
        "deadline, nodes, per_peer, bounded\n                    )\n"
        "                    bases = []",
        "                    bases = []",
        NET_RS,
    ),
    Mutant(
        "net reduce-scatter: no credit after the reduce",
        NET_PIPE,
        "vec_tensor(dst, u, out_dtype, vec).store(res)\n"
        "                    cute.arch.sync_threads()\n                    _credit_all(",
        "vec_tensor(dst, u, out_dtype, vec).store(res)\n"
        "                    cute.arch.sync_threads()\n                    if tidx < 0:\n"
        "                        _credit_all(",
        NET_RS,
    ),
    Mutant(
        "net reduce-scatter: round the fp32 output to the input dtype",
        NET_PIPE,
        "finish(accs[r], scale, acc_t, out_dtype, op, world_size)",
        "finish(accs[r], scale, acc_t, dtype, op, world_size).to(out_dtype)",
        "net_reduce_scatter_to_float32",
    ),
    Mutant(
        "net all-gather: copy before the data arrives",
        NET_PIPE,
        "                    _receive_all(\n                        table, state, status, k, "
        "deadline, nodes, per_peer, bounded\n                    )\n"
        "                    for q in cutlass.range_constexpr(nodes - 1):\n"
        "                        n = _peer_node(q, me)\n                        if (root",
        "                    for q in cutlass.range_constexpr(nodes - 1):\n"
        "                        n = _peer_node(q, me)\n                        if (root",
        "net_all_gather or net_mixed",
    ),
    Mutant(
        "net all-reduce: reduce before the reduce-scatter data arrives",
        NET,
        "                    wl = cutlass.min(wlen, nbytes - base)\n"
        "                    if tidx == 0:\n",
        "                    wl = cutlass.min(wlen, nbytes - base)\n"
        "                    if tidx < 0:\n",
        "net_all_reduce",
    ),
    Mutant(
        "net LL: read the words without the call number check",
        NET,
        "                    while ((v >> Int64(32)) & Int64(0xFFFFFFFF)) != flag:",
        "                    while ((v >> Int64(32)) & Int64(0xFFFFFFFF)) != (\n"
        "                        (v >> Int64(32)) & Int64(0xFFFFFFFF)\n"
        "                    ):",
        "net_all_reduce",
    ),
    Mutant(
        "oracle: fold starts from +0",
        NUMERICS,
        "    acc = inputs[0].to(dtype)\n    for x in inputs[1:]:",
        "    acc = torch.zeros_like(inputs[0], dtype=dtype)\n    for x in inputs:",
        "neg_zero or min_max or contract_is_within",
    ),
    Mutant(
        "oracle: a min/max tie keeps the first operand",
        NUMERICS,
        "        tie, pick = bits(a) & bits(b), torch.fmax(a, b)",
        "        tie, pick = bits(a), torch.fmax(a, b)",
        "min_max",
    ),
    Mutant(
        "fp8: convert a short vector with no padding",
        COMMON,
        "    if cutlass.const_expr(not fp8 or n % _FP8_GROUP == 0):",
        "    if cutlass.const_expr(True):",
        VIRTUAL,
    ),
    Mutant(
        "e5m2: an overflow gives the largest finite value",
        COMMON,
        "        out = _e5m2_overflow(acc, out)",
        "        out = out",
        VIRTUAL,
    ),
    Mutant(
        "oracle: unsigned 64-bit min/max with a signed compare",
        NUMERICS,
        "        flip = _SIGN_64 if width == 64 else 0",
        "        flip = 0",
        VIRTUAL,
    ),
    Mutant(
        "oracle: unsigned 64-bit avg with a signed division",
        NUMERICS,
        "    if acc.dtype == torch.uint32:\n        return _uncarry(c // n, acc.dtype)",
        "    if acc.dtype in _UNSIGNED_BITS:\n        return _uncarry(c // n, acc.dtype)",
        VIRTUAL,
    ),
    Mutant(
        "groups: split orders the ranks by the old rank only",
        GROUPS,
        "    return [r for c, _, r in sorted(entries) if c == color]",
        "    return [r for c, _, r in sorted(entries, key=lambda e: e[2]) if c == color]",
        "split_members or split_orders",
    ),
    Mutant(
        "groups: shrink with abort does not stop the parent",
        MULTI,
        '        if abort:\n            self.abort()\n        child = f"shrink',
        '        child = f"shrink',
        "shrink_leaves_out and network-True",
    ),
    Mutant(
        "groups: backend split orders the ranks by number",
        BACKEND,
        "        members = list(ranks)\n",
        "        members = sorted(ranks)\n",
        "split_group_and_new_group",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "groups: backend split counts only on members",
        BACKEND,
        "        split = self._splits\n        self._splits += 1\n        members = list(ranks)\n        if self.rank() not in members:\n            return None\n",
        "        split = self._splits\n        members = list(ranks)\n        if self.rank() not in members:\n            return None\n        self._splits += 1\n",
        "split_group_and_new_group",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "groups: shrink uses the split counter",
        MULTI,
        "        self.shrinks += 1\n",
        "        self.splits += 1\n",
        "shrink_leaves_out and network-False",
    ),
    Mutant(
        "groups: nodes of different sizes keep their layout",
        MULTI,
        "        nodes = tuple((r,) for r in range(world_size))\n",
        "",
        "different_sizes",
    ),
    Mutant(
        "oracle: an fp8 tie rounds up",
        NUMERICS,
        "    up = (hi - mag < mag - lo) | ((hi - mag == mag - lo) & (codes[i] % 2 == 0))",
        "    up = (hi - mag < mag - lo) | (hi - mag == mag - lo)",
        "fp8",
    ),
    Mutant(
        "one-sided: the last block signals before the copy",
        ONE_SIDED,
        "        if delay_ns > Int64(0):\n"
        "            spin_ns(delay_ns)\n"
        "        for i in cutlass.range(bidx * THREADS + tidx, n, blocks * THREADS):\n"
        "            vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())\n"
        "        cute.arch.sync_threads()\n"
        "        if tidx == 0:\n"
        "            _last_block_releases(counter, done, control, blocks)\n",
        "        if tidx == 0:\n"
        "            _last_block_releases(counter, done, control, blocks)\n"
        "        if delay_ns > Int64(0):\n"
        "            spin_ns(delay_ns)\n"
        "        for i in cutlass.range(bidx * THREADS + tidx, n, blocks * THREADS):\n"
        "            vec_tensor(dst, i, dtype, vec).store(vec_tensor(src, i, dtype, vec).load())\n"
        "        cute.arch.sync_threads()\n",
        "slow_writer",
    ),
    Mutant(
        "one-sided: the network fetch-add comes before the data",
        ONE_SIDED,
        NET_WRITES + NET_FETCH_ADD,
        NET_FETCH_ADD + NET_WRITES,
        PUTS_NET,
    ),
    Mutant(
        "one-sided: the wait does not update the expected value",
        ONE_SIDED,
        "    cute.arch.store(slot.llvm_ptr, want)\n",
        "",
        PUTS_LOCAL,
    ),
    Mutant(
        "one-sided: the wait ignores the abort word",
        ONE_SIDED,
        "                if S.check_flag(control, deadline, addr, bounded):\n"
        "                    stop = Int32(1)\n",
        "                if cute.arch.globaltimer() > deadline:\n"
        "                    if S.check_flag(control, deadline, addr, bounded):\n"
        "                        stop = Int32(1)\n",
        "abort_stops_a_waiting_wait_signal and local",
    ),
    Mutant(
        "one-sided: a put on the node ignores the offset",
        ONE_SIDED_HOST,
        "                int(src.data_ptr()), window.ptrs[peer] + offset, nbytes, peer, signal",
        "                int(src.data_ptr()), window.ptrs[peer], nbytes, peer, signal",
        PUTS_LOCAL,
    ),
    Mutant(
        "one-sided: a network put ignores the offset",
        ONE_SIDED_HOST,
        "            offset,\n            int(sig.net[peer].data_ptr()),",
        "            0,\n            int(sig.net[peer].data_ptr()),",
        PUTS_NET,
    ),
    Mutant(
        "one-sided: every block adds to the counter",
        ONE_SIDED,
        "    if seen == Int64(blocks - Int32(1)):",
        "    if seen >= Int64(0):",
        PUTS_LOCAL,
    ),
    Mutant(
        "one-sided: register does not wait for the device",
        ONE_SIDED_HOST,
        "    def _register(self, tensor: torch.Tensor) -> Window:\n"
        "        torch.cuda.synchronize(self._index)\n",
        "    def _register(self, tensor: torch.Tensor) -> Window:\n",
        "pending_writes",
    ),
    Mutant(
        "one-sided: register does not check the mappings of the peers",
        ONE_SIDED_HOST,
        "        verdicts = self._world.all_gather_object(self._probe(ptrs, probe, gathered))\n",
        '        verdicts = self._world.all_gather_object("")\n',
        "windows_match",
    ),
    Mutant(
        "one-sided: close leaves the windows open",
        ONE_SIDED_HOST,
        "            if window is not None:\n                window.open = False\n",
        "            if window is None:\n                window.open = False\n",
        "reuse_the_source and one_node",
    ),
    Mutant(
        "one-sided: the wait does not merge repeated pairs",
        ONE_SIDED_HOST,
        "        for (peer, signal), count in merged.items():\n",
        "        for peer, signal, count in waits:\n",
        "repeated",
    ),
    Mutant(
        "one-sided: the wait reads only lane 0",
        ONE_SIDED,
        WAIT_ALL_LANES,
        WAIT_LANE_ZERO,
        SLOW_NET,
    ),
    Mutant(
        "one-sided: all lanes share one counter",
        ONE_SIDED,
        "            _cell(sig_table, row, REMOTE) + sig_off + row * Int64(8),\n",
        "            _cell(sig_table, row, REMOTE) + sig_off,\n",
        SLOW_NET,
        extra=((WAIT_ALL_LANES, WAIT_LANE_ZERO),),
    ),
    Mutant(
        "one-sided: a network put does not wait for its fetch-adds",
        ONE_SIDED,
        "        _drain(table, state, row, Int64(0), 0, deadline, control, bounded)\n",
        "",
        "reuse_the_source and network",
    ),
    Mutant(
        "zero-copy: the pulls do not wait for the ready barrier",
        COMM,
        "            side.wait_stream(main)\n            if output is not None:\n                for q in sources:",
        "            if output is not None:\n                for q in sources:",
        "barriers_order",
    ),
    Mutant(
        "zero-copy: the done barrier does not wait for the pulls",
        COMM,
        "            done.wait_stream(side)\n            done.wait_stream(main)\n            finish(",
        "            done.wait_stream(main)\n            finish(",
        "barriers_order",
    ),
    Mutant(
        "zero-copy: return before the peers end their pulls",
        COMM,
        "                done.cuda_stream,\n            )\n        finally:\n"
        "            main.wait_stream(side)\n            main.wait_stream(done)\n",
        "                done.cuda_stream,\n            )\n        finally:\n"
        "            main.wait_stream(side)\n",
        "barriers_order",
    ),
    Mutant(
        "zero-copy: no check of the window and the offset",
        WINDOW_KERNEL,
        "        if seen != tag:",
        "        if seen != seen:",
        "disagree and offset",
    ),
    Mutant(
        "zero-copy: all_to_all and scatter pull the piece of rank 0",
        COMM,
        "        piece = rank * nbytes if pattern in _PIECES else 0",
        "        piece = 0",
        "window_inputs_match",
    ),
    Mutant(
        "any source: no wait for the earlier calls",
        COMM,
        "            torch.cuda.current_stream(self._index).synchronize()\n",
        "",
        "earlier_receives",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "any source: take the lowest pending rank",
        COMM,
        "        order = [(self._last_source + k) % w for k in range(1, w + 1)]\n",
        "        order = list(range(w))\n",
        "in_turn",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "any source: the poll ignores the abort word",
        COMM,
        "            self.check()\n            if self._bounded and time.monotonic() > deadline:",
        "            if self._bounded and time.monotonic() > deadline:",
        "abort_stops_a_waiting_recv_any",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "any source: the poll has no deadline",
        COMM,
        "            if self._bounded and time.monotonic() > deadline:",
        "            if self._bounded and time.monotonic() < 0:",
        "recv_any_stops_at_the_deadline",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "any source: the work keeps no source rank",
        BACKEND,
        "            source = run()\n",
        "            source = run() and None\n",
        "c10d_recv_from_any_source",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "options: new_group does not inherit the options of the parent",
        BACKEND,
        "        return parent.options\n",
        "        return PycclOptions()\n",
        "use_and_inherit",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "options: split_group ignores pg_options",
        BACKEND,
        "        if isinstance(opts, PycclOptions):\n            return opts\n",
        "        if isinstance(opts, PycclOptions):\n            return self._options\n",
        "use_and_inherit",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "options: the ranks do not compare the options",
        BACKEND_OPTIONS,
        "    values = [json.loads(v) for v in store.multi_get(keys)]\n",
        "    values = [json.loads(store.get(keys[rank]))] * world_size\n",
        "different_options",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "window: put ignores the element size",
        BACKEND_WINDOW,
        "        offset = target_offset_nelems * target.element_size()\n",
        "        offset = target_offset_nelems\n",
        "map_to_pyccl_windows",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "window: wait_signal waits for no signal",
        BACKEND_WINDOW,
        "comm.wait_signal([(peer_rank, SIGNAL, 1)])",
        "comm.wait_signal([(peer_rank, SIGNAL, 0)])",
        "map_to_pyccl_windows",
        where=BACKEND_TESTS,
    ),
    Mutant(
        "streams: the first call on the default stream is not recorded",
        f"{PKG}/_streams.py",
        "        self.raw = NO_STREAM\n",
        "        self.raw = 0\n",
        "shared_parent_waits and fresh",
    ),
    Mutant(
        "shared: no entry barrier",
        COMM,
        "        if not self._entry or self.world_size == 1:\n            return\n",
        "        if True:\n            return\n",
        "shared_parent_waits and same",
    ),
    Mutant(
        "shared: the parent keeps no entry barrier after a shared split",
        COMM,
        "                self._kernel(entry)\n            self._entry = True\n",
        "                self._kernel(entry)\n",
        "shared_parent_waits and same",
    ),
    Mutant(
        "shared: a sender does not wait for its receivers",
        COMM,
        "            entry.mask({s.peer for s, _ in rounds if s is not None}),\n",
        "            entry.mask(set()),\n",
        "shared_parent_waits and send and same",
    ),
    Mutant(
        "shared: the two-shot with warp specialization has no entry barrier",
        COMM,
        "                self._enter(stream)\n                self._two_shot_ws(",
        "                self._two_shot_ws(",
        "shared_parent_waits and all_reduce_ws and same",
    ),
    Mutant(
        "shared: an all_to_allv sender does not wait for its receivers",
        COMM,
        "            entry.mask({q for q, n in enumerate(send) if n and q != rank}),\n",
        "            entry.mask(set()),\n",
        "shared_parent_waits and all_to_allv and same",
    ),
    Mutant(
        "shared: each member has its own StreamOrder",
        COMM,
        "        self._order = StreamOrder(index) if share is None else share.parent._order\n",
        "        self._order = StreamOrder(index)\n",
        "shared_parent_waits and side",
    ),
    Mutant(
        "shared: a child communicator has its own status record",
        COMM,
        "            status = status or parent._status\n",
        "",
        "abort_stops_all_shared and local",
    ),
    Mutant(
        "shared: a child of a node communicator has its own status record",
        MULTI,
        "        self._status = Status(self.device) if parent is None else parent._status\n",
        "        self._status = Status(self.device)\n",
        "abort_stops_all_shared and one_node",
    ),
    Mutant(
        "shared: the first close frees the family",
        MULTI,
        "        if family.open == 0:\n            self._close_family()\n",
        "        self._close_family()\n",
        "live_until_the_last_close",
    ),
    Mutant(
        "shared: a child with another node order uses the rail transport",
        MULTI,
        "        if parent.transport is None or rail != parent.topology.rail:\n",
        "        if parent.transport is None:\n",
        "shared_split_matches and network",
    ),
    Mutant(
        "link plan: an explicit setting does not win",
        MULTI,
        "        scaled(DEFAULT_P2P_QPS_PER_NIC) if p2p_qps_per_nic is None else p2p_qps_per_nic,\n",
        "        scaled(DEFAULT_P2P_QPS_PER_NIC),\n",
        "link_plan",
    ),
    Mutant(
        "link plan: the plan ignores the number of peers",
        MULTI,
        "    share = link_qps // (peers * max(1, nics))\n",
        "    share = link_qps // max(1, nics)\n",
        "link_plan",
    ),
    Mutant(
        "zero-copy: broadcast and scatter pull from rank 0",
        COMM,
        "            sources = [] if rank == root else [root]",
        "            sources = [] if rank == root else [0]",
        "window_inputs_match",
    ),
    Mutant(
        "zero-copy: a block goes on after a tag mismatch",
        WINDOW_KERNEL,
        "    if S.block_any(bad) != Int32(0):\n        S.exit_block()\n",
        "",
        "disagree and offset and reduce",
    ),
    Mutant(
        "zero-copy reduce: no ready barrier and no tag check",
        WINDOW_REDUCE,
        "        block_barrier(flag_table, rank, READY, deadline, world_size, bounded)\n",
        "",
        "barriers_order_the_reductions",
        extra=(("        check_tag(flag_table, rank, tag, world_size)\n", ""),),
    ),
    Mutant(
        "zero-copy reduce: no done barrier",
        WINDOW_REDUCE,
        "        block_barrier(flag_table, rank, DONE, deadline, world_size, bounded)\n",
        "",
        "barriers_order_the_reductions",
    ),
    Mutant(
        "zero-copy reduce: no tag check",
        WINDOW_REDUCE,
        "        check_tag(flag_table, rank, tag, world_size)\n",
        "",
        "disagree and offset and reduce",
    ),
    Mutant(
        "zero-copy reduce: all_reduce writes only its own window",
        WINDOW_REDUCE,
        "            targets = bases\n",
        "            targets = [dst]\n",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: no scalar tail",
        WINDOW_REDUCE,
        "        if bidx == 0 and tidx < head + tail:",
        "        if bidx == 0 and tidx < head:",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: no scalar head before the vectors",
        COMM,
        "        head = min(-start % VEC_BYTES // itemsize, hi - lo)\n",
        "        head = 0\n",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: each rank reduces part 0 of reduce_scatter",
        COMM,
        "            lo, hi = rank * n, (rank + 1) * n\n",
        "            lo, hi = 0, n\n",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: each rank writes the result of reduce",
        COMM,
        "            lo, hi = (0, n) if rank == root else (0, 0)\n",
        "            lo, hi = 0, n\n",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: the output alignment ignores the head",
        COMM,
        "    if (t.data_ptr() + lead) % align == 0:\n",
        "    if t.data_ptr() % align == 0:\n",
        "reductions_at_each_alignment",
    ),
    Mutant(
        "zero-copy reduce: no limit on the number of elements",
        COMM,
        "        if input.numel() >= WINDOW_NUMEL_LIMIT:\n            return False\n",
        "",
        "window_path_needs_fewer",
    ),
    Mutant(
        "zero-copy reduce: the segments start after no head",
        COMM,
        "    cuts = [0, *(head + min(q * seg, body) * vec for q in range(1, w)), n]\n",
        "    cuts = [0, *(min(q * seg, body) * vec for q in range(1, w)), n]\n",
        "segments_cover",
    ),
)


def _run(mutant: Mutant, timeout: int) -> tuple[bool, str]:
    path = ROOT / mutant.path
    original = path.read_text()
    text = original
    for old, new in ((mutant.old, mutant.new), *mutant.extra):
        if text.count(old) != 1:
            return False, "mutation text not found exactly once"
        text = text.replace(old, new)
    path.write_text(text)
    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "pytest",
            "-q",
            "-x",
            "-p",
            "no:cacheprovider",
            mutant.where,
            "-k",
            mutant.tests,
        ],
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    try:
        out, _ = proc.communicate(timeout=timeout)
        summary = out.strip().splitlines()[-1] if out.strip() else ""
        if proc.returncode not in (0, 1):
            return False, f"pytest exit code {proc.returncode}: {summary}"
        caught = proc.returncode == 1
    except subprocess.TimeoutExpired:
        os.killpg(proc.pid, signal.SIGKILL)
        proc.communicate()
        caught, summary = True, "timed out (a hang counts as caught)"
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid, signal.SIGKILL)
            proc.communicate()
        path.write_text(original)
    return caught, summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Check that pyccl tests catch bugs")
    parser.add_argument("-k", default="", help="run only mutants with this text")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    survivors = 0
    for mutant in MUTANTS:
        if args.k not in mutant.name:
            continue
        caught, summary = _run(mutant, args.timeout)
        survivors += not caught
        print(f"{'caught  ' if caught else 'SURVIVED'} {mutant.name}: {summary}")
    return 1 if survivors else 0


if __name__ == "__main__":
    sys.exit(main())
