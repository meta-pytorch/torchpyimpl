# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
import struct
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gda


def main():
    p = argparse.ArgumentParser()
    p.add_argument("role", type=int)
    p.add_argument("addr")
    p.add_argument("port", type=int)
    p.add_argument("--nics", default="mlx5_0")
    p.add_argument("--qps", type=int, default=1)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-bytes", type=int, default=256 << 20)
    p.add_argument("--timeout", type=float, default=5.0)
    p.add_argument("--tc", type=int, default=0)
    p.add_argument("--modes", default="0,1")
    a = p.parse_args()
    role, peer = a.role, 1 - a.role
    store = dist.TCPStore(
        a.addr, a.port, 2, is_master=role == 0, timeout=timedelta(seconds=120)
    )
    torch.cuda.set_device(a.gpu)
    names = a.nics.split(",")
    nics = [gda.Nic(n, a.qps) for n in names]
    nq = len(nics) * a.qps
    assert nq <= 32

    n = a.max_bytes
    send = (torch.arange(n, dtype=torch.int64, device="cuda") * (3 + role) % 251).to(
        torch.uint8
    )
    recv = torch.zeros(n, dtype=torch.uint8, device="cuda")
    sig = torch.zeros(32, dtype=torch.int64, device="cuda")
    fetch = torch.zeros(32, dtype=torch.int64, device="cuda")
    expect = (torch.arange(n, dtype=torch.int64, device="cuda") * (3 + peer) % 251).to(
        torch.uint8
    )
    torch.cuda.synchronize()
    mrs = [
        {
            k: nic.register(t)
            for k, t in (("send", send), ("recv", recv), ("sig", sig), ("fetch", fetch))
        }
        for nic in nics
    ]

    for i, nic in enumerate(nics):
        store.set(
            f"qp{role}.{i}",
            b"".join(struct.pack("!H", len(b)) + b for b in nic.qp_infos()),
        )
        store.set(
            f"mr{role}.{i}",
            struct.pack(
                "!QIQI",
                mrs[i]["recv"].addr,
                mrs[i]["recv"].rkey,
                mrs[i]["sig"].addr,
                mrs[i]["sig"].rkey,
            ),
        )
    remote_mrs = []
    for i, nic in enumerate(nics):
        blob, infos = store.get(f"qp{peer}.{i}"), []
        while blob:
            (ln,) = struct.unpack("!H", blob[:2])
            infos.append(blob[2 : 2 + ln])
            blob = blob[2 + ln :]
        mtu = nic.connect(infos, a.tc)
        remote_mrs.append(struct.unpack("!QIQI", store.get(f"mr{peer}.{i}")))

    queues = gda.device_queues(nics)
    table = torch.zeros(nq, gda.FIELDS, dtype=torch.int64)
    for q, row in enumerate(queues):
        i = q // a.qps
        raddr, rkey, sraddr, srkey = remote_mrs[i]
        row.update(
            {
                gda.F_RADDR: raddr,
                gda.F_RKEY: rkey,
                gda.F_LADDR: mrs[i]["send"].addr,
                gda.F_LKEY: mrs[i]["send"].lkey,
                gda.F_SIG_RADDR: sraddr,
                gda.F_SIG_RKEY: srkey,
                gda.F_FETCH: mrs[i]["fetch"].addr,
                gda.F_FETCH_LKEY: mrs[i]["fetch"].lkey,
            }
        )
        for f, v in row.items():
            table[q, f] = v
    table = table.cuda()
    state = torch.zeros(nq, gda.STATE, dtype=torch.int64, device="cuda")
    err = torch.zeros(8, dtype=torch.int64, pin_memory=True)
    dbg = torch.zeros(128, dtype=torch.int64, device="cuda")
    put, wait, pingpong = gda.compile_all()
    stream = torch.cuda.current_stream().cuda_stream
    tmo = int(a.timeout * 1e9)
    received = [0] * nq
    tag = [0]

    def barrier():
        tag[0] += 1
        store.set(f"b{tag[0]}.{role}", b"1")
        while not store.check([f"b{tag[0]}.{peer}"]):
            if store.check(["failed"]):
                print(
                    f"role {role}: peer failed; local state={state.tolist()}",
                    flush=True,
                )
                raise SystemExit(1)
            time.sleep(0.01)

    def run(fn, *args):
        try:
            fn(*args)
        except Exception:
            print(f"role {role}: kernel failed, err={err.tolist()}", flush=True)
            raise

    def wait_for(target, step=1):
        wait(
            sig.data_ptr(),
            nq,
            target,
            target - step,
            tmo,
            err.data_ptr(),
            dbg.data_ptr(),
            stream,
        )
        torch.cuda.synchronize()
        drops = dbg[96 : 96 + nq].tolist()
        if any(drops):
            print(
                f"role {role}: FLAG WENT BACKWARDS {drops} times per QP (target {target})",
                flush=True,
            )
        if err[0].item():
            print(
                f"role {role}: signal timeout: err={err.tolist()} signals={sig[:nq].tolist()} target={target}",
                flush=True,
            )
            store.set("failed", b"1")
            raise SystemExit(1)

    def chunk_for(per_qp):
        return max(1, -(-per_qp // (200 << 20))) << 20

    print(
        f"role {role}: gpu {a.gpu} nics {names} qps/nic {a.qps} gid {nics[0].gid_index} mtu {mtu} tc {a.tc} rd_atomic {nics[0].rd_atomic}",
        flush=True,
    )
    barrier()

    modes = {
        m: {0: "fetch-add", 1: "flag write"}[m] for m in map(int, a.modes.split(","))
    }
    for mode in modes:
        recv.zero_()
        torch.cuda.synchronize()
        barrier()
        per_qp = n // nq
        run(
            put,
            table.data_ptr(),
            state.data_ptr(),
            nq,
            per_qp,
            chunk_for(per_qp),
            1,
            mode,
            tmo,
            err.data_ptr(),
            dbg.data_ptr(),
            stream,
        )
        received = [r + 1 for r in received]
        wait_for(received[0])
        ok = torch.equal(recv[: per_qp * nq], expect[: per_qp * nq])
        print(
            f"role {role}: {modes[mode]}: bidirectional {per_qp * nq} B over {nq} QPs: data "
            f"{'correct' if ok else 'WRONG'}, signals {sig[:nq].tolist()}",
            flush=True,
        )
        assert ok
    barrier()

    pings = 0
    for mode in modes:
        for nbytes in (0, 8, 4096, 65536):
            iters = 2000
            start, stop = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            barrier()
            start.record()
            run(
                pingpong,
                table.data_ptr(),
                state.data_ptr(),
                sig.data_ptr(),
                31,
                iters,
                role,
                nbytes,
                pings,
                mode,
                tmo,
                err.data_ptr(),
                stream,
            )
            stop.record()
            stop.synchronize()
            pings += iters
            if role == 0:
                print(
                    f"  {modes[mode]:>10} ping-pong {nbytes:>6} B: half round trip "
                    f"{start.elapsed_time(stop) * 1e3 / iters / 2:6.2f} us",
                    flush=True,
                )
    barrier()

    for mode in modes:
        for direction in ("uni", "bi"):
            for nbytes in (
                64 << 10,
                256 << 10,
                1 << 20,
                4 << 20,
                16 << 20,
                64 << 20,
                256 << 20,
            ):
                if nbytes > n or nbytes < nq:
                    continue
                per_qp = nbytes // nq
                rounds = max(4, min(200, (2 << 30) // nbytes))
                sender = direction == "bi" or role == 0
                receiver = direction == "bi" or role == 1
                start, stop = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                barrier()
                start.record()
                if sender:
                    run(
                        put,
                        table.data_ptr(),
                        state.data_ptr(),
                        nq,
                        per_qp,
                        chunk_for(per_qp),
                        rounds,
                        mode,
                        tmo,
                        err.data_ptr(),
                        dbg.data_ptr(),
                        stream,
                    )
                if receiver:
                    received = [r + rounds for r in received]
                    wait_for(received[0], rounds)
                stop.record()
                try:
                    stop.synchronize()
                except Exception:
                    print(
                        f"role {role}: kernel failed {modes[mode]} {direction} {nbytes}: err={err.tolist()}",
                        flush=True,
                    )
                    raise
                ms = start.elapsed_time(stop)
                d = dbg.tolist()
                if sender:
                    ends = [(d[2 * q + 1] - d[2 * q]) / 1e3 for q in range(nq)]
                    print(
                        f"    role {role} put per-QP us: {[round(e) for e in ends]}",
                        flush=True,
                    )
                if receiver:
                    seen = [(d[65 + 2 * q] - d[64 + 2 * q]) / 1e3 for q in range(nq)]
                    print(
                        f"    role {role} wait per-QP us: {[round(e) for e in seen]}",
                        flush=True,
                    )
                if role == 0:
                    print(
                        f"  {modes[mode]:>10} {direction:>3} {nbytes >> 10:>6} KiB x{rounds:<3}: "
                        f"{nbytes * rounds / ms / 1e6:7.1f} GB/s per direction",
                        flush=True,
                    )
    barrier()
    print(f"role {role}: done", flush=True)


main()
