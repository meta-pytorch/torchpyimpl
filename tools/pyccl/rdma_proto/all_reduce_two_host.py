# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import argparse
import os
import struct
import sys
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
    p.add_argument("--nics", default="mlx5_0,mlx5_1")
    p.add_argument("--qps", type=int, default=4)
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--max-bytes", type=int, default=256 << 20)
    p.add_argument("--tc", type=int, default=0)
    p.add_argument("--dtype", default="bfloat16")
    a = p.parse_args()
    role, peer = a.role, 1 - a.role
    store = dist.TCPStore(
        a.addr, a.port, 2, is_master=role == 0, timeout=timedelta(seconds=120)
    )
    torch.cuda.set_device(a.gpu)
    names = a.nics.split(",")
    nics = [gda.Nic(n, a.qps) for n in names]
    nq = len(nics) * a.qps
    n = a.max_bytes
    send = torch.zeros(n, dtype=torch.uint8, device="cuda")
    recv = torch.zeros(2 * n, dtype=torch.uint8, device="cuda")
    ll_max = 2 << 20
    ll_send = torch.zeros(2 * ll_max, dtype=torch.uint8, device="cuda")
    ll_recv = torch.zeros(2 * ll_max, dtype=torch.uint8, device="cuda")
    sig = torch.zeros(32, dtype=torch.int64, device="cuda")
    fetch = torch.zeros(32, dtype=torch.int64, device="cuda")
    torch.cuda.synchronize()
    mrs = [
        {
            k: nic.register(t)
            for k, t in (
                ("send", send),
                ("recv", recv),
                ("sig", sig),
                ("fetch", fetch),
                ("ll_send", ll_send),
                ("ll_recv", ll_recv),
            )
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
                "!QIQIQI",
                mrs[i]["recv"].addr,
                mrs[i]["recv"].rkey,
                mrs[i]["sig"].addr,
                mrs[i]["sig"].rkey,
                mrs[i]["ll_recv"].addr,
                mrs[i]["ll_recv"].rkey,
            ),
        )
    remote = []
    for i, nic in enumerate(nics):
        blob, infos = store.get(f"qp{peer}.{i}"), []
        while blob:
            (ln,) = struct.unpack("!H", blob[:2])
            infos.append(blob[2 : 2 + ln])
            blob = blob[2 + ln :]
        nic.connect(infos, a.tc)
        remote.append(struct.unpack("!QIQIQI", store.get(f"mr{peer}.{i}")))
    queues = gda.device_queues(nics)
    table = torch.zeros(nq, gda.FIELDS, dtype=torch.int64)
    for q, row in enumerate(queues):
        i = q // a.qps
        raddr, rkey, sraddr, srkey, llraddr, llrkey = remote[i]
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
                gda.F_LL_RADDR: llraddr,
                gda.F_LL_RKEY: llrkey,
                gda.F_LL_LADDR: mrs[i]["ll_send"].addr,
                gda.F_LL_LKEY: mrs[i]["ll_send"].lkey,
                gda.F_LL_RECV_LOCAL: ll_recv.data_ptr(),
            }
        )
        for f, v in row.items():
            table[q, f] = v
    table = table.cuda()
    state = torch.zeros(nq, gda.STATE, dtype=torch.int64)
    for q, row in enumerate(queues):
        state[q, gda.S_RQ_PI] = row[gda.F_RQ_NUM]
    state = state.cuda()
    err = torch.zeros(8, dtype=torch.int64, pin_memory=True)
    exchange = gda.compile_exchange()
    exchange_imm = gda.compile_exchange_imm()
    ll = gda.compile_ll(a.dtype == "bfloat16")
    stream = torch.cuda.current_stream().cuda_stream
    epoch = [0]
    calls = [0]
    proto = ["simple"]
    dtype = getattr(torch, a.dtype)
    esize = torch.empty(0, dtype=dtype).element_size()

    def all_reduce(x, out):
        nbytes = x.numel() * esize
        if proto[0] == "ll":
            pass
        if proto[0] == "ll":
            epoch[0] += 1
            nwords = nbytes // 4
            used = max(1, min(nq, nwords * 8 // (64 << 10)))
            ll(
                table.data_ptr(),
                state.data_ptr(),
                x.data_ptr(),
                out.data_ptr(),
                nwords,
                used,
                (epoch[0] % 2) * ll_max,
                epoch[0],
                int(10e9),
                err.data_ptr(),
                stream,
            )
            return
        parity = calls[0] % 2
        send[:nbytes].view(dtype).copy_(x)
        calls[0] += 1
        chunk = max(1, -(-nbytes // nq // (200 << 20))) << 20
        if proto[0] == "imm":
            exchange_imm(
                table.data_ptr(),
                state.data_ptr(),
                nq,
                nbytes,
                chunk,
                parity * n,
                int(10e9),
                err.data_ptr(),
                stream,
            )
        else:
            exchange(
                table.data_ptr(),
                state.data_ptr(),
                sig.data_ptr(),
                nq,
                nbytes,
                chunk,
                parity * n,
                calls[0],
                int(10e9),
                err.data_ptr(),
                stream,
            )
        torch.add(
            send[:nbytes].view(dtype),
            recv[parity * n : parity * n + nbytes].view(dtype),
            out=out,
        )

    def sync():
        try:
            torch.cuda.synchronize()
        except Exception:
            print(
                f"role {role}: kernel failed: err={err.tolist()} proto={proto[0]}",
                flush=True,
            )
            raise

    def barrier(tag):
        store.set(f"{tag}.{role}", b"1")
        store.wait([f"{tag}.{peer}"])

    print(f"role {role}: nics {names} x {a.qps} QPs, dtype {a.dtype}", flush=True)
    runs = [("ll", s) for s in (4 << 10, 16 << 10, 64 << 10, 256 << 10, 1 << 20)]
    runs += [
        ("simple", s)
        for s in (4 << 10, 64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20)
    ]
    runs += [
        ("imm", s)
        for s in (4 << 10, 64 << 10, 1 << 20, 4 << 20, 16 << 20, 64 << 20, 256 << 20)
    ]
    for proto[0], nbytes in runs:
        numel = nbytes // esize
        g = [
            torch.Generator(device="cuda").manual_seed(1000 * r + nbytes % 997)
            for r in range(2)
        ]
        xs = [
            torch.randn(numel, device="cuda", generator=g[r]).to(dtype)
            for r in range(2)
        ]
        expect = (xs[0].float() + xs[1].float()).to(dtype)
        out = torch.empty(numel, dtype=dtype, device="cuda")
        barrier(f"c{proto[0]}{nbytes}")
        all_reduce(xs[role], out)
        sync()
        ok = torch.equal(
            out.view(torch.int16) if esize == 2 else out.view(torch.int32),
            expect.view(torch.int16) if esize == 2 else expect.view(torch.int32),
        )
        digest = int(out.view(torch.uint8).to(torch.int64).sum().item())
        store.set(f"d{proto[0]}{nbytes}.{role}", str(digest))
        same = int(store.get(f"d{proto[0]}{nbytes}.{peer}")) == digest
        iters = 200 if nbytes <= (1 << 20) else max(10, (4 << 30) // nbytes // 2)
        for _ in range(5):
            all_reduce(xs[role], out)
        sync()
        barrier(f"t{proto[0]}{nbytes}")
        start, stop = (
            torch.cuda.Event(enable_timing=True),
            torch.cuda.Event(enable_timing=True),
        )
        start.record()
        for _ in range(iters):
            all_reduce(xs[role], out)
        stop.record()
        stop.synchronize()
        us = start.elapsed_time(stop) * 1e3 / iters
        if role == 0:
            print(
                f"  {proto[0]:>6} {nbytes >> 10:>7} KiB: {us:9.1f} us  {nbytes / us / 1e3:7.1f} GB/s  bitwise "
                f"{'OK' if ok else 'WRONG'}  ranks {'identical' if same else 'DIFFER'}",
                flush=True,
            )
        assert ok and same
    barrier("end")
    print(f"role {role}: done", flush=True)


main()
