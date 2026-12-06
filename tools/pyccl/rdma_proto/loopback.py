# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import os
import sys


sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gda
import torch
from cuda.bindings import driver as cu


torch.cuda.set_device(0)
a, b = gda.Nic("mlx5_0", 1), gda.Nic("mlx5_1", 1)
a.connect(b.qp_infos(), 0)
b.connect(a.qp_infos(), 0)
n = 1 << 20
src = torch.arange(n, dtype=torch.int32, device="cuda")
dst = torch.zeros(n, dtype=torch.int32, device="cuda")
sig = torch.zeros(32, dtype=torch.int64, device="cuda")
fetch = torch.zeros(32, dtype=torch.int64, device="cuda")
torch.cuda.synchronize()
ms, md, mg, mf = a.register(src), b.register(dst), b.register(sig), a.register(fetch)
qa, qb = gda.device_queues([a, b])
for k in (
    gda.F_SQ,
    gda.F_CQ,
    gda.F_RCQ,
    gda.F_RQ_DBREC,
    gda.F_SQ_DBREC,
    gda.F_CQ_DBREC,
    gda.F_RCQ_DBREC,
    gda.F_SQ_NUM,
    gda.F_CQ_NUM,
    gda.F_RQ_NUM,
):
    print(k, hex(qa[k]))
qa.update(
    {
        gda.F_RADDR: md.addr,
        gda.F_RKEY: md.rkey,
        gda.F_LADDR: ms.addr,
        gda.F_LKEY: ms.lkey,
        gda.F_SIG_RADDR: mg.addr,
        gda.F_SIG_RKEY: mg.rkey,
        gda.F_FETCH: mf.addr,
        gda.F_FETCH_LKEY: mf.lkey,
    }
)
table = torch.zeros(1, gda.FIELDS, dtype=torch.int64)
for f, v in qa.items():
    table[0, f] = v
table = table.cuda()
state = torch.zeros(1, gda.STATE, dtype=torch.int64, device="cuda")
err = torch.zeros(8, dtype=torch.int64, pin_memory=True)
dbg = torch.zeros(128, dtype=torch.int64, device="cuda")
put, wait, pingpong = gda.compile_all()
put(
    table.data_ptr(),
    state.data_ptr(),
    1,
    n * 4,
    1 << 20,
    1,
    0,
    int(3e9),
    err.data_ptr(),
    dbg.data_ptr(),
    torch.cuda.current_stream().cuda_stream,
)
try:
    torch.cuda.synchronize()
    print(
        "put ok; state",
        state.tolist(),
        "data",
        torch.equal(src, dst),
        "sig",
        sig[:2].tolist(),
    )
except Exception:
    print("put failed", err.tolist())
    for name, k, num in (("scq", gda.F_CQ, gda.F_CQ_NUM), ("rcq", gda.F_RCQ, None)):
        buf = bytearray(4 * 64)
        cu.cuMemcpyDtoH(buf, qa[k], len(buf))
        print(name, [buf[i * 64 + 56 : i * 64 + 64].hex() for i in range(4)])
