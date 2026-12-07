# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import importlib
import os
from dataclasses import dataclass
from typing import Any

from cuda.bindings import driver

from torchpyimpl.distributed.comms.pyccl.net._memory import check


NCCL_CONF: str = "/etc/nccl.conf"
SYSFS_IB: str = "/sys/class/infiniband"
SYSFS_PCI: str = "/sys/bus/pci/devices"
PORT: int = 1


@dataclass(frozen=True)
class NetConfig:
    traffic_class: int = 0
    gid_index: int | None = None
    hop_limit: int = 255
    devices: tuple[str, ...] = ()
    exclude: bool = False
    qps_per_nic: int | None = None


@dataclass(frozen=True)
class Nic:
    name: str
    numa_node: int
    rate_gbps: int
    link_layer: str


def _nccl_conf(path: str = NCCL_CONF) -> dict[str, str]:
    values: dict[str, str] = {}
    if not os.path.exists(path):
        return values
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def _setting(conf: dict[str, str], name: str, nccl_name: str) -> str | None:
    for key, source in ((name, os.environ), (nccl_name, os.environ), (nccl_name, conf)):
        value = source.get(key)
        if value:
            return value
    return None


def load_config(conf_path: str = NCCL_CONF) -> NetConfig:
    conf = _nccl_conf(conf_path)
    tc = _setting(conf, "PYCCL_NET_TC", "NCCL_IB_TC")
    gid = _setting(conf, "PYCCL_NET_GID_INDEX", "NCCL_IB_GID_INDEX")
    hca = _setting(conf, "PYCCL_NET_DEVICES", "NCCL_IB_HCA") or ""
    qps = os.environ.get("PYCCL_NET_QPS_PER_NIC")
    exclude = hca.startswith("^")
    names = tuple(
        entry.split(":")[0].strip()
        for entry in hca.lstrip("^=").split(",")
        if entry.strip()
    )
    return NetConfig(
        traffic_class=int(tc) if tc else 0,
        gid_index=int(gid) if gid else None,
        devices=names,
        exclude=exclude,
        qps_per_nic=int(qps) if qps else None,
    )


def _read(path: str, default: str = "") -> str:
    try:
        with open(path) as f:
            return f.read().strip()
    except OSError:
        return default


def gpu_numa_node(device: int) -> int:
    dev = check(driver.cuDeviceGet(device), "cuDeviceGet")
    bus = check(driver.cuDeviceGetPCIBusId(64, dev), "cuDeviceGetPCIBusId")
    if isinstance(bus, bytes):
        bus = bus.decode()
    bus = bus.strip().strip("\x00").strip().lower()
    return int(_read(os.path.join(SYSFS_PCI, bus, "numa_node"), "-1"))


def list_nics(ib: Any) -> list[Nic]:
    nics = []
    for dev in ib.get_device_list():
        root = os.path.join(SYSFS_IB, dev.name)
        port = os.path.join(root, "ports", str(PORT))
        if "ACTIVE" not in _read(os.path.join(port, "state")):
            continue
        rate = _read(os.path.join(port, "rate"), "0").split()[0]
        nics.append(
            Nic(
                name=dev.name,
                numa_node=int(_read(os.path.join(root, "device", "numa_node"), "-1")),
                rate_gbps=int(float(rate)),
                link_layer=_read(os.path.join(port, "link_layer")),
            )
        )
    return nics


def available() -> bool:
    try:
        ib = importlib.import_module("ibverbs")
    except ImportError:
        return False
    return bool(list_nics(ib))


def select_nics(nics: list[Nic], device: int, config: NetConfig) -> list[Nic]:
    if config.devices:
        listed = set(config.devices)
        nics = [n for n in nics if (n.name in listed) != config.exclude]
    if not nics:
        raise RuntimeError(
            "pyccl net: no active RDMA device is available. Examine "
            "PYCCL_NET_DEVICES, NCCL_IB_HCA and the port state"
        )
    node = gpu_numa_node(device)
    local = [n for n in nics if n.numa_node == node] or nics
    fastest = max(n.rate_gbps for n in local)
    return sorted((n for n in local if n.rate_gbps == fastest), key=lambda n: n.name)


def roce_gid(ctx: Any, name: str, config: NetConfig) -> tuple[int, Any]:
    if config.gid_index is not None:
        return config.gid_index, ctx.query_gid(PORT, config.gid_index)
    best: tuple[int, int, Any] | None = None
    types = os.path.join(SYSFS_IB, name, "ports", str(PORT), "gid_attrs", "types")
    for index in range(ctx.query_port(PORT).gid_tbl_len):
        gid = ctx.query_gid(PORT, index)
        if gid.raw == b"\0" * 16:
            continue
        kind = _read(os.path.join(types, str(index)))
        if not kind:
            continue
        score = (4 if "v2" in kind.lower() else 0) + (
            0 if gid.raw[:2] == b"\xfe\x80" else 2
        )
        if best is None or score > best[0]:
            best = (score, index, gid)
    if best is None:
        raise RuntimeError(f"pyccl net: {name} has no usable GID")
    return best[1], best[2]
