# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import mmap
import os
from typing import Any

import torch
from cuda.bindings import driver


PAGE: int = mmap.PAGESIZE
REGISTER_PORTABLE: int = 0x1
REGISTER_DEVICEMAP: int = 0x2
REGISTER_IOMEMORY: int = 0x4


def check(result: Any, call: str) -> Any:
    err = result[0] if isinstance(result, tuple) else result
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"pyccl net: {call} failed: {err}")
    if isinstance(result, tuple) and len(result) == 2:
        return result[1]
    return None


class _ArrayView:
    def __init__(self, ptr: int, nbytes: int) -> None:
        self.__cuda_array_interface__ = {
            "shape": (nbytes,),
            "typestr": "|u1",
            "data": (ptr, False),
            "version": 3,
            "strides": None,
        }


def register_range(pd: Any, ptr: int, nbytes: int, access: int) -> Any:
    lo = ptr // PAGE * PAGE
    hi = -(-(ptr + max(nbytes, 1)) // PAGE) * PAGE
    fd = check(
        driver.cuMemGetHandleForAddressRange(
            lo,
            hi - lo,
            driver.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
            0,
        ),
        "cuMemGetHandleForAddressRange",
    )
    try:
        return pd.reg_dmabuf_mr(0, hi - lo, lo, int(fd), access)
    finally:
        os.close(int(fd))


class DeviceBuffer:
    def __init__(self, nbytes: int, device: int) -> None:
        prop = driver.CUmemAllocationProp()
        prop.type = driver.CUmemAllocationType.CU_MEM_ALLOCATION_TYPE_PINNED
        prop.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        prop.location.id = device
        prop.allocFlags.gpuDirectRDMACapable = 1
        prop.requestedHandleTypes = (
            driver.CUmemAllocationHandleType.CU_MEM_HANDLE_TYPE_POSIX_FILE_DESCRIPTOR
        )
        granularity = check(
            driver.cuMemGetAllocationGranularity(
                prop,
                driver.CUmemAllocationGranularity_flags.CU_MEM_ALLOC_GRANULARITY_RECOMMENDED,
            ),
            "cuMemGetAllocationGranularity",
        )
        size = -(-nbytes // granularity) * granularity
        self.device = device
        self.nbytes = size
        self._handle = check(driver.cuMemCreate(size, prop, 0), "cuMemCreate")
        self._ptr = check(
            driver.cuMemAddressReserve(size, granularity, 0, 0), "cuMemAddressReserve"
        )
        check(driver.cuMemMap(self._ptr, size, 0, self._handle, 0), "cuMemMap")
        access = driver.CUmemAccessDesc()
        access.location.type = driver.CUmemLocationType.CU_MEM_LOCATION_TYPE_DEVICE
        access.location.id = device
        access.flags = driver.CUmemAccess_flags.CU_MEM_ACCESS_FLAGS_PROT_READWRITE
        check(driver.cuMemSetAccess(self._ptr, size, [access], 1), "cuMemSetAccess")
        self.ptr = int(self._ptr)
        self.tensor = torch.as_tensor(
            _ArrayView(self.ptr, size), device=torch.device("cuda", device)
        )
        self.tensor.zero_()

    def register(self, pd: Any, access: int) -> Any:
        fd = check(
            driver.cuMemGetHandleForAddressRange(
                self.ptr,
                self.nbytes,
                driver.CUmemRangeHandleType.CU_MEM_RANGE_HANDLE_TYPE_DMA_BUF_FD,
                0,
            ),
            "cuMemGetHandleForAddressRange",
        )
        try:
            return pd.reg_dmabuf_mr(0, self.nbytes, self.ptr, int(fd), access)
        finally:
            os.close(int(fd))

    def close(self) -> None:
        if self._ptr is None:
            return
        check(driver.cuMemUnmap(self._ptr, self.nbytes), "cuMemUnmap")
        check(driver.cuMemAddressFree(self._ptr, self.nbytes), "cuMemAddressFree")
        check(driver.cuMemRelease(self._handle), "cuMemRelease")
        self._ptr = None


class HostMaps:
    def __init__(self) -> None:
        self._ranges: list[tuple[int, int]] = []
        self._mapped: list[tuple[int, int, int]] = []

    def add(self, addr: int, nbytes: int) -> None:
        base = addr & ~(PAGE - 1)
        end = (addr + nbytes + PAGE - 1) & ~(PAGE - 1)
        self._ranges.append((base, end))

    def register(self) -> None:
        merged: list[tuple[int, int]] = []
        for base, end in sorted(self._ranges):
            if merged and base <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(merged[-1][1], end))
            else:
                merged.append((base, end))
        for base, end in merged:
            check(
                driver.cuMemHostRegister(
                    base, end - base, REGISTER_PORTABLE | REGISTER_DEVICEMAP
                ),
                "cuMemHostRegister",
            )
            dev = int(
                check(
                    driver.cuMemHostGetDevicePointer(base, 0),
                    "cuMemHostGetDevicePointer",
                )
            )
            self._mapped.append((base, end, dev))

    def device(self, addr: int) -> int:
        for base, end, dev in self._mapped:
            if base <= addr < end:
                return dev + addr - base
        raise KeyError(f"pyccl net: host address 0x{addr:x} is not mapped")

    def close(self) -> None:
        for base, _end, _dev in self._mapped:
            check(driver.cuMemHostUnregister(base), "cuMemHostUnregister")
        self._mapped.clear()


class Doorbells:
    def __init__(self) -> None:
        self._pages: dict[int, int] = {}

    def device(self, addr: int) -> int:
        base = addr & ~(PAGE - 1)
        if base not in self._pages:
            check(
                driver.cuMemHostRegister(
                    base,
                    PAGE,
                    REGISTER_PORTABLE | REGISTER_DEVICEMAP | REGISTER_IOMEMORY,
                ),
                "cuMemHostRegister(IOMEMORY)",
            )
            self._pages[base] = int(
                check(
                    driver.cuMemHostGetDevicePointer(base, 0),
                    "cuMemHostGetDevicePointer",
                )
            )
        return self._pages[base] + addr - base

    def close(self) -> None:
        for base in self._pages:
            check(driver.cuMemHostUnregister(base), "cuMemHostUnregister")
        self._pages.clear()
