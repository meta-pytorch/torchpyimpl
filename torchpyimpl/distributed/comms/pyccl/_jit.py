# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import logging
import time
from typing import Any, TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Callable

import cutlass.cute as cute
from cuda.bindings import driver


logger: logging.Logger = logging.getLogger(__name__)


def _check(result: tuple[Any, ...], what: str) -> tuple[Any, ...]:
    if result[0] != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"{what} failed: {result[0]}")
    return result[1:]


def compile_and_load(fn: Callable[..., Any], *args: Any) -> Callable[..., None]:
    start = time.perf_counter()
    compiled = cute.compile(fn, *args)
    library = driver.CUlibrary(int(compiled.library))
    (count,) = _check(
        driver.cuLibraryGetKernelCount(library), "cuLibraryGetKernelCount"
    )
    (kernels,) = _check(
        driver.cuLibraryEnumerateKernels(count, library), "cuLibraryEnumerateKernels"
    )
    for kernel in kernels:
        (function,) = _check(driver.cuKernelGetFunction(kernel), "cuKernelGetFunction")
        _check(driver.cuFuncLoad(function), "cuFuncLoad")
    logger.info(
        "pyccl: compiled and loaded %s in %.2f s",
        getattr(fn, "__name__", fn),
        time.perf_counter() - start,
    )
    return compiled
