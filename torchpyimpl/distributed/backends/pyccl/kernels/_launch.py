# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.


from __future__ import annotations

import importlib.util
from typing import Any, TYPE_CHECKING

import cutlass.cute as cute
from cuda.bindings import driver as cuda_driver


if TYPE_CHECKING:
    from collections.abc import Callable


_TVM_FFI: bool = importlib.util.find_spec("tvm_ffi") is not None


class Launcher:
    def __init__(
        self, fn: Any, types: tuple[Callable[[Any], Any], ...], *constexprs: Any
    ) -> None:
        self._types = types
        example = [t(0) for t in types]
        stream = cuda_driver.CUstream(0)
        if _TVM_FFI:
            self._fn = cute.compile(
                fn, *example, *constexprs, stream, options="--enable-tvm-ffi"
            )
        else:
            self._fn = cute.compile(fn, *example, *constexprs, stream)

    def __call__(self, stream: int, *args: int | tuple[int, ...]) -> None:
        if _TVM_FFI:
            self._fn(*args, stream)
        else:
            wrapped = [t(a) for t, a in zip(self._types, args, strict=True)]
            self._fn(*wrapped, cuda_driver.CUstream(stream))
