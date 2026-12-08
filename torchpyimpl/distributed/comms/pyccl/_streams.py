# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import threading

import torch
from cuda.bindings import driver


NO_STREAM: int = -1


def _capture_id(raw: int) -> int:
    err, _status, capture_id, *_ = driver.cuStreamGetCaptureInfo(driver.CUstream(raw))
    if err != driver.CUresult.CUDA_SUCCESS:
        raise RuntimeError(f"cuStreamGetCaptureInfo failed: {err}")
    return int(capture_id)


class _Last:
    __slots__ = ("raw", "stream")

    def __init__(self) -> None:
        self.raw = NO_STREAM
        self.stream: torch.cuda.Stream | None = None


class StreamOrder:
    __slots__ = ("_capture", "_capture_id", "_device", "_eager", "_lock")

    def __init__(self, device: int) -> None:
        self._device = device
        self._eager = _Last()
        self._capture = _Last()
        self._capture_id: int | None = None
        self._lock = threading.Lock()

    def enter(self, raw: int, stream: torch.cuda.Stream | None = None) -> None:
        with self._lock:
            last = self._eager
            if torch.cuda.is_current_stream_capturing():
                capture_id = _capture_id(raw)
                if capture_id != self._capture_id:
                    self._capture_id = capture_id
                    self._capture = _Last()
                last = self._capture
            if last.raw == raw:
                return
            current = stream or torch.cuda.current_stream(self._device)
            if last.stream is not None:
                event = torch.cuda.Event()
                event.record(last.stream)
                current.wait_event(event)
            last.raw = raw
            last.stream = current
