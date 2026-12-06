#!/bin/bash
# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

set -euo pipefail
if [ $# -lt 2 ] || [ -z "${PYCCL_REMOTE:-}" ]; then
  echo "usage: PYCCL_REMOTE='<command that runs a shell command on the peer>' $0 <script> <this host name> [args...]" >&2
  exit 2
fi
SCRIPT="$1"
MASTER="$2"
shift 2
DIR="$(cd "$(dirname "$0")" && pwd)"
PY="${PYCCL_PYTHON:-$(cd "$DIR/../../.." && pwd)/.venv/bin/python}"
PORT=$((29000 + RANDOM % 1000))
LOG="${PYCCL_PEER_LOG:-/tmp/pyccl_rdma_peer.log}"
$PYCCL_REMOTE "cd $DIR && PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True $PY $SCRIPT 1 $MASTER $PORT $*" > "$LOG" 2>&1 &
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "$PY" "$DIR/$SCRIPT" 0 "$MASTER" "$PORT" "$@"
wait
echo "peer log: $LOG"
