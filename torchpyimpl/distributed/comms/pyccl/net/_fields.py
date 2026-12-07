# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations


(
    SQ,
    SQ_MASK,
    SQ_NUM,
    QPN,
    SQ_DBREC,
    DB,
    CQ,
    CQ_MASK,
    CQ_LOG,
    CQ_NUM,
    CQ_DBREC,
    RQ_DBREC,
    RCQ,
    RCQ_MASK,
    RCQ_LOG,
    RCQ_DBREC,
    REMOTE,
    RKEY,
    LOCAL,
    LKEY,
) = range(20)
FIELDS: int = 24

PI, SQ_DONE, CQ_PI, CQ_CI, RQ_PI, RCQ_CI, SENT = range(7)
STATE: int = 8

ERR_CODE, ERR_ROW, ERR_A, ERR_B = range(4)
ERR_WORDS: int = 8
ERR_CQ_TIMEOUT: int = 1
ERR_CQE: int = 2
ERR_LL_TIMEOUT: int = 3
