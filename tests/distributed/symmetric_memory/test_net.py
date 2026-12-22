# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

import pytest

from torchpyimpl.distributed.symmetric_memory import _net


def test_topology_groups_ranks_by_host() -> None:
    topo = _net.topology(["a", "a", "b", "b"], 3, None)
    assert (topo.num_domains, topo.domain_size, topo.domain, topo.rail) == (2, 2, 1, 1)
    assert topo.rail_peer(0) == 1
    assert topo.peer_domains() == [0]


def test_topology_accepts_a_smaller_domain_size() -> None:
    topo = _net.topology(["a", "a", "a", "a"], 2, 1)
    assert (topo.num_domains, topo.domain, topo.rail) == (4, 2, 0)
    assert topo.peer_domains() == [0, 1, 3]


def test_topology_rejects_a_domain_on_two_hosts() -> None:
    with pytest.raises(ValueError, match="not on one host"):
        _net.topology(["a", "b", "a", "b"], 0, None)


@pytest.mark.parametrize(
    "hosts", [["a", "b", "b", "b"], ["a", "a", "b", "b", "b", "b"]]
)
def test_topology_rejects_hosts_with_different_rank_counts(hosts: list[str]) -> None:
    with pytest.raises(ValueError, match="different numbers of ranks"):
        _net.topology(hosts, 0, None)


def test_topology_rejects_a_size_that_does_not_divide() -> None:
    with pytest.raises(ValueError, match="does not divide"):
        _net.topology(["a", "a", "a"], 0, 2)
