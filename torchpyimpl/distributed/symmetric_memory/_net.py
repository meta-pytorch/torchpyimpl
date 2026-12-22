# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Topology:
    rank: int
    world_size: int
    domain_size: int

    @property
    def num_domains(self) -> int:
        return self.world_size // self.domain_size

    @property
    def domain(self) -> int:
        return self.rank // self.domain_size

    @property
    def rail(self) -> int:
        return self.rank % self.domain_size

    def rail_peer(self, domain: int) -> int:
        return domain * self.domain_size + self.rail

    def peer_domains(self) -> list[int]:
        return [d for d in range(self.num_domains) if d != self.domain]


def topology(hosts: list[str], rank: int, domain_size: int | None) -> Topology:
    world_size = len(hosts)
    if domain_size is None:
        counts = {host: hosts.count(host) for host in dict.fromkeys(hosts)}
        if len(set(counts.values())) != 1:
            raise ValueError(
                f"connect: the hosts have different numbers of ranks: {counts}. "
                "Give each host the same number of ranks"
            )
        domain_size = counts[hosts[0]]
    if domain_size < 1 or world_size % domain_size:
        raise ValueError(
            f"connect: the domain size {domain_size} does not divide the group "
            f"size {world_size}"
        )
    for start in range(0, world_size, domain_size):
        if len(set(hosts[start : start + domain_size])) != 1:
            raise ValueError(
                f"connect: ranks {start} to {start + domain_size - 1} are not on one "
                "host. Give each host the same number of ranks, in consecutive order"
            )
    return Topology(rank, world_size, domain_size)
