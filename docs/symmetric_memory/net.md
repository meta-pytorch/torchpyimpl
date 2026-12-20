# Network queues

`torchpyimpl/distributed/symmetric_memory/_net.py`, with `connect`,
`NetSpec` and `PeerTable` exported from `torchpyimpl.distributed.symmetric_memory`.
The device functions are in `_net_device.py`.

A rendezvous maps the memory of the ranks in one NVLink domain. A kernel
can not get to the memory of a GPU in a different domain through these
maps. `connect` gives the kernels of a rank RDMA queues to the same
allocation on its rail peers in the other domains. After `connect`, the GPU
writes the work requests, rings the doorbells and polls the completions.
No CPU thread takes part.

`connect` uses `torch.distributed._ibverbs`. It needs a PyTorch with this
module, mlx5 NICs (ConnectX) and DMA-BUF support.

## Topology

`topology(hosts, rank, domain_size)` gives the domains of a group from the
host name of each rank:

- Consecutive ranks on one host form a domain. Each host must have the same
  number of ranks.
- `domain_size` can make the domains smaller. For example, 1 makes each
  rank a domain, so that two GPUs of one host use the network between them.
- The rail of a rank is its index in its domain. The rail peers of a rank
  are the ranks with the same index in the other domains.

```
  domain 0 (host A)        domain 1 (host B)
  rank 0  rail 0  <------>  rank 2  rail 0
  rank 1  rail 1  <------>  rank 3  rail 1
```

A rank has queues only to its rail peers. A collective that needs data
from other ranks of a peer domain moves it in the domain first, over
NVLink.

## connect

```python
from torchpyimpl.distributed import symmetric_memory as symm_mem

buf = symm_mem.empty(nbytes, dtype=torch.uint8, device="cuda")
hdl = symm_mem.rendezvous(buf, domain_group)
net = symm_mem.NetSpec(traffic_class=tc)
table = symm_mem.connect(hdl, group, net)
```

`tc` is the traffic class of the RDMA traffic on your network.

`hdl` is a handle on the group of the domain of the rank. `group` has the
ranks of all domains. A rendezvous maps the memory of each rank of its
group, so a handle can not span domains. Thus `connect` takes the full
group as a second argument. `group` can be a process group or a backend
that runs collectives on CPU tensors.

| `NetSpec` field | Default | Meaning |
|---|---|---|
| `queues` | 1 | Queue pairs for each rail peer and NIC |
| `traffic_class` | 0 | The traffic class of the queue pairs |
| `gid_index` | the best RoCE v2 GID | The GID index of the port |
| `devices` | the NICs nearest to the GPU | The names of the RDMA devices |
| `domain_size` | the ranks of one host | The ranks of one domain |

`connect` does these steps:

1. The ranks exchange their host names, and each rank makes the topology.
2. Each rank opens its NICs. It registers the allocation of the handle on
   each NIC through a DMA-BUF. The ranks exchange the base addresses and
   the remote keys.
3. Each rank makes `queues` RC queue pairs on each NIC for each rail peer.
   The ranks exchange the queue pair information. Each rank moves its
   queue pairs to RTS.
4. `_ibverbs.mlx5.map_queues` maps the rings, the doorbell records and the
   doorbell registers for the GPU. `connect` writes the peer table to
   device memory.

Each rank keeps a local error until all ranks agree after steps 2, 3 and
4. If one rank can not open a NIC, register the memory or connect a queue
pair, all ranks raise `RuntimeError`. Thus no rank waits for a peer that
stopped.

`connect` synchronizes the device. Call it before you start a CUDA graph
capture.

## The peer table

The table has one row for each queue pair. The rows of the first peer
domain come first, in the order of the domains. In each domain, queue
`q` uses NIC `q % num_nics`. `PeerTable.row(domain, queue)`,
`domain_of(row)`, `peer_of(row)` and `nic_of(row)` convert between the
two forms.

`PeerTable.table` is an int64 tensor of 24 fields for each row:

| Fields | Contents |
|---|---|
| `SQ`, `SQ_MASK`, `SQ_NUM`, `QPN` | The send ring, its size and the queue pair number |
| `SQ_DBREC`, `DB` | The doorbell record and the doorbell register of the send ring |
| `CQ`, `CQ_MASK`, `CQ_LOG`, `CQ_NUM`, `CQ_DBREC` | The send completion ring |
| `RQ_DBREC` | The doorbell record of the receive ring |
| `RCQ`, `RCQ_MASK`, `RCQ_LOG`, `RCQ_DBREC` | The receive completion ring |
| `REMOTE`, `RKEY` | The base address and the remote key of the allocation of the peer, on this NIC |
| `LOCAL`, `LKEY` | The base address and the local key of the allocation of this rank, on this NIC |

`PeerTable.state` has 8 int64 words for each row: the producer and
consumer indexes of the rings. Only the kernels change them after
`connect`. The kernels must use each row from one thread at a time.

The rings, the doorbell records and the completions are in host memory
that the GPU can get to. The rings must have 64-byte work requests and
64-byte completions. If not, `connect` raises.

## Device functions

`_net_device.py` has CuTe DSL functions that a kernel calls with the
pointers of `PeerTable.table` and `PeerTable.state` and a row:

| Function | Effect |
|---|---|
| `put(table, state, row, remote_off, local_off, nbytes, ..., signal, keep=0)` | Writes `nbytes` from `local_off` of this allocation to `remote_off` of the allocation of the peer |
| `wait_signal(table, state, row, ...)` | Waits for the next signal from the peer of the row |
| `flush(table, state, row, ...)` | Waits until the NIC completed all writes of the row |
| `drain(table, state, row, need, keep, ...)` | Waits until the send ring has space for `need` work requests and at most `keep` puts are not complete |

`put` writes one RDMA WRITE work request for each 1 GiB. With
`signal=True`, the last work request is an RDMA WRITE with immediate data.
The peer gets one receive completion for it, and `wait_signal` on the
peer returns after that completion. On an RC queue pair, this completion
comes after the data of all earlier writes on the queue pair. Thus the
data is in the memory of the peer when `wait_signal` returns.

A `put` of 0 bytes writes a work request with no data segment, because
mlx5 reads a byte count of 0 as 2 GiB. With `signal=True`, it is only a
signal. Then `put` writes the doorbell record and the doorbell register,
with a system fence before each one.

Each `put` asks for one send completion. Before it writes, `put` polls
send completions until the send ring has space and at most `keep` earlier
puts of the row are not complete. Thus the send completion ring can not
overflow. A kernel that sends ahead of its peers sets `keep` to the
number of puts that it lets stay in flight.

`wait_signal` gives each receive back to the NIC with an increment of the
receive doorbell record. `map_queues` posts a full receive ring at setup,
so a peer can send up to one ring of signals before this rank waits.

`PeerTable.state` has these words for each row:

| Word | Meaning |
|---|---|
| `PI` | The send work requests that this rank wrote |
| `SQ_DONE` | The send work requests that the NIC completed |
| `CQ_PI`, `CQ_CI` | The send completions that this rank asked for, and that it polled |
| `RQ_PI` | The receives that this rank gave to the NIC |
| `RCQ_CI` | The receive completions that this rank polled |

**Abort and timeout.** A poll reads the abort flag every 256 polls. After
an abort, `put` does not ring the doorbell and the functions return 0.
They return 1 if they did their work. A poll traps after the deadline, as
the pyccl kernels do. A deadline of 0 disables the trap.

**Errors.** A completion with an error writes `[1, cq, opcode, syndrome]`
to the error record in pinned host memory, and the kernel traps. The host
can read the record after the trap.

## Close

`PeerTable.close()` synchronizes the device. Then it closes the GPU
mapping, the queue pairs, the completion queues, the memory regions and
the NICs, in this order. A second `close()` does nothing. Close the table
before you free the allocation.
