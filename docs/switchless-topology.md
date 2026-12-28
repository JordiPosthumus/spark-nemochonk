# Switchless RoCE Topologies (`tp3-triangle` & `tp4-ring`)

`spark-nemochonk` uses Christopher Owen's [`dgx-spark-networking`](https://github.com/christopherowen/dgx-spark-networking) (`sparknet` `v0.6.0`) to validate cable maps and render per-rank RDMA RoCE settings (`SPARKNET_ROCE_*` and `NCCL_IB_HCA`).

## 3-Node Switchless Triangle (`tp3-triangle`, `oneshot-direct`)

Each DGX Spark has four ConnectX-7 ports across two PCIe root complexes (`rocep1s0f0` + `roceP2p1s0f0` on cable port pair 0, and `rocep1s0f1` + `roceP2p1s0f1` on cable port pair 1). In a 3-node triangle, every Spark connects directly to both peers with dual-rail striping:

```text
          dgx1 (rank 0, head)
         /                   \
  10.12.{1,2}.0/24     10.13.{1,2}.0/24
  (2x 100GbE CX7)      (2x 100GbE CX7)
       /                       \
dgx2 (rank 1) ----------- dgx3 (rank 2)
             10.23.{1,2}.0/24
             (2x 100GbE CX7)
```

- **Transport:** `oneshot-direct` — every rank exchanges RDMA writes directly with both peers in 1 hop (`~18 us` small-payload all-reduce vs `~90+ us` on stock NCCL).
- **GID Discovery:** Neither `NCCL_IB_GID_INDEX` nor `SPARKNET_ROCE_GID_INDEX` is hardcoded. Each port carries a single IPv4 `/24` address in its cable subnet (`roce_subnets`), and `sparknet` + `NCCL` discover the active `RoCEv2` GID dynamically (resilient across link flaps).

## 4-Node Switchless Ring (`tp4-ring`, `oneshot-ring4`)

Four Sparks form a closed bidirectional cable loop (`0 <-> 1 <-> 2 <-> 3 <-> 0`) with two ConnectX-7 paths per neighbour:

- **Transport:** `oneshot-ring4` — `sparknet` relays one-shot RDMA collectives around the 4-node neighbour ring for small/medium payloads, while patched `NCCL v2.32.3-1` (`NCCL_SWITCHLESS_BIDIRECTIONAL=2`, `4` channels) carries large prefill collectives without attempting non-neighbour connections.

## Switched Fabrics (`tp3-switched` .. `tp8-switched`, `oneshot-switched`)

When nodes connect through a RoCEv2 switch, `roce_hcas` lists each node's switch-facing ConnectX-7 HCAs and `fabric.transport` switches to `oneshot-switched` (`fabric.topology = "switched"`).
