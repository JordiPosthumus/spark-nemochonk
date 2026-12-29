# `sparknet` (`dgx-spark-networking` `v0.9.4`) Patch Series

Ordered patches layered on `christopherowen/dgx-spark-networking` revision `6838c9b796f3ad38044fdf71eb7baf6b8021b04f` (`v0.9.4`), ported directly from Christopher Owen's promoted `christopherowen/spark-ds41f` series (`Apache-2.0`), producing verified git tree `252987a9963576dc3f83dd6deb49fadb2b75361b`:

| # | Patch | Author / Provenance | Purpose |
|---|---|---|---|
| `0001` | `0001-switched-oneshot-inline-828-cyclic-mesh-tp8.patch` | Christopher Owen (`spark-ds41f`) | 828 B inline RC QP fastpath, switched HCA alternation, `grid==1` single-CTA fastpath, and cyclic `DirectMesh` TP8 zero-spill gather. |
| `0002` | `0002-direct-rdma-staging-anygrid.patch` | Christopher Owen (`spark-ds41f`) | CUDA-graph capture-invariant direct RDMA staging handle and `anygrid` `atomicInc` barrier coordination. |
| `0003` | `0003-ring4-inline-cutthrough-and-poll-opt.patch` | Christopher Owen (`spark-ds41f`) | `ring4` split-half inline cut-through down to 512 B and poll-loop micro-optimizations. |
| `0004` | `0004-lockless-cx7-thread-domain.patch` | Christopher Owen (`spark-ds41f`) | Lockless ConnectX-7 `ibv_alloc_td` Thread Domains + `CQ_EX` 956 B inline RDMA (eliminates pthread mutex lock/unlock on every QP post and CQ poll). |
| `0005` | `0005-direct-rdma-single-sys-fence-and-poll-backoff.patch` | Christopher Owen (`spark-ds41f`) | Single-CTA `fence.acq_rel.sys` on the final doorbell CTA only, plus 128 ns poll backoff on SM121. |
