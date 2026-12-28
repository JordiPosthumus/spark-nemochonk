# Building `spark-nemochonk:0.1.0`

`docker/Dockerfile` builds a deterministic ARM64 CUDA 13.5 container image for **Mistral 5 Flash** (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) on NVIDIA DGX Spark (`GB10`, `SM121`).

## Build Pipeline (`bin/spark build`)

Always build on an **idle** DGX Spark with at least `64 GiB` `MemAvailable` (never on a Spark actively serving a ring):

```bash
# 1. Fetch & verify pinned git trees (NCCL v2.32.3-1 + 4 patches, TileLang v0.1.16, sparknet v0.6.0)
#    and verify docker/vendor/b12x-84fa0d61.tar.gz against SHA256SUMS:
bin/spark build prepare

# 2. Verify build contexts offline before launching BuildKit:
bin/spark build check

# 3. Build spark-nemochonk:0.1.0 with OCI provenance labels:
bin/spark build image --apply

# 4. Distribute git revision + OCI image across the configured cluster nodes:
bin/spark cluster sync --apply
```

## Multi-Stage Image Structure

1. **`base`** — Official ARM64 `vllm/vllm-openai` CUDA 13.5 / PyTorch 2.16 nightly pinned by SHA256 digest in [`upstreams.lock.json`](../upstreams.lock.json).
2. **`nccl-builder`** — Compiles `NVIDIA/nccl` `v2.32.3-1` (`-gencode=arch=compute_121,code=sm_121`) with `patches/nccl/series` (expected tree `bae6b6ad4d6c885814fc36115821dbd5232c4217`).
3. **`tilelang-builder`** — Builds `tile-ai/tilelang` `v0.1.16` wheel pinned to the base image's `z3-solver`.
4. **`sparknet-builder`** — Builds Christopher Owen's `dgx-spark-networking` `v0.6.0` wheel (`oneshot-direct` for `tp3-triangle`, `oneshot-ring4` for `tp4-ring`, `oneshot-switched`).
5. **`spark-nemochonk-builder`** — Builds `packages/spark_nemochonk` (`0.1.0`) and compiles `csrc/zero_skip.cu` (`nvcc -O3 -arch=sm_121`) into `/opt/spark-nemochonk/libzskip.so` supporting `N ∈ {7168, 3584, 2560, 1792, 1536, 1280, 1024}`.
6. **`runtime`** — Installs patched `libnccl.so.2`, unpacks SHA256-verified `b12x-84fa0d61.tar.gz`, applies all 19 lossless patches in `patches/vllm/series` (`--fuzz=0`), installs wheels (`--no-deps`), prebuilds `sparknet`'s RDMA RoCE C proxy into `/opt/sparknet/roce`, and verifies ABI symbols and digests at build time.
