# syntax=docker/dockerfile:1.7
#
# Lossless Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) runtime
# image for 3x/4x NVIDIA DGX Spark (GB10, SM121), built by `bin/spark build image`
# from the pinned upstream contexts prepared by `bin/spark build prepare`.
#
# Architecture modeled on Christopher Owen's `christopherowen/spark-ds41f` +
# `christopherowen/dgx-spark-networking` (`sparknet`), layered with SM121 kernels
# from `local-inference-lab/b12x` and `getrefined/nemochonk-flash-4x-dgx-spark`.

ARG BASE_IMAGE=docker.io/vllm/vllm-openai@sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46

FROM ${BASE_IMAGE} AS base

# Stage 1: Rebuild NCCL 2.32.3-1 for SM121 with AArch64 IB CTS memory-barrier
# fix (Stanislav Bardyuk) and bidirectional switchless-ring balancing (Christopher Owen).
FROM base AS nccl-builder
USER root
COPY --from=nccl-source . /workspace/nccl/
ARG NCCL_COMPILE_JOBS=6
RUN set -eux; \
    make -C /workspace/nccl -j${NCCL_COMPILE_JOBS} src.build \
      CUDA_HOME=/usr/local/cuda \
      NVCC_GENCODE="-gencode=arch=compute_121,code=sm_121"; \
    mkdir -p /opt/nccl; \
    cp -L /workspace/nccl/build/lib/libnccl.so.2 /opt/nccl/libnccl.so.2; \
    sha256sum /opt/nccl/libnccl.so.2 | cut -d" " -f1 > /opt/nccl/libnccl.so.2.sha256

# Stage 2: Build TileLang v0.1.16 wheel (constrained to the base image's z3-solver)
# required by sparknet v0.6.0's one-shot RoCE collective kernels on SM121.
FROM base AS tilelang-builder
USER root
RUN apt-get update \
    && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends \
      cmake git \
    && rm -rf /var/lib/apt/lists/*
COPY --from=tilelang-source . /workspace/tilelang/
ARG TILELANG_COMPILE_JOBS=8
RUN set -eux; \
    z3=$(python3 -c 'import importlib.metadata as m; print(m.version("z3-solver"))'); \
    printf 'z3-solver==%s\n' "$z3" > /tmp/tilelang-build-constraints.txt; \
    export PIP_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    export PIP_BUILD_CONSTRAINT=/tmp/tilelang-build-constraints.txt; \
    CMAKE_BUILD_PARALLEL_LEVEL=${TILELANG_COMPILE_JOBS} \
    CMAKE_ARGS="-DUSE_CUDA=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc" \
    NO_VERSION_LABEL=1 \
    NO_GIT_VERSION=1 \
      python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/tilelang \
        /workspace/tilelang; \
    ls /opt/tilelang/tilelang-*.whl

# Stage 3: Build sparknet (christopherowen/dgx-spark-networking v0.9.4+ patched) wheel.
FROM base AS sparknet-builder
USER root
COPY --from=sparknet-source . /workspace/sparknet/
RUN python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/sparknet /workspace/sparknet && \
    ls /opt/sparknet/dgx_spark_networking-*.whl

# Stage 4: Build standalone `spark_nemochonk` runtime wheel + SM121 native libraries:
# - `libzskip.so` (multi-TP clamped-ReLU2 zero-skipping MoE v3, including pre-trimmed N=2048/768)
# - `libbf12_unpack_gemm.so` (AoT SM121 BF12+CSR fast unpack, M=1..16 zero-split-K GEMV, M=17..128 cp.async TC GEMM, & fused Clamped-ReLU2 w2 zero-skip, ABI v3)
# - `libcert2_lmhead.so` (0-ULP IEEE-754 outward-rounded 128-col INT8 CERT=2 lm_head screen)
# - `libl2_prefetch.so` (4-CTA strided SM121 bulk L2 weight prefetcher)
# - `libfused_roce_wideresidual.so` (SM121 PDL SparknetDirectHandle RoCE + WideResidual + dual RMSNorm)
# - `libsm121_dsa_indexer.so` (AoT SM121 KPool + BlockMax-32 Lightning Indexer & fixed-(64,2) 0-ULP Sparse MQA)
# - `libsm121_gdp.so` (AoT SM121 40-layer GDP prep + 16-warp recurrent + fused RMSNormGated)
# - `libsm121_moe_router.so` (AoT SM121 0-ULP MistralLatentMoE sigmoid-bias top-k router, ABI v1)
# - `libdirect_pread.so` (TP-shard-only O_DIRECT + io_uring mlock bounce-ring safetensors loader)
FROM base AS spark-nemochonk-builder
USER root
COPY packages/spark_nemochonk /workspace/spark_nemochonk/
RUN set -eux; \
    python3 -m pip wheel --no-cache-dir --no-deps --wheel-dir /opt/spark-nemochonk-wheels \
      /workspace/spark_nemochonk; \
    ls /opt/spark-nemochonk-wheels/spark_nemochonk_runtime-*.whl; \
    mkdir -p /opt/spark-nemochonk; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/zero_skip.cu \
      -o /opt/spark-nemochonk/libzskip.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/bf12_unpack_gemm.cu \
      -o /opt/spark-nemochonk/libbf12_unpack_gemm.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/cert2_lmhead.cu \
      -o /opt/spark-nemochonk/libcert2_lmhead.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/l2_prefetch.cu \
      -o /opt/spark-nemochonk/libl2_prefetch.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/fused_roce_wideresidual.cu \
      -o /opt/spark-nemochonk/libfused_roce_wideresidual.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/sm121_dsa_indexer.cu \
      -o /opt/spark-nemochonk/libsm121_dsa_indexer.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared \
      -Xcompiler -fPIC -cudart shared \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/sm121_gdp.cu \
      -o /opt/spark-nemochonk/libsm121_gdp.so; \
    /usr/local/cuda/bin/nvcc -O3 -arch=sm_121a -std=c++17 -shared -Xcompiler -fPIC -cudart shared /workspace/spark_nemochonk/spark_nemochonk/csrc/sm121_moe_router.cu -o /opt/spark-nemochonk/libsm121_moe_router.so; \
    cc -O3 -std=c11 -Wall -Wextra -shared -fPIC -pthread -D_GNU_SOURCE \
      /workspace/spark_nemochonk/spark_nemochonk/csrc/direct_pread.c \
      -ldl -o /opt/spark-nemochonk/libdirect_pread.so

# Stage 5: Final lossless runtime image.
FROM base AS runtime
USER root

ENV VLLM_NO_USAGE_STATS=1 \
    DO_NOT_TRACK=1 \
    TORCH_DISABLE_NATIVE_JIT=1 \
    SPARKNET_ROCE_CACHE_DIR=/opt/sparknet/roce

ARG BASE_IMAGE_NAME=docker.io/vllm/vllm-openai
ARG BASE_IMAGE_DIGEST=sha256:1e677792c92d1d34b53a2c26da904c039db035924cb5e36e41a158128c0f2c46
ARG DEPLOYMENT_COMMIT=uncommitted
ARG NCCL_REVISION=12df1a11afad322be5a204a2db890161cbf8131d
ARG NCCL_TREE=bae6b6ad4d6c885814fc36115821dbd5232c4217
ARG NCCL_VERSION_CODE=23203
ARG TILELANG_REVISION=640fdcae3cd93620e5fcf98d36ee0ef7e17ae1f1
ARG SPARKNET_REVISION=6838c9b796f3ad38044fdf71eb7baf6b8021b04f
ARG SPARKNET_TREE=b0b7e7af830412b30c07bb52340aed065f59792f
ARG B12X_REVISION=84fa0d61
ARG SPARK_NEMOCHONK_VERSION=0.3.2

LABEL org.opencontainers.image.source="https://github.com/JordiPosthumus/spark-nemochonk" \
      org.opencontainers.image.revision="${DEPLOYMENT_COMMIT}" \
      org.opencontainers.image.base.name="${BASE_IMAGE_NAME}" \
      org.opencontainers.image.base.digest="${BASE_IMAGE_DIGEST}" \
      local.spark-nemochonk.nccl.revision="${NCCL_REVISION}" \
      local.spark-nemochonk.nccl.tree="${NCCL_TREE}" \
      local.spark-nemochonk.tilelang.revision="${TILELANG_REVISION}" \
      local.spark-nemochonk.sparknet.revision="${SPARKNET_REVISION}" \
      local.spark-nemochonk.sparknet.tree="${SPARKNET_TREE}" \
      local.spark-nemochonk.b12x.revision="${B12X_REVISION}" \
      local.spark-nemochonk.spark_nemochonk.version="${SPARK_NEMOCHONK_VERSION}"

# 1. Install patched SM121 NCCL 2.32.3-1 into PyTorch's nvidia-nccl-cu13 wheel.
COPY --from=nccl-builder /opt/nccl/ /opt/spark-nemochonk/nccl/
RUN set -eux; \
    target=$(python3 -c 'from pathlib import Path; import nvidia.nccl; print(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")'); \
    test -f "$target"; \
    cp -p "$target" /opt/spark-nemochonk/nccl/libnccl.so.2.wheel; \
    install -m 0755 /opt/spark-nemochonk/nccl/libnccl.so.2 "$target"; \
    rm -f /opt/spark-nemochonk/nccl/libnccl.so.2

# 2. Unpack SHA256-verified b12x SM121 CuTe-DSL kernels (`B12xExperts`, `gdp_prefill`, `bf12_csr_gemv`).
COPY docker/vendor /tmp/b12x-vendor
RUN set -eux; \
    S=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent.parent)'); \
    cd /tmp/b12x-vendor; \
    grep " b12x-${B12X_REVISION}.tar.gz\$" SHA256SUMS | sha256sum -c -; \
    rm -rf "$S/flashinfer/experimental/b12x" "$S/b12x"; \
    tar -xzf "b12x-${B12X_REVISION}.tar.gz" -C "$S"; \
    mkdir -p /opt/spark-nemochonk; \
    rm -rf /opt/spark-nemochonk/b12x-licences; \
    if [ -d "$S/b12x-licences" ]; then mv "$S/b12x-licences" /opt/spark-nemochonk/; fi; \
    echo "${B12X_REVISION}" > /opt/spark-nemochonk/b12x-revision; \
    python3 -m compileall -q "$S/b12x" "$S/flashinfer/experimental/b12x" >/dev/null; \
    rm -rf /tmp/b12x-vendor

# 3. Apply the ordered lossless vLLM patch series (`patches/vllm/series`).
COPY patches/vllm /tmp/vllm-patches
RUN set -eux; \
    S=$(python3 -c 'from pathlib import Path; import vllm; print(Path(vllm.__file__).parent.parent)'); \
    cd "$S"; \
    while IFS= read -r patch_name; do \
      case "$patch_name" in ""|\#*) continue ;; esac; \
      echo "applying /tmp/vllm-patches/${patch_name}"; \
      patch -p1 --fuzz=0 --no-backup-if-mismatch < "/tmp/vllm-patches/${patch_name}"; \
    done < /tmp/vllm-patches/series; \
    cp /tmp/vllm-patches/series /opt/spark-nemochonk/vllm-patch-series; \
    rm -rf /tmp/vllm-patches; \
    python3 -m compileall -q \
      "$S/vllm/models/mistral" \
      "$S/vllm/model_executor/models" \
      "$S/vllm/model_executor/layers" \
      "$S/vllm/model_executor/kernels" \
      "$S/vllm/v1/worker/gpu" \
      "$S/vllm/distributed"

# 4. Install TileLang v0.1.16, sparknet v0.9.4+, spark_nemochonk wheel, and native .so libraries.
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libzskip.so /opt/spark-nemochonk/libzskip.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libbf12_unpack_gemm.so /opt/spark-nemochonk/libbf12_unpack_gemm.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libcert2_lmhead.so /opt/spark-nemochonk/libcert2_lmhead.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libl2_prefetch.so /opt/spark-nemochonk/libl2_prefetch.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libfused_roce_wideresidual.so /opt/spark-nemochonk/libfused_roce_wideresidual.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libsm121_dsa_indexer.so /opt/spark-nemochonk/libsm121_dsa_indexer.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libsm121_gdp.so /opt/spark-nemochonk/libsm121_gdp.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libsm121_moe_router.so /opt/spark-nemochonk/libsm121_moe_router.so
COPY --from=spark-nemochonk-builder /opt/spark-nemochonk/libdirect_pread.so /opt/spark-nemochonk/libdirect_pread.so
COPY scripts/probe_sm121_wave1.py /workspace/probe_sm121_wave1.py
COPY scripts/probe_sm121_wave1.py /opt/spark-nemochonk/probe_sm121_wave1.py
COPY scripts/probe_sm121_wave2.py /workspace/probe_sm121_wave2.py
COPY scripts/probe_sm121_wave2.py /opt/spark-nemochonk/probe_sm121_wave2.py
COPY scripts/probe_sm121_wave3.py /workspace/probe_sm121_wave3.py
COPY scripts/probe_sm121_wave3.py /opt/spark-nemochonk/probe_sm121_wave3.py
COPY scripts/probe_sm121_wave4.py /workspace/probe_sm121_wave4.py
COPY scripts/probe_sm121_wave4.py /opt/spark-nemochonk/probe_sm121_wave4.py
COPY scripts/probe_sm121_wave5.py /workspace/probe_sm121_wave5.py
COPY scripts/probe_sm121_wave5.py /opt/spark-nemochonk/probe_sm121_wave5.py
COPY scripts/probe_sm121_wave6.py /workspace/probe_sm121_wave6.py
COPY scripts/probe_sm121_wave6.py /opt/spark-nemochonk/probe_sm121_wave6.py
COPY scripts/probe_sm121_wave7.py /workspace/probe_sm121_wave7.py
COPY scripts/probe_sm121_wave7.py /opt/spark-nemochonk/probe_sm121_wave7.py
COPY scripts/probe_sm121_wave8.py /workspace/probe_sm121_wave8.py
COPY scripts/probe_sm121_wave8.py /opt/spark-nemochonk/probe_sm121_wave8.py
COPY scripts/probe_sm121_wave9.py /workspace/probe_sm121_wave9.py
COPY scripts/probe_sm121_wave9.py /opt/spark-nemochonk/probe_sm121_wave9.py
COPY scripts/probe_sm121_wave10.py /workspace/probe_sm121_wave10.py
COPY scripts/probe_sm121_wave10.py /opt/spark-nemochonk/probe_sm121_wave10.py
COPY scripts/probe_sm121_wave11.py /workspace/probe_sm121_wave11.py
COPY scripts/probe_sm121_wave11.py /opt/spark-nemochonk/probe_sm121_wave11.py
COPY scripts/probe_sm121_wave12.py /workspace/probe_sm121_wave12.py
COPY scripts/probe_sm121_wave12.py /opt/spark-nemochonk/probe_sm121_wave12.py
RUN chmod 0755 \
      /workspace/probe_sm121_wave1.py \
      /opt/spark-nemochonk/probe_sm121_wave1.py \
      /workspace/probe_sm121_wave2.py \
      /opt/spark-nemochonk/probe_sm121_wave2.py \
      /workspace/probe_sm121_wave3.py \
      /opt/spark-nemochonk/probe_sm121_wave3.py \
      /workspace/probe_sm121_wave4.py \
      /opt/spark-nemochonk/probe_sm121_wave4.py \
      /workspace/probe_sm121_wave5.py \
      /opt/spark-nemochonk/probe_sm121_wave5.py \
      /workspace/probe_sm121_wave6.py \
      /opt/spark-nemochonk/probe_sm121_wave6.py \
      /workspace/probe_sm121_wave7.py \
      /opt/spark-nemochonk/probe_sm121_wave7.py \
      /workspace/probe_sm121_wave8.py \
      /opt/spark-nemochonk/probe_sm121_wave8.py \
      /workspace/probe_sm121_wave9.py \
      /opt/spark-nemochonk/probe_sm121_wave9.py \
      /workspace/probe_sm121_wave10.py \
      /opt/spark-nemochonk/probe_sm121_wave10.py \
      /workspace/probe_sm121_wave11.py \
      /opt/spark-nemochonk/probe_sm121_wave11.py \
      /workspace/probe_sm121_wave12.py \
      /opt/spark-nemochonk/probe_sm121_wave12.py
RUN --mount=type=bind,from=tilelang-builder,source=/opt/tilelang,target=/tmp/tilelang-wheels \
    --mount=type=bind,from=sparknet-builder,source=/opt/sparknet,target=/tmp/sparknet-wheels \
    --mount=type=bind,from=spark-nemochonk-builder,source=/opt/spark-nemochonk-wheels,target=/tmp/nemochonk-wheels \
    set -eux; \
    python3 -m pip install --no-cache-dir --no-deps --force-reinstall \
      /tmp/tilelang-wheels/tilelang-*.whl \
      /tmp/sparknet-wheels/dgx_spark_networking-*.whl \
      /tmp/nemochonk-wheels/spark_nemochonk_runtime-*.whl; \
    python3 -m pip uninstall --yes tile_kernels >/dev/null 2>&1 || true; \
    if [ ! -f /usr/include/infiniband/verbs.h ]; then \
      apt-get update && DEBIAN_FRONTEND=noninteractive apt-get install -y --no-install-recommends libibverbs-dev && rm -rf /var/lib/apt/lists/*; \
    fi

# 5. Prebuild sparknet's RDMA RoCE C proxy and verify NCCL, b12x, spark_nemochonk, and libzskip.so.
RUN LIBRARY_PATH=/usr/local/cuda/lib64/stubs \
    NCCL_VERSION_CODE=${NCCL_VERSION_CODE} \
    SPARK_NEMOCHONK_VERSION=${SPARK_NEMOCHONK_VERSION} \
    python3 - <<'PY'
import ctypes
import hashlib
import importlib.metadata as metadata
import os
from pathlib import Path

import nvidia.nccl

nccl = str(Path(nvidia.nccl.__path__[0]) / "lib/libnccl.so.2")
version = ctypes.c_int()
assert ctypes.CDLL(nccl).ncclGetVersion(ctypes.byref(version)) == 0
assert version.value == int(os.environ["NCCL_VERSION_CODE"]), version.value
built_sha = Path("/opt/spark-nemochonk/nccl/libnccl.so.2.sha256").read_text().strip()
assert hashlib.sha256(Path(nccl).read_bytes()).hexdigest() == built_sha, "NCCL digest mismatch"

assert metadata.version("spark-nemochonk-runtime") == os.environ["SPARK_NEMOCHONK_VERSION"]
import spark_nemochonk
from spark_nemochonk import (
    bf12_lossless,
    cert2_lmhead,
    direct_io,
    draft_depth,
    fused_roce_wideresidual,
    l2_prefetch,
    moe_router,
    pretrim_moe,
    prompt_logprobs,
    roce_guard,
    scheduler_pacing,
    sm121_dsa,
    sm121_gdp,
    sp_prefill,
    trim_moe,
    zero_skip,
)
from spark_nemochonk.tp_padding import (
    compute_tp_geometry,
    compute_vit_tp_geometry,
    resolve_layer_moe_intermediate_size,
)
from spark_nemochonk.bf12_lossless import is_eligible_bf12_shape

zskip = ctypes.CDLL("/opt/spark-nemochonk/libzskip.so")
assert zskip.zs_abi_version() == 3, "libzskip ABI mismatch"
assert zskip.zs_p1_feature_version() == 5, "libzskip P1 feature mismatch (need single-CTA zero-atomic fc2 + 12 KiB BF16 fc1 SMEM + M=17..48 TMA TC crossover)"
assert zskip.zs_has_sm121_tma() == 1, "libzskip missing sm_121a 1D TMA codegen"
assert hasattr(zskip, "zs_moe_tc"), "libzskip missing Wave-7 zs_moe_tc"
for _zs_sym in ("zs_tc_pigeonhole_tiles", "zs_tc_meta_inter_bytes", "zs_tc_route_out_bytes"):
    assert hasattr(zskip, _zs_sym), f"libzskip missing Wave-13 P1 symbol {_zs_sym}"
for shard_n in (7168, 3584, 2560, 2048, 1792, 1536, 1280, 1024, 768):
    assert zskip.zs_supported_n(shard_n) == 1, f"libzskip missing shard N={shard_n}"

bf12ug = ctypes.CDLL("/opt/spark-nemochonk/libbf12_unpack_gemm.so")
assert bf12ug.bf12ug_abi_version() == 6, "libbf12_unpack_gemm ABI mismatch"
assert bf12ug.bf12ug_has_sm121_tma() == 1, "libbf12_unpack_gemm missing sm_121a 1D TMA codegen"

cert2 = ctypes.CDLL("/opt/spark-nemochonk/libcert2_lmhead.so")
assert cert2.cert2_abi_version() == 4, "libcert2_lmhead ABI mismatch"
assert cert2.cert2_has_sm121_tma() == 1, "libcert2_lmhead missing sm_121a 1D TMA screen codegen"
assert hasattr(cert2, "cert2_reset_survivors"), "libcert2_lmhead missing Wave-7 cert2_reset_survivors"
for _cert2_sym in (
    "cert2_pack_weights_v4",
    "cert2_pack_wmeta4_from_planar",
    "cert2_quant_act_and_screen_v4",
    "cert2_local_argmax_bf12_v4",
    "cert2_reduce_rank_argmax_v4",
):
    assert hasattr(cert2, _cert2_sym), f"libcert2_lmhead missing Wave-13 ABI v4 symbol {_cert2_sym}"

l2pf = ctypes.CDLL("/opt/spark-nemochonk/libl2_prefetch.so")
assert l2pf.l2pf_abi_version() == 2, "libl2_prefetch ABI mismatch"

frwr = ctypes.CDLL("/opt/spark-nemochonk/libfused_roce_wideresidual.so")
assert frwr.frwr_abi_version() == 5, "libfused_roce_wideresidual ABI mismatch"
for _frwr_sym in (
    "frwr_local_wideresidual_h5632_launch",
    "trunk_roce_seed_wideresidual_h5632_launch",
    "trunk_roce_seed_wideresidual_h5632_consumer_launch",
):
    assert hasattr(frwr, _frwr_sym), f"libfused_roce_wideresidual missing Wave-13 ABI v5 symbol {_frwr_sym}"
assert hasattr(frwr, "sparknet_direct_stage_doorbell_launch"), "libfused_roce_wideresidual missing Wave-9 doorbell stage"
assert hasattr(frwr, "sparknet_direct_wait_reduce_bf16_launch"), "libfused_roce_wideresidual missing Wave-9 wait_reduce_bf16"
assert hasattr(frwr, "fused_roce_wideresidual_v2_launch"), "libfused_roce_wideresidual missing Wave-9 v2 launch"
assert hasattr(frwr, "frwr_configure_persisting_l2"), "libfused_roce_wideresidual missing Wave-9 persisting L2 config"

dsa = ctypes.CDLL("/opt/spark-nemochonk/libsm121_dsa_indexer.so")
assert dsa.sm121_dsa_abi_version() == 2, "libsm121_dsa_indexer ABI mismatch"
assert dsa.sdsa_abi_version() == 4, "libsm121_dsa_indexer sdsa ABI mismatch"
assert dsa.sdsa_has_sm121_tma() == 1, "libsm121_dsa_indexer missing sm_121a 1D TMA codegen"

sgdp = ctypes.CDLL("/opt/spark-nemochonk/libsm121_gdp.so")
assert sgdp.sm121_gdp_abi_version() == 1, "libsm121_gdp ABI mismatch"
assert sgdp.sgdp_abi_version() == 2, "libsm121_gdp sgdp ABI mismatch"
assert hasattr(sgdp, "sm121_gdp_verify_uniform_sfu_dedup"), "libsm121_gdp missing Wave-8 sm121_gdp_verify_uniform_sfu_dedup"

router = ctypes.CDLL("/opt/spark-nemochonk/libsm121_moe_router.so")
assert router.sm121_router_abi_version() == 1, "libsm121_moe_router ABI mismatch"

dpread = ctypes.CDLL("/opt/spark-nemochonk/libdirect_pread.so")
assert dpread.dp_abi_version() == 1, "libdirect_pread ABI mismatch"
assert dpread.dp_bounce_abi_version() == 2, "libdirect_pread bounce-ring ABI mismatch"
assert hasattr(dpread, "dp_bounce_has_slot_events"), "libdirect_pread missing Wave-8 dp_bounce_has_slot_events"

from sparknet.oneshot._proxy import load as load_sparknet_proxy
abi = load_sparknet_proxy().roce_abi_version()
assert abi >= 10, f"expected sparknet v0.9.4+ proxy ABI >= 10, got {abi}"
print("sparknet RoCE proxy ABI:", abi)
print("spark-nemochonk 0.3.2 runtime image verification passed")
PY
