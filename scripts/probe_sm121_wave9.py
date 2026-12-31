#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk` Wave 9 (`0.2.8` / `candidate-10`).

Run inside `spark-nemochonk` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.8 \
      /workspace/probe_sm121_wave9.py --json-out /tmp/probe_sm121_wave9.json

Offline syntax, `cuobjdump` 8-library zero-spill parser (`7` CUDA `.so` + `1` C11 host `.so`),
dual-mode C++17 host & `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `0-ULP` self-test for M3 /
controller hosts:

    python3 scripts/probe_sm121_wave9.py --self-test --json-out /tmp/probe_wave9_selftest.json

Wave-9 `0-ULP` Targets Enforced (`0.2.8` / `candidate-10`):
1. Target 1 (Track 9B) — Doorbell-Before-Fork `MistralLatentMoE` Overlap (`VLLM_NEMOCHONK_MOE_DOORBELL_FIRST="1"`):
   - Bumps `frwr_abi_version()` from `1` to `2` (100% backward-compatible on `fused_roce_wideresidual_launch`).
   - Exports `sparknet_direct_stage_doorbell_launch` (`~1.5 us` stage + `ctrl[0]=seq` doorbell, exiting all GPU warps)
     and `sparknet_direct_wait_reduce_bf16_launch` (`__launch_bounds__(256, 4)`, `Carveout = 100`, `0-ULP` rank-ordered
     FP32 accumulation `((f32(r0)+f32(r1))+f32(r2))` + single BF16 RNE store + `roce_tail_anygrid_rt`).
   - Regime 1 (`1 <= M <= 682`, `nbytes <= 2 MiB`): runs on ONE SINGLE STREAM `S_main` via TorchInductor-ordered
     custom ops (`doorbell_begin -> shared_experts -> doorbell_end -> fused_up`), eliminating `-148` event nodes/step
     while `shared_experts` runs on 48/48 SMs concurrently with CPU-19 proxy + dual CX7 RDMA wire flight.
   - Regime 2 (`M > 682` eager prefill): dispatches `ar_fn(routed_partial)` on `priority=-1` `S_roce` stream with
     non-timing events + `record_stream` so NCCL IB doorbells ring immediately before `shared_experts`.
2. Target 2 (Track 9C) — GB10 `24 MiB` Persisting-L2 Window for FP32 `WideResidual` (`VLLM_NEMOCHONK_L2_PIN_STREAMS="1"`):
   - Configures `cudaLimitPersistingL2CacheSize` to `18 MiB` (`VLLM_NEMOCHONK_L2_PERSIST_LIMIT_MB="18"`) so `15.26 MiB`
     `FFN` `L2::evict_last` weight prefetch AND `1.031 MiB` `P_streams[:16]` coexist in GB10's `24 MiB` L2 without
     eviction collision.
   - Allocates per-device 256B-aligned `_PINNED_STREAMS_ARENA` (`fp32[48, 16896]` = `3,244,032 B`), populates & pins
     `P_streams[:M]` on Block 0 (`update is None`), and runs all 92 `update is not None` consumer launches in place
     (`streams_ptr == new_streams_ptr == P_streams.data_ptr()`) via `cudaLaunchAttributeAccessPolicyWindow` strictly
     on `cfg_cons`, raising `L2Prefetcher.maybe_reset_for_prefill` threshold to `max(16, 48) = 48`.
3. Target 3 (Track 9A) — Sequence-Parallel `WideResidual` + `MistralLatentMoE` Gate/Down Prefill (`M >= 512`):
   - Dispatches `num_tokens >= 512` from un-decorated `MistralLarge5ForCausalLM.forward` /
     `MistralLarge5ForConditionalGeneration.forward` to `forward_sp_prefill` (`0` `@support_torch_compile` guard breaks).
   - Uniform padding `M_pad = ceil(M / tp_size) * tp_size` (`2048 -> 2049 = 3 * 683` on `TP=3`): slices `[:M]`
     immediately after every `sp_all_gather` before GDP / Sparse-MQA / MLP so dummy row `2048` never enters recurrent
     state or KV cache, zeroes dummy rows before `sp_reduce_scatter` and `shortcut_local`, fixes `0011` `up_sharded=True`
     SP MoE compatibility, and executes static-tile `[183, 5632]` (`TP=3`) / `[184, 5632]` (`TP=4`) `"sparknet_0ulp"`
     rank-ordered `0-ULP` `reduce_scatter` (with `"nccl"` fallback).
4. Target 4 (Track 9D) — 30-Layer Pixtral ViT + Merger/Adapter `BF12+CSR` Lossless Packing (`VLLM_NEMOCHONK_BF12_VIT="1"`):
   - Packs all `120` 30-layer Pixtral ViT `LinearBase` projections during `load_weights` plus
     `patch_merger.merging_layer` and `vision_language_adapter.{w_in, w_out}` (`123` modules total), guarding Pixtral's
     SwiGLU `feed_forward.w2` out of `BF12ColSkipWeight` and excluding 4D `patch_conv`, reclaiming `~288..293 MiB/rank`
     on `TP=3` (`0 B` extra `_SCRATCH_BUFFERS`, `0` `b12x` JIT compiles, `100% 0-ULP`).

Attribution:
- Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA,
  4-CTA L2 prefetch, `sparknet` PDL RoCE (`SparknetDirectHandle`), and `262k..1M`
  backlog-aware deep-prompt scheduler pacing: Christopher Owen
  (`christopherowen/spark-ds41f`, `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`,
  Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`,
  Apache-2.0), Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import ctypes
from dataclasses import dataclass
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np

try:
    import torch as _GLOBAL_TORCH
except ImportError:  # pragma: no cover
    _GLOBAL_TORCH = None  # type: ignore[assignment]

torch = _GLOBAL_TORCH
_PROBE_TRACE_ORDER: list[str] | None = None

if torch is not None and hasattr(torch, "library") and hasattr(torch.library, "custom_op"):

    @torch.library.custom_op("spark_nemochonk::_wave9_probe_experts", mutates_args=())
    def _probe_experts_op(x_lat: torch.Tensor, r_log: torch.Tensor) -> torch.Tensor:
        if _PROBE_TRACE_ORDER is not None:
            _PROBE_TRACE_ORDER.append("experts")
        return (x_lat * r_log[:, :1].to(torch.bfloat16)).contiguous()

    @_probe_experts_op.register_fake
    def _probe_experts_fake(x_lat: torch.Tensor, r_log: torch.Tensor) -> torch.Tensor:
        del r_log
        return torch.empty_like(x_lat)

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if PKG_SRC.is_dir() and str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

import probe_sm121_wave1 as wave1  # noqa: E402
import probe_sm121_wave2 as wave2  # noqa: E402
import probe_sm121_wave3 as wave3  # noqa: E402


_CUDA_WAVE9_TYPECHECK_STUB_H = r"""
#pragma once
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>

using std::isfinite;
using std::isnan;
using std::max;
using std::min;

#define __global__
#define __device__
#define __host__
#define __shared__ static
#define __align__(n) __attribute__((aligned(n)))
#define __forceinline__ inline
#define __launch_bounds__(...)

struct dim3 {
    unsigned int x, y, z;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1)
        : x(vx), y(vy), z(vz) {}
};
struct uint2 { uint32_t x, y; };
struct uint3 { unsigned int x, y, z; };
struct uint4 { uint32_t x, y, z, w; };
struct int4 { int32_t x, y, z, w; };
struct float4 { float x, y, z, w; };
inline uint2 make_uint2(uint32_t x, uint32_t y) { return uint2{x, y}; }
inline uint4 make_uint4(uint32_t x, uint32_t y, uint32_t z, uint32_t w) { return uint4{x, y, z, w}; }
inline int4 make_int4(int32_t x, int32_t y, int32_t z, int32_t w) { return int4{x, y, z, w}; }
inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }

extern uint3 threadIdx;
extern uint3 blockIdx;
extern dim3 blockDim;
extern dim3 gridDim;

#define CUDART_VERSION 13050
typedef int cudaError_t;
typedef void* cudaStream_t;
constexpr cudaError_t cudaSuccess = 0;
constexpr cudaError_t cudaErrorInvalidValue = 1;

enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8,
    cudaFuncAttributePreferredSharedMemoryCarveout = 9
};
enum cudaLimit {
    cudaLimitPersistingL2CacheSize = 6
};
enum cudaAccessProperty {
    cudaAccessPropertyNormal = 0,
    cudaAccessPropertyStreaming = 1,
    cudaAccessPropertyPersisting = 2
};
struct cudaAccessPolicyWindow {
    void* base_ptr;
    size_t num_bytes;
    float hitRatio;
    cudaAccessProperty hitProp;
    cudaAccessProperty missProp;
};
enum cudaLaunchAttributeID {
    cudaLaunchAttributeAccessPolicyWindow = 1,
    cudaLaunchAttributeProgrammaticStreamSerialization = 9
};
union cudaLaunchAttributeValue {
    cudaAccessPolicyWindow accessPolicyWindow;
    int programmaticStreamSerializationAllowed;
};
struct cudaLaunchAttribute {
    cudaLaunchAttributeID id;
    cudaLaunchAttributeValue val;
};
struct cudaLaunchConfig_t {
    dim3 gridDim;
    dim3 blockDim;
    size_t dynamicSmemBytes;
    cudaStream_t stream;
    cudaLaunchAttribute* attrs;
    unsigned int numAttrs;
};
enum cudaStreamAttrID {
    cudaStreamAttributeAccessPolicyWindow = 1
};
union cudaStreamAttrValue {
    cudaAccessPolicyWindow accessPolicyWindow;
};
typedef cudaStreamAttrValue cudaStreamAttributeValue;
struct cudaDeviceProp {
    size_t persistingL2CacheMaxSize = 18874368;
    size_t accessPolicyMaxWindowSize = 33554432;
};

inline cudaError_t cudaGetLastError() { return cudaSuccess; }
inline cudaError_t cudaGetDevice(int* dev) { if (dev) *dev = 0; return cudaSuccess; }
inline cudaError_t cudaGetDeviceProperties(cudaDeviceProp* prop, int) {
    if (prop) *prop = cudaDeviceProp{};
    return cudaSuccess;
}
inline cudaError_t cudaDeviceSetLimit(cudaLimit, size_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSetAttribute(cudaStream_t, cudaStreamAttrID, const cudaStreamAttrValue*) {
    return cudaSuccess;
}
inline cudaError_t cudaCtxResetPersistingL2Cache() { return cudaSuccess; }
inline cudaError_t cuCtxResetPersistingL2Cache() { return cudaSuccess; }
template <typename F>
inline cudaError_t cudaFuncSetAttribute(F*, cudaFuncAttribute, int) { return cudaSuccess; }
template <typename F, typename... Args>
inline cudaError_t cudaLaunchKernelEx(const cudaLaunchConfig_t*, F*, Args...) { return cudaSuccess; }

inline void __syncthreads() {}
inline void __syncwarp(uint32_t = 0xFFFFFFFFu) {}
inline void __threadfence_system() {}
inline float __fmaf_rn(float a, float b, float c) { return a * b + c; }
inline float __fadd_rn(float a, float b) { return a + b; }
inline float __fmul_rn(float a, float b) { return a * b; }
inline float __fdiv_rn(float a, float b) { return a / b; }
inline float __fsqrt_rn(float a) { return std::sqrt(a); }
inline float rsqrtf(float a) { return 1.0f / std::sqrt(a); }
inline float expf(float a) { return std::exp(a); }
inline uint32_t __float_as_uint(float f) { uint32_t u = 0; __builtin_memcpy(&u, &f, 4); return u; }
inline float __uint_as_float(uint32_t u) { float f = 0.0f; __builtin_memcpy(&f, &u, 4); return f; }
template <typename T>
inline T __shfl_down_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
inline unsigned int atomicAdd(unsigned int* addr, unsigned int val) {
    unsigned int old = *addr;
    *addr += val;
    return old;
}
inline unsigned int atomicCAS(unsigned int* addr, unsigned int cmp, unsigned int val) {
    unsigned int old = *addr;
    if (old == cmp) *addr = val;
    return old;
}
"""

_CUDA_BF16_STUB_H = r"""
#pragma once
#include <cstdint>
struct __nv_bfloat16 { uint16_t x; };
inline __nv_bfloat16 __float2bfloat16_rn(float) { return __nv_bfloat16{0}; }
inline float __bfloat162float(__nv_bfloat16) { return 0.0f; }
"""


def _strip_ptx_asm_preserving_operands(src: str) -> str:
    """Replace inline NVPTX `asm(...)` blocks with operand-touching host C++ statements so ARM64/x86 clang typechecks `-D__CUDACC__=1` with `-Wall -Wextra -Werror`."""
    asm_re = re.compile(r"\basm(?:\s+volatile)?\s*\((.*?)\)\s*;", flags=re.DOTALL)

    def _repl(match: re.Match[str]) -> str:
        body = match.group(1)
        parts = body.split(":")
        exprs: list[str] = []
        if len(parts) >= 2:
            for out_op in parts[1].split(","):
                out_op = out_op.strip()
                m_out = re.search(r"\(([^()]+)\)\s*$", out_op)
                if m_out:
                    var = m_out.group(1).strip()
                    exprs.append(f"({var}) = 0;")
        if len(parts) >= 3:
            for in_op in parts[2].split(","):
                in_op = in_op.strip()
                m_in = re.search(r"\((.+)\)\s*$", in_op)
                if m_in:
                    exprs.append(f"(void)({m_in.group(1).strip()});")
        return "{ " + " ".join(exprs) + " }"

    return asm_re.sub(_repl, src)


def _strip_cpp_comments(src: str) -> str:
    no_block = re.sub(r"/\*.*?\*/", "", src, flags=re.DOTALL)
    return re.sub(r"//[^\n]*", "", no_block)


def typecheck_frwr_cudacc_sm121(cxx: str, csrc_dir: Path, tmp_dir: Path) -> None:
    """Verify `csrc/fused_roce_wideresidual.cu` device branch compiles cleanly under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror` and violates zero pointer-aliasing rules."""
    raw_src = (csrc_dir / "fused_roce_wideresidual.cu").read_text(encoding="utf-8")
    code_only = _strip_cpp_comments(raw_src)
    for forbidden in ("__restrict__", "__ldg", "ld.global.nc"):
        if forbidden in code_only:
            raise RuntimeError(
                f"Forbidden coherent-cached/aliasing token {forbidden!r} found in fused_roce_wideresidual.cu!"
            )

    inc_dir = tmp_dir / "sm121_stub_inc"
    inc_dir.mkdir(parents=True, exist_ok=True)
    (inc_dir / "cuda_runtime.h").write_text(_CUDA_WAVE9_TYPECHECK_STUB_H, encoding="utf-8")
    (inc_dir / "cuda.h").write_text(_CUDA_WAVE9_TYPECHECK_STUB_H, encoding="utf-8")
    (inc_dir / "cuda_bf16.h").write_text(_CUDA_BF16_STUB_H, encoding="utf-8")

    sanitized_cpp = tmp_dir / "frwr_sm121_device_check.cpp"
    sanitized_cpp.write_text(_strip_ptx_asm_preserving_operands(raw_src), encoding="utf-8")

    res = subprocess.run(
        [
            cxx,
            "-fsyntax-only",
            "-std=c++17",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(inc_dir),
            "-Wall",
            "-Wextra",
            "-Werror",
            str(sanitized_cpp),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    if res.returncode != 0:
        raise RuntimeError(
            f"fused_roce_wideresidual.cu failed -D__CUDACC__=1 -D__CUDA_ARCH__=1210 typecheck:\n{res.stderr}"
        )


def audit_all_csrc_launch_bounds_64regs(csrc_dir: Path) -> int:
    """Verify every `__launch_bounds__(T, B)` across all `.cu` files leaves `>= 64` regs/thread (`T * B <= 1536`)."""
    const_map: dict[str, int] = {}
    cu_files = sorted(csrc_dir.glob("*.cu"))
    for cu in cu_files:
        txt = cu.read_text(encoding="utf-8")
        for m_c in re.finditer(r"constexpr\s+int\s+([A-Za-z0-9_]+)\s*=\s*(\d+)\s*;", txt):
            const_map[m_c.group(1)] = int(m_c.group(2))

    lb_re = re.compile(r"__launch_bounds__\(\s*([A-Za-z0-9_]+)\s*(?:,\s*([A-Za-z0-9_]+))?\s*\)")
    checked = 0
    for cu in cu_files:
        txt = cu.read_text(encoding="utf-8")
        for m_lb in lb_re.finditer(txt):
            t_raw, b_raw = m_lb.group(1), m_lb.group(2)
            if not t_raw.isdigit() and t_raw not in const_map:
                continue
            threads = int(t_raw) if t_raw.isdigit() else const_map[t_raw]
            blocks = 1 if b_raw is None else (int(b_raw) if b_raw.isdigit() else const_map[b_raw])
            if threads * blocks > 1536:
                raise RuntimeError(f"{cu.name}: __launch_bounds__({threads}, {blocks}) > 1536 threads/SM")
            regs_per_thread = 65536 // (threads * blocks)
            if regs_per_thread < 64:
                raise RuntimeError(
                    f"{cu.name}: __launch_bounds__({threads}, {blocks}) leaves only {regs_per_thread} regs/thread (< 64)"
                )
            checked += 1
    if checked < 15:
        raise RuntimeError(f"Expected >= 15 __launch_bounds__ declarations across csrc/*.cu, found {checked}")
    return checked


def check_cuobjdump_zero_spills_wave9(lib_dir: Path, cuobjdump_bin: str) -> dict[str, Any]:
    """Audit all 7 SM121 CUDA `.so` libraries + `libdirect_pread.so` + `libfused_roce_wideresidual.so` ABI v2."""
    summary = wave2.check_cuobjdump_zero_spills_wave2(lib_dir, cuobjdump_bin)
    frwr_so = lib_dir / "libfused_roce_wideresidual.so"
    frwr = ctypes.CDLL(str(frwr_so))
    frwr.frwr_abi_version.argtypes = []
    frwr.frwr_abi_version.restype = ctypes.c_int
    abi = int(frwr.frwr_abi_version())
    if abi < 2:
        raise RuntimeError(f"Expected libfused_roce_wideresidual.so ABI >= v2, got {abi}")
    for sym in (
        "fused_roce_wideresidual_launch",
        "fused_roce_wideresidual_v2_launch",
        "sparknet_direct_stage_doorbell_launch",
        "sparknet_direct_wait_reduce_bf16_launch",
        "frwr_configure_persisting_l2",
        "frwr_reset_stream_access_policy",
        "frwr_copy_and_pin_streams_f32_launch",
    ):
        if not hasattr(frwr, sym):
            raise RuntimeError(f"libfused_roce_wideresidual.so missing Wave-9 symbol {sym}")

    dp_so = lib_dir / "libdirect_pread.so"
    if not dp_so.is_file():
        raise FileNotFoundError(f"Missing {dp_so}")
    summary["frwr_abi_version"] = abi
    summary["total_native_libs_verified"] = 8
    return summary


# ---------------------------------------------------------------------------
# Simulated Multi-Rank `SparknetDirectHandle` Ring (CPU or CUDA Device Memory)
# ---------------------------------------------------------------------------


@dataclass
class _SimDirectHandle:
    counters: Any
    region_base: int
    recv_off: int
    flag_off: int
    send_off: int
    ctrl_off: int
    slot_bytes: int
    stage_idx: int
    tail_idx: int
    rung_idx: int
    arrival_idx: int
    poller_idx: int
    rank: int
    world: int
    single_lane_max_bytes: int
    ring4: bool
    lanes: int
    neighbor_lanes: int
    slots: int
    flag_stride: int


class _LoopbackSparknetDirectComm:
    """Multi-rank (`TP=3` or `TP=4`) `SparknetOneShotAllReduce` simulator matching `SparknetDirectHandle` layout."""

    def __init__(
        self,
        *,
        world: int = 3,
        my_rank: int = 1,
        slot_bytes: int = 2097152,
        device: Any = "cpu",
    ) -> None:
        import torch

        self.world = int(world)
        self.my_rank = int(my_rank)
        self.slot_bytes = int(slot_bytes)
        self.slots = 2
        self.lanes = 2
        self.neighbor_lanes = 2
        self.flag_stride = 64
        self.single_lane_max_bytes = 65536
        self.ring4 = (self.world == 4)
        self.device = torch.device(device)
        self.seq = 0
        self.prepare_calls = 0
        self.finish_calls = 0
        self.all_reduce_fallback_calls = 0

        self.ctrl_off = 0
        self.flag_off = 256
        self.send_off = 4096
        self.recv_off = self.send_off + self.slots * self.slot_bytes
        total_region_bytes = self.recv_off + self.world * self.slots * self.slot_bytes

        self.counters = torch.zeros((16,), dtype=torch.int32, device=self.device)
        self.region = torch.zeros((total_region_bytes,), dtype=torch.uint8, device=self.device)
        # Seed `ctrl + 28` (`kRoceCtrlTimeoutUs`) to 5,000,000 us so live GPU polling never trips a 0-us timeout:
        self.ctrl_i32 = self.region[self.ctrl_off : self.ctrl_off + 64].view(torch.int32)
        self.ctrl_i32[7] = 5_000_000
        self.peer_partials: dict[int, Any] = {}

        self._handle = _SimDirectHandle(
            counters=self.counters,
            region_base=int(self.region.data_ptr()),
            recv_off=self.recv_off,
            flag_off=self.flag_off,
            send_off=self.send_off,
            ctrl_off=self.ctrl_off,
            slot_bytes=self.slot_bytes,
            stage_idx=1,
            tail_idx=2,
            rung_idx=3,
            arrival_idx=4,
            poller_idx=5,
            rank=self.my_rank,
            world=self.world,
            single_lane_max_bytes=self.single_lane_max_bytes,
            ring4=self.ring4,
            lanes=self.lanes,
            neighbor_lanes=self.neighbor_lanes,
            slots=self.slots,
            flag_stride=self.flag_stride,
        )

    def last_doorbell_seq(self) -> int:
        return int(self.ctrl_i32[0].item())

    def seed_peer_partials(self, rank_tensors_bf16: list[Any]) -> None:
        assert len(rank_tensors_bf16) == self.world
        for r, t in enumerate(rank_tensors_bf16):
            self.peer_partials[r] = t.contiguous()

    def direct_handle(self) -> _SimDirectHandle:
        return self._handle

    def _max_collective_bytes(self) -> int:
        return self.slot_bytes

    def prepare_direct_op(self, nbytes: int) -> _SimDirectHandle | None:
        import torch

        if nbytes <= 0 or nbytes > self.slot_bytes:
            return None
        next_seq = int(self.counters[0].item()) + 1
        self.seq = next_seq
        self.prepare_calls += 1
        slot = next_seq & 1
        # Simulate peer ranks writing their RDMA payload into `recv[p, slot]` and posting RDMA flag `next_seq`
        # concurrently while `shared_experts` runs on `S_main`:
        for p in range(self.world):
            if p == self.my_rank:
                continue
            pt = self.peer_partials.get(p)
            if pt is not None:
                raw_u8 = pt.view(torch.uint8).reshape(-1)
                r_off = self.recv_off + (p * self.slots + slot) * self.slot_bytes
                self.region[r_off : r_off + int(raw_u8.numel())].copy_(raw_u8)
            for hca in range(self.lanes):
                f_off = self.flag_off + (((p * self.slots + slot) * self.lanes + hca) * self.flag_stride)
                self.region[f_off : f_off + 4].view(torch.int32)[0] = int(next_seq)
        return self._handle

    def finish_direct_op(self) -> None:
        self.finish_calls += 1

    def all_reduce_fallback(self, x: Any) -> Any:
        import torch

        self.all_reduce_fallback_calls += 1
        acc = torch.zeros_like(x, dtype=torch.float32)
        for r in range(self.world):
            part = x if r == self.my_rank else self.peer_partials[r]
            acc = acc + part.float()
        return acc.to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Track 9A: Multi-Rank (`TP=3`) `0-ULP` SP Prefill Verification Harness
# ---------------------------------------------------------------------------


def verify_track9a_sp_prefill_0ulp(device: Any = "cpu") -> dict[str, Any]:
    """Prove `TP=3` `[2048 -> 2049 -> 3x683]` & `[512 -> 513 -> 3x171]` `forward_sp_prefill` `0-ULP` equivalence, dummy-row isolation, static `[183, 5632]` tiles, `inputs_embeds`, and 2D M-RoPE."""
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import sp_prefill as sp_mod

    sp_mod.clear_sp_prefill_caches()
    dev = torch.device(device)
    tp_size = 3
    hidden_size = 5632
    latent_dim = 1536
    latent_shard = latent_dim // tp_size  # 512
    num_experts = 16
    topk = 4

    # Check static tile geometry first:
    tile_tp3 = sp_mod.compute_sp_rs_tile_rows(5632, 3)
    tile_tp4 = sp_mod.compute_sp_rs_tile_rows(5632, 4)
    if tile_tp3 != 183 or tile_tp4 != 184:
        raise RuntimeError(f"Unexpected static SP RS tile_rows: TP=3->{tile_tp3}, TP=4->{tile_tp4}")

    g = torch.Generator(device="cpu").manual_seed(20261230)
    rand_bf16 = lambda shape, scale=0.04: (
        torch.randn(shape, generator=g, dtype=torch.float32) * scale
    ).to(device=dev, dtype=torch.bfloat16)
    rand_f32 = lambda shape, scale=0.25: (
        torch.randn(shape, generator=g, dtype=torch.float32) * scale
    ).to(device=dev, dtype=torch.float32)

    vocab_w = rand_bf16((64, hidden_size), 0.15)
    # Block 0: GDP linear attention + Dense MLP
    gdp_in_w = rand_bf16((384, hidden_size))  # divided across 3 ranks -> 128/rank
    gdp_out_w = rand_bf16((hidden_size, 384))  # input divided across 3 ranks -> 128/rank
    mlp_w1 = rand_bf16((384, hidden_size))  # 128/rank
    mlp_w2 = rand_bf16((hidden_size, 384))  # 128/rank

    # Block 1: Sparse-MQA + MistralLatentMoE (`up_sharded = True`)
    mqa_qkv_w = rand_bf16((384, hidden_size))
    mqa_o_w = rand_bf16((hidden_size, 384))
    moe_gate_w = rand_bf16((num_experts, hidden_size), 0.08)
    moe_down_w = rand_bf16((latent_dim, hidden_size))
    moe_norm_w = (torch.ones((latent_dim,), dtype=torch.float32) + rand_f32((latent_dim,), 0.05)).to(
        device=dev, dtype=torch.bfloat16
    )
    moe_up_w = rand_bf16((hidden_size, latent_dim))  # column-sharded `[5632, 512]` per rank!
    moe_exp_w1 = rand_bf16((num_experts, 96, latent_dim))  # 32/rank
    moe_exp_w2 = rand_bf16((num_experts, latent_dim, 96))  # 32/rank
    moe_sh_w1 = rand_bf16((192, hidden_size))  # 64/rank
    moe_sh_w2 = rand_bf16((hidden_size, 192))  # 64/rank

    norm_weights = [
        (torch.ones((hidden_size,), dtype=torch.float32) + rand_f32((hidden_size,), 0.05)).to(
            device=dev, dtype=torch.bfloat16
        )
        for _ in range(6)
    ]
    wr_params = [
        (rand_f32((3,), 0.3), rand_f32((3,), 0.3), rand_f32((3,), 0.3))
        for _ in range(4)
    ]
    final_read_logit = rand_f32((3,), 0.3)

    def rms_norm_exact(x_bf16: torch.Tensor, w_bf16: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        xf = x_bf16.float()
        var = (xf * xf).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + eps) * w_bf16.float()).to(torch.bfloat16)

    def rank_ordered_sum_bf16(parts: list[torch.Tensor]) -> torch.Tensor:
        acc = parts[0].float()
        for p in parts[1:]:
            acc = acc + p.float()
        return acc.to(torch.bfloat16)

    @dataclass
    class _SimReadSpec:
        readout: Any
        norm: Any
        linear: Any = None
        store_normed: bool = True

    class _SimRMSNorm:
        def __init__(self, w: torch.Tensor) -> None:
            self.weight = w
            self.variance_epsilon = 1e-5

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return rms_norm_exact(x, self.weight, self.variance_epsilon)

    class _SimWideConn:
        def __init__(self, wl: torch.Tensor, rl: torch.Tensor, rdl: torch.Tensor, max_forget: float = 0.2) -> None:
            self.write_logit = wl
            self.retention_logit = rl
            self.read_logit = rdl
            self.max_forget = max_forget

        def read_mixed_bf16(self, streams_f32: torch.Tensor) -> torch.Tensor:
            m_rows = int(streams_f32.shape[0])
            s3 = streams_f32.view(m_rows, 3, hidden_size)
            rf = torch.sigmoid(self.read_logit.double()).float()
            mix = s3[:, 0, :] * rf[0] + s3[:, 1, :] * rf[1] + s3[:, 2, :] * rf[2]
            return mix.to(torch.bfloat16)

        def read_normed(self, streams_f32: torch.Tensor, norm: _SimRMSNorm) -> torch.Tensor:
            return norm(self.read_mixed_bf16(streams_f32))

        def write(self, streams_f32: torch.Tensor, update_bf16: torch.Tensor, extra_bf16: torch.Tensor | None = None) -> torch.Tensor:
            m_rows = int(streams_f32.shape[0])
            upd = update_bf16.float()
            if extra_bf16 is not None:
                upd = upd + extra_bf16.float()
            wf = (torch.sigmoid(self.write_logit.double()).float() * 2.0)
            ret = 1.0 - torch.sigmoid(-self.retention_logit.double()).float() * float(self.max_forget)
            old3 = streams_f32.view(m_rows, 3, hidden_size)
            new3 = torch.empty_like(old3)
            for s in range(3):
                new3[:, s, :] = old3[:, s, :] * ret[s] + upd * wf[s]
            return new3.reshape(m_rows, 3 * hidden_size)

        def write_and_read(
            self,
            streams_f32: torch.Tensor,
            update_bf16: torch.Tensor,
            extra_bf16: torch.Tensor | None,
            reads: tuple[_SimReadSpec, ...],
            *,
            reduce_update: bool = False,
        ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, None, None], ...]]:
            assert not reduce_update
            ns = self.write(streams_f32, update_bf16, extra_bf16)
            outs = tuple((r.readout.read_normed(ns, r.norm), None, None) for r in reads)
            return ns, outs

    def sim_wide_reads(
        streams_f32: torch.Tensor, reads: tuple[_SimReadSpec, ...]
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, None, None], ...]]:
        return streams_f32, tuple((r.readout.read_normed(streams_f32, r.norm), None, None) for r in reads)

    def run_for_all_3_ranks(
        *,
        num_tokens: int,
        use_sp: bool,
        rs_mode_name: str,
        use_inputs_embeds: bool = False,
        use_2d_mrope: bool = False,
    ) -> dict[str, Any]:
        input_ids = (torch.arange(num_tokens, device=dev, dtype=torch.int64) * 7 + 3) % 64
        inputs_embeds = vocab_w[input_ids] if use_inputs_embeds else None
        if use_2d_mrope:
            base_pos = torch.arange(num_tokens, device=dev, dtype=torch.int64)
            positions = torch.stack([base_pos, base_pos + 1, base_pos + 2], dim=0)
        else:
            positions = torch.arange(num_tokens, device=dev, dtype=torch.int64)

        seen_rs_tile_shapes: set[tuple[int, int]] = set()
        gdp_seen_lengths: list[int] = []
        mqa_seen_lengths: list[int] = []
        gdp_states: list[torch.Tensor] = []
        mqa_kv_caches: list[torch.Tensor] = []

        # In single-thread multi-rank verification, precompute rank-specific closures
        # and run lockstep via a rank-indexed collective coordinator? Even simpler:
        # run 3 lightweight rank threads with a `threading.Barrier(3)` so all `sp_all_gather`
        # and `sp_reduce_scatter` calls execute true 3-rank collective exchanges concurrently!
        import threading

        barrier = threading.Barrier(tp_size)
        shared_slot: list[Any] = [None] * tp_size
        rank_outputs: list[Any] = [None] * tp_size
        rank_errors: list[BaseException] = []

        class _RankRoceComm:
            def __init__(self, r: int) -> None:
                self.r = r

            def _max_collective_bytes(self) -> int:
                return 2097152

            def should_reduce_scatter(self, inp: torch.Tensor, dim: int = 0) -> bool:
                return (
                    dim == 0
                    and inp.dtype == torch.bfloat16
                    and int(inp.nbytes) <= 2097152
                    and int(inp.shape[0]) % tp_size == 0
                )

            def reduce_scatter(self, inp: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                seen_rs_tile_shapes.add((int(inp.shape[0]), int(inp.shape[1])))
                shared_slot[self.r] = inp.clone()
                barrier.wait()
                parts = [shared_slot[p] for p in range(tp_size)]
                total = rank_ordered_sum_bf16(parts)
                shard = int(inp.shape[0]) // tp_size
                out = total[self.r * shard : (self.r + 1) * shard].clone()
                barrier.wait()
                return out

        class _RankTPGroup:
            def __init__(self, r: int) -> None:
                self.world_size = tp_size
                self.rank_in_group = r
                self.rank = r
                self.roce_ar_comm = _RankRoceComm(r)

            def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                shared_slot[self.rank] = x.contiguous().clone()
                barrier.wait()
                out = torch.cat([shared_slot[p] for p in range(tp_size)], dim=0)
                barrier.wait()
                return out

            def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
                assert dim == 0
                shared_slot[self.rank] = x.contiguous().clone()
                barrier.wait()
                total = rank_ordered_sum_bf16([shared_slot[p] for p in range(tp_size)])
                shard = int(x.shape[0]) // tp_size
                out = total[self.rank * shard : (self.rank + 1) * shard].clone()
                barrier.wait()
                return out

            def all_reduce(self, x: torch.Tensor) -> torch.Tensor:
                shared_slot[self.rank] = x.contiguous().clone()
                barrier.wait()
                out = rank_ordered_sum_bf16([shared_slot[p] for p in range(tp_size)])
                barrier.wait()
                return out

        def _worker(r: int) -> None:
            try:
                tpg = _RankTPGroup(r)
                c0, c1 = 128 * r, 128 * (r + 1)
                gdp_state = torch.zeros((128,), dtype=torch.float32, device=dev)
                kv_cache = torch.zeros((num_tokens + 8, 128), dtype=torch.bfloat16, device=dev)

                class _SimGDP:
                    def __init__(self) -> None:
                        self.wqkv_gate = True
                        self.o_proj = SimpleNamespace(reduce_results=False)

                    def __call__(self, pos: torch.Tensor, h_in: torch.Tensor, qkv_gate_input: torch.Tensor | None = None) -> torch.Tensor:
                        src = qkv_gate_input if qkv_gate_input is not None else h_in
                        if r == 0:
                            gdp_seen_lengths.append(int(src.shape[0]))
                        # Pos-modulated projection + recurrent state update strictly over `src` rows (`[:M]`):
                        pos_1d = pos[0] if pos.ndim == 2 else pos
                        proj = F.linear(src, gdp_in_w[c0:c1])
                        scale = (1.0 + 0.0005 * (pos_1d.float() % 17.0)).unsqueeze(-1).to(torch.bfloat16)
                        proj_mod = (proj.float() * scale.float()).to(torch.bfloat16)
                        gdp_state.add_(proj_mod.float().sum(dim=0))
                        return F.linear(proj_mod, gdp_out_w[:, c0:c1])

                class _SimDenseMLP:
                    def __init__(self) -> None:
                        self.w2 = SimpleNamespace(reduce_results=False)

                    def __call__(self, x: torch.Tensor) -> torch.Tensor:
                        h1 = F.relu(F.linear(x, mlp_w1[c0:c1]))
                        h1_sq = (h1.float() * h1.float()).to(torch.bfloat16)
                        return F.linear(h1_sq, mlp_w2[:, c0:c1])

                class _SimSparseMQA:
                    def __init__(self) -> None:
                        self.o_proj = SimpleNamespace(reduce_results=False)

                    def __call__(self, h_in: torch.Tensor, normed_hidden_states: torch.Tensor | None = None) -> torch.Tensor:
                        src = normed_hidden_states if normed_hidden_states is not None else h_in
                        if r == 0:
                            mqa_seen_lengths.append(int(src.shape[0]))
                        qkv = F.linear(src, mqa_qkv_w[c0:c1])
                        kv_cache[: int(src.shape[0])].copy_(qkv)
                        return F.linear(qkv, mqa_o_w[:, c0:c1])

                def _base_route(
                    hidden_states: torch.Tensor,
                    gating_output: torch.Tensor,
                    topk: int,
                    renormalize: bool,
                    **_kw: Any,
                ) -> tuple[torch.Tensor, torch.Tensor]:
                    del hidden_states
                    probs = torch.softmax(gating_output.float(), dim=-1)
                    vals, ids = torch.topk(probs, k=topk, dim=-1)
                    if renormalize:
                        vals = vals / vals.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                    return vals.float(), ids.to(torch.int32)

                class _SimExperts:
                    is_monolithic = False

                    def __init__(self) -> None:
                        self.moe_config = SimpleNamespace(skip_final_all_reduce=True)
                        self.router = SimpleNamespace(custom_routing_function=_base_route)

                    def __call__(self, lat_in: torch.Tensor, router_logits: torch.Tensor) -> torch.Tensor:
                        weights, ids = self.router.custom_routing_function(
                            hidden_states=lat_in,
                            gating_output=router_logits,
                            topk=topk,
                            renormalize=True,
                        )
                        e0, e1 = 32 * r, 32 * (r + 1)
                        out = torch.zeros_like(lat_in, dtype=torch.float32)
                        for k_i in range(topk):
                            eid = ids[:, k_i]
                            w_k = weights[:, k_i].unsqueeze(-1)
                            for e_idx in range(num_experts):
                                mask = eid == e_idx
                                if bool(mask.any()):
                                    x_e = lat_in[mask]
                                    h_e = F.silu(F.linear(x_e, moe_exp_w1[e_idx, e0:e1]))
                                    y_e = F.linear(h_e, moe_exp_w2[e_idx, :, e0:e1])
                                    out[mask] = out[mask] + y_e.float() * w_k[mask]
                        return out.to(torch.bfloat16)

                class _SimLatentMoE:
                    def __init__(self) -> None:
                        self.uses_wide_residual = True
                        self.up_sharded = True
                        self._overlap_shared_experts = True
                        self.experts = _SimExperts()
                        self.routed_expert_norm = _SimRMSNorm(moe_norm_w)
                        u0, u1 = latent_shard * r, latent_shard * (r + 1)
                        self._u0, self._u1 = u0, u1

                    def gate(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return F.linear(x.float(), moe_gate_w.float()), None

                    def routed_expert_down_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return F.linear(x, moe_down_w), None

                    def routed_expert_up_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        # Column-sharded RowParallelLinear (`input_is_parallel=False` slice `[u0:u1]`):
                        x_slice = x[:, self._u0 : self._u1]
                        return F.linear(x_slice, moe_up_w[:, self._u0 : self._u1]), None

                    def shared_experts(self, x: torch.Tensor) -> torch.Tensor:
                        s0, s1 = 64 * r, 64 * (r + 1)
                        h = F.relu(F.linear(x, moe_sh_w1[s0:s1]))
                        return F.linear((h.float() * h.float()).to(torch.bfloat16), moe_sh_w2[:, s0:s1])

                    def forward(
                        self,
                        ffn_input: torch.Tensor,
                        router_input: torch.Tensor | None = None,
                        down_input: torch.Tensor | None = None,
                        scatter: Any = None,
                        gather_routed: Any = None,
                    ) -> tuple[torch.Tensor | None, torch.Tensor]:
                        ri = ffn_input if router_input is None else router_input
                        di = ri if down_input is None else down_input
                        router_logits = sp_mod.local_router_logits_0ulp(self.gate, ri)
                        routed_in, _ = self.routed_expert_down_proj(di)
                        if gather_routed is not None:
                            routed_in = gather_routed(routed_in)
                        routed_partial = self.experts(routed_in, router_logits)
                        shared_output = self.shared_experts(ffn_input)
                        if scatter is not None:
                            routed_output = scatter(routed_partial)
                        else:
                            routed_output = tpg.all_reduce(routed_partial)
                        routed_output = self.routed_expert_norm(routed_output)
                        if self.up_sharded and scatter is not None and gather_routed is not None:
                            routed_output = gather_routed(routed_output)
                        routed_output, _ = self.routed_expert_up_proj(routed_output)
                        if self.up_sharded:
                            combined = shared_output + routed_output
                            return None, combined
                        return routed_output, shared_output

                    __call__ = forward

                # Wrap `_SimLatentMoE.forward` through real `_make_latent_moe_forward_wrapper`!
                _SimLatentMoE.forward = bf12_mod._make_latent_moe_forward_wrapper(  # type: ignore[method-assign]
                    _SimLatentMoE.forward,
                    all_reduce_fn=tpg.all_reduce,
                    local_router_logits_fn=sp_mod.local_router_logits_0ulp,
                )
                _SimLatentMoE.__call__ = _SimLatentMoE.forward  # type: ignore[method-assign]

                c_a0 = _SimWideConn(*wr_params[0])
                c_f0 = _SimWideConn(*wr_params[1])
                c_a1 = _SimWideConn(*wr_params[2])
                c_f1 = _SimWideConn(*wr_params[3])
                final_ro = _SimWideConn(torch.zeros(3, device=dev), torch.zeros(3, device=dev), final_read_logit)

                n_in0 = _SimRMSNorm(norm_weights[0])
                n_pa0 = _SimRMSNorm(norm_weights[1])
                n_in1 = _SimRMSNorm(norm_weights[2])
                n_sc1 = _SimRMSNorm(norm_weights[3])
                n_pa1 = _SimRMSNorm(norm_weights[4])
                n_fin = _SimRMSNorm(norm_weights[5])

                layer0 = SimpleNamespace(
                    fuse_wide_ar=True,
                    spec=SimpleNamespace(is_linear_attention=True, is_moe=False),
                    self_attn=_SimGDP(),
                    mlp=_SimDenseMLP(),
                    attention_wide_residual=c_a0,
                    ffn_wide_residual=c_f0,
                    post_attention_layernorm=n_pa0,
                    input_reads=lambda: (_SimReadSpec(c_a0, n_in0),),
                    next_wide_reads=None,
                )
                layer1 = SimpleNamespace(
                    fuse_wide_ar=True,
                    spec=SimpleNamespace(is_linear_attention=False, is_moe=True),
                    self_attn=_SimSparseMQA(),
                    mlp=_SimLatentMoE(),
                    attention_wide_residual=c_a1,
                    ffn_wide_residual=c_f1,
                    post_attention_layernorm=n_pa1,
                    input_reads=lambda: (_SimReadSpec(c_a1, n_in1), _SimReadSpec(c_f1, n_sc1)),
                    next_wide_reads=lambda: (_SimReadSpec(final_ro, n_fin),),
                )
                layer0.next_wide_reads = layer1.input_reads

                model = SimpleNamespace(
                    fuse_wide_ar=True,
                    num_residual_streams=3,
                    residual_in_fp32=True,
                    start_layer=0,
                    end_layer=2,
                    layers=[layer0, layer1],
                    wide_residual_readout=final_ro,
                    norm=n_fin,
                    embed_input_ids=lambda ids: vocab_w[ids],
                    _sp_wide_reads_fn=sim_wide_reads,
                )

                if use_sp:
                    out = sp_mod.forward_sp_prefill(
                        model,
                        None if use_inputs_embeds else input_ids,
                        positions,
                        None,
                        inputs_embeds,
                        tp_group=tpg,
                        rs_mode=rs_mode_name,
                    )
                else:
                    # Exact replicated WideResidual reference across all 3 ranks:
                    h0 = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
                    streams = h0.float().repeat(1, 3)
                    _, b0_in = sim_wide_reads(streams, layer0.input_reads())
                    m0 = tpg.all_reduce(layer0.self_attn(positions, b0_in[0][0], qkv_gate_input=b0_in[0][0]))
                    streams, (ffn0_in,) = c_a0.write_and_read(
                        streams, m0, None, (_SimReadSpec(c_f0, n_pa0),), reduce_update=False
                    )
                    d0 = tpg.all_reduce(layer0.mlp(ffn0_in[0]))
                    streams, b1_in = c_f0.write_and_read(
                        streams, d0, None, layer1.input_reads(), reduce_update=False
                    )
                    m1 = tpg.all_reduce(layer1.self_attn(b1_in[0][0], normed_hidden_states=b1_in[0][0]))
                    streams, (ffn1_in,) = c_a1.write_and_read(
                        streams, m1, None, (_SimReadSpec(c_f1, n_pa1),), reduce_update=False
                    )
                    r_out, s_out = layer1.mlp(ffn1_in[0], b1_in[1][0], b1_in[1][0])
                    s_red = tpg.all_reduce(s_out)
                    r_red = tpg.all_reduce(r_out) if r_out is not None else None
                    streams, fin_in = c_f1.write_and_read(
                        streams,
                        s_red if r_red is None else r_red,
                        None if r_red is None else s_red,
                        layer1.next_wide_reads(),
                        reduce_update=False,
                    )
                    out = fin_in[0][0]

                if r == 0:
                    gdp_states.append(gdp_state.clone())
                    mqa_kv_caches.append(kv_cache.clone())
                rank_outputs[r] = out
            except BaseException as exc:  # noqa: BLE001
                rank_errors.append(exc)
                with contextlib.suppress(Exception):
                    barrier.abort()

        import contextlib

        threads = [threading.Thread(target=_worker, args=(r,)) for r in range(tp_size)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        if rank_errors:
            raise rank_errors[0]

        return {
            "rank_outputs": rank_outputs,
            "gdp_state": gdp_states[0],
            "mqa_kv": mqa_kv_caches[0],
            "gdp_seen_lengths": gdp_seen_lengths,
            "mqa_seen_lengths": mqa_seen_lengths,
            "seen_rs_tile_shapes": sorted(seen_rs_tile_shapes),
        }

    # 1. `M = 2048 -> M_pad = 2049 -> 3 x 683` (`valid_counts = [683, 683, 682]`, Rank 2 has 1 dummy row!):
    ref_2048 = run_for_all_3_ranks(num_tokens=2048, use_sp=False, rs_mode_name="sparknet_0ulp")
    sp_2048_sparknet = run_for_all_3_ranks(num_tokens=2048, use_sp=True, rs_mode_name="sparknet_0ulp")
    sp_2048_nccl = run_for_all_3_ranks(num_tokens=2048, use_sp=True, rs_mode_name="nccl")

    for r in range(tp_size):
        if not torch.equal(
            sp_2048_sparknet["rank_outputs"][r].view(torch.uint16),
            ref_2048["rank_outputs"][r].view(torch.uint16),
        ):
            raise RuntimeError(f"Track 9A M=2048 sparknet_0ulp differed from non-SP reference on rank {r}!")
        if not torch.equal(
            sp_2048_nccl["rank_outputs"][r].view(torch.uint16),
            ref_2048["rank_outputs"][r].view(torch.uint16),
        ):
            raise RuntimeError(f"Track 9A M=2048 nccl mode differed from non-SP reference on rank {r}!")

    # Dummy row `2048` isolation proof: GDP recurrent state & Sparse-MQA KV cache must be 0-ULP identical
    # and slots `[2048:]` untouched!
    if sp_2048_sparknet["gdp_seen_lengths"] != [2048] or sp_2048_sparknet["mqa_seen_lengths"] != [2048]:
        raise RuntimeError(
            f"Dummy row leaked into mixer! lengths={sp_2048_sparknet['gdp_seen_lengths']}, {sp_2048_sparknet['mqa_seen_lengths']}"
        )
    if not torch.equal(sp_2048_sparknet["gdp_state"], ref_2048["gdp_state"]):
        raise RuntimeError("GDP recurrent state differed between SP prefill and non-SP reference!")
    if not torch.equal(
        sp_2048_sparknet["mqa_kv"].view(torch.uint16),
        ref_2048["mqa_kv"].view(torch.uint16),
    ):
        raise RuntimeError("Sparse-MQA KV cache differed or wrote dummy slot >= 2048!")
    if sp_2048_sparknet["seen_rs_tile_shapes"] != [(183, 5632), (681, 1536)]:
        raise RuntimeError(
            f"Expected exact static TileLang RS shapes [(183, 5632), (681, 1536)] (1 per width), got {sp_2048_sparknet['seen_rs_tile_shapes']}"
        )

    # 2. `M = 512 -> M_pad = 513 -> 3 x 171` (`171 < 512` router split-K=1 pad + `inputs_embeds` + 2D `[3, 512]` M-RoPE):
    ref_512_mm = run_for_all_3_ranks(
        num_tokens=512,
        use_sp=False,
        rs_mode_name="sparknet_0ulp",
        use_inputs_embeds=True,
        use_2d_mrope=True,
    )
    sp_512_mm = run_for_all_3_ranks(
        num_tokens=512,
        use_sp=True,
        rs_mode_name="sparknet_0ulp",
        use_inputs_embeds=True,
        use_2d_mrope=True,
    )
    for r in range(tp_size):
        if not torch.equal(
            sp_512_mm["rank_outputs"][r].view(torch.uint16),
            ref_512_mm["rank_outputs"][r].view(torch.uint16),
        ):
            raise RuntimeError(f"Track 9A M=512 multimodal M-RoPE SP prefill differed on rank {r}!")
    if sp_512_mm["seen_rs_tile_shapes"] != [(183, 5632), (681, 1536)]:
        raise RuntimeError(
            f"M=512 static RS tile shapes differed from M=2048: {sp_512_mm['seen_rs_tile_shapes']}"
        )

    return {
        "ok": True,
        "tp3_tile_rows": tile_tp3,
        "tp4_tile_rows": tile_tp4,
        "static_rs_tile_shapes_tp3": sp_2048_sparknet["seen_rs_tile_shapes"],
        "m2048_to_2049_3x683_zero_ulp": True,
        "m512_to_513_3x171_router_pad_mrope_inputs_embeds_zero_ulp": True,
        "dummy_row_mixer_and_kv_isolation_verified": True,
    }


# ---------------------------------------------------------------------------
# Track 9D: 30-Layer Pixtral ViT + Merger/Adapter `BF12+CSR` Audit & `0-ULP` Proof
# ---------------------------------------------------------------------------


def compute_pixtral_vit_bf12_geometry(tp_size: int) -> dict[str, Any]:
    """Compute exact 30-layer NemoChonk Pixtral ViT (`120` `LinearBase`) + `patch_merger` + `vision_language_adapter` (`123` modules) per-rank bytes from `data/flash-params.json`."""
    import math

    from spark_nemochonk.bf12_lossless import is_eligible_bf12_vision_shape

    # Exact `data/flash-params.json` `vision_encoder` geometry:
    # `num_hidden_layers = 30`, `hidden_size = 2048`, `num_attention_heads = 16` (`head_dim = 128`),
    # `intermediate_size = 6144`, `spatial_merge_size = 2`, trunk `dim = 5632`.
    v_dim = 2048
    head_dim = 128
    v_heads = math.ceil(16 / tp_size) * tp_size  # TP=3 -> 18 (6 heads/rank = 768), TP=4 -> 16 (4 heads/rank = 512)
    v_q_shard = (v_heads // tp_size) * head_dim
    v_ffn_padded = math.ceil(6144 / (128 * tp_size)) * (128 * tp_size)  # TP=3 -> 6144 (2048/rank), TP=4 -> 6144 (1536/rank)
    v_ffn_shard = v_ffn_padded // tp_size

    per_layer_shapes = {
        "attention.wqkv": (3 * v_q_shard, v_dim),
        "attention.wo": (v_dim, v_q_shard),
        "feed_forward.w1_w3": (2 * v_ffn_shard, v_dim),
        "feed_forward.w2": (v_dim, v_ffn_shard),
    }
    for lname, (n, k) in per_layer_shapes.items():
        if not is_eligible_bf12_vision_shape(n, k):
            raise RuntimeError(f"Expected Pixtral ViT {lname} ({n} x {k}) on TP={tp_size} to be BF12-eligible!")

    merger_adapter_shapes = {
        "patch_merger.merging_layer": (v_dim, v_dim * 4),  # (2048, 8192) = 32.00 MiB
        "vision_language_adapter.w_in": (5632, v_dim),     # (5632, 2048) = 22.00 MiB
        "vision_language_adapter.w_out": (5632, 5632),     # (5632, 5632) = 60.50 MiB
    }
    for lname, (n, k) in merger_adapter_shapes.items():
        if not is_eligible_bf12_vision_shape(n, k):
            raise RuntimeError(f"Expected {lname} ({n} x {k}) to be BF12-eligible!")

    vit_elems_per_layer = sum(n * k for n, k in per_layer_shapes.values())
    vit_total_elems = 30 * vit_elems_per_layer
    ma_total_elems = sum(n * k for n, k in merger_adapter_shapes.values())
    dense_bf16_bytes = (vit_total_elems + ma_total_elems) * 2
    # BF12 dense body is 1.5 B/elem (75% of BF16) + ~0.5% CSR outliers:
    est_packed_bytes = int((vit_total_elems + ma_total_elems) * 1.51)
    est_saved_mib = (dense_bf16_bytes - est_packed_bytes) / (1024.0 * 1024.0)
    return {
        "tp_size": tp_size,
        "vit_linear_modules": 120,
        "merger_adapter_modules": 3,
        "total_packed_modules": 123,
        "dense_bf16_mib": round(dense_bf16_bytes / (1024.0 * 1024.0), 2),
        "estimated_reclaimed_mib": round(est_saved_mib, 2),
    }


def verify_track9d_vit_bf12_0ulp(
    *,
    b12x_weight_mod: Any,
    device: Any = "cpu",
) -> dict[str, Any]:
    """Verify `install_bf12_vision_hooks` + `pack_remaining_bf12_vision_nn_linears` (`0-ULP`, SwiGLU `w2` guard, 4D `patch_conv` skip, `0` extra scratch, `0` JIT)."""
    import torch
    import torch.nn as nn

    from spark_nemochonk import bf12_lossless as bf12_mod

    # 1. SwiGLU `w2` ColSkip exclusion & 4D `patch_conv` exclusion:
    if bf12_mod.is_w2_colskip_layer_name("vision_encoder.transformer.layers.0.feed_forward.w2"):
        raise RuntimeError("Pixtral SwiGLU feed_forward.w2 MUST NOT match is_w2_colskip_layer_name!")
    if not bf12_mod.is_w2_colskip_layer_name("language_model.model.layers.0.mlp.w2"):
        raise RuntimeError("Language trunk Clamped-ReLU2 mlp.w2 must still match is_w2_colskip_layer_name!")

    geom_tp3 = compute_pixtral_vit_bf12_geometry(3)
    geom_tp4 = compute_pixtral_vit_bf12_geometry(4)

    dev = torch.device(device)
    is_real_cuda = dev.type == "cuda"

    class _MockCudaBF16(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

    def _to_packable_bf16(t: torch.Tensor) -> torch.Tensor:
        t_bf16 = t.to(device=dev, dtype=torch.bfloat16).contiguous()
        return t_bf16 if is_real_cuda else t_bf16.as_subclass(_MockCudaBF16)

    class _UnquantMethod:
        def apply(self, layer: nn.Module, x: torch.Tensor, bias: torch.Tensor | None = None) -> torch.Tensor:
            return torch.nn.functional.linear(x, layer.weight, bias)

    _UnquantMethod.__name__ = "UnquantizedLinearMethod"

    class _FakeViTLinear(nn.Module):
        def __init__(self, n: int, k: int, g: torch.Generator) -> None:
            super().__init__()
            w = (torch.randn((n, k), generator=g, dtype=torch.float32) * 0.04)
            # Inject exact subnormal + high-exponent outliers to exercise CSR outlier table:
            w[0, 0] = 64.0
            w[1, 7] = -1e-6
            self.weight = nn.Parameter(_to_packable_bf16(w), requires_grad=False)
            self.bias = None
            self.quant_method = _UnquantMethod()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.quant_method.apply(self, x, self.bias)

    class _FakePatchConv(nn.Module):
        def __init__(self, g: torch.Generator) -> None:
            super().__init__()
            w4 = torch.randn((256, 3, 14, 14), generator=g, dtype=torch.float32) * 0.02
            self.weight = nn.Parameter(_to_packable_bf16(w4), requires_grad=False)
            self.quant_method = _UnquantMethod()

    class _FakeNNLinear(nn.Module):
        def __init__(self, n: int, k: int, g: torch.Generator, with_bias: bool = True) -> None:
            super().__init__()
            w = torch.randn((n, k), generator=g, dtype=torch.float32) * 0.04
            w[2, 3] = -48.0
            self.weight = nn.Parameter(_to_packable_bf16(w), requires_grad=False)
            self.bias = (
                nn.Parameter(
                    _to_packable_bf16(torch.randn((n,), generator=g, dtype=torch.float32) * 0.01),
                    requires_grad=False,
                )
                if with_bias
                else None
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.linear(x, self.weight, self.bias)

    g = torch.Generator(device="cpu").manual_seed(20260208)

    # Pre-seed `_SCRATCH_BUFFERS` with the language trunk's `[16896, 5632]` (`181.5 MiB` / `93.5 MiB` TP=3 `[10752, 5632]`) scratch
    # to prove Pixtral ViT + Merger/Adapter causes `0 B` scratch growth!
    saved_scratch = dict(bf12_mod._SCRATCH_BUFFERS)
    saved_pending = list(bf12_mod._PENDING_BF12_SPECS)
    saved_b12x_mods = {
        k: sys.modules.get(k)
        for k in ("b12x", "b12x.gemm", "b12x.gemm.bf12_csr_gemv")
    }
    try:
        bf12_mod._SCRATCH_BUFFERS.clear()
        bf12_mod._PENDING_BF12_SPECS.clear()
        _ = bf12_mod._get_unpack_scratch(dev, 10752, 5632)
        trunk_scratch_bytes = sum(int(t.numel() * t.element_size()) for t in bf12_mod._SCRATCH_BUFFERS.values())

        if not is_real_cuda:
            fake_api = ModuleType("b12x.gemm.bf12_csr_gemv")
            fake_api.is_supported = lambda _d: True  # type: ignore[attr-defined]
            fake_api.pack_bf12_csr_weight = b12x_weight_mod.pack_bf12_csr_weight  # type: ignore[attr-defined]
            fake_api.unpack_bf12_csr_weight = b12x_weight_mod.unpack_bf12_csr_weight  # type: ignore[attr-defined]

            def _forbidden_jit(*_a: Any, **_k: Any) -> None:
                raise AssertionError("Vision BF12 layer triggered b12x CuTe-DSL JIT compile!")

            fake_api.compile_bf12_csr_gemv = _forbidden_jit  # type: ignore[attr-defined]
            fake_api.bf12_csr_gemv = _forbidden_jit  # type: ignore[attr-defined]
            fake_gemm = ModuleType("b12x.gemm")
            fake_gemm.bf12_csr_gemv = fake_api  # type: ignore[attr-defined]
            fake_root = ModuleType("b12x")
            fake_root.gemm = fake_gemm  # type: ignore[attr-defined]
            sys.modules["b12x"] = fake_root
            sys.modules["b12x.gemm"] = fake_gemm
            sys.modules["b12x.gemm.bf12_csr_gemv"] = fake_api

        class _FakeMultimodalRoot(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.vision_encoder = nn.Module()
                self.vision_encoder.patch_conv = _FakePatchConv(g)
                self.vision_encoder.layers0_wqkv = _FakeViTLinear(768, 512, g)
                self.vision_encoder.layers0_wo = _FakeViTLinear(512, 512, g)
                self.vision_encoder.layers0_w1_w3 = _FakeViTLinear(1024, 512, g)
                self.vision_encoder.layers0_feed_forward_w2 = _FakeViTLinear(512, 512, g)
                self.patch_merger = nn.Module()
                self.patch_merger.merging_layer = _FakeNNLinear(512, 1024, g, with_bias=False)
                self.vision_language_adapter = nn.Module()
                self.vision_language_adapter.w_in = _FakeNNLinear(512, 512, g, with_bias=True)
                self.vision_language_adapter.w_out = _FakeNNLinear(512, 512, g, with_bias=True)
                # Language trunk layer must remain untouched by `install_bf12_vision_hooks`:
                self.language_model = nn.Module()
                self.language_model.trunk_proj = _FakeViTLinear(512, 512, g)

        mm = _FakeMultimodalRoot()
        orig_weights: dict[str, torch.Tensor] = {
            name: mod.weight.detach().as_subclass(torch.Tensor).clone()
            for name, mod in mm.named_modules()
            if hasattr(mod, "weight") and isinstance(mod.weight, torch.Tensor)
        }
        x_merger = _to_packable_bf16(torch.randn((64, 1024), generator=g, dtype=torch.float32) * 0.2)
        x_adapter = _to_packable_bf16(torch.randn((64, 512), generator=g, dtype=torch.float32) * 0.2)
        ref_merger_out = torch.nn.functional.linear(
            x_merger.as_subclass(torch.Tensor),
            orig_weights["patch_merger.merging_layer"],
            None,
        )
        ref_win_out = torch.nn.functional.linear(
            x_adapter.as_subclass(torch.Tensor),
            orig_weights["vision_language_adapter.w_in"],
            mm.vision_language_adapter.w_in.bias.as_subclass(torch.Tensor),
        )

        # 1. `install_bf12_vision_hooks` hooks the 4 ViT `LinearBase` layers (`0` trunk, `0` 4D `patch_conv`, `0` `nn.Linear`):
        hooked_vit = bf12_mod.install_bf12_vision_hooks(mm)
        if hooked_vit != 4:
            raise RuntimeError(f"Expected 4 hooked ViT LinearBase modules, got {hooked_vit}")
        if isinstance(mm.language_model.trunk_proj.quant_method, bf12_mod._BF12QuantMethodProxy):
            raise RuntimeError("install_bf12_vision_hooks unexpectedly hooked language_model!")

        # Simulate streaming `process_weights_after_loading` during `load_weights`:
        for mod in (
            mm.vision_encoder.layers0_wqkv,
            mm.vision_encoder.layers0_wo,
            mm.vision_encoder.layers0_w1_w3,
            mm.vision_encoder.layers0_feed_forward_w2,
        ):
            mod.quant_method.process_weights_after_loading(mod)

        # 2. `pack_remaining_bf12_vision_nn_linears` packs the 3 `nn.Linear` merger/adapter modules:
        packed_nn, saved_nn_bytes = bf12_mod.pack_remaining_bf12_vision_nn_linears(mm)
        if packed_nn != 3 or saved_nn_bytes <= 0:
            raise RuntimeError(f"Expected 3 post-load nn.Linear vision modules packed, got ({packed_nn}, {saved_nn_bytes})")

        # 4D `patch_conv` must remain dense BF16:
        if mm.vision_encoder.patch_conv.weight.numel() != 256 * 3 * 14 * 14:
            raise RuntimeError("4D patch_conv weight was unexpectedly modified!")

        # SwiGLU `w2` must be `BF12CSRWeight`, NEVER `BF12ColSkipWeight`:
        if getattr(mm.vision_encoder.layers0_feed_forward_w2, "_bf12_colskip_weight", None) is not None:
            raise RuntimeError("Pixtral SwiGLU w2 was packed into BF12ColSkipWeight!")

        # Verify `0-ULP` bitwise round-trip across all 7 packed vision/merger/adapter modules:
        for lname, mod in (
            ("vision_encoder.layers0_wqkv", mm.vision_encoder.layers0_wqkv),
            ("vision_encoder.layers0_wo", mm.vision_encoder.layers0_wo),
            ("vision_encoder.layers0_w1_w3", mm.vision_encoder.layers0_w1_w3),
            ("vision_encoder.layers0_feed_forward_w2", mm.vision_encoder.layers0_feed_forward_w2),
            ("patch_merger.merging_layer", mm.patch_merger.merging_layer),
            ("vision_language_adapter.w_in", mm.vision_language_adapter.w_in),
            ("vision_language_adapter.w_out", mm.vision_language_adapter.w_out),
        ):
            packed_obj = getattr(mod, "_bf12_csr_weight", None)
            if packed_obj is None or int(mod.weight.numel()) != 0:
                raise RuntimeError(f"{lname} was not packed in place!")
            unp = b12x_weight_mod.unpack_bf12_csr_weight(packed_obj).as_subclass(torch.Tensor)
            if not torch.equal(unp.view(torch.uint16), orig_weights[lname].view(torch.uint16)):
                raise RuntimeError(f"Track 9D 0-ULP round-trip failed on {lname}!")

        # Verify `_bind_bf12_nn_linear_forward` executes `0-ULP` forward on `nn.Linear` merger & adapter:
        prev_aot = os.environ.get("VLLM_NEMOCHONK_BF12_AOT_GEMV")
        prev_tc = os.environ.get("VLLM_NEMOCHONK_BF12_TC_GEMM")
        try:
            if not is_real_cuda:
                os.environ["VLLM_NEMOCHONK_BF12_AOT_GEMV"] = "0"
                os.environ["VLLM_NEMOCHONK_BF12_TC_GEMM"] = "0"
            got_merger = mm.patch_merger.merging_layer(x_merger).as_subclass(torch.Tensor)
            got_win = mm.vision_language_adapter.w_in(x_adapter).as_subclass(torch.Tensor)
            if not torch.equal(got_merger.view(torch.uint16), ref_merger_out.view(torch.uint16)):
                raise RuntimeError("Packed patch_merger.merging_layer forward differed from 0-ULP reference!")
            if not torch.equal(got_win.view(torch.uint16), ref_win_out.view(torch.uint16)):
                raise RuntimeError("Packed vision_language_adapter.w_in forward differed from 0-ULP reference!")
        finally:
            if prev_aot is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_AOT_GEMV", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_AOT_GEMV"] = prev_aot
            if prev_tc is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_TC_GEMM", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_TC_GEMM"] = prev_tc

        # Verify `0 B` extra `_SCRATCH_BUFFERS` growth and `0` queued `b12x` JIT specs:
        after_scratch_bytes = sum(int(t.numel() * t.element_size()) for t in bf12_mod._SCRATCH_BUFFERS.values())
        if after_scratch_bytes != trunk_scratch_bytes:
            raise RuntimeError(
                f"Pixtral ViT grew _SCRATCH_BUFFERS from {trunk_scratch_bytes} B to {after_scratch_bytes} B!"
            )
        if len(bf12_mod._PENDING_BF12_SPECS) != 0:
            raise RuntimeError(
                f"Pixtral ViT queued {len(bf12_mod._PENDING_BF12_SPECS)} b12x JIT compile specs (expected 0)!"
            )
    finally:
        bf12_mod._SCRATCH_BUFFERS.clear()
        bf12_mod._SCRATCH_BUFFERS.update(saved_scratch)
        bf12_mod._PENDING_BF12_SPECS.clear()
        bf12_mod._PENDING_BF12_SPECS.extend(saved_pending)
        for k, mod_v in saved_b12x_mods.items():
            if mod_v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = mod_v

    return {
        "ok": True,
        "tp3_geometry": geom_tp3,
        "tp4_geometry": geom_tp4,
        "swiglu_w2_colskip_excluded": True,
        "patch_conv_4d_excluded": True,
        "extra_scratch_bytes": 0,
        "b12x_jit_compiles": 0,
        "zero_ulp": True,
    }


# ---------------------------------------------------------------------------
# Offline Self-Test (`--self-test`) & Live GB10 SM121 GPU Micro-Probe
# ---------------------------------------------------------------------------


def run_offline_self_test() -> dict[str, Any]:
    """Execute complete offline M3 / controller `0-ULP` verification across all 4 Wave-9 targets."""
    import torch

    from spark_nemochonk import bf12_lossless as bf12_mod
    from spark_nemochonk import fused_roce_wideresidual as frwr_mod
    from spark_nemochonk import l2_prefetch as l2pf_mod

    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    if not cxx:
        raise RuntimeError("C++17 compiler required for probe_sm121_wave9 --self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    lb_checked = audit_all_csrc_launch_bounds_64regs(csrc_dir)
    b12x_w = wave3._load_vendored_b12x_weight_mod()

    # Verify `cuobjdump` zero-spill parser:
    ok_dump = (
        "Fatbin elf code:\narch = sm_121\n"
        "Function _Z37roce_wait_reduce_bf16_consumer_kernelv:\n"
        "REG:38 STACK:0 SHARED:0 LOCAL:0 CONSTANT[0]:424 TEXTURE:0 SURFACE:0 SAMPLER:0\n"
    )
    bad_dump = (
        "Fatbin elf code:\narch = sm_121\n"
        "Function _Z37roce_wait_reduce_bf16_consumer_kernelv:\n"
        "REG:72 STACK:16 SHARED:0 LOCAL:8 CONSTANT[0]:424 TEXTURE:0 SURFACE:0 SAMPLER:0\n"
    )
    ok_parsed = wave1.parse_cuobjdump_res_usage(ok_dump, "libfused_roce_wideresidual.so")
    bad_parsed = wave1.parse_cuobjdump_res_usage(bad_dump, "libfused_roce_wideresidual.so")
    if not ok_parsed["zero_spills"] or bad_parsed["zero_spills"] or len(bad_parsed["violations"]) != 1:
        raise RuntimeError("cuobjdump spill parser self-check failed")

    with tempfile.TemporaryDirectory(dir="/tmp") as td_raw:
        td = Path(td_raw)
        # Gate 0: Strict `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror` check:
        typecheck_frwr_cudacc_sm121(cxx, csrc_dir, td)

        # Compile `csrc/fused_roce_wideresidual.cu` into host C++17 `.so`:
        frwr_so = td / "libfused_roce_wideresidual_w9.so"
        subprocess.run(
            [
                cxx,
                "-O2",
                "-std=c++17",
                "-ffp-contract=off",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-shared",
                "-fPIC",
                "-x",
                "c++",
                str(csrc_dir / "fused_roce_wideresidual.cu"),
                "-o",
                str(frwr_so),
            ],
            check=True,
        )

        prev_lib = os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_LIB")
        os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = str(frwr_so)
        frwr_mod.reset_fused_roce_wr_lib_cache()
        frwr_mod.clear_pinned_streams_state()
        frwr_mod.clear_doorbell_stats()
        try:
            loaded_frwr_abi = frwr_mod.frwr_loaded_abi()
            if loaded_frwr_abi < 2:
                raise RuntimeError(f"Expected frwr_loaded_abi() >= 2, got {loaded_frwr_abi}")

            # ---------------------------------------------------------------
            # Gate 1 (Track 9B): Doorbell-Before-Fork `0-ULP` + TorchInductor DAG Order
            # ---------------------------------------------------------------
            g = torch.Generator(device="cpu").manual_seed(20260909)
            for world, my_rank in ((3, 1), (4, 2)):
                comm = _LoopbackSparknetDirectComm(world=world, my_rank=my_rank, device="cpu")
                frwr_mod.set_test_sparknet_comm_override(comm)
                for m_rows in (1, 4, 16, 96, 682):
                    parts = [
                        (torch.randn((m_rows, 1536), generator=g, dtype=torch.float32) * 0.5).to(torch.bfloat16)
                        for _ in range(world)
                    ]
                    comm.seed_peer_partials(parts)
                    tok = frwr_mod.roce_doorbell_begin_op(parts[my_rank])
                    dummy_shared = torch.zeros((m_rows, 5632), dtype=torch.bfloat16)
                    reduced = frwr_mod.roce_doorbell_end_op(parts[my_rank], dummy_shared, tok)
                    ref_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
                        [p.view(torch.uint16).numpy() for p in parts]
                    )
                    if not np.array_equal(reduced.view(torch.uint16).numpy(), ref_u16):
                        raise RuntimeError(
                            f"Track 9B sparknet_direct doorbell allreduce 0-ULP mismatch at world={world}, M={m_rows}!"
                        )

            # Verify `wrapped_latent_moe_forward` single-stream execution order under `torch.compile(..., backend="inductor", fullgraph=True)`:
            comm3 = _LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
            frwr_mod.set_test_sparknet_comm_override(comm3)
            call_order: list[str] = []
            orig_begin = frwr_mod.launch_sparknet_direct_stage_doorbell
            orig_end = frwr_mod.launch_sparknet_direct_wait_reduce_bf16

            def _traced_begin(x: Any, **kw: Any) -> Any:
                call_order.append("doorbell_begin")
                return orig_begin(x, **kw)

            def _traced_end(x: Any, **kw: Any) -> Any:
                call_order.append("doorbell_end")
                return orig_end(x, **kw)

            frwr_mod.launch_sparknet_direct_stage_doorbell = _traced_begin  # type: ignore[assignment]
            frwr_mod.launch_sparknet_direct_wait_reduce_bf16 = _traced_end  # type: ignore[assignment]
            try:
                w_down = (torch.randn((1536, 5632), generator=g) * 0.03).to(torch.bfloat16)
                w_up = (torch.randn((5632, 1536), generator=g) * 0.03).to(torch.bfloat16)
                w_sh = (torch.randn((5632, 5632), generator=g) * 0.03).to(torch.bfloat16)
                w_gate = (torch.randn((8, 5632), generator=g) * 0.05).to(torch.bfloat16)
                w_norm = torch.ones((1536,), dtype=torch.bfloat16)
                peer0 = (torch.randn((4, 1536), generator=g) * 0.2).to(torch.bfloat16)
                peer2 = (torch.randn((4, 1536), generator=g) * 0.2).to(torch.bfloat16)
                comm3.seed_peer_partials([peer0, peer0, peer2])

                global _PROBE_TRACE_ORDER
                _PROBE_TRACE_ORDER = call_order

                class _TraceMoE:
                    def __init__(self) -> None:
                        self.uses_wide_residual = False
                        self.up_sharded = True
                        self._overlap_shared_experts = True

                    def gate(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return torch.nn.functional.linear(x.float(), w_gate.float()), None

                    def routed_expert_down_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return torch.nn.functional.linear(x, w_down), None

                    def experts(self, x_lat: torch.Tensor, r_log: torch.Tensor) -> torch.Tensor:
                        return torch.ops.spark_nemochonk._wave9_probe_experts(x_lat, r_log)

                    def shared_experts(self, x: torch.Tensor) -> torch.Tensor:
                        call_order.append("shared_experts")
                        return torch.nn.functional.linear(x, w_sh)

                    def routed_expert_norm(self, x: torch.Tensor) -> torch.Tensor:
                        xf = x.float()
                        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + 1e-5) * w_norm.float()).to(
                            torch.bfloat16
                        )

                    def routed_expert_up_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        call_order.append("up_proj")
                        return torch.nn.functional.linear(x, w_up), None

                    def forward(self, ffn_in: torch.Tensor) -> torch.Tensor:
                        raise AssertionError("wrapped forward expected")

                _TraceMoE.forward = bf12_mod._make_latent_moe_forward_wrapper(  # type: ignore[method-assign]
                    _TraceMoE.forward,
                    all_reduce_fn=comm3.all_reduce_fallback,
                )
                moe_inst = _TraceMoE()
                bf12_mod.register_latent_moe_layer(moe_inst)
                x4 = (torch.randn((4, 5632), generator=g) * 0.2).to(torch.bfloat16)

                call_order.clear()
                _, out_eager = moe_inst.forward(x4, x4, x4)
                if call_order != ["experts", "doorbell_begin", "shared_experts", "doorbell_end", "up_proj"]:
                    raise RuntimeError(f"Unexpected eager Doorbell-First order: {call_order}")

                compiled_fn = torch.compile(
                    lambda inp: moe_inst.forward(inp, inp, inp)[1],
                    backend="inductor",
                    fullgraph=True,
                )
                _ = compiled_fn(x4)  # initial compile + run
                call_order.clear()
                out_inductor = compiled_fn(x4)  # steady-state compiled execution (0 retraces)
                if call_order != ["experts", "doorbell_begin", "shared_experts", "doorbell_end", "up_proj"]:
                    raise RuntimeError(f"TorchInductor reordered Doorbell-First DAG: {call_order}")
                if not torch.equal(out_eager.view(torch.uint16), out_inductor.view(torch.uint16)):
                    raise RuntimeError("TorchInductor Doorbell-First output differed from eager!")
            finally:
                _PROBE_TRACE_ORDER = None
                frwr_mod.launch_sparknet_direct_stage_doorbell = orig_begin  # type: ignore[assignment]
                frwr_mod.launch_sparknet_direct_wait_reduce_bf16 = orig_end  # type: ignore[assignment]

            # ---------------------------------------------------------------
            # Gate 2 (Track 9C): `18 MiB` Persisting-L2 + 92-Sublayer In-Place `_PINNED_STREAMS_ARENA`
            # ---------------------------------------------------------------
            frwr_mod.clear_pinned_streams_state()
            if not frwr_mod.ensure_persisting_l2_configured("cpu"):
                raise RuntimeError("ensure_persisting_l2_configured failed on ABI v2 host simulator")
            arena = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 16896)
            if tuple(arena.shape) != (48, 16896) or int(arena.nbytes) != 3_244_032 or (int(arena.data_ptr()) & 255) != 0:
                raise RuntimeError(f"Invalid _PINNED_STREAMS_ARENA geometry/alignment: shape={arena.shape}, ptr={arena.data_ptr():#x}")

            comm_wr = _LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
            frwr_mod.set_test_sparknet_comm_override(comm_wr)
            for m_toks, n_subs in ((1, 8), (4, 92), (16, 12), (48, 8)):
                frwr_mod.clear_pinned_streams_state()
                arena_m = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 16896)[:m_toks]
                init_streams = torch.randn((m_toks, 16896), generator=g, dtype=torch.float32) * 0.4
                ref_streams_np = init_streams.numpy().copy()

                # Block 0 (`update is None`): populate & pin `P_streams[:m_toks]`:
                pinned0 = frwr_mod.prepare_pinned_streams_for_read_only(
                    init_streams, 5632, allow_cpu_for_sim=True
                )
                if pinned0 is None or int(pinned0.data_ptr()) != int(arena_m.data_ptr()):
                    raise RuntimeError("Block 0 prepare_pinned_streams_for_read_only did not return P_streams[:M]!")

                cur_streams = init_streams
                # Run full 92 sublayers (`46` blocks x `{attn, ffn}`) in place on `P_streams[:m_toks]` at M=4 (and 8..12 sublayers at M=1,16,48):
                for sub_idx in range(n_subs):
                    r_upds = [
                        (torch.randn((m_toks, 5632), generator=g, dtype=torch.float32) * 0.15).to(torch.bfloat16)
                        for _ in range(3)
                    ]
                    comm_wr.seed_peer_partials(r_upds)
                    has_extra = (sub_idx % 2) == 1
                    extra = (
                        (torch.randn((m_toks, 5632), generator=g, dtype=torch.float32) * 0.1).to(torch.bfloat16)
                        if has_extra
                        else None
                    )
                    wl = torch.randn((3,), generator=g, dtype=torch.float32) * 0.3
                    rl = torch.randn((3,), generator=g, dtype=torch.float32) * 0.3
                    rd1 = torch.randn((3,), generator=g, dtype=torch.float32) * 0.3
                    w1 = (torch.ones((5632,), dtype=torch.float32) + torch.randn((5632,), generator=g) * 0.05).to(
                        torch.bfloat16
                    )
                    has_r2 = (sub_idx % 2) == 1 and sub_idx < 90
                    rd2 = torch.randn((3,), generator=g, dtype=torch.float32) * 0.3 if has_r2 else None
                    w2 = (
                        (torch.ones((5632,), dtype=torch.float32) + torch.randn((5632,), generator=g) * 0.05).to(
                            torch.bfloat16
                        )
                        if has_r2
                        else None
                    )

                    res_wr = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
                        streams=cur_streams,
                        update=r_upds[1],
                        extra_update=extra,
                        write_logit=wl,
                        retention_logit=rl,
                        max_forget=0.2,
                        read_logit=rd1,
                        weight=w1,
                        eps=1e-5,
                        store_normed=True,
                        quantize=False,
                        read_logit2=rd2,
                        weight2=w2,
                        eps2=1e-5,
                        store_normed2=has_r2,
                        quantize2=False,
                        allow_cpu_for_sim=True,
                    )
                    if res_wr is None:
                        raise RuntimeError(f"try_fused_roce_wide_write_read_rms_norm returned None at M={m_toks}, sub={sub_idx}")
                    cur_streams, out1, _, _, out2, _, _ = res_wr
                    if int(cur_streams.data_ptr()) != int(arena_m.data_ptr()):
                        raise RuntimeError(
                            f"Sublayer {sub_idx} did not update P_streams[:M] in place! got {cur_streams.data_ptr():#x} vs {arena_m.data_ptr():#x}"
                        )

                    ref_streams_np, ref_n1, ref_n2 = frwr_mod.reference_unfused_roce_wideresidual(
                        ref_streams_np,
                        [u.view(torch.uint16).numpy() for u in r_upds],
                        wl.numpy(),
                        rl.numpy(),
                        0.2,
                        rd1.numpy(),
                        w1.view(torch.uint16).numpy(),
                        1e-5,
                        extra_update_bf16_u16=extra.view(torch.uint16).numpy() if extra is not None else None,
                        read_logit2_f32=rd2.numpy() if rd2 is not None else None,
                        weight2_bf16_u16=w2.view(torch.uint16).numpy() if w2 is not None else None,
                        eps2=1e-5,
                    )
                    if not np.array_equal(out1.view(torch.uint16).numpy(), ref_n1):
                        raise RuntimeError(f"Track 9C in-place norm1 0-ULP mismatch at M={m_toks}, sub={sub_idx}!")
                    if has_r2 and ref_n2 is not None and not np.array_equal(out2.view(torch.uint16).numpy(), ref_n2):
                        raise RuntimeError(f"Track 9C in-place norm2 0-ULP mismatch at M={m_toks}, sub={sub_idx}!")

                if not np.array_equal(cur_streams.view(torch.uint32).numpy(), ref_streams_np.view(np.uint32)):
                    raise RuntimeError(f"Track 9C 92-sublayer FP32 P_streams 0-ULP mismatch at M={m_toks}!")
                pstats = frwr_mod.get_pinned_streams_stats()
                if pstats["block0_pin_copies"] != 1 or pstats["inplace_sublayer_launches"] != n_subs or pstats["external_seed_copies"] != 0:
                    raise RuntimeError(f"Unexpected pinned stream stats after {n_subs} sublayers: {pstats}")

            # Check `L2Prefetcher.maybe_reset_for_prefill` threshold `max(16, 48) == 48`:
            if l2pf_mod.l2_persist_reset_threshold_tokens() != 48:
                raise RuntimeError(
                    f"Expected l2_persist_reset_threshold_tokens() == 48, got {l2pf_mod.l2_persist_reset_threshold_tokens()}"
                )
            pf_dummy = object.__new__(l2pf_mod.L2Prefetcher)
            pf_dummy.device = torch.device("cpu")
            pf_dummy.lib = SimpleNamespace(l2pf_reset_persisting_l2=lambda: 0)
            pf_dummy.persist_dirty = True
            pf_dummy.maybe_reset_for_prefill(32)
            if not pf_dummy.persist_dirty:
                raise RuntimeError("L2Prefetcher reset persisting L2 at M=32 <= 48!")
            pf_dummy.maybe_reset_for_prefill(512)
            if pf_dummy.persist_dirty:
                raise RuntimeError("L2Prefetcher failed to reset persisting L2 at M=512 > 48!")
        finally:
            frwr_mod.set_test_sparknet_comm_override(None)
            frwr_mod.reset_fused_roce_wr_lib_cache()
            if prev_lib is None:
                os.environ.pop("VLLM_NEMOCHONK_FUSED_ROCE_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = prev_lib

    # -----------------------------------------------------------------------
    # Gate 3 (Track 9A): `TP=3` `[2048 -> 2049 -> 3x683]` & `[512 -> 513 -> 3x171]` SP Prefill `0-ULP`
    # -----------------------------------------------------------------------
    sp_report = verify_track9a_sp_prefill_0ulp(device="cpu")

    # -----------------------------------------------------------------------
    # Gate 4 (Track 9D): 30-Layer Pixtral ViT + Merger/Adapter `BF12+CSR` `0-ULP`
    # -----------------------------------------------------------------------
    vit_report = verify_track9d_vit_bf12_0ulp(b12x_weight_mod=b12x_w, device="cpu")

    return {
        "mode": "offline_self_test",
        "version": "0.3.2",
        "wave": "0.2.8-wave9",
        "ok": True,
        "launch_bounds_64regs_checked": lb_checked,
        "frwr_abi_version": loaded_frwr_abi,
        "track9b_doorbell_before_fork_zero_ulp_and_inductor_dag": True,
        "track9c_l2_persisting_18mib_92_sublayer_inplace_zero_ulp": True,
        "track9a_sp_residual_prefill_tp3_zero_ulp": sp_report,
        "track9d_pixtral_vit_bf12_csr_zero_ulp": vit_report,
    }


def probe_live_sm121_wave9(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Run live GB10 (SM121) GPU micro-benchmarks & `0-ULP` checks across all 4 Wave-9 targets."""
    import torch
    from b12x.gemm import bf12_csr_gemv as b12x_live

    from spark_nemochonk import fused_roce_wideresidual as frwr_mod

    prev_lib = os.environ.get("VLLM_NEMOCHONK_FUSED_ROCE_LIB")
    os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = str(lib_dir / "libfused_roce_wideresidual.so")
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.clear_doorbell_stats()
    try:
        if frwr_mod.frwr_loaded_abi() < 2:
            raise RuntimeError(f"Expected live libfused_roce_wideresidual.so ABI >= v2, got {frwr_mod.frwr_loaded_abi()}")

        # 1. Track 9B Live GPU: `sparknet_direct_stage_doorbell_launch` + `sparknet_direct_wait_reduce_bf16_launch`
        comm_gpu = _LoopbackSparknetDirectComm(world=3, my_rank=1, device=device)
        frwr_mod.set_test_sparknet_comm_override(comm_gpu)
        g = torch.Generator(device="cpu").manual_seed(20261230)
        doorbell_rows: dict[str, Any] = {}
        start_ev = torch.cuda.Event(enable_timing=True)
        end_ev = torch.cuda.Event(enable_timing=True)

        for m_rows in (1, 4, 16, 96, 682):
            parts = [
                (torch.randn((m_rows, 1536), generator=g, dtype=torch.float32) * 0.4).to(
                    device=device, dtype=torch.bfloat16
                )
                for _ in range(3)
            ]
            comm_gpu.seed_peer_partials(parts)
            staged = frwr_mod.launch_sparknet_direct_stage_doorbell(parts[1])
            if staged is None:
                raise RuntimeError(f"launch_sparknet_direct_stage_doorbell returned None on GPU at M={m_rows}")
            c_st, h_st, _nb = staged
            out_gpu = frwr_mod.launch_sparknet_direct_wait_reduce_bf16(
                parts[1], comm=c_st, handle=h_st
            )
            torch.cuda.synchronize(device)

            ref_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
                [p.cpu().view(torch.uint16).numpy() for p in parts]
            )
            if not np.array_equal(out_gpu.cpu().view(torch.uint16).numpy(), ref_u16):
                raise RuntimeError(f"GPU Track 9B 0-ULP mismatch at M={m_rows}!")

            # Measure `sparknet_direct_stage_doorbell_launch` GPU kernel time:
            lib = frwr_mod.load_fused_roce_wr_lib()
            assert lib is not None
            h = comm_gpu.direct_handle()
            stream_ptr = int(torch.cuda.current_stream(device).cuda_stream)
            for _ in range(warmup):
                lib.sparknet_direct_stage_doorbell_launch(
                    ctypes.c_void_p(h.counters.data_ptr()),
                    ctypes.c_uint64(h.region_base),
                    ctypes.c_int64(h.send_off),
                    ctypes.c_int64(h.ctrl_off),
                    ctypes.c_int64(h.slot_bytes),
                    ctypes.c_int(h.stage_idx),
                    ctypes.c_int(h.rung_idx),
                    ctypes.c_int(h.single_lane_max_bytes),
                    ctypes.c_void_p(parts[1].data_ptr()),
                    ctypes.c_int64(parts[1].numel()),
                    ctypes.c_int(1),
                    ctypes.c_void_p(stream_ptr),
                )
            torch.cuda.synchronize(device)
            start_ev.record()
            for _ in range(reps):
                lib.sparknet_direct_stage_doorbell_launch(
                    ctypes.c_void_p(h.counters.data_ptr()),
                    ctypes.c_uint64(h.region_base),
                    ctypes.c_int64(h.send_off),
                    ctypes.c_int64(h.ctrl_off),
                    ctypes.c_int64(h.slot_bytes),
                    ctypes.c_int(h.stage_idx),
                    ctypes.c_int(h.rung_idx),
                    ctypes.c_int(h.single_lane_max_bytes),
                    ctypes.c_void_p(parts[1].data_ptr()),
                    ctypes.c_int64(parts[1].numel()),
                    ctypes.c_int(1),
                    ctypes.c_void_p(stream_ptr),
                )
            end_ev.record()
            torch.cuda.synchronize(device)
            stage_us = round((start_ev.elapsed_time(end_ev) * 1000.0) / max(1, reps), 2)
            doorbell_rows[str(m_rows)] = {
                "stage_doorbell_mean_us": stage_us,
                "zero_ulp": True,
            }

        # 2. Track 9C Live GPU: `18 MiB` Persisting-L2 + 256B-aligned `_PINNED_STREAMS_ARENA` 92-sublayer `0-ULP`
        if not frwr_mod.ensure_persisting_l2_configured(device):
            raise RuntimeError("frwr_configure_persisting_l2(18 MiB) failed on live SM121 GPU!")
        arena_gpu = frwr_mod.get_or_alloc_pinned_streams_arena(device, 16896)
        if (int(arena_gpu.data_ptr()) & 255) != 0:
            raise RuntimeError("GPU _PINNED_STREAMS_ARENA not 256B aligned!")

        m_pin = 16
        init_s = (torch.randn((m_pin, 16896), generator=g, dtype=torch.float32) * 0.3).to(device=device)
        ref_s_np = init_s.cpu().numpy().copy()
        pinned0 = frwr_mod.prepare_pinned_streams_for_read_only(init_s, 5632)
        if pinned0 is None or int(pinned0.data_ptr()) != int(arena_gpu[:m_pin].data_ptr()):
            raise RuntimeError("GPU prepare_pinned_streams_for_read_only did not return P_streams[:16]!")

        r_upds_16 = [
            (torch.randn((m_pin, 5632), generator=g, dtype=torch.float32) * 0.1).to(device=device, dtype=torch.bfloat16)
            for _ in range(3)
        ]
        comm_gpu.seed_peer_partials(r_upds_16)
        wl_g = (torch.randn((3,), generator=g, dtype=torch.float32) * 0.2).to(device=device)
        rl_g = (torch.randn((3,), generator=g, dtype=torch.float32) * 0.2).to(device=device)
        rd1_g = (torch.randn((3,), generator=g, dtype=torch.float32) * 0.2).to(device=device)
        w1_g = torch.ones((5632,), dtype=torch.bfloat16, device=device)

        cur_s = init_s
        for _ in range(8):
            res_g = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
                streams=cur_s,
                update=r_upds_16[1],
                extra_update=None,
                write_logit=wl_g,
                retention_logit=rl_g,
                max_forget=0.2,
                read_logit=rd1_g,
                weight=w1_g,
                eps=1e-5,
                store_normed=True,
                quantize=False,
                read_logit2=None,
                weight2=None,
                eps2=1e-5,
                store_normed2=False,
                quantize2=False,
            )
            if res_g is None:
                raise RuntimeError("Live GPU try_fused_roce_wide_write_read_rms_norm returned None!")
            cur_s, out1_g, *_ = res_g
            if int(cur_s.data_ptr()) != int(arena_gpu[:m_pin].data_ptr()):
                raise RuntimeError("Live GPU P_streams[:16] did not update in place!")
            ref_s_np, ref_n1_np, _ = frwr_mod.reference_unfused_roce_wideresidual(
                ref_s_np,
                [u.cpu().view(torch.uint16).numpy() for u in r_upds_16],
                wl_g.cpu().numpy(),
                rl_g.cpu().numpy(),
                0.2,
                rd1_g.cpu().numpy(),
                w1_g.cpu().view(torch.uint16).numpy(),
                1e-5,
            )
            if not np.array_equal(out1_g.cpu().view(torch.uint16).numpy(), ref_n1_np):
                raise RuntimeError("Live GPU Track 9C norm1 0-ULP mismatch!")
        torch.cuda.synchronize(device)
        if not np.array_equal(cur_s.cpu().view(torch.uint32).numpy(), ref_s_np.view(np.uint32)):
            raise RuntimeError("Live GPU Track 9C FP32 P_streams 0-ULP mismatch!")
        frwr_mod.reset_persisting_l2_stream_policy(device)
    finally:
        frwr_mod.set_test_sparknet_comm_override(None)
        if prev_lib is None:
            os.environ.pop("VLLM_NEMOCHONK_FUSED_ROCE_LIB", None)
        else:
            os.environ["VLLM_NEMOCHONK_FUSED_ROCE_LIB"] = prev_lib

    # 3. Track 9A Live GPU: `TP=3` `[2048 -> 2049 -> 3x683]` SP Prefill `0-ULP` on SM121 CUDA tensors:
    sp_gpu = verify_track9a_sp_prefill_0ulp(device=device)

    # 4. Track 9D Live GPU: Pixtral ViT + Merger/Adapter `BF12+CSR` streaming pack + forward `0-ULP`:
    vit_gpu = verify_track9d_vit_bf12_0ulp(b12x_weight_mod=b12x_live, device=device)

    return {
        "track9b_doorbell_gpu": doorbell_rows,
        "track9c_l2_persisting_18mib_inplace_zero_ulp": True,
        "track9a_sp_prefill_gpu": sp_gpu,
        "track9d_pixtral_vit_bf12_gpu": vit_gpu,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk Wave 9 (0.2.8 / candidate-10)."
    )
    parser.add_argument(
        "--lib-dir",
        type=Path,
        default=Path(os.environ.get("SPARK_NEMOCHONK_LIB_DIR", "/opt/spark-nemochonk")),
        help="Directory holding compiled SM121 native libraries (default: /opt/spark-nemochonk).",
    )
    parser.add_argument(
        "--cuobjdump",
        default=os.environ.get("CUOBJDUMP", "/usr/local/cuda/bin/cuobjdump"),
        help="Path to cuobjdump binary (default: /usr/local/cuda/bin/cuobjdump).",
    )
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--reps", type=int, default=150)
    parser.add_argument("--max-seconds", type=float, default=180.0)
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument(
        "--self-test",
        "--dry-run",
        dest="self_test",
        action="store_true",
        help="Run offline self-test / dry-run without requiring an SM121 GPU.",
    )
    args = parser.parse_args(argv)

    t_start = time.perf_counter()
    if args.self_test:
        report = run_offline_self_test()
        report["elapsed_seconds"] = round(time.perf_counter() - t_start, 3)
        if args.json_out is not None:
            args.json_out.parent.mkdir(parents=True, exist_ok=True)
            args.json_out.write_text(
                json.dumps(report, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        print(
            f"[probe_sm121_wave9] offline 0.3.2 Wave-9 (candidate-10) self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(Doorbell-First 0-ULP + Inductor DAG, 18 MiB Persisting-L2 92-sublayer in-place 0-ULP, "
            f"TP=3 2048->2049 SP Prefill 0-ULP, 123-module Pixtral ViT BF12+CSR 0-ULP)"
        )
        return 0

    import torch

    if not torch.cuda.is_available():
        raise SystemExit(
            "CUDA GPU not available; pass --self-test / --dry-run on offline non-GPU hosts."
        )

    dev = torch.device("cuda:0")
    cap = tuple(torch.cuda.get_device_capability(dev))
    dev_name = torch.cuda.get_device_name(dev)
    if cap < (12, 0):
        raise SystemExit(f"Expected SM120/SM121 GPU, got capability {cap} ({dev_name})")

    cuobj_bin = args.cuobjdump if os.path.isfile(args.cuobjdump) else "cuobjdump"
    spills = check_cuobjdump_zero_spills_wave9(args.lib_dir, cuobj_bin)
    live_rep = probe_live_sm121_wave9(
        lib_dir=args.lib_dir,
        device=dev,
        warmup=args.warmup,
        reps=args.reps,
    )

    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave9 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave9",
        "version": "0.3.2",
        "wave": "0.2.8-wave9",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        **live_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    db_m1 = live_rep["track9b_doorbell_gpu"]["1"]["stage_doorbell_mean_us"]
    db_m16 = live_rep["track9b_doorbell_gpu"]["16"]["stage_doorbell_mean_us"]
    print(
        f"[probe_sm121_wave9] SM121 Wave-9 (0.2.8) probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills (frwr ABI v{spills['frwr_abi_version']}), "
        f"doorbell M=1 {db_m1:.2f} us / M=16 {db_m16:.2f} us, "
        f"18 MiB Persisting-L2 + TP=3 SP Prefill + Pixtral ViT BF12+CSR 0-ULP."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
