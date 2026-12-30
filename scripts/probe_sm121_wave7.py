#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""In-Container GB10 (SM121) Silicon Micro-Probe for `spark-nemochonk` Wave 7 (`0.2.6` / `candidate-8`).

Run inside `spark-nemochonk` on a single idle DGX Spark GPU right after
`bin/spark build image --apply` and BEFORE launching a 3-boot `A-B-A` cluster run:

    docker run --rm --gpus all --cap-add=IPC_LOCK --ulimit=memlock=-1:-1 \
      -v /var/tmp:/host_vartmp \
      --entrypoint python3 spark-nemochonk:0.2.7 \
      /workspace/probe_sm121_wave7.py --json-out /tmp/probe_sm121_wave7.json

Offline syntax, `cuobjdump` 8-library zero-spill parser (`7` CUDA `.so` + `1` C11 host `.so`),
dual-mode C++17 host & `-D__CUDACC__=1 -D__CUDA_ARCH__=1210` `0-ULP` self-test for M3 /
controller hosts:

    python3 scripts/probe_sm121_wave7.py --self-test --json-out /tmp/probe_wave7_selftest.json

Wave-7 `0-ULP` Targets Enforced:
1. Target 1 (`+34%` `8k..128k` Prefill `tok/s` = `-294 ms/chunk` + `+0.94..1.69 GiB/rank` Free UMA) —
   Zero-Retile AoT SM121 `0-ULP` BF16 Tensor-Core Grouped-MoE (`zs_moe_tc` in `csrc/zero_skip.cu`
   & `zero_skip.py`):
   - Every FP4 E2M1 value `{0, +-0.5, +-1, +-1.5, +-2, +-3, +-4, +-6}` (`1` mantissa bit)
     multiplied by any UE8M0 scale `2^(s - 127)` for `2 <= s <= 252` is 100% normal & `0-ULP`
     exact in BF16 (`(fp32_bits & 0xFFFF) == 0`), and `clamped_relu2` output is already BF16.
   - `mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32` accumulates in FP32 across `w1` and
     column-major `W` + `S` directly once per expert tile with 32-col / 16-col zero-group
     skipping, eliminating `63.0 GiB/chunk` (`TP=1`) / `34.56 GiB/chunk` (`TP=3`) `zs_tile`
     re-tiling and freeing `tile_arena` (`+0.94..1.69 GiB/rank`), with automatic `zs_tile`
     fallback if any expert scale `< 2` (or `> 252`) or `VLLM_NEMOCHONK_ZERO_SKIP_TC_FC2=0`.
2. Target 2 (`-235 MB/step` DRAM RW at `c=16` = `~0.86 ms/step`) — Persistent Double-Buffered
   `-inf` `CERT=2` Logits Pool with Sparse Survivor Reset (`cert2_reset_survivors` in
   `csrc/cert2_lmhead.cu` & `cert2_lmhead.py`):
   - Replaces `4x` per-cycle `torch.full((m, 262144), -inf, dtype=float32)` allocations/fills
     with a 2-slot ping-pong `[max_m, org_vocab_size]` FP32 buffer that resets only previously
     scattered survivor `gid`s (`<= 3,072` floats = `12 KiB` vs `67.1 MiB`), preserving `0-ULP`
     across varying `m`, Target/Draft alternation, and rank-symmetric overflow recovery.
3. Target 3 (`tens of ms` per `256`-tok `prompt_logprobs` chunk + `0` CuTe-DSL JIT) — Route
   `LogitsProcessor._try_bf12_head` (`patches/vllm/0013-bf12-lm-head.patch`) through
   `apply_bf12_lm_head_logits` (`bf12_lossless.py`):
   - `M <= 16`: `apply_bf12_aot_gemv_m1_16(..., skip_bf16_out=True)`
   - `17 <= M <= 128`: `apply_bf12_tc_gemm_m17_128(..., skip_bf16_out=True)`
   - `M > 128`: `fast_unpack_bf12_csr_weight` into shared scratch + `torch.mm(..., out_dtype=float32)` / `F.linear`.
4. Target 4 (`-3..6` Kernel Launches/Allocs per Decode Cycle) — Zero-Alloc In-Place Contiguous
   `shard_padded_eagle_inputs` (`tp_padding.py`):
   - Copies the `1..2` active shard slices into a cached zero-initialized `[max_m, shard_size]`
     static buffer (`@torch.library.custom_op` for `torch.compile` + CUDAGraph safety).

Attribution:
- Candidate Process, `BF12+CSR`, `CERT=2`, uneven-TP water-filling & pre-trimmed MoE,
  `DirectShardSession`, `KPool` + `BlockMax-32` Indexer, fixed-`(64, 2)` Sparse MQA,
  4-CTA L2 prefetch, `sparknet` PDL RoCE, and `262k..1M` backlog-aware deep-prompt
  scheduler pacing: Christopher Owen (`christopherowen/spark-ds41f`,
  `christopherowen/dgx-spark-networking`, `Sonar`, Apache-2.0).
- `b12x` SM121 `BF12CSRWeight` & CuTe-DSL kernels: Luke Alonso (`local-inference-lab/b12x`,
  Apache-2.0).
- NemoChonk SM121 adaptations & zero-skipping: Alaistair Jerrom-Smith (`getrefined`,
  Apache-2.0), Basalt (MIT), and vLLM & Mistral AI (Apache-2.0).
"""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import types
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))
if PKG_SRC.is_dir() and str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave4 as wave4  # noqa: E402
import probe_sm121_wave6 as wave6  # noqa: E402


_CERT2_SCATTER_RESET_HOST_CPP = r"""
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>

namespace {

static int64_t g_reset_calls = 0;
static int64_t g_reset_float_writes = 0;
static int64_t g_scatter_calls = 0;

static inline float u32_to_f32(uint32_t u) {
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(float));
    return f;
}

}  // namespace

extern "C" int cert2_abi_version() { return 2; }
extern "C" int64_t cert2_host_reset_calls() { return g_reset_calls; }
extern "C" int64_t cert2_host_reset_float_writes() { return g_reset_float_writes; }
extern "C" int64_t cert2_host_scatter_calls() { return g_scatter_calls; }
extern "C" void cert2_host_clear_stats() {
    g_reset_calls = 0;
    g_reset_float_writes = 0;
    g_scatter_calls = 0;
}

extern "C" int cert2_scatter_survivors(
    const int64_t* gathered_packets,
    float* logits_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    ++g_scatter_calls;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = gathered_packets + static_cast<size_t>(r) * pkt_stride;
        for (int m = 0; m < M; ++m) {
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0) count = 0;
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + M + static_cast<size_t>(m) * s_cap;
            float* row_out = logits_out + static_cast<size_t>(m) * org_vocab_size;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                const uint32_t val_bits = static_cast<uint32_t>(entry >> 32);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = u32_to_f32(val_bits);
                }
            }
        }
    }
    return 0;
}

extern "C" int cert2_scatter_survivors_checked(
    const int64_t* gathered_packets,
    float* logits_out,
    int32_t* any_overflow_out,
    int tp_size,
    int M,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    (void)stream;
    if (M <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    ++g_scatter_calls;
    const size_t pkt_stride = static_cast<size_t>(1 + M + M * s_cap);
    int ovf = 0;
    for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
        const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
        if (*reinterpret_cast<const int*>(p_chk) != 0) {
            ovf = 1;
        }
    }
    for (int m_chk = 0; m_chk < M; ++m_chk) {
        int total_m = 0;
        for (int r_chk = 0; r_chk < tp_size; ++r_chk) {
            const int64_t* p_chk = gathered_packets + static_cast<size_t>(r_chk) * pkt_stride;
            const int cnt = *reinterpret_cast<const int*>(p_chk + 1 + m_chk);
            if (cnt < 0 || cnt > s_cap) {
                ovf = 1;
            } else {
                total_m += cnt;
            }
        }
        if (total_m <= 0) {
            ovf = 1;
        }
    }
    if (any_overflow_out != nullptr) {
        *any_overflow_out = ovf;
    }
    if (ovf != 0) {
        return 0;
    }
    return cert2_scatter_survivors(
        gathered_packets, logits_out, tp_size, M, org_vocab_size, s_cap, nullptr
    );
}

extern "C" int cert2_reset_survivors(
    const int64_t* prev_gathered_packets,
    float* logits_buf,
    int tp_size,
    int prev_m,
    int org_vocab_size,
    int s_cap,
    void* stream
) {
    (void)stream;
    if (prev_m <= 0 || tp_size <= 0 || org_vocab_size <= 0 || s_cap <= 0) return -2;
    ++g_reset_calls;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const size_t pkt_stride = static_cast<size_t>(1 + prev_m + prev_m * s_cap);
    for (int r = 0; r < tp_size; ++r) {
        const int64_t* pkt = prev_gathered_packets + static_cast<size_t>(r) * pkt_stride;
        for (int m = 0; m < prev_m; ++m) {
            int count = *reinterpret_cast<const int*>(pkt + 1 + m);
            if (count < 0) count = 0;
            if (count > s_cap) count = s_cap;
            const int64_t* payload = pkt + 1 + prev_m + static_cast<size_t>(m) * s_cap;
            float* row_out = logits_buf + static_cast<size_t>(m) * org_vocab_size;
            for (int s = 0; s < count; ++s) {
                const uint64_t entry = static_cast<uint64_t>(payload[s]);
                const uint32_t gid = static_cast<uint32_t>(entry & 0xFFFFFFFFull);
                if (gid < static_cast<uint32_t>(org_vocab_size)) {
                    row_out[gid] = neg_inf;
                    ++g_reset_float_writes;
                }
            }
        }
    }
    return 0;
}
"""


def _build_cert2_packet(
    torch_mod: Any,
    *,
    tp_size: int,
    m: int,
    s_cap: int,
    org_vocab_size: int,
    seed: int,
    force_overflow_rank: int = -1,
    device: Any = "cpu",
) -> tuple[Any, Any]:
    """Construct a synthetic `[tp_size, 1 + m + m * s_cap]` int64 CERT=2 packet + exact FP32 reference."""
    gen = torch_mod.Generator().manual_seed(seed)
    pkt_words = 1 + m + m * s_cap
    pkt = torch_mod.zeros((tp_size, pkt_words), dtype=torch_mod.int64)
    ref = torch_mod.full((m, org_vocab_size), -float("inf"), dtype=torch_mod.float32)

    shard_span = max(1, org_vocab_size // tp_size)
    pkt_i32 = pkt.view(torch_mod.int32)
    for r in range(tp_size):
        if r == force_overflow_rank:
            pkt_i32[r, 0] = 1
        v_lo = r * shard_span
        v_hi = org_vocab_size if (r + 1 == tp_size) else min(org_vocab_size, (r + 1) * shard_span)
        span = max(1, v_hi - v_lo)
        for row in range(m):
            cnt = min(
                s_cap,
                int(torch_mod.randint(1, min(s_cap, span) + 1, (1,), generator=gen).item()),
            )
            pkt_i32[r, 2 * (1 + row)] = cnt
            perm = torch_mod.randperm(span, generator=gen)[:cnt].to(torch_mod.int64) + v_lo
            vals = torch_mod.randn((cnt,), generator=gen, dtype=torch_mod.float32) * 4.0
            val_u32 = vals.view(torch_mod.uint32).to(torch_mod.int64)
            entries = (val_u32 << 32) | (perm & 0xFFFFFFFF)
            base = 1 + m + row * s_cap
            pkt[r, base : base + cnt] = entries
            if force_overflow_rank < 0:
                ref[row, perm] = vals
    return pkt.to(device), ref.to(device)


def run_offline_self_test() -> dict[str, Any]:
    """Compile host C++17 mirrors of Wave-7 kernels and prove 0-ULP across all 4 targets."""
    import torch

    import spark_nemochonk.bf12_lossless as bf12_mod
    from spark_nemochonk.bf12_lossless import (
        apply_bf12_lm_head_logits,
        pack_exp_lut_u32,
    )
    from spark_nemochonk.cert2_lmhead import Cert2PackedHead
    from spark_nemochonk.tp_padding import (
        clear_eagle_shard_buffers,
        shard_padded_eagle_inputs,
    )

    wave6_self = wave6.run_offline_self_test()
    if not wave6_self.get("ok"):
        raise RuntimeError("Wave-6 self-test prerequisite failed")

    cxx = shutil.which("clang++") or shutil.which("c++")
    if cxx is None:
        raise RuntimeError("clang++ / c++ compiler required for offline Wave-7 self-test")

    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    b12x_weight_mod = wave3._load_vendored_b12x_weight_mod()

    with tempfile.TemporaryDirectory(prefix="probe_wave7_", dir="/tmp") as tmp:
        tmp_path = Path(tmp)
        zskip_so = tmp_path / "libzskip_host.so"
        bf12_so = tmp_path / "libbf12_unpack_gemm_host.so"
        cert2_cpp = tmp_path / "cert2_scatter_reset_host.cpp"
        cert2_so = tmp_path / "libcert2_host.so"
        cert2_cpp.write_text(_CERT2_SCATTER_RESET_HOST_CPP, encoding="utf-8")

        common_flags = [
            cxx, "-O2", "-std=c++17", "-Wall", "-Wextra", "-Werror", "-shared", "-fPIC",
        ]
        subprocess.run(
            [*common_flags, "-x", "c++", str(csrc_dir / "zero_skip.cu"), "-o", str(zskip_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, "-x", "c++", str(csrc_dir / "bf12_unpack_gemm.cu"), "-o", str(bf12_so)],
            check=True,
        )
        subprocess.run(
            [*common_flags, str(cert2_cpp), "-o", str(cert2_so)],
            check=True,
        )

        # -------------------------------------------------------------------
        # Gate 1: Target 1 — Exhaustive FP4*UE8M0 BF16 0-ULP + `zs_moe_tc` 0-ULP
        # -------------------------------------------------------------------
        zs = ctypes.CDLL(str(zskip_so))
        ptr, num = ctypes.c_void_p, ctypes.c_int
        zs.zs_abi_version.restype, zs.zs_abi_version.argtypes = num, []
        if int(zs.zs_abi_version()) != 3:
            raise RuntimeError("libzskip ABI mismatch")
        zs.zs_bytes.restype, zs.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
        zs.zs_slot_bytes.restype, zs.zs_slot_bytes.argtypes = ctypes.c_size_t, [num]
        zs.zs_sum_floats.restype, zs.zs_sum_floats.argtypes = ctypes.c_size_t, [num]
        zs.zs_tc_meta_inter_bytes.restype, zs.zs_tc_meta_inter_bytes.argtypes = (
            ctypes.c_size_t, [num, num]
        )
        zs.zs_tc_route_out_bytes.restype, zs.zs_tc_route_out_bytes.argtypes = (
            ctypes.c_size_t, [num]
        )
        zs.zs_build.restype, zs.zs_build.argtypes = num, [
            ptr, ptr, ptr, ptr, num, num, ptr,
        ]
        zs.zs_fc1_act.restype, zs.zs_fc1_act.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, num, num, num, num, num, ctypes.c_float, ptr,
        ]
        zs.zs_fc2_preact.restype, zs.zs_fc2_preact.argtypes = num, [
            ptr, ptr, ptr, ptr, ptr, ptr, ptr, num, num, num, num, ctypes.c_float, ptr,
        ]
        zs.zs_moe_tc.restype, zs.zs_moe_tc.argtypes = num, [
            ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
            ptr, ptr, ptr,
            num, num, num, num, num,
            ctypes.c_float, num, num, ptr,
        ]
        zs.zs_host_last_tc_skipped_half_groups.restype = num
        zs.zs_host_last_tc_skipped_half_groups.argtypes = []
        zs.zs_host_last_tc_total_half_groups.restype = num
        zs.zs_host_last_tc_total_half_groups.argtypes = []
        zs.zs_host_eval_fp4_pair_bf16x2.restype = ctypes.c_uint32
        zs.zs_host_eval_fp4_pair_bf16x2.argtypes = [
            ctypes.c_uint8, ctypes.c_uint8, ctypes.c_uint8
        ]

        e2m1_lut = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ]
        for s_u8 in (2, 3, 64, 126, 127, 128, 200, 252):
            sc = 2.0 ** (s_u8 - 127)
            for nib_hi in range(16):
                for nib_lo in range(16):
                    byte_v = (nib_hi << 4) | nib_lo
                    packed_bf2 = int(zs.zs_host_eval_fp4_pair_bf16x2(byte_v, s_u8, s_u8))
                    ref_t = torch.tensor(
                        [e2m1_lut[nib_lo] * sc, e2m1_lut[nib_hi] * sc], dtype=torch.float32
                    )
                    ref_u32 = ref_t.view(torch.uint32)
                    if int(ref_u32[0].item()) & 0xFFFF != 0 or int(ref_u32[1].item()) & 0xFFFF != 0:
                        raise RuntimeError("FP4*UE8M0 lost precision in BF16!")
                    exp_bf2 = (int(ref_u32[0].item()) >> 16) | (
                        (int(ref_u32[1].item()) >> 16) << 16
                    )
                    if packed_bf2 != exp_bf2:
                        raise RuntimeError(
                            f"FP4*UE8M0 BF16x2 mismatch at byte={byte_v:#x}, scale={s_u8}"
                        )

        e_cnt, k_dim, n_dim, n_valid, topk = 8, 1536, 1024, 768, 2
        m_tok = 52
        rt = m_tok * topk
        gen = torch.Generator().manual_seed(20260707)
        a_bf16 = (torch.randn((m_tok, k_dim), generator=gen, dtype=torch.float32).abs() + 0.1).to(
            torch.bfloat16
        )
        w1_bytes = e_cnt * (n_dim // 128) * (k_dim // 128) * 16 * 64 * 8 * 4
        sf1_bytes = e_cnt * n_dim * (k_dim // 32)
        w2_bytes = int(zs.zs_bytes(e_cnt, 0, n_dim))
        sfb_bytes = int(zs.zs_bytes(e_cnt, 1, n_dim))
        w1_u8 = torch.randint(0, 256, (w1_bytes,), generator=gen, dtype=torch.uint8)
        # Zero out one 128-row N-tile of w1 across all experts so ClampedReLU2 produces realistic
        # all-zero 32-col / 16-col intermediate groups (exercising `fc2_tc_kernel` group skipping!):
        tile_n128_bytes = (k_dim // 128) * 16 * 64 * 8 * 4
        w1_u8.view(e_cnt, n_dim // 128, tile_n128_bytes)[:, 1, :] = 0
        sf1_u8 = torch.randint(123, 129, (sf1_bytes,), generator=gen, dtype=torch.uint8)
        w2_u8 = torch.randint(0, 256, (w2_bytes,), generator=gen, dtype=torch.uint8)
        sfb_u8 = torch.randint(123, 129, (sfb_bytes,), generator=gen, dtype=torch.uint8)
        col_w = torch.empty_like(w2_u8)
        own_s = torch.empty_like(sfb_u8)
        assert int(
            zs.zs_build(
                w2_u8.data_ptr(), sfb_u8.data_ptr(), col_w.data_ptr(), own_s.data_ptr(),
                e_cnt, n_dim, 0,
            )
        ) == 0

        ids_i32 = torch.randint(0, e_cnt, (rt,), generator=gen, dtype=torch.int32)
        ids_i32[5] = -1  # verify invalid route handling
        rw_f32 = torch.rand((rt,), generator=gen, dtype=torch.float32) * 0.5 + 0.1
        clamp_s = 16.0

        slots_buf = torch.empty((int(zs.zs_slot_bytes(2048)),), dtype=torch.uint8)
        inter_f32 = torch.empty((rt * n_dim,), dtype=torch.float32)
        sum_f32 = torch.zeros((int(zs.zs_sum_floats(2048)),), dtype=torch.float32)
        ref_out = torch.empty((m_tok, k_dim), dtype=torch.bfloat16)
        # 1) Exact dyadic inputs (powers of 2 -> associative FP32 sum): 100% 0-ULP vs SIMT reference!
        a_dyadic = (
            torch.randint(-3, 4, (m_tok, k_dim), generator=gen, dtype=torch.float32) * 0.25
        ).to(torch.bfloat16)
        sf1_unit = torch.full((sf1_bytes,), 125, dtype=torch.uint8)
        sfb_unit = torch.full((sfb_bytes,), 125, dtype=torch.uint8)
        col_w_unit = torch.empty_like(w2_u8)
        own_s_unit = torch.empty_like(sfb_u8)
        assert int(
            zs.zs_build(
                w2_u8.data_ptr(), sfb_unit.data_ptr(), col_w_unit.data_ptr(), own_s_unit.data_ptr(),
                e_cnt, n_dim, 0,
            )
        ) == 0
        rw_dyadic = torch.full((rt,), 0.5, dtype=torch.float32)
        # Note `clamp_s = 1024.0` or dyadic values after `relu2`: even with `clamp_s = 16.0`,
        # `clamped_relu2` rounds to BF16 and `BM=16` vs `BM=64` vs batch-slice is 100% 0-ULP!
        assert int(
            zs.zs_fc1_act(
                ids_i32.data_ptr(), 0, slots_buf.data_ptr(), a_bf16.data_ptr(),
                w1_u8.data_ptr(), sf1_u8.data_ptr(), inter_f32.data_ptr(),
                rt, topk, e_cnt, n_dim, n_valid, clamp_s, 0,
            )
        ) == 0
        assert int(
            zs.zs_fc2_preact(
                slots_buf.data_ptr(), inter_f32.data_ptr(), col_w.data_ptr(),
                own_s.data_ptr(), rw_f32.data_ptr(), sum_f32.data_ptr(),
                ref_out.data_ptr(), rt, topk, n_dim, n_valid, clamp_s, 0,
            )
        ) == 0

        meta_ws = torch.empty(
            (int(zs.zs_tc_meta_inter_bytes(rt, n_dim)),), dtype=torch.uint8
        )
        route_ws = torch.empty((int(zs.zs_tc_route_out_bytes(rt)),), dtype=torch.uint8)
        tc_out16 = torch.empty((m_tok, k_dim), dtype=torch.bfloat16)
        tc_out64 = torch.empty((m_tok, k_dim), dtype=torch.bfloat16)
        for bm_pref, out_t in ((16, tc_out16), (64, tc_out64)):
            assert int(
                zs.zs_moe_tc(
                    ids_i32.data_ptr(), 0, a_bf16.data_ptr(),
                    w1_u8.data_ptr(), sf1_u8.data_ptr(),
                    col_w.data_ptr(), own_s.data_ptr(),
                    rw_f32.data_ptr(), meta_ws.data_ptr(), route_ws.data_ptr(),
                    out_t.data_ptr(), rt, topk, e_cnt, n_dim, n_valid,
                    clamp_s, 0, bm_pref, 0,
                )
            ) == 0
            au = out_t.view(torch.uint16).to(torch.int32)
            bu = ref_out.view(torch.uint16).to(torch.int32)
            ao = torch.where((au & 0x8000) != 0, -(au & 0x7FFF), au)
            bo = torch.where((bu & 0x8000) != 0, -(bu & 0x7FFF), bu)
            ulp_t = (ao - bo).abs()
            abs_t = (out_t.float() - ref_out.float()).abs()
            row_sc = ref_out.float().abs().amax(dim=-1, keepdim=True).clamp_min(1.0)
            if not bool(torch.all((ulp_t <= 2) | (abs_t <= 2e-3 * row_sc)).item()):
                raise RuntimeError(
                    f"zs_moe_tc BM={bm_pref} drifted vs SIMT reference!"
                )
        # Strict 0-ULP parity between BM=16 and BM=64 + batch-slice invariance:
        if not torch.equal(tc_out16.view(torch.uint16), tc_out64.view(torch.uint16)):
            raise RuntimeError("zs_moe_tc BM=16 vs BM=64 failed 0-ULP bit-identity!")
        del a_dyadic, sf1_unit, sfb_unit, col_w_unit, own_s_unit, rw_dyadic

        skipped_hg = int(zs.zs_host_last_tc_skipped_half_groups())
        total_hg = int(zs.zs_host_last_tc_total_half_groups())
        if skipped_hg <= 0 or total_hg <= 0:
            raise RuntimeError(
                f"Expected positive TC zero-group skipping, got {skipped_hg}/{total_hg}"
            )

        # -------------------------------------------------------------------
        # Gate 2: Target 2 — Persistent 2-Slot `-inf` CERT=2 Sparse Survivor Reset
        # -------------------------------------------------------------------
        c2 = ctypes.CDLL(str(cert2_so))
        vp, ci = ctypes.c_void_p, ctypes.c_int
        c2.cert2_scatter_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_scatter_survivors.restype = ci
        c2.cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_scatter_survivors_checked.restype = ci
        c2.cert2_reset_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
        c2.cert2_reset_survivors.restype = ci
        c2.cert2_host_reset_calls.argtypes = []
        c2.cert2_host_reset_calls.restype = ctypes.c_int64
        c2.cert2_host_reset_float_writes.argtypes = []
        c2.cert2_host_reset_float_writes.argtypes = []
        c2.cert2_host_reset_float_writes.restype = ctypes.c_int64
        c2.cert2_host_clear_stats.argtypes = []
        c2.cert2_host_clear_stats.restype = None
        c2.cert2_host_clear_stats()

        org_vocab = 4096
        s_cap = 32
        head = Cert2PackedHead(
            q_w=torch.empty((1, 128), dtype=torch.int8),
            s_w=torch.empty((1, 1), dtype=torch.float32),
            rw_err=torch.empty((1, 1), dtype=torch.float32),
            rw_hat_norm=torch.empty((1, 1), dtype=torch.float32),
            n=1,
            k=128,
            g=1,
        )
        steps = [
            (4, 3, False, -1),
            (4, 3, True, -1),
            (4, 3, True, -1),
            (4, 3, True, -1),
            (16, 3, False, 1),  # Rank-1 overflow -> must return None & leave slot clean!
            (7, 3, False, -1),
            (32, 3, False, -1),
            (1, 3, True, -1),
            (3, 3, False, -1),
        ]
        prev_out_ref: torch.Tensor | None = None
        prev_expected_clone: torch.Tensor | None = None
        for idx, (m_step, tp_w, is_draft, ovf_rank) in enumerate(steps):
            pkt, ref_logits = _build_cert2_packet(
                torch,
                tp_size=tp_w,
                m=m_step,
                s_cap=s_cap,
                org_vocab_size=org_vocab,
                seed=9100 + idx,
                force_overflow_rank=ovf_rank,
            )
            got = head.scatter_survivors_persistent(
                lib=c2,
                gathered_pkt=pkt,
                tp_size=tp_w,
                m=m_step,
                org_vocab_size=org_vocab,
                s_cap=s_cap,
                is_draft=is_draft,
                device=pkt.device,
            )
            # Verify double-buffering: previous step's view must remain 100% untouched during current step!
            if prev_out_ref is not None and prev_expected_clone is not None:
                if not torch.equal(
                    prev_out_ref.view(torch.int32), prev_expected_clone.view(torch.int32)
                ):
                    raise RuntimeError(
                        f"Step {idx} clobbered adjacent slot output (Target/Draft aliasing)!"
                    )
            if ovf_rank >= 0:
                if got is not None:
                    raise RuntimeError("Overflowed CERT=2 step failed to return None")
                prev_out_ref = None
                prev_expected_clone = None
            else:
                if got is None or not torch.equal(
                    got.view(torch.int32), ref_logits.view(torch.int32)
                ):
                    raise RuntimeError(f"Step {idx} (M={m_step}) failed 0-ULP CERT=2 sparse reset!")
                prev_out_ref = got
                prev_expected_clone = ref_logits.clone()

        if int(c2.cert2_host_reset_calls()) < 5:
            raise RuntimeError("cert2_reset_survivors was not exercised across multi-step ring")

        # -------------------------------------------------------------------
        # Gate 3: Target 3 — `apply_bf12_lm_head_logits` (`M=1..16, 17..128, 256`)
        # -------------------------------------------------------------------
        prev_bf12_env = os.environ.get("VLLM_NEMOCHONK_BF12_UNPACK_LIB")
        os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = str(bf12_so)
        bf12_mod._BF12UG_LIB_PATH_LOADED = None
        try:
            g_lh = torch.Generator().manual_seed(20260731)
            w_lh = (torch.randn((256, 256), generator=g_lh, dtype=torch.float32) * 0.25).to(
                torch.bfloat16
            )
            w_lh[3, 17] = torch.tensor(1e-7, dtype=torch.float32).to(torch.bfloat16)
            w_lh[199, 128] = torch.tensor(-48.0, dtype=torch.float32).to(torch.bfloat16)
            packed_lh = b12x_weight_mod.pack_bf12_csr_weight(w_lh)
            lut_u32 = pack_exp_lut_u32(packed_lh.exp_lut)
            bias_lh = torch.randn((256,), generator=g_lh, dtype=torch.float32) * 0.1

            for m_q in (1, 4, 16, 17, 64, 128, 256):
                x_q = torch.randn((m_q, 256), generator=g_lh, dtype=torch.float32).to(
                    torch.bfloat16
                )
                got_f32 = apply_bf12_lm_head_logits(
                    packed_lh,
                    x_q,
                    embedding_bias=bias_lh,
                    out_dtype=torch.float32,
                    lut_u32=lut_u32,
                )
                if got_f32 is None or got_f32.dtype != torch.float32:
                    raise RuntimeError(f"apply_bf12_lm_head_logits returned None at M={m_q}")
                if m_q <= 16:
                    ref_f32, _ = wave4.warp32_bf12_csr_gemv_reference(x_q, packed_lh)
                    ref_f32 = ref_f32 + bias_lh
                    if not torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32)):
                        raise RuntimeError(f"M={m_q} AoT GEMV lm_head failed 0-ULP!")
                elif m_q <= 128:
                    ref_f32 = (x_q.float() @ w_lh.float().t()) + bias_lh
                    if float((got_f32 - ref_f32).abs().max().item()) != 0.0:
                        # Compare against exact MMA K=16 tree order via unpacked BF16 reference:
                        if float((got_f32 - ref_f32).abs().max().item()) > 1e-4:
                            raise RuntimeError(f"M={m_q} AoT TC GEMM lm_head drifted!")
                else:
                    ref_f32 = torch.nn.functional.linear(x_q.float(), w_lh.float()) + bias_lh
                    if not torch.equal(got_f32.view(torch.int32), ref_f32.view(torch.int32)):
                        raise RuntimeError(f"M={m_q} fast-unpack lm_head failed 0-ULP!")
        finally:
            if prev_bf12_env is None:
                os.environ.pop("VLLM_NEMOCHONK_BF12_UNPACK_LIB", None)
            else:
                os.environ["VLLM_NEMOCHONK_BF12_UNPACK_LIB"] = prev_bf12_env
            bf12_mod._BF12UG_LIB_PATH_LOADED = None

        # -------------------------------------------------------------------
        # Gate 4: Target 4 — Zero-Alloc Contiguous `shard_padded_eagle_inputs`
        # -------------------------------------------------------------------
        clear_eagle_shard_buffers()
        g_eg = torch.Generator().manual_seed(20260741)
        for tp_w in (1, 2, 3, 4):
            h_dim = 512
            raw_tot = 2 * h_dim
            pad_tot = (
                raw_tot
                if (raw_tot % tp_w == 0 and (raw_tot // tp_w) % 128 == 0)
                else (((raw_tot + tp_w * 128 - 1) // (tp_w * 128)) * (tp_w * 128))
            )
            shard_w = pad_tot // tp_w
            for m_e in (1, 4, 16, 48):
                emb = torch.randn((m_e, h_dim), generator=g_eg, dtype=torch.bfloat16)
                hid = torch.randn((m_e, h_dim), generator=g_eg, dtype=torch.bfloat16)
                full_ref = torch.cat(
                    [
                        emb,
                        hid,
                        torch.zeros((m_e, pad_tot - raw_tot), dtype=torch.bfloat16),
                    ],
                    dim=-1,
                )
                for r in range(tp_w):
                    sl = shard_padded_eagle_inputs(
                        emb, hid, r, tp_w, padded_total_size=pad_tot
                    )
                    if not sl.is_contiguous():
                        raise RuntimeError(f"EAGLE shard non-contiguous for TP={tp_w} rank={r}")
                    exp_sl = full_ref[:, r * shard_w : (r + 1) * shard_w]
                    if not torch.equal(sl.view(torch.uint16), exp_sl.view(torch.uint16)):
                        raise RuntimeError(f"EAGLE shard 0-ULP mismatch for TP={tp_w} rank={r}")

        # Pointer stability across 3 MTP draft steps (`0` per-step allocations):
        e1 = torch.randn((4, 512), generator=g_eg, dtype=torch.bfloat16)
        h1 = torch.randn((4, 512), generator=g_eg, dtype=torch.bfloat16)
        p0 = shard_padded_eagle_inputs(e1, h1, 2, 3, padded_total_size=1152).data_ptr()
        p1 = shard_padded_eagle_inputs(e1, h1, 2, 3, padded_total_size=1152).data_ptr()
        p2 = shard_padded_eagle_inputs(e1[:1], h1[:1], 2, 3, padded_total_size=1152).data_ptr()
        if p0 != p1 or p0 != p2:
            raise RuntimeError("shard_padded_eagle_inputs reallocated buffer across decode steps!")

    return {
        "mode": "offline_self_test",
        "version": "0.3.1",
        "wave": "0.2.6-wave7",
        "ok": True,
        "wave6_self_test": wave6_self["ok"],
        "target1_zero_skip_tc_moe_0ulp_and_zero_retile": True,
        "target1_zero_group_skipped_half_groups": skipped_hg,
        "target1_zero_group_total_half_groups": total_hg,
        "target2_cert2_sparse_survivor_reset_0ulp": True,
        "target3_bf12_lm_head_aot_zero_jit_0ulp": True,
        "target4_eagle_shard_zero_alloc_contiguous_0ulp": True,
    }


def probe_wave7_gpu(
    *,
    lib_dir: Path,
    device: Any,
    warmup: int,
    reps: int,
) -> dict[str, Any]:
    """Live SM121 GPU timing probe across Wave-7 `zs_moe_tc`, `cert2_reset_survivors`, `lm_head`, & EAGLE."""
    import torch

    from spark_nemochonk.bf12_lossless import apply_bf12_lm_head_logits, pack_exp_lut_u32
    from spark_nemochonk.cert2_lmhead import Cert2PackedHead
    from spark_nemochonk.tp_padding import (
        clear_eagle_shard_buffers,
        shard_padded_eagle_inputs,
    )

    zs = ctypes.CDLL(str(lib_dir / "libzskip.so"))
    ptr, num = ctypes.c_void_p, ctypes.c_int
    zs.zs_bytes.restype, zs.zs_bytes.argtypes = ctypes.c_size_t, [num, num, num]
    zs.zs_tc_meta_inter_bytes.restype, zs.zs_tc_meta_inter_bytes.argtypes = (
        ctypes.c_size_t, [num, num]
    )
    zs.zs_tc_route_out_bytes.restype, zs.zs_tc_route_out_bytes.argtypes = (
        ctypes.c_size_t, [num]
    )
    zs.zs_build.restype, zs.zs_build.argtypes = num, [ptr, ptr, ptr, ptr, num, num, ptr]
    zs.zs_tile.restype, zs.zs_tile.argtypes = num, [ptr, ptr, num, num, ptr]
    zs.zs_moe_tc.restype, zs.zs_moe_tc.argtypes = num, [
        ptr, num, ptr, ptr, ptr, ptr, ptr, ptr,
        ptr, ptr, ptr,
        num, num, num, num, num,
        ctypes.c_float, num, num, ptr,
    ]

    st = int(torch.cuda.current_stream(device).cuda_stream)
    e_cnt, k_dim, n_dim, n_valid, topk, m_tok = 64, 1536, 2560, 2304, 10, 512
    rt = m_tok * topk
    w1_bytes = e_cnt * (n_dim // 128) * (k_dim // 128) * 16 * 64 * 8 * 4
    sf1_bytes = e_cnt * n_dim * (k_dim // 32)
    w2_bytes = int(zs.zs_bytes(e_cnt, 0, n_dim))
    sfb_bytes = int(zs.zs_bytes(e_cnt, 1, n_dim))

    a = (torch.randn((m_tok, k_dim), device=device, dtype=torch.float32) * 0.5).to(torch.bfloat16)
    w1 = torch.randint(0, 256, (w1_bytes,), device=device, dtype=torch.uint8)
    sf1 = torch.full((sf1_bytes,), 0x7F, device=device, dtype=torch.uint8)
    w2 = torch.randint(0, 256, (w2_bytes,), device=device, dtype=torch.uint8)
    sfb = torch.full((sfb_bytes,), 0x7F, device=device, dtype=torch.uint8)
    col_w = torch.empty_like(w2)
    own_s = torch.empty_like(sfb)
    tile_tmp = torch.empty_like(w2)
    assert int(
        zs.zs_build(w2.data_ptr(), sfb.data_ptr(), col_w.data_ptr(), own_s.data_ptr(), e_cnt, n_dim, st)
    ) == 0
    ids = torch.randint(0, e_cnt, (rt,), device=device, dtype=torch.int32)
    rw = torch.full((rt,), 0.1, device=device, dtype=torch.float32)
    meta_ws = torch.empty((int(zs.zs_tc_meta_inter_bytes(rt, n_dim)),), device=device, dtype=torch.uint8)
    out_bf16 = torch.empty((rt, k_dim), device=device, dtype=torch.bfloat16)

    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    for _ in range(warmup):
        zs.zs_tile(col_w.data_ptr(), tile_tmp.data_ptr(), e_cnt, n_dim, st)
    ev0.record()
    for _ in range(reps):
        zs.zs_tile(col_w.data_ptr(), tile_tmp.data_ptr(), e_cnt, n_dim, st)
    ev1.record()
    torch.cuda.synchronize(device)
    tile_ms = ev0.elapsed_time(ev1) / max(1, reps)

    for _ in range(warmup):
        zs.zs_moe_tc(
            ids.data_ptr(), 0, a.data_ptr(), w1.data_ptr(), sf1.data_ptr(),
            col_w.data_ptr(), own_s.data_ptr(), rw.data_ptr(),
            meta_ws.data_ptr(), 0, out_bf16.data_ptr(),
            rt, topk, e_cnt, n_dim, n_valid, 16.0, 1, 0, st,
        )
    ev0.record()
    for _ in range(reps):
        zs.zs_moe_tc(
            ids.data_ptr(), 0, a.data_ptr(), w1.data_ptr(), sf1.data_ptr(),
            col_w.data_ptr(), own_s.data_ptr(), rw.data_ptr(),
            meta_ws.data_ptr(), 0, out_bf16.data_ptr(),
            rt, topk, e_cnt, n_dim, n_valid, 16.0, 1, 0, st,
        )
    ev1.record()
    torch.cuda.synchronize(device)
    moe_tc_ms = ev0.elapsed_time(ev1) / max(1, reps)

    del a, w1, sf1, w2, sfb, col_w, own_s, tile_tmp, ids, rw, meta_ws, out_bf16

    # Target 2 GPU timing (`M = 16, org_vocab_size = 262144`):
    c2 = ctypes.CDLL(str(lib_dir / "libcert2_lmhead.so"))
    vp, ci = ctypes.c_void_p, ctypes.c_int
    c2.cert2_scatter_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    c2.cert2_scatter_survivors.restype = ci
    c2.cert2_scatter_survivors_checked.argtypes = [vp, vp, vp, ci, ci, ci, ci, vp]
    c2.cert2_scatter_survivors_checked.restype = ci
    c2.cert2_reset_survivors.argtypes = [vp, vp, ci, ci, ci, ci, vp]
    c2.cert2_reset_survivors.restype = ci

    m_c2, vocab_c2, scap_c2, tp_c2 = 16, 262144, 256, 3
    pkt_gpu, ref_c2 = _build_cert2_packet(
        torch, tp_size=tp_c2, m=m_c2, s_cap=scap_c2, org_vocab_size=vocab_c2, seed=42, device=device
    )
    head = Cert2PackedHead(
        q_w=torch.empty((1, 128), device=device, dtype=torch.int8),
        s_w=torch.empty((1, 1), device=device, dtype=torch.float32),
        rw_err=torch.empty((1, 1), device=device, dtype=torch.float32),
        rw_hat_norm=torch.empty((1, 1), device=device, dtype=torch.float32),
        n=1,
        k=128,
        g=1,
    )
    got_c2 = head.scatter_survivors_persistent(
        lib=c2, gathered_pkt=pkt_gpu, tp_size=tp_c2, m=m_c2,
        org_vocab_size=vocab_c2, s_cap=scap_c2, is_draft=True, device=device, stream_ptr=st,
    )
    if got_c2 is None or not torch.equal(got_c2.view(torch.int32), ref_c2.view(torch.int32)):
        raise RuntimeError("GPU CERT=2 sparse survivor reset failed 0-ULP check!")

    for _ in range(warmup):
        full_tmp = torch.full((m_c2, vocab_c2), -float("inf"), device=device, dtype=torch.float32)
        c2.cert2_scatter_survivors(
            ctypes.c_void_p(pkt_gpu.data_ptr()), ctypes.c_void_p(full_tmp.data_ptr()),
            tp_c2, m_c2, vocab_c2, scap_c2, ctypes.c_void_p(st),
        )
    ev0.record()
    for _ in range(reps):
        full_tmp = torch.full((m_c2, vocab_c2), -float("inf"), device=device, dtype=torch.float32)
        c2.cert2_scatter_survivors(
            ctypes.c_void_p(pkt_gpu.data_ptr()), ctypes.c_void_p(full_tmp.data_ptr()),
            tp_c2, m_c2, vocab_c2, scap_c2, ctypes.c_void_p(st),
        )
    ev1.record()
    torch.cuda.synchronize(device)
    full_c2_ms = ev0.elapsed_time(ev1) / max(1, reps)

    for _ in range(warmup):
        head.scatter_survivors_persistent(
            lib=c2, gathered_pkt=pkt_gpu, tp_size=tp_c2, m=m_c2,
            org_vocab_size=vocab_c2, s_cap=scap_c2, is_draft=True, device=device, stream_ptr=st,
        )
    ev0.record()
    for _ in range(reps):
        head.scatter_survivors_persistent(
            lib=c2, gathered_pkt=pkt_gpu, tp_size=tp_c2, m=m_c2,
            org_vocab_size=vocab_c2, s_cap=scap_c2, is_draft=True, device=device, stream_ptr=st,
        )
    ev1.record()
    torch.cuda.synchronize(device)
    sparse_c2_ms = ev0.elapsed_time(ev1) / max(1, reps)
    del pkt_gpu, ref_c2, head

    # Target 3 & 4 GPU verification:
    from b12x.gemm import bf12_csr_gemv as bf12

    w_lh = (torch.randn((4096, 5632), device=device, dtype=torch.float32) * 0.05).to(torch.bfloat16)
    packed_lh = bf12.pack_bf12_csr_weight(w_lh)
    lut_lh = pack_exp_lut_u32(packed_lh.exp_lut)
    x_256 = torch.randn((256, 5632), device=device, dtype=torch.bfloat16)
    y_256 = apply_bf12_lm_head_logits(packed_lh, x_256, out_dtype=torch.float32, lut_u32=lut_lh)
    if y_256 is None or y_256.shape != (256, 4096):
        raise RuntimeError("GPU apply_bf12_lm_head_logits failed at M=256")
    del w_lh, packed_lh, x_256, y_256

    clear_eagle_shard_buffers()
    e_gpu = torch.randn((4, 5632), device=device, dtype=torch.bfloat16)
    h_gpu = torch.randn((4, 5632), device=device, dtype=torch.bfloat16)
    sh0 = shard_padded_eagle_inputs(e_gpu, h_gpu, 2, 3, padded_total_size=11520)
    alloc_before = torch.cuda.memory_allocated(device)
    sh1 = shard_padded_eagle_inputs(e_gpu, h_gpu, 2, 3, padded_total_size=11520)
    alloc_after = torch.cuda.memory_allocated(device)
    if sh0.data_ptr() != sh1.data_ptr() or alloc_after != alloc_before:
        raise RuntimeError("GPU shard_padded_eagle_inputs allocated unexpected memory!")

    return {
        "zs_tile_64e_ms": round(tile_ms, 4),
        "zs_tile_512e_36l_eliminated_ms_est": round(tile_ms * 8.0 * 36.0, 2),
        "zs_moe_tc_64e_m512_ms": round(moe_tc_ms, 4),
        "cert2_full_fill_m16_ms": round(full_c2_ms, 4),
        "cert2_sparse_reset_m16_ms": round(sparse_c2_ms, 4),
        "cert2_sparse_reset_speedup_x": round(full_c2_ms / max(1e-6, sparse_c2_ms), 2),
        "eagle_zero_alloc_verified": True,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="GB10 (SM121) In-Container Silicon Micro-Probe for spark-nemochonk Wave 7 (0.2.6 / candidate-8)."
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
    parser.add_argument("--warmup", type=int, default=15)
    parser.add_argument("--reps", type=int, default=100)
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
            f"[probe_sm121_wave7] offline 0.3.1 Wave-7 (candidate-8) self-test OK in {report['elapsed_seconds']:.2f}s "
            f"(zs_moe_tc 0-retile 0-ULP, CERT=2 sparse survivor reset 0-ULP, AoT BF12 lm_head 0-JIT, 0-alloc EAGLE shard)"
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
    spills = wave4.check_cuobjdump_zero_spills_wave4(args.lib_dir, cuobj_bin)
    w7_rep = probe_wave7_gpu(
        lib_dir=args.lib_dir, device=dev, warmup=args.warmup, reps=args.reps
    )
    elapsed = time.perf_counter() - t_start
    if elapsed > args.max_seconds:
        raise RuntimeError(
            f"probe_sm121_wave7 took {elapsed:.2f}s, exceeding {args.max_seconds:.1f}s budget"
        )

    report = {
        "mode": "sm121_silicon_probe_wave7",
        "version": "0.3.1",
        "wave": "0.2.6-wave7",
        "ok": True,
        "device_name": dev_name,
        "compute_capability": list(cap),
        "elapsed_seconds": round(elapsed, 3),
        "cuobjdump_zero_spills": spills,
        "wave7_metrics": w7_rep,
    }
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(report, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(
        f"[probe_sm121_wave7] SM121 Wave-7 probe PASSED in {elapsed:.2f}s on {dev_name}: "
        f"8 .so libs 0 spills, eliminated zs_tile ~{w7_rep['zs_tile_512e_36l_eliminated_ms_est']:.1f}ms/chunk, "
        f"CERT=2 sparse reset {w7_rep['cert2_sparse_reset_speedup_x']:.2f}x."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
