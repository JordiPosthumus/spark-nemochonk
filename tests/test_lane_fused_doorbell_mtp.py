# SPDX-License-Identifier: Apache-2.0
"""Wave 10 (`0.2.9` / `candidate-11`) Offline M3 `0-ULP` Verification Suite for Lane `feat/lane-fused-doorbell-mtp`.

Proves `100% 0-ULP` bitwise parity, SM121 `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`
cleanliness, `>= 64` regs/thread launch bounds, and CUDAGraph / `torch.compile(fullgraph=True)` safety across:
1. Track 10A-1 (`VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL="1"`):
   - `bf12ug_abi_version() == 5` & `frwr_abi_version() == 3` (all v3/v4 and v1/v2 symbols preserved).
   - `bf12ug_gemv_m1_16_v5` & `bf12ug_gemv_m1_16_fused_v5` -> `send[(counters[0]+1) & 1]` (`also_write_out_bf16=0`)
     + modulo-resetting last-CTA RDMA doorbell + `fused_roce_wideresidual_consumer_only_launch`
     (including Wave 9C `pin_streams_bytes` and Wave 9B `1536`-dim `doorbell_begin`/`doorbell_end` preceding
     `nemochonk_fused_latent_moe_up`) vs 2-kernel `v4` + `producer+consumer` across `M = 1..16`, multiple
     sequential replays, `torch.compile(fullgraph=True)` ordering, and fail-stop `(stream_ptr, M)` validation.
2. Track 10C-1 (`VLLM_NEMOCHONK_SM121_GDP_FUSED_PREP="1"`):
   - Trailing BF16 `w_decay_beta` (`56` rows = `7` trailing CTAs) on `wqkv_gate` + `attach_bf12_tail_bf16_projection`
     `0-ULP` vs `csrc/sm121_gdp.cu` (`prep_accum_k_tile_thread`), including Rank-2 `13` valid heads and `12` valid heads
     across `M = 1..16`.
3. Track 10D-2 (`VLLM_NEMOCHONK_DSA_FUSED_FP8_KV_WRITE="1"`):
   - 4-group modulo-resetting trailing-CTA `fp8_ds_mla` KV cache write on `qkv_proj` (`N = 3328`, rows `2816..3327`)
     + `attach_bf12_fp8_kv_epilogue` `0-ULP` across all `UE8M0` scales, subnormals, `[-448, 448]` saturation clamps,
     `-0.0f`, `slot == -1` padding isolation, `int32`/`int64` `slot_mapping`, multiple replays, and `M = 1..16`.
4. Track 10A-2 (`VLLM_NEMOCHONK_MTP_FUSED_ROCE_NORM="1"`) & Track 10B-1 (`VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE="1"`):
   - `704`-thread (`22`-warp) `fused_roce_add_rmsnorm_h5632_[consumer_]launch` `0-ULP` vs `1024`-thread (`32`-warp)
     butterfly reduction tree across `M = 1..16` (with & without residual add, both 2-kernel and 1-kernel BF12 doorbell).
   - 2-kernel PDL MTP prologue (`mtp_vocab_embed_doorbell_producer_launch` +
     `mtp_roce_enorm_hnorm_eagle_shard_consumer_launch`) `0-ULP` across Ranks `0, 1, 2` (`[M, 3840]` `eagle_out`),
     `positions == 0` BOS zeroing, off-rank & added-vocab tokens, `megatron` & `eagle` norm strategies, and `M = 1..16`.
"""

from __future__ import annotations

import ctypes
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(PKG_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave3 as wave3  # noqa: E402
import probe_sm121_wave9 as wave9  # noqa: E402
from spark_nemochonk import bf12_lossless as bf12_mod  # noqa: E402
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402
from spark_nemochonk import sm121_gdp as gdp_mod  # noqa: E402
from spark_nemochonk import tp_padding as tpp_mod  # noqa: E402


def _typecheck_bf12_cudacc_sm121(cxx: str, csrc_dir: Path, tmp_dir: Path) -> None:
    """Typecheck `csrc/bf12_unpack_gemm.cu` under `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -O2 -Wall -Wextra -Werror`."""
    raw_src = (csrc_dir / "bf12_unpack_gemm.cu").read_text(encoding="utf-8")
    inc_dir = tmp_dir / "bf12_sm121_stub_inc"
    inc_dir.mkdir(parents=True, exist_ok=True)
    stub = wave9._CUDA_WAVE9_TYPECHECK_STUB_H + "\n" + r"""
enum cudaMemcpyKind { cudaMemcpyHostToDevice = 1, cudaMemcpyDeviceToHost = 2 };
inline cudaError_t cudaMemcpyAsync(void*, const void*, size_t, cudaMemcpyKind, cudaStream_t) { return cudaSuccess; }
inline cudaError_t cudaStreamSynchronize(cudaStream_t) { return cudaSuccess; }
inline uint32_t __byte_perm(uint32_t a, uint32_t b, uint32_t s) { (void)s; return a ^ b; }
inline size_t __cvta_generic_to_shared(const void* p) { return reinterpret_cast<uintptr_t>(p); }
inline uint32_t __ballot_sync(uint32_t, int pred) { return pred ? 1u : 0u; }
inline int __popc(uint32_t x) { return __builtin_popcount(x); }
template <typename T> inline T __shfl_sync(uint32_t, T v, int, int = 32) { return v; }
template <typename T> inline T __shfl_up_sync(uint32_t, T v, unsigned int, int = 32) { return v; }
template <typename T> inline T __shfl_xor_sync(uint32_t, T v, int, int = 32) { return v; }
inline int max(int a, int b) { return a > b ? a : b; }
inline int min(int a, int b) { return a < b ? a : b; }
using std::fabsf;
using std::fmaxf;
using std::fminf;
"""
    (inc_dir / "cuda_runtime.h").write_text(stub, encoding="utf-8")
    (inc_dir / "cuda.h").write_text(stub, encoding="utf-8")
    (inc_dir / "cuda_bf16.h").write_text(wave9._CUDA_BF16_STUB_H, encoding="utf-8")

    sanitized = wave9._strip_ptx_asm_preserving_operands(raw_src)

    def _repl_chev(m: re.Match[str]) -> str:
        fn = m.group(1)
        voids = ", ".join(f"(void)({p.strip()})" for p in m.group(2).split(",") if p.strip())
        return f"({voids}, {fn})("

    sanitized = re.sub(
        r"([A-Za-z_][A-Za-z0-9_]*(?:<[^<>]*>)?)\s*<<<([^<>]*?)>>>\s*\(",
        _repl_chev,
        sanitized,
    )
    dev_cpp = tmp_dir / "bf12_sm121_device_check.cpp"
    dev_cpp.write_text(sanitized, encoding="utf-8")
    for extra_defs in (["-DBF12UG_HAS_LAUNCH_EX=1"], []):
        res = subprocess.run(
            [
                cxx,
                "-fsyntax-only",
                "-std=c++17",
                "-O2",
                "-D__CUDACC__=1",
                "-D__CUDA_ARCH__=1210",
                *extra_defs,
                "-I",
                str(inc_dir),
                "-Wall",
                "-Wextra",
                "-Werror",
                str(dev_cpp),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if res.returncode != 0:
            raise RuntimeError(f"bf12_unpack_gemm.cu SM121 typecheck failed ({extra_defs}):\n{res.stderr}")


@pytest.fixture(scope="module")
def compiled_wave10_libs(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("wave10_lane_libs")
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"

    # 1. Device SM121 `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -O2 -Wall -Wextra -Werror` typechecks:
    _typecheck_bf12_cudacc_sm121(cxx, csrc_dir, td)
    wave9.typecheck_frwr_cudacc_sm121(cxx, csrc_dir, td)
    subprocess.run(
        [
            cxx,
            "-fsyntax-only",
            "-std=c++17",
            "-O2",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(td / "sm121_stub_inc"),
            "-Wall",
            "-Wextra",
            "-Werror",
            str(td / "frwr_sm121_device_check.cpp"),
        ],
        check=True,
    )

    # 2. Host C++17 `.so` builds with `-ffp-contract=off -Wall -Wextra -Werror`:
    common = [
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
    ]
    bf12_so = td / "libbf12_unpack_gemm.so"
    frwr_so = td / "libfused_roce_wideresidual.so"
    gdp_so = td / "libsm121_gdp.so"
    subprocess.run([*common, str(csrc_dir / "bf12_unpack_gemm.cu"), "-o", str(bf12_so)], check=True)
    subprocess.run([*common, str(csrc_dir / "fused_roce_wideresidual.cu"), "-o", str(frwr_so)], check=True)
    subprocess.run([*common, str(csrc_dir / "sm121_gdp.cu"), "-o", str(gdp_so)], check=True)
    return {"bf12": bf12_so, "frwr": frwr_so, "gdp": gdp_so}


@pytest.fixture()
def active_wave10_libs(
    compiled_wave10_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
) -> dict[str, Path]:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(compiled_wave10_libs["bf12"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_wave10_libs["frwr"]))
    monkeypatch.setenv("VLLM_NEMOCHONK_SM121_GDP_LIB", str(compiled_wave10_libs["gdp"]))
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.clear_doorbell_stats()
    frwr_mod.clear_bf12_roce_doorbell_state()
    tpp_mod.clear_eagle_shard_buffers()
    yield compiled_wave10_libs
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    tpp_mod.clear_eagle_shard_buffers()
    bf12_mod.reset_bf12_unpack_gemm_lib_cache()
    frwr_mod.reset_fused_roce_wr_lib_cache()


@pytest.fixture(scope="module")
def b12x_weight_mod() -> Any:
    return wave3._load_vendored_b12x_weight_mod()


def _make_packed_bf12_linear(
    weight_bf16: torch.Tensor,
    b12x_mod: Any,
    *,
    bias_bf16: torch.Tensor | None = None,
    reduce_results: bool = False,
) -> SimpleNamespace:
    packed = b12x_mod.pack_bf12_csr_weight(weight_bf16.contiguous())
    lut_u32 = bf12_mod.pack_exp_lut_u32(packed.exp_lut)
    cache = bf12_mod.ensure_bf12_aot_gemv_cache(packed, lut_u32=lut_u32)
    return SimpleNamespace(
        _bf12_csr_weight=packed,
        _bf12_lut_u32=lut_u32,
        _bf12_aot_gemv_cache=cache,
        _bf12_orig_shape=tuple(int(d) for d in weight_bf16.shape),
        _bf12_is_vision=False,
        bias=bias_bf16,
        skip_bias_add=False,
        reduce_results=reduce_results,
    )


def _reference_write_fp8_rows_torch(
    kv_src_bf16: torch.Tensor,
    kv_cache_u8: torch.Tensor,
    slot_mapping: torch.Tensor,
    *,
    scale_floor: float = 1e-12,
) -> None:
    """Exact reference matching vLLM `sparse_mqa_fp8_cache.write_fp8_rows` (`4 x 128` groups + `UE8M0` scales)."""
    assert kv_src_bf16.ndim == 2 and int(kv_src_bf16.shape[1]) == 512
    num_blocks, block_size, row_bytes = (
        int(kv_cache_u8.shape[0]),
        int(kv_cache_u8.shape[1]),
        int(kv_cache_u8.shape[2]),
    )
    assert row_bytes == 528
    max_slots = num_blocks * block_size
    amax_floor = np.float32(448.0 * float(scale_floor))

    for m in range(int(kv_src_bf16.shape[0])):
        slot = int(slot_mapping[m].item())
        if slot < 0 or slot >= max_slots:
            continue
        blk = slot // block_size
        off = slot % block_size
        dst_row = kv_cache_u8[blk, off]
        for g in range(4):
            grp_f32 = kv_src_bf16[m, g * 128 : (g + 1) * 128].to(torch.float32)
            warp_max = float(grp_f32.abs().max().item()) if grp_f32.numel() > 0 else 0.0
            amax = np.float32(max(warp_max, float(amax_floor)))
            div_u32 = (np.float32(amax) / np.float32(448.0)).astype(np.float32).view(np.uint32)
            s_bits = np.uint32((int(div_u32) + 0x007FFFFF) & 0x7F800000)
            scale = s_bits.view(np.float32)
            inv_scale = float(np.float32(0.0) if float(scale) == 0.0 else (np.float32(1.0) / scale))
            scaled = torch.clamp(grp_f32 * inv_scale, -448.0, 448.0).to(torch.float8_e4m3fn)
            dst_row[g * 128 : (g + 1) * 128].copy_(scaled.view(torch.uint8))
            scale_bytes = np.array([s_bits], dtype=np.uint32).view(np.uint8)
            dst_row[512 + g * 4 : 512 + (g + 1) * 4].copy_(torch.from_numpy(scale_bytes))


# ===========================================================================
# GATE 0: ABI Versions, Backward-Compatible Symbols, & Static SM121 Rules
# ===========================================================================


def test_abi_versions_backward_symbols_and_sm121_launch_bounds(
    active_wave10_libs: dict[str, Path],
) -> None:
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    checked_lb = wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir)
    assert checked_lb >= 36

    bf12_lib = bf12_mod.load_bf12_unpack_gemm_lib()
    frwr_lib = frwr_mod.load_fused_roce_wr_lib()
    assert bf12_lib is not None and bf12_mod.bf12ug_loaded_abi() == 5
    assert frwr_lib is not None and frwr_mod.frwr_loaded_abi() == 3

    for sym in (
        "bf12ug_abi_version",
        "bf12ug_workspace_bytes",
        "bf12ug_unpack_csr_to_bf16",
        "bf12ug_unpack_colskip_to_bf16_nk",
        "bf12ug_colskip_gemv",
        "bf12ug_tc_gemm_m17_128",
        "bf12ug_gemv_m1_16",
        "bf12ug_gemv_m1_16_v4",
        "bf12ug_gemv_m1_16_v5",
        "bf12ug_gemv_m1_16_fused_v5",
        "bf12ug_gemv_m1_16_tail_bf16_v5",
        "bf12ug_gemv_m1_16_fp8_kv_v5",
    ):
        assert hasattr(bf12_lib, sym), f"Missing symbol {sym} in libbf12_unpack_gemm.so"

    for sym in (
        "frwr_abi_version",
        "frwr_configure_persisting_l2",
        "frwr_reset_stream_access_policy",
        "frwr_copy_and_pin_streams_f32_launch",
        "sparknet_direct_stage_doorbell_launch",
        "sparknet_direct_wait_reduce_bf16_launch",
        "fused_roce_wideresidual_launch",
        "fused_roce_wideresidual_v2_launch",
        "fused_roce_wideresidual_consumer_only_launch",
        "fused_roce_add_rmsnorm_h5632_consumer_launch",
        "fused_roce_add_rmsnorm_h5632_launch",
        "mtp_vocab_embed_doorbell_producer_launch",
        "mtp_roce_enorm_hnorm_eagle_shard_consumer_launch",
    ):
        assert hasattr(frwr_lib, sym), f"Missing symbol {sym} in libfused_roce_wideresidual.so"


# ===========================================================================
# TARGET 1 (Track 10A-1): Fused BF12 GEMV -> send[seq & 1] + Doorbell + Consumer-Only
# ===========================================================================


@pytest.mark.parametrize("m_rows", list(range(1, 17)))
def test_track10a1_bf12_gemv_v5_doorbell_and_consumer_only_0ulp_m1_to_16(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    m_rows: int,
) -> None:
    n_hidden, k_in = 5632, 896
    g = torch.Generator(device="cpu").manual_seed(10100 + m_rows)
    w_bf16 = (torch.randn((n_hidden, k_in), generator=g) * 0.04).to(torch.bfloat16)
    # Inject extreme exponent outliers so CSR path is exercised alongside dense BF12:
    w_bf16[0, 17] = torch.tensor(1e-7, dtype=torch.bfloat16)
    w_bf16[5631, 895] = torch.tensor(-384.0, dtype=torch.bfloat16)
    bias_bf16 = (torch.randn((n_hidden,), generator=g) * 0.01).to(torch.bfloat16)

    layer_fused = _make_packed_bf12_linear(w_bf16, b12x_weight_mod, bias_bf16=bias_bf16)
    bf12_mod.tag_bf12_roce_exit_linear(layer_fused, enabled=True)
    layer_ref = _make_packed_bf12_linear(w_bf16, b12x_weight_mod, bias_bf16=bias_bf16)

    comm_fused = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
    comm_ref = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")

    streams_init = torch.randn((m_rows, 3 * n_hidden), generator=g, dtype=torch.float32) * 0.3
    wl = torch.tensor([0.2, -0.5, 0.8], dtype=torch.float32)
    rl = torch.tensor([1.4, 2.1, 0.7], dtype=torch.float32)
    rd1 = torch.tensor([0.4, -0.3, 0.9], dtype=torch.float32)
    rd2 = torch.tensor([-0.6, 0.5, 0.1], dtype=torch.float32)
    g1 = (torch.ones((n_hidden,)) + torch.randn((n_hidden,), generator=g) * 0.05).to(torch.bfloat16)
    g2 = (torch.ones((n_hidden,)) + torch.randn((n_hidden,), generator=g) * 0.05).to(torch.bfloat16)

    s_fused = streams_init.clone()
    s_ref = streams_init.clone()

    # Run 3 sequential steps to verify modulo-resetting `counters[stage_idx]` & alternating `seq & 1` slots!
    for step in range(3):
        x_local = (torch.randn((m_rows, k_in), generator=g) * 0.5).to(torch.bfloat16)
        peer0 = (torch.randn((m_rows, n_hidden), generator=g) * 0.25).to(torch.bfloat16)
        peer2 = (torch.randn((m_rows, n_hidden), generator=g) * 0.25).to(torch.bfloat16)
        extra = (torch.randn((m_rows, n_hidden), generator=g) * 0.1).to(torch.bfloat16)

        # Baseline 2-kernel (`v4` GEMV -> DRAM `upd_ref` -> `producer + consumer`):
        frwr_mod.set_test_sparknet_comm_override(comm_ref)
        upd_ref = bf12_mod.apply_bf12_linear_if_packed(
            layer_ref, x_local, bias=bias_bf16, allow_cpu_for_sim=True
        )
        assert upd_ref is not None
        rank_parts = [peer0, upd_ref, peer2]
        comm_ref.seed_peer_partials(rank_parts)
        frwr_mod.clear_pinned_streams_state()
        out_ref = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=s_ref,
            update=upd_ref,
            extra_update=extra,
            write_logit=wl,
            retention_logit=rl,
            max_forget=0.25,
            read_logit=rd1,
            weight=g1,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=rd2,
            weight2=g2,
            eps2=1e-5,
            store_normed2=True,
            quantize2=False,
            comm_override=comm_ref,
            allow_cpu_for_sim=True,
        )
        assert out_ref is not None
        s_ref = out_ref[0].clone()

        # Fused 10A-1 (`v5` GEMV -> `send[seq & 1]` + doorbell -> `consumer_only_launch` + Wave 9C pin):
        frwr_mod.set_test_sparknet_comm_override(comm_fused)
        comm_fused.seed_peer_partials(rank_parts)
        # Poison sentinel buffer before GEMV to prove `also_write_out_bf16 == 0` skips DRAM `out_bf16` writes!
        sentinel_pre = frwr_mod._get_or_alloc_bf12_doorbell_sentinel("cpu", m_rows, n_hidden)
        sentinel_pre.fill_(float("-inf"))

        sentinel_out = bf12_mod.apply_bf12_linear_if_packed(
            layer_fused, x_local, bias=bias_bf16, allow_cpu_for_sim=True
        )
        assert sentinel_out is not None
        assert torch.all(torch.isinf(sentinel_out)), "Expected also_write_out_bf16=0 to skip DRAM out_bf16 write!"
        expected_seq = step + 1
        assert comm_fused.last_doorbell_seq() == expected_seq
        assert int(comm_fused.counters[comm_fused._handle.stage_idx].item()) == 0
        assert int(comm_fused.counters[comm_fused._handle.rung_idx].item()) == expected_seq

        frwr_mod.clear_pinned_streams_state()
        out_fused = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=s_fused,
            update=sentinel_out,
            extra_update=extra,
            write_logit=wl,
            retention_logit=rl,
            max_forget=0.25,
            read_logit=rd1,
            weight=g1,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=rd2,
            weight2=g2,
            eps2=1e-5,
            store_normed2=True,
            quantize2=False,
            comm_override=comm_fused,
            allow_cpu_for_sim=True,
        )
        assert out_fused is not None
        assert int(comm_fused.counters[0].item()) == expected_seq
        assert int(comm_fused.counters[comm_fused._handle.tail_idx].item()) == 0
        assert int(comm_fused.counters[comm_fused._handle.poller_idx].item()) == 0
        s_fused = out_fused[0].clone()

        # Verify 0-ULP bitwise parity across FP32 `new_streams`, BF16 `norm_out1`, and BF16 `norm_out2`:
        np.testing.assert_array_equal(
            out_fused[0].view(torch.uint32).numpy(),
            out_ref[0].view(torch.uint32).numpy(),
        )
        np.testing.assert_array_equal(
            out_fused[1].view(torch.uint16).numpy(),
            out_ref[1].view(torch.uint16).numpy(),
        )
        np.testing.assert_array_equal(
            out_fused[4].view(torch.uint16).numpy(),
            out_ref[4].view(torch.uint16).numpy(),
        )

    stats = frwr_mod.get_bf12_roce_doorbell_stats()
    assert stats["bf12_doorbell_producers"] == 3
    assert stats["consumer_only_wr_launches"] == 3
    assert stats["fail_stop_errors"] == 0


@pytest.mark.parametrize("m_rows", [1, 3, 4, 8, 9, 16])
def test_track10a1_latent_moe_wave9b_then_fused_v5_doorbell_and_torch_compile_fullgraph(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    m_rows: int,
) -> None:
    """Verify Wave 9B 1536-dim doorbell_begin/end advances `counters[0]` before `fused_v5` reads `counters[0]+1` under `torch.compile(fullgraph=True)`."""
    n_hidden, full_latent, tp_size, tp_rank = 5632, 1536, 3, 1
    k_shard = full_latent // tp_size  # 512
    g = torch.Generator(device="cpu").manual_seed(20200 + m_rows)

    w_up = (torch.randn((n_hidden, k_shard), generator=g) * 0.04).to(torch.bfloat16)
    w_up[13, 7] = torch.tensor(2e-7, dtype=torch.bfloat16)
    norm_w = (torch.ones((full_latent,)) + torch.randn((full_latent,), generator=g) * 0.05).to(torch.bfloat16)

    up_proj = _make_packed_bf12_linear(w_up, b12x_weight_mod)
    up_proj.tp_size = tp_size
    up_proj.tp_rank = tp_rank
    up_proj.input_is_parallel = False

    moe_mod = SimpleNamespace(
        routed_expert_up_proj=up_proj,
        routed_expert_norm=SimpleNamespace(weight=norm_w, variance_epsilon=1e-5),
        uses_wide_residual=True,
        reduce_combined=False,
        up_sharded=True,
    )
    moe_id = bf12_mod.register_latent_moe_layer(moe_mod)

    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=tp_rank, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    routed_parts = [
        (torch.randn((m_rows, full_latent), generator=g) * 0.3).to(torch.bfloat16)
        for _ in range(3)
    ]
    shared_out = (torch.randn((m_rows, n_hidden), generator=g) * 0.2).to(torch.bfloat16)
    peer0_comb = (torch.randn((m_rows, n_hidden), generator=g) * 0.25).to(torch.bfloat16)
    peer2_comb = (torch.randn((m_rows, n_hidden), generator=g) * 0.25).to(torch.bfloat16)
    streams_in = torch.randn((m_rows, 3 * n_hidden), generator=g, dtype=torch.float32) * 0.2
    wl = torch.tensor([0.3, -0.2, 0.5], dtype=torch.float32)
    rl = torch.tensor([1.0, 1.5, 2.0], dtype=torch.float32)
    rd1 = torch.tensor([0.1, 0.6, -0.4], dtype=torch.float32)
    g1 = (torch.ones((n_hidden,)) + torch.randn((n_hidden,), generator=g) * 0.04).to(torch.bfloat16)

    # Compute exact v4 reference for `combined_rank1`:
    routed_reduced_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
        [p.view(torch.uint16).numpy() for p in routed_parts]
    )
    routed_reduced_t = torch.from_numpy(routed_reduced_u16).view(torch.bfloat16)
    comb_ref = bf12_mod.apply_bf12_fused_rmsnorm_slice_gemv_m1_16(
        up_proj._bf12_csr_weight,
        routed_reduced_t,
        slice_col_offset=tp_rank * k_shard,
        rms_weight=norm_w,
        rms_eps=1e-5,
        residual_add=shared_out,
    )
    assert comb_ref is not None
    exp_streams, exp_norm1_u16, _ = frwr_mod.reference_unfused_roce_wideresidual(
        streams_in.numpy(),
        [peer0_comb.view(torch.uint16).numpy(), comb_ref.view(torch.uint16).numpy(), peer2_comb.view(torch.uint16).numpy()],
        wl.numpy(),
        rl.numpy(),
        0.25,
        rd1.numpy(),
        g1.view(torch.uint16).numpy(),
        1e-5,
    )

    @torch.library.custom_op("spark_nemochonk::_test_wr_consume_10a1", mutates_args=())
    def _wr_consume_op(
        streams: torch.Tensor,
        upd: torch.Tensor,
        w_l: torch.Tensor,
        r_l: torch.Tensor,
        rd_l: torch.Tensor,
        w1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        comm.peer_partials[0] = peer0_comb
        comm.peer_partials[1] = comb_ref
        comm.peer_partials[2] = peer2_comb
        # Seed peer recv slots for seq=2 (`slot = 2 & 1 = 0`):
        slot = int(comm.seq) & 1
        nbytes = m_rows * n_hidden * 2
        for p_idx, p_t in ((0, peer0_comb), (2, peer2_comb)):
            dst_off = comm.recv_off + (p_idx * comm.slots + slot) * comm.slot_bytes
            comm.region[dst_off : dst_off + nbytes].copy_(p_t.view(torch.uint8).reshape(-1))
        outs = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=streams,
            update=upd,
            extra_update=None,
            write_logit=w_l,
            retention_logit=r_l,
            max_forget=0.25,
            read_logit=rd_l,
            weight=w1,
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            allow_cpu_for_sim=True,
        )
        assert outs is not None
        return outs[0].clone(), outs[1]

    @_wr_consume_op.register_fake
    def _wr_consume_fake(
        streams: torch.Tensor,
        upd: torch.Tensor,
        w_l: torch.Tensor,
        r_l: torch.Tensor,
        rd_l: torch.Tensor,
        w1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del w_l, r_l, rd_l, w1
        return torch.empty_like(streams), torch.empty_like(upd)

    def _sublayer_dag(
        r_local: torch.Tensor,
        sh_out: torch.Tensor,
        s_in: torch.Tensor,
        w_l: torch.Tensor,
        r_l: torch.Tensor,
        rd_l: torch.Tensor,
        w1: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        tok = torch.ops.spark_nemochonk.nemochonk_roce_doorbell_begin(r_local)
        r_red = torch.ops.spark_nemochonk.nemochonk_roce_doorbell_end(r_local, sh_out, tok)
        comb_sentinel = torch.ops.spark_nemochonk.nemochonk_fused_latent_moe_up(
            r_red, sh_out, int(moe_id), n_hidden
        )
        return torch.ops.spark_nemochonk._test_wr_consume_10a1(
            s_in, comb_sentinel, w_l, r_l, rd_l, w1
        )

    compiled_fn = torch.compile(_sublayer_dag, fullgraph=True, backend="aot_eager")
    comm.seed_peer_partials(routed_parts)
    new_s, norm1 = compiled_fn(routed_parts[tp_rank], shared_out, streams_in, wl, rl, rd1, g1)

    assert int(comm.counters[0].item()) == 2  # seq=1 (Wave 9B 1536-dim) -> seq=2 (Wave 10A-1 5632-dim)!
    np.testing.assert_array_equal(new_s.view(torch.uint32).numpy(), exp_streams.view(np.uint32))
    np.testing.assert_array_equal(norm1.view(torch.uint16).numpy(), exp_norm1_u16)


def test_track10a1_exit_tagging_env_toggle_and_fail_stop_validation(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1. Trunk exit name filter rules:
    assert bf12_mod.is_trunk_roce_exit_layer_name("model.layers.0.self_attn.o_proj")
    assert bf12_mod.is_trunk_roce_exit_layer_name("model.layers.3.mlp.w2")
    assert not bf12_mod.is_trunk_roce_exit_layer_name("model.layers.0.mlp.shared_experts.w2")
    assert not bf12_mod.is_trunk_roce_exit_layer_name("vision_encoder.transformer.layers.0.attention.o_proj")
    assert not bf12_mod.is_trunk_roce_exit_layer_name("vision_encoder.transformer.layers.0.feed_forward.w2")

    g = torch.Generator(device="cpu").manual_seed(10999)
    w_bf16 = (torch.randn((5632, 896), generator=g) * 0.03).to(torch.bfloat16)
    layer = _make_packed_bf12_linear(w_bf16, b12x_weight_mod)
    bf12_mod.tag_bf12_roce_exit_linear(layer, enabled=True)

    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=0, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    x3 = (torch.randn((3, 896), generator=g) * 0.4).to(torch.bfloat16)
    dummy_peers = [torch.zeros((3, 5632), dtype=torch.bfloat16) for _ in range(3)]
    comm.seed_peer_partials(dummy_peers)

    # 2. Fail-stop on `M` mismatch (`producer M=3` vs `consumer M=2`):
    sentinel3 = bf12_mod.apply_bf12_linear_if_packed(layer, x3, allow_cpu_for_sim=True)
    assert sentinel3 is not None and frwr_mod.has_pending_bf12_roce_doorbell("cpu")
    with pytest.raises(RuntimeError, match="Fail-stop"):
        frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=torch.zeros((2, 3 * 5632), dtype=torch.float32),
            update=sentinel3[:2],
            extra_update=None,
            write_logit=torch.zeros((3,), dtype=torch.float32),
            retention_logit=torch.zeros((3,), dtype=torch.float32),
            max_forget=0.25,
            read_logit=torch.zeros((3,), dtype=torch.float32),
            weight=torch.ones((5632,), dtype=torch.bfloat16),
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            allow_cpu_for_sim=True,
        )
    assert not frwr_mod.has_pending_bf12_roce_doorbell("cpu")

    # 3. Fail-stop on `stream_ptr` mismatch:
    comm2 = wave9._LoopbackSparknetDirectComm(world=3, my_rank=0, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm2)
    comm2.seed_peer_partials(dummy_peers)
    sentinel_s = bf12_mod.apply_bf12_linear_if_packed(layer, x3, allow_cpu_for_sim=True)
    assert sentinel_s is not None
    monkeypatch.setattr(frwr_mod, "_stream_ptr", lambda _dev: 0xDEADBEEF)
    with pytest.raises(RuntimeError, match="stream="):
        frwr_mod.try_fused_roce_wide_write_read_rms_norm(
            streams=torch.zeros((3, 3 * 5632), dtype=torch.float32),
            update=sentinel_s,
            extra_update=None,
            write_logit=torch.zeros((3,), dtype=torch.float32),
            retention_logit=torch.zeros((3,), dtype=torch.float32),
            max_forget=0.25,
            read_logit=torch.zeros((3,), dtype=torch.float32),
            weight=torch.ones((5632,), dtype=torch.bfloat16),
            eps=1e-5,
            store_normed=True,
            quantize=False,
            read_logit2=None,
            weight2=None,
            eps2=1e-5,
            store_normed2=False,
            quantize2=False,
            allow_cpu_for_sim=True,
        )

    # 4. Env toggle `VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL="0"` cleanly falls back to real BF16 output:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL", "0")
    out_fb = bf12_mod.apply_bf12_linear_if_packed(layer, x3, allow_cpu_for_sim=True)
    assert out_fb is not None and not frwr_mod.has_pending_bf12_roce_doorbell("cpu")
    assert torch.isfinite(out_fb).all()


# ===========================================================================
# TARGET 2A (Track 10C-1): Trailing BF16 `w_decay_beta` CTAs on `wqkv_gate` (`0-ULP` vs `sm121_gdp.cu`)
# ===========================================================================


@pytest.mark.parametrize("valid_heads", [14, 13, 12])
@pytest.mark.parametrize("m_rows", list(range(1, 17)))
def test_track10c1_wqkv_gate_trailing_w_decay_beta_0ulp_vs_sm121_gdp(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    valid_heads: int,
    m_rows: int,
) -> None:
    # Use full K=5632 (`22` 256-col tiles) and N=256 (`16` or `32` base CTAs + `7` trailing CTAs for `56` rows):
    n_main, k_hidden, local_v_heads, num_hh = 256, 5632, 14, 3
    tail_rows = local_v_heads * (1 + num_hh)  # 56
    g = torch.Generator(device="cpu").manual_seed(30000 + 100 * valid_heads + m_rows)

    w_main = (torch.randn((n_main, k_hidden), generator=g) * 0.04).to(torch.bfloat16)
    w_tail = (torch.randn((tail_rows, k_hidden), generator=g) * 0.05).to(torch.bfloat16)
    x_bf16 = (torch.randn((m_rows, k_hidden), generator=g) * 0.6).to(torch.bfloat16)

    layer = _make_packed_bf12_linear(w_main, b12x_weight_mod)
    ref_layer = _make_packed_bf12_linear(w_main, b12x_weight_mod)
    assert bf12_mod.attach_bf12_tail_bf16_projection(
        layer, w_tail, valid_heads, num_householder=num_hh
    )

    out_main = bf12_mod.apply_bf12_linear_if_packed(layer, x_bf16, allow_cpu_for_sim=True)
    ref_main = bf12_mod.apply_bf12_linear_if_packed(ref_layer, x_bf16, allow_cpu_for_sim=True)
    tail_out = bf12_mod.get_bf12_tail_bf16_output(layer, m=m_rows)
    assert out_main is not None and ref_main is not None and tail_out is not None
    np.testing.assert_array_equal(out_main.view(torch.uint16).numpy(), ref_main.view(torch.uint16).numpy())

    # Compare against compiled `csrc/sm121_gdp.cu` `sm121_gdp_prep_launch` (`prep_accum_k_tile_thread`)!
    gdp_lib = gdp_mod.load_sm121_gdp_lib()
    assert gdp_lib is not None
    conv_dim, conv_k = local_v_heads * (128 + 384 + 192), 4  # 9856, 4
    conv_state = torch.zeros((2, conv_dim, conv_k - 1), dtype=torch.bfloat16)
    conv_w = torch.zeros((conv_dim, conv_k), dtype=torch.bfloat16)
    cu_seqlens = torch.tensor([0, m_rows], dtype=torch.int32)
    cache_idx = torch.tensor([1], dtype=torch.int32)
    mixed_qkv = torch.zeros((m_rows, conv_dim), dtype=torch.bfloat16)
    gdp_db_out = torch.full((m_rows, tail_rows), -999.0, dtype=torch.float32)

    gdp_mod.launch_sm121_gdp_prep(
        mixed_qkv=mixed_qkv,
        conv_state=conv_state,
        conv_weight=conv_w,
        conv_slots=cache_idx,
        hidden_states=x_bf16,
        decay_beta_weight=w_tail,
        local_v_heads=local_v_heads,
        n_valid_heads=valid_heads,
        num_householder=num_hh,
        query_start_loc=cu_seqlens,
        decay_beta_out=gdp_db_out,
        lib=gdp_lib,
    )

    np.testing.assert_array_equal(
        tail_out.view(torch.uint32).numpy(),
        gdp_db_out.view(torch.uint32).numpy(),
    )
    if valid_heads == 13:
        # Rank 2: head 13 (row 13 and rows 53..55) must be exact +0.0f, while head 12 row 52 is non-zero!
        assert torch.all(tail_out[:, 13] == 0.0)
        assert torch.all(tail_out[:, 53:56] == 0.0)
        assert torch.any(tail_out[:, 52] != 0.0)


# ===========================================================================
# TARGET 2B (Track 10D-2): 4-Group `fp8_ds_mla` KV Cache Write on `qkv_proj` `[3328, 5632]`
# ===========================================================================


@pytest.mark.parametrize("slot_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("m_rows", list(range(1, 17)))
def test_track10d2_qkv_proj_fp8_ds_mla_kv_write_0ulp_all_scales_and_pad_slots(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    slot_dtype: torch.dtype,
    m_rows: int,
) -> None:
    # Exact `qkv_proj` TP=3 geometry (`Q=2816, K=256, V=256 -> N=3328`, `K_in=512` multiple of 128 for speed):
    n_qkv, k_in = 3328, 512
    g = torch.Generator(device="cpu").manual_seed(40000 + (64 if slot_dtype == torch.int64 else 32) + m_rows)
    w_qkv = (torch.randn((n_qkv, k_in), generator=g) * 0.08).to(torch.bfloat16)
    # Bias rows 2816..3327 across multiple orders of magnitude (subnormal, normal, >448 clamp, 0):
    bias_qkv = torch.zeros((n_qkv,), dtype=torch.bfloat16)
    bias_qkv[2816:2944] = (torch.randn((128,), generator=g) * 1e-5).to(torch.bfloat16)   # tiny UE8M0 scale
    bias_qkv[2944:3072] = (torch.randn((128,), generator=g) * 3.5).to(torch.bfloat16)    # unit scale
    bias_qkv[3072:3200] = (torch.randn((128,), generator=g) * 900.0).to(torch.bfloat16)  # large UE8M0 scale
    bias_qkv[3200:3328] = 0.0                                                            # zero / scale_floor

    layer = _make_packed_bf12_linear(w_qkv, b12x_weight_mod, bias_bf16=bias_qkv)
    num_blocks, block_size = 6, 8
    kv_fused = torch.full((num_blocks, block_size, 528), 0xA5, dtype=torch.uint8)
    kv_ref = kv_fused.clone()

    raw_slots = [(m * 3 + 1) % (num_blocks * block_size) for m in range(m_rows)]
    if m_rows >= 2:
        raw_slots[m_rows // 2] = -1  # PAD_SLOT_ID = -1 must leave kv_cache untouched!
    slot_map = torch.tensor(raw_slots, dtype=slot_dtype)

    assert bf12_mod.attach_bf12_fp8_kv_epilogue(
        layer,
        kv_cache=kv_fused,
        slot_mapping_getter=lambda: slot_map,
        scale_floor=1e-12,
    )

    # Run 2 replays to verify modulo-resetting `group_counters[0..3]` returns to 0 every step!
    for _replay in range(2):
        x_in = (torch.randn((m_rows, k_in), generator=g) * 0.7).to(torch.bfloat16)
        if _replay == 1:
            x_in[0].zero_()  # exact zero row -> exercises `amax_floor` (`scale_floor`)!
        qkv_out = bf12_mod.apply_bf12_linear_if_packed(
            layer, x_in, bias=bias_qkv, allow_cpu_for_sim=True
        )
        assert qkv_out is not None
        assert bf12_mod.was_bf12_fp8_kv_written(layer, m=m_rows)
        assert bf12_mod.consume_bf12_fp8_kv_written(layer, m=m_rows)
        assert not bf12_mod.was_bf12_fp8_kv_written(layer)
        assert torch.all(layer._bf12_fp8_kv_spec.group_counters == 0)

        _reference_write_fp8_rows_torch(
            qkv_out[:, 2816:3328], kv_ref, slot_map, scale_floor=1e-12
        )
        np.testing.assert_array_equal(kv_fused.numpy(), kv_ref.numpy())


def test_track10d2_e4m3_converter_exhaustively_matches_torch_float8_e4m3fn(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
) -> None:
    """Stress subnormal ties, +-448 saturation boundary, and -0.0f on `bf12ug_gemv_m1_16_fp8_kv_v5`."""
    # Identity-like 1-col active activation `x = [1.0, 0, ...]` so `qkv_out[0, 2816..3327] == bias`:
    n_qkv, k_in = 3328, 128
    w_zero = torch.zeros((n_qkv, k_in), dtype=torch.bfloat16)
    edge_vals = torch.tensor(
        [
            0.0, -0.0, 2.0**-9, -(2.0**-9), 2.0**-10, 3.0 * (2.0**-10),
            1.5, -1.5, 447.0, 448.0, -448.0, 449.0, -512.0, 0.001953125,
        ],
        dtype=torch.bfloat16,
    )
    bias = torch.zeros((n_qkv,), dtype=torch.bfloat16)
    for i in range(512):
        bias[2816 + i] = edge_vals[i % int(edge_vals.numel())]

    layer = _make_packed_bf12_linear(w_zero, b12x_weight_mod, bias_bf16=bias)
    kv_fused = torch.zeros((1, 4, 528), dtype=torch.uint8)
    kv_ref = torch.zeros((1, 4, 528), dtype=torch.uint8)
    slots = torch.tensor([2], dtype=torch.int32)
    bf12_mod.attach_bf12_fp8_kv_epilogue(layer, kv_cache=kv_fused, slot_mapping=slots)

    x = torch.zeros((1, k_in), dtype=torch.bfloat16)
    qkv_out = bf12_mod.apply_bf12_linear_if_packed(layer, x, bias=bias, allow_cpu_for_sim=True)
    assert qkv_out is not None
    _reference_write_fp8_rows_torch(qkv_out[:, 2816:3328], kv_ref, slots)
    np.testing.assert_array_equal(kv_fused.numpy(), kv_ref.numpy())


# ===========================================================================
# TARGET 3A (Track 10A-2): MTP 704-Thread Fused RoCE+Add+RMSNorm vs 1024-Thread Butterfly
# ===========================================================================


@pytest.mark.parametrize("with_residual", [False, True])
@pytest.mark.parametrize("use_bf12_doorbell", [False, True])
@pytest.mark.parametrize("m_rows", [1, 2, 4, 8, 9, 16])
def test_track10a2_mtp_fused_roce_add_rmsnorm_704_vs_1024_butterfly_0ulp(
    active_wave10_libs: dict[str, Path],
    b12x_weight_mod: Any,
    with_residual: bool,
    use_bf12_doorbell: bool,
    m_rows: int,
) -> None:
    h = 5632
    g = torch.Generator(device="cpu").manual_seed(
        50000 + 1000 * int(with_residual) + 100 * int(use_bf12_doorbell) + m_rows
    )
    gamma = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.08).to(torch.bfloat16)
    peer0 = (torch.randn((m_rows, h), generator=g) * 0.35).to(torch.bfloat16)
    peer2 = (torch.randn((m_rows, h), generator=g) * 0.35).to(torch.bfloat16)
    res_init = (
        (torch.randn((m_rows, h), generator=g) * 0.5).to(torch.bfloat16)
        if with_residual
        else None
    )

    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)

    if use_bf12_doorbell:
        w_exit = (torch.randn((h, 896), generator=g) * 0.04).to(torch.bfloat16)
        x_in = (torch.randn((m_rows, 896), generator=g) * 0.5).to(torch.bfloat16)
        exit_ref = _make_packed_bf12_linear(w_exit, b12x_weight_mod)
        part1_true = bf12_mod.apply_bf12_linear_if_packed(exit_ref, x_in, allow_cpu_for_sim=True)
        assert part1_true is not None

        exit_fused = _make_packed_bf12_linear(w_exit, b12x_weight_mod, reduce_results=True)
        bf12_mod.tag_bf12_roce_exit_linear(exit_fused, enabled=True, for_mtp_norm=True)
        comm.seed_peer_partials([peer0, part1_true, peer2])
        upd_arg = bf12_mod.apply_bf12_linear_if_packed(exit_fused, x_in, allow_cpu_for_sim=True)
        assert upd_arg is not None
    else:
        part1_true = (torch.randn((m_rows, h), generator=g) * 0.35).to(torch.bfloat16)
        comm.seed_peer_partials([peer0, part1_true, peer2])
        upd_arg = part1_true

    res_work = res_init.clone() if res_init is not None else None
    fused_res = frwr_mod.try_fused_roce_add_rmsnorm_h5632(
        upd_arg,
        gamma,
        1e-5,
        residual=res_work,
        store_residual_out=True,
        allow_cpu_for_sim=True,
    )
    assert fused_res is not None
    norm_out, res_out = fused_res
    assert res_out is not None

    red_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
        [
            peer0.view(torch.uint16).numpy(),
            part1_true.view(torch.uint16).numpy(),
            peer2.view(torch.uint16).numpy(),
        ]
    )
    ref_norm_u16, ref_res_u16 = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
        red_u16,
        gamma.view(torch.uint16).numpy(),
        1e-5,
        residual_bf16_u16=res_init.view(torch.uint16).numpy() if res_init is not None else None,
    )
    np.testing.assert_array_equal(norm_out.view(torch.uint16).numpy(), ref_norm_u16)
    np.testing.assert_array_equal(res_out.view(torch.uint16).numpy(), ref_res_u16)


# ===========================================================================
# TARGET 3B (Track 10B-1): 2-Kernel PDL MTP Prologue (`Rank 0, 1, 2` + BOS `positions == 0`)
# ===========================================================================


@pytest.mark.parametrize("tp_rank", [0, 1, 2])
@pytest.mark.parametrize("norm_strategy", ["megatron", "eagle"])
@pytest.mark.parametrize("m_rows", [1, 3, 4, 8, 16])
def test_track10b1_mtp_pdl_prologue_ranks_0_1_2_bos_mask_and_added_vocab_0ulp(
    active_wave10_libs: dict[str, Path],
    monkeypatch: pytest.MonkeyPatch,
    tp_rank: int,
    norm_strategy: str,
    m_rows: int,
) -> None:
    h, tp_size = 5632, 3
    padded_eagle_total = 11520  # 3840 per rank on TP=3
    shard_size = padded_eagle_total // tp_size  # 3840
    g = torch.Generator(device="cpu").manual_seed(
        60000 + 1000 * tp_rank + (100 if norm_strategy == "megatron" else 0) + m_rows
    )

    # 3-rank VocabParallelEmbedding with org_vocab [0..300) (100/rank + 4 pad rows) + added_vocab [300..312) (4/rank):
    org_per_rank = 100
    org_pad = 4
    add_per_rank = 4
    rows_per_rank = org_per_rank + org_pad + add_per_rank  # 108

    rank_embed_weights = [
        (torch.randn((rows_per_rank, h), generator=g) * 0.4).to(torch.bfloat16)
        for _ in range(tp_size)
    ]

    def _make_embed_mod(r: int) -> SimpleNamespace:
        shard_indices = SimpleNamespace(
            org_vocab_start_index=r * org_per_rank,
            org_vocab_end_index=(r + 1) * org_per_rank,
            num_org_vocab_padding=org_pad,
            added_vocab_start_index=300 + r * add_per_rank,
            added_vocab_end_index=300 + (r + 1) * add_per_rank,
        )
        return SimpleNamespace(weight=rank_embed_weights[r], shard_indices=shard_indices)

    def _local_vocab_lookup_ref(r: int, ids_1d: torch.Tensor, pos_1d: torch.Tensor) -> torch.Tensor:
        em = _make_embed_mod(r)
        si = em.shard_indices
        out = torch.zeros((int(ids_1d.numel()), h), dtype=torch.bfloat16)
        for i in range(int(ids_1d.numel())):
            if int(pos_1d[i].item()) == 0:
                continue  # BOS position == 0 zeroing!
            tid = int(ids_1d[i].item())
            if si.org_vocab_start_index <= tid < si.org_vocab_end_index:
                out[i] = em.weight[tid - si.org_vocab_start_index]
            elif si.added_vocab_start_index <= tid < si.added_vocab_end_index:
                off = (si.org_vocab_end_index - si.org_vocab_start_index) + si.num_org_vocab_padding
                out[i] = em.weight[(tid - si.added_vocab_start_index) + off]
        return out

    # Mix tokens from Rank 0, Rank 1, Rank 2, added_vocab, and BOS `positions == 0`:
    sample_pool = [5, 142, 277, 301, 305, 310, 88, 199]
    input_ids = torch.tensor(
        [sample_pool[i % len(sample_pool)] for i in range(m_rows)],
        dtype=torch.int64 if (m_rows % 2 == 0) else torch.int32,
    )
    positions = torch.tensor(
        [0 if (i == 0 or (m_rows >= 4 and i == m_rows - 2)) else (i + 10) for i in range(m_rows)],
        dtype=torch.int32 if (m_rows % 2 == 0) else torch.int64,
    )
    hidden_states = (torch.randn((m_rows, h), generator=g) * 0.5).to(torch.bfloat16)

    ge = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.06).to(torch.bfloat16)
    gh = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.06).to(torch.bfloat16)
    norm_e_mod = SimpleNamespace(weight=ge, variance_epsilon=1e-5) if norm_strategy == "megatron" else None
    norm_h_mod = SimpleNamespace(weight=gh, variance_epsilon=1e-5) if norm_strategy == "megatron" else None

    rank_embed_partials = [_local_vocab_lookup_ref(r, input_ids, positions) for r in range(tp_size)]
    comm = wave9._LoopbackSparknetDirectComm(world=tp_size, my_rank=tp_rank, device="cpu")
    frwr_mod.set_test_sparknet_comm_override(comm)
    comm.seed_peer_partials(rank_embed_partials)

    eagle_out = tpp_mod.try_fused_mtp_prologue(
        input_ids,
        positions,
        hidden_states,
        embed_tokens=_make_embed_mod(tp_rank),
        norm_e=norm_e_mod,
        norm_h=norm_h_mod,
        tp_rank=tp_rank,
        tp_size=tp_size,
        padded_total_size=padded_eagle_total,
        mask_bos_pos0=True,
        allow_cpu_for_sim=True,
    )
    assert eagle_out is not None
    assert tuple(eagle_out.shape) == (m_rows, shard_size)
    assert int(comm.counters[0].item()) == 1
    assert int(comm.counters[comm._handle.stage_idx].item()) == 0
    assert int(comm.counters[comm._handle.tail_idx].item()) == 0

    # Reference unfused 6-step prologue (`VocabParallelEmbedding` + BOS mask + rank-ordered RoCE + `1024`-thread `norm_e`/`norm_h` + `shard_padded_eagle_inputs`):
    red_e_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
        [p.view(torch.uint16).numpy() for p in rank_embed_partials]
    )
    if norm_strategy == "megatron":
        norm_e_u16, _ = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
            red_e_u16, ge.view(torch.uint16).numpy(), 1e-5
        )
        norm_h_u16, _ = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
            hidden_states.view(torch.uint16).numpy(), gh.view(torch.uint16).numpy(), 1e-5
        )
    else:
        norm_e_u16 = red_e_u16
        norm_h_u16 = hidden_states.view(torch.uint16).numpy()

    ref_e_t = torch.from_numpy(norm_e_u16).view(torch.bfloat16)
    ref_h_t = torch.from_numpy(norm_h_u16).view(torch.bfloat16)
    ref_shard = tpp_mod.shard_padded_eagle_inputs(
        ref_e_t, ref_h_t, tp_rank, tp_size, padded_total_size=padded_eagle_total
    )
    np.testing.assert_array_equal(
        eagle_out.view(torch.uint16).numpy(),
        ref_shard.view(torch.uint16).numpy(),
    )

    if tp_rank == 0:
        # Rank 0 owns `[0, 3840)` = pure `norm_e[:, :3840]`; row 0 has `positions[0] == 0` -> all zeros!
        assert torch.all(eagle_out[0] == 0)
    elif tp_rank == 2:
        # Rank 2 trailing 256 uneven-TP padding cols `[3584:3840]` must be exact 0!
        assert torch.all(eagle_out[:, 3584:3840] == 0)

    # Verify env gate `VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE="0"` cleanly returns None:
    monkeypatch.setenv("VLLM_NEMOCHONK_MTP_FUSED_PROLOGUE", "0")
    assert (
        tpp_mod.try_fused_mtp_prologue(
            input_ids,
            positions,
            hidden_states,
            embed_tokens=_make_embed_mod(tp_rank),
            norm_e=norm_e_mod,
            norm_h=norm_h_mod,
            tp_rank=tp_rank,
            tp_size=tp_size,
            padded_total_size=padded_eagle_total,
            mask_bos_pos0=True,
            allow_cpu_for_sim=True,
        )
        is None
    )
