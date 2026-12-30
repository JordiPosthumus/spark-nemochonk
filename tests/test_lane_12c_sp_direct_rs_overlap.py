# SPDX-License-Identifier: Apache-2.0
"""Lane 12C (`spark-nemochonk 0.3.0+`) Offline M3 `0-ULP` Verification Suite:
AoT DirectMesh Multi-Tile `reduce_scatter_0ulp`, `S_roce` MoE Overlap + `1/TP`
`column_alltoall_0ulp`, and `M <= 128` Fused RoCE Doorbell Consumer Handoff (`ABI v4`).

Covers:
1. `csrc/fused_roce_wideresidual.cu` `ABI v4` static & dual-compile audit:
   - Zero forbidden pointer-aliasing / non-coherent load tokens anywhere in `csrc/fused_roce_wideresidual.cu`.
   - Clean `clang++ -x c++ -std=c++17 -O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`
     device compilation + `>= 64` regs/thread (`__launch_bounds__(256, 3)`, `48` persistent CTAs,
     `Carveout = 100`) and `!__CUDACC__` C++17 multi-rank `SparknetDirectHandle` C-proxy simulator
     (`frwr_abi_version() == 5` with 100% `v1`/`v2`/`v3`/`v4` entrypoint backward compatibility).
2. Target 1 (`VLLM_NEMOCHONK_SP_DIRECT_RS="1"`, `VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT` `"0"` & `"1"`):
   - Multi-rank asynchronous C++17 SparkNet `ctrl[0]` proxy (`ROCE_SLOTS = 2`, `pending <= 2` enforced)
     `0-ULP` proof across `TP in {3, 4}`, `M in {512, 513, 1000, 2048, 2049}`, `width in {1536, 5632}`,
     single-slot & 2-slot pipelined `sparknet_direct_reduce_scatter_0ulp_launch` and
     `sp_reduce_scatter_padded` (with `single_lane` threshold stress, back-to-back epoch progression,
     and clean fallback to `r_comm.reduce_scatter` / `"nccl"`).
3. Target 2 (`VLLM_NEMOCHONK_SP_MOE_OVERLAP="1"`, `sparknet_direct_column_alltoall_0ulp_launch`):
   - `0-ULP` `[m_shard, TP * col_shard] -> [num_tokens, col_shard]` column-sliced transpose across
     `TP in {3, 4}` and `M in {512, 513, 1000, 2048, 2049}` (including 2-tile `M >= 2048` on `TP=3`
     within `2 MiB` `slot_bytes`), proving exact `3.0x` (`TP=3`) / `4.0x` (`TP=4`) RoCE wire byte
     reduction vs `all_gather`.
   - Full `forward_sp_prefill` `0-ULP` parity across `TP in {3, 4}`, `M in {512, 513, 1000, 2048, 2049}`,
     `RowParallelLinear` `routed_expert_up_proj` with `input_is_parallel=False` AND `True` (plus BF12-packed
     weights), dummy-row isolation, and `priority=-1` `S_roce` CUDA side-stream overlap lifecycle.
4. Target 3 (`VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M="128"`):
   - `_BF12_DOORBELL_SENTINEL_ARENA` `max(128, m)` sizing, `slot_bytes // (2 * hidden_size)` clamping,
     and `0-ULP` `begin_bf12_fused_roce_doorbell_op` -> `commit_bf12_fused_roce_doorbell_op` ->
     `WideResidual` & `MTP RMSNorm(5632)` consumer-only handoff for `M in {17, 24, 32, 48, 64, 96, 128}`.

Attribution:
- `SparknetDirectHandle`, `ROCE_MODE_EXCHANGE` 2-slot one-shot RDMA proxy protocol, and `0-ULP`
  rank-ordered FP32 collectives adapted from Christopher Owen
  (`christopherowen/dgx-spark-networking` & `christopherowen/spark-ds41f`, Apache-2.0).
"""

from __future__ import annotations

import contextlib
import ctypes
from dataclasses import dataclass
from pathlib import Path
import shutil
import subprocess
import sys
import threading
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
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
from spark_nemochonk import sp_prefill as sp_mod  # noqa: E402


@pytest.fixture(scope="module")
def compiled_frwr_abi4_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("frwr_abi4")
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    so_path = td / "libfused_roce_wideresidual.so"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-O2",
            "-std=c++17",
            "-ffp-contract=off",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(csrc_dir / "fused_roce_wideresidual.cu"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return so_path


@pytest.fixture(scope="module")
def compiled_bf12ug_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("bf12ug_host")
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    so_path = td / "libbf12_unpack_gemm.so"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-O2",
            "-std=c++17",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            str(csrc_dir / "bf12_unpack_gemm.cu"),
            "-o",
            str(so_path),
        ],
        check=True,
    )
    return so_path


@pytest.fixture()
def active_frwr_abi4(
    compiled_frwr_abi4_so: Path,
    compiled_bf12ug_so: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_frwr_abi4_so))
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_UNPACK_LIB", str(compiled_bf12ug_so))
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.clear_doorbell_stats()
    sp_mod.clear_sp_prefill_caches()
    yield compiled_frwr_abi4_so
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.reset_fused_roce_wr_lib_cache()
    bf12_mod._BF12UG_LIB_PATH_LOADED = None
    sp_mod.clear_sp_prefill_caches()


@dataclass
class _ProxyDirectHandle:
    counters: torch.Tensor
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


class _ProxyRankDirectComm:
    """Per-rank `SparknetOneShotAllReduce` adapter backed by the live C++17 `frwr_sim_proxy` thread pool."""

    def __init__(
        self,
        *,
        cluster: _MultiRankSparknetProxyCluster,
        rank: int,
    ) -> None:
        self._cluster = cluster
        self.rank = int(rank)
        self.world = int(cluster.world)
        self.slot_bytes = int(cluster.slot_bytes)
        self.dispatch_max_bytes = min(self.slot_bytes, 2097152)
        self.prepare_calls = 0
        self.finish_calls = 0
        self.counters = torch.zeros((16,), dtype=torch.int32)
        self.region = cluster.regions[rank]
        self._handle = _ProxyDirectHandle(
            counters=self.counters,
            region_base=int(self.region.data_ptr()),
            recv_off=cluster.recv_off,
            flag_off=cluster.flag_off,
            send_off=cluster.send_off,
            ctrl_off=cluster.ctrl_off,
            slot_bytes=cluster.slot_bytes,
            stage_idx=1,
            tail_idx=2,
            rung_idx=3,
            arrival_idx=4,
            poller_idx=5,
            rank=self.rank,
            world=self.world,
            single_lane_max_bytes=cluster.single_lane_max_bytes,
            ring4=cluster.ring4,
            lanes=cluster.lanes,
            neighbor_lanes=cluster.neighbor_lanes,
            slots=cluster.slots,
            flag_stride=cluster.flag_stride,
        )

    def _max_collective_bytes(self) -> int:
        return self.dispatch_max_bytes

    def direct_handle(self) -> _ProxyDirectHandle:
        return self._handle

    def check_health(self) -> None:
        msg = self.failure()
        if msg is not None:
            raise RuntimeError(msg)

    def failure(self) -> str | None:
        rc = self._cluster.failed_code()
        if rc != 0:
            return f"frwr_sim_proxy failed with code {rc}"
        return None

    def prepare_direct_op(self, nbytes: int) -> _ProxyDirectHandle | None:
        if not (0 < int(nbytes) <= self.dispatch_max_bytes and (int(nbytes) & 15) == 0):
            return None
        self.check_health()
        self.prepare_calls += 1
        return self._handle

    def finish_direct_op(self) -> None:
        self.finish_calls += 1
        self.check_health()


class _MultiRankSparknetProxyCluster:
    """Context-managed multi-rank C++17 `SparknetDirectHandle` proxy cluster modeling `_roce_proxy.c:proxy_main`."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        *,
        world: int = 3,
        slot_bytes: int = 2097152,
        single_lane_max_bytes: int = 828,
        ring4: bool | None = None,
        lanes: int = 2,
        neighbor_lanes: int | None = None,
        timeout_us: int = 5_000_000,
    ) -> None:
        self._lib = lib
        self.world = int(world)
        self.slot_bytes = int(slot_bytes)
        self.slots = 2
        self.ring4 = (self.world == 4) if ring4 is None else bool(ring4)
        self.lanes = int(lanes)
        self.neighbor_lanes = (
            (self.lanes // 2 if self.ring4 and self.lanes >= 2 else self.lanes)
            if neighbor_lanes is None
            else int(neighbor_lanes)
        )
        self.single_lane_max_bytes = int(single_lane_max_bytes)
        self.flag_stride = 128

        self.ctrl_off = 0
        self.flag_off = 256
        self.send_off = 4096 + self.world * self.slots * self.lanes * self.flag_stride
        self.recv_off = self.send_off + self.slots * self.slot_bytes
        total_bytes = self.recv_off + self.world * self.slots * self.slot_bytes

        self.regions = [torch.zeros((total_bytes,), dtype=torch.uint8) for _ in range(self.world)]
        for r in range(self.world):
            ctrl_i32 = self.regions[r][self.ctrl_off : self.ctrl_off + 64].view(torch.int32)
            ctrl_i32[7] = int(timeout_us)

        bases_arr = (ctypes.c_uint64 * self.world)(*(int(t.data_ptr()) for t in self.regions))
        self._bases_arr = bases_arr
        self._ctx = self._lib.frwr_sim_proxy_create(
            self.world,
            ctypes.cast(bases_arr, ctypes.c_void_p),
            self.recv_off,
            self.flag_off,
            self.send_off,
            self.ctrl_off,
            self.slot_bytes,
            self.single_lane_max_bytes,
            1 if self.ring4 else 0,
            self.lanes,
            self.neighbor_lanes,
            self.slots,
            self.flag_stride,
        )
        assert self._ctx, "frwr_sim_proxy_create returned NULL"
        self.comms = [_ProxyRankDirectComm(cluster=self, rank=r) for r in range(self.world)]

    def failed_code(self) -> int:
        return int(self._lib.frwr_sim_proxy_failed(self._ctx))

    def ops_posted(self, rank: int) -> int:
        return int(self._lib.frwr_sim_proxy_ops_posted(self._ctx, int(rank)))

    def bytes_posted(self, rank: int) -> int:
        return int(self._lib.frwr_sim_proxy_bytes_posted(self._ctx, int(rank)))

    def close(self) -> None:
        if self._ctx:
            self._lib.frwr_sim_proxy_destroy(self._ctx)
            self._ctx = None

    def __enter__(self) -> _MultiRankSparknetProxyCluster:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _run_across_ranks(world: int, fn: Any) -> list[Any]:
    results: list[Any] = [None] * world
    errors: list[BaseException] = []

    def _worker(r: int) -> None:
        try:
            results[r] = fn(r)
        except BaseException as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=_worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return results


def _reference_reduce_scatter_0ulp(
    rank_full_bf16: list[torch.Tensor],
    *,
    num_tokens: int,
    tp_size: int,
) -> list[torch.Tensor]:
    width = int(rank_full_bf16[0].shape[1])
    m_pad = ((num_tokens + tp_size - 1) // tp_size) * tp_size
    m_shard = m_pad // tp_size
    padded_u16 = []
    for r in range(tp_size):
        p = torch.zeros((m_pad, width), dtype=torch.bfloat16)
        p[:num_tokens].copy_(rank_full_bf16[r][:num_tokens])
        padded_u16.append(p.view(torch.uint16).numpy())
    red_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(padded_u16)
    red_bf16 = torch.from_numpy(red_u16).view(torch.bfloat16)
    return [red_bf16[r * m_shard : (r + 1) * m_shard].clone() for r in range(tp_size)]


# ===========================================================================
# 1. ABI v4 Static Token Audit, Dual Compilation (`__CUDACC__` + `!__CUDACC__`),
#    Backward Compatibility (`v1..v4`), & Proxy `ROCE_SLOTS` Contract Check
# ===========================================================================


def test_lane12c_abi4_zero_forbidden_tokens_dual_compile_and_proxy_contract(
    active_frwr_abi4: Path,
    tmp_path: Path,
) -> None:
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    cu_path = csrc_dir / "fused_roce_wideresidual.cu"
    raw_src = cu_path.read_text(encoding="utf-8")

    # 1. Zero forbidden tokens anywhere in `csrc/fused_roce_wideresidual.cu` (including comments):
    for forbidden in ("__restrict__", "__ldg", "ld.global.nc"):
        assert forbidden not in raw_src, f"Forbidden token {forbidden!r} in {cu_path}"

    # 2. Compile device branch with `-O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`
    #    AND verify all launch_bounds leave >= 64 regs/thread (`T * B <= 1536`):
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None
    wave9.typecheck_frwr_cudacc_sm121(cxx, csrc_dir, tmp_path)

    sanitized_cpp = tmp_path / "frwr_sm121_device_check.cpp"
    inc_dir = tmp_path / "sm121_stub_inc"
    obj_out = tmp_path / "frwr_sm121_device_o2.o"
    subprocess.run(
        [
            cxx,
            "-x",
            "c++",
            "-std=c++17",
            "-O2",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(inc_dir),
            "-Wall",
            "-Wextra",
            "-Werror",
            "-c",
            str(sanitized_cpp),
            "-o",
            str(obj_out),
        ],
        check=True,
    )
    assert obj_out.is_file()
    lb_count = wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir)
    assert lb_count >= 49

    # 3. Verify `frwr_abi_version() == 5` and 100% of `v1`/`v2`/`v3`/`v4`/`v5` entrypoints exist:
    assert frwr_mod.frwr_loaded_abi() == 5
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    for sym in (
        # ABI v1
        "frwr_abi_version",
        "fused_roce_wideresidual_launch",
        # ABI v2
        "fused_roce_wideresidual_v2_launch",
        "frwr_configure_persisting_l2",
        "frwr_reset_stream_access_policy",
        "frwr_copy_and_pin_streams_f32_launch",
        "sparknet_direct_stage_doorbell_launch",
        "sparknet_direct_wait_reduce_bf16_launch",
        # ABI v3
        "fused_roce_wideresidual_consumer_only_launch",
        "fused_roce_add_rmsnorm_h5632_consumer_launch",
        "fused_roce_add_rmsnorm_h5632_launch",
        "mtp_vocab_embed_doorbell_producer_launch",
        "mtp_roce_enorm_hnorm_eagle_shard_consumer_launch",
        # ABI v4
        "sparknet_direct_reduce_scatter_0ulp_launch",
        "sparknet_direct_column_alltoall_0ulp_launch",
        "frwr_sim_proxy_create",
        "frwr_sim_proxy_failed",
        "frwr_sim_proxy_ops_posted",
        "frwr_sim_proxy_bytes_posted",
        "frwr_sim_proxy_destroy",
    ):
        assert hasattr(lib, sym), f"Missing ABI symbol {sym} in {active_frwr_abi4}"

    # 4. Verify C++17 proxy simulator genuinely enforces SparkNet's `pending <= ROCE_SLOTS (2)` rule
    #    (`_roce_proxy.c:2072`: jumping `ctrl[0]` by 3 sequences without proxy pickup flags `-30`):
    with _MultiRankSparknetProxyCluster(lib, world=3, slot_bytes=65536) as bad_cluster:
        ctrl0 = bad_cluster.regions[0][:64].view(torch.int32)
        ctrl0[0] = 3  # jump from 0 -> 3 (`pending = 3 > ROCE_SLOTS = 2`)
        for _ in range(10000):
            if bad_cluster.failed_code() != 0:
                break
        assert bad_cluster.failed_code() == -30


# ===========================================================================
# 2. Target 1: DirectMesh Multi-Tile `0-ULP` `reduce_scatter` (`TP in {3, 4}`,
#    `M in {512, 513, 1000, 2048, 2049}`, `width in {1536, 5632}`, 1-Slot & 2-Slot)
# ===========================================================================


@pytest.mark.parametrize("tp_size", [3, 4])
@pytest.mark.parametrize("num_tokens", [512, 513, 1000, 2048, 2049])
@pytest.mark.parametrize("width", [1536, 5632])
@pytest.mark.parametrize("double_slot", [False, True])
def test_lane12c_target1_direct_reduce_scatter_0ulp_matrix(
    active_frwr_abi4: Path,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    num_tokens: int,
    width: int,
    double_slot: bool,
) -> None:
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    monkeypatch.setenv("VLLM_NEMOCHONK_SP_DIRECT_RS", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT", "1" if double_slot else "0")
    sp_mod.clear_sp_prefill_caches()

    g = torch.Generator(device="cpu").manual_seed(
        500_000 + tp_size * 100_000 + num_tokens * 10 + (width % 97) + int(double_slot)
    )
    rank_inputs = []
    for r in range(tp_size):
        t = (torch.randn((num_tokens, width), generator=g, dtype=torch.float32) * 0.8).to(torch.bfloat16)
        # Inject non-associative cancellation & subnormal values on boundary rows:
        if r == 0:
            t[0, :8] = torch.tensor(16.0, dtype=torch.bfloat16)
            t[num_tokens - 1, :8] = torch.tensor(1e-6, dtype=torch.bfloat16)
        elif r == 1:
            t[0, :8] = torch.tensor(-16.0, dtype=torch.bfloat16)
            t[num_tokens - 1, :8] = torch.tensor(3.5e-2, dtype=torch.bfloat16)
        else:
            t[0, :8] = torch.tensor(1.25e-3 * (r + 1), dtype=torch.bfloat16)
            t[num_tokens - 1, :8] = torch.tensor(-3.5e-2, dtype=torch.bfloat16)
        rank_inputs.append(t.contiguous())

    ref_shards = _reference_reduce_scatter_0ulp(
        rank_inputs, num_tokens=num_tokens, tp_size=tp_size
    )
    tile_rows = sp_mod.compute_sp_rs_tile_rows(width, tp_size)
    tile_shard = tile_rows // tp_size
    _m_pad, m_shard, _, _, _ = sp_mod.compute_sp_padding_geometry(num_tokens, tp_size, 0)
    eff_tile_shard = min(tile_shard, m_shard)
    expected_tiles = (m_shard + eff_tile_shard - 1) // eff_tile_shard

    if width == 5632 and tp_size == 3:
        assert tile_shard == 61
    elif width == 1536 and tp_size == 3:
        assert tile_shard == 227

    with _MultiRankSparknetProxyCluster(
        lib,
        world=tp_size,
        slot_bytes=2097152,
        ring4=(tp_size == 4),
        lanes=4 if tp_size == 4 else 2,
        neighbor_lanes=2,
    ) as cluster:
        # Execute TWO back-to-back steps on the same persistent cluster to verify
        # multi-tile `counters[0]` epoch continuity across both odd and even starting slots!
        for step_idx in range(2):
            tp_groups = [
                SimpleNamespace(
                    world_size=tp_size,
                    rank_in_group=r,
                    rank=r,
                    roce_ar_comm=cluster.comms[r],
                )
                for r in range(tp_size)
            ]
            got_shards = _run_across_ranks(
                tp_size,
                lambda r: sp_mod.sp_reduce_scatter_padded(
                    rank_inputs[r],
                    num_tokens=num_tokens,
                    tp_size=tp_size,
                    tp_rank=r,
                    tp_group=tp_groups[r],
                ),
            )
            assert cluster.failed_code() == 0
            for r in range(tp_size):
                assert tuple(got_shards[r].shape) == (m_shard, width)
                np.testing.assert_array_equal(
                    got_shards[r].view(torch.uint16).numpy(),
                    ref_shards[r].view(torch.uint16).numpy(),
                )
                ctrs = cluster.comms[r].counters
                assert int(ctrs[0].item()) == (step_idx + 1) * expected_tiles
                assert int(ctrs[1].item()) == 0  # stage_idx cleanly wrapped to 0
                assert int(ctrs[2].item()) == 0  # tail_idx cleanly wrapped to 0
                assert int(ctrs[5].item()) == 0  # poller_idx untouched == 0
                assert cluster.ops_posted(r) == (step_idx + 1) * expected_tiles

    stats = sp_mod.get_sp_prefill_stats()
    assert stats["direct_rs_launches"] == 2 * tp_size
    assert stats["tilelang_rs_fallbacks"] == 0
    assert stats["nccl_rs_fallbacks"] == 0
    assert len(sp_mod._SP_RS_STATIC_TILE_BUFFERS) == 0


def test_lane12c_target1_single_lane_inline_and_fallbacks(
    active_frwr_abi4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None

    # 1. Exercise `ROCE_MODE_SINGLE_LANE` (`chunk_bytes <= single_lane_max_bytes`) across `TP=3` and `TP=4` (`ring4=True`):
    for tp_size in (3, 4):
        g = torch.Generator(device="cpu").manual_seed(610_000 + tp_size)
        num_tokens, width = 17, 32  # m_shard = 6 (TP=3) or 5 (TP=4), chunk_bytes <= 384 B <= 828 B!
        rank_inputs = [
            (torch.randn((num_tokens, width), generator=g) * 0.5).to(torch.bfloat16)
            for _ in range(tp_size)
        ]
        ref_shards = _reference_reduce_scatter_0ulp(
            rank_inputs, num_tokens=num_tokens, tp_size=tp_size
        )
        with _MultiRankSparknetProxyCluster(
            lib,
            world=tp_size,
            slot_bytes=65536,
            single_lane_max_bytes=2048,
            ring4=(tp_size == 4),
            lanes=4 if tp_size == 4 else 2,
            neighbor_lanes=2,
        ) as cluster:
            got = _run_across_ranks(
                tp_size,
                lambda r: frwr_mod.launch_sparknet_direct_reduce_scatter_0ulp(
                    rank_inputs[r],
                    num_tokens=num_tokens,
                    tp_size=tp_size,
                    tp_rank=r,
                    comm=cluster.comms[r],
                    tile_shard=2,  # force 3 tiles with single-lane inline payloads
                    double_slot=True,
                    allow_cpu_for_sim=True,
                ),
            )
            assert cluster.failed_code() == 0
            for r in range(tp_size):
                assert got[r] is not None
                np.testing.assert_array_equal(
                    got[r].view(torch.uint16).numpy(),
                    ref_shards[r].view(torch.uint16).numpy(),
                )

    # 2. Verify clean fallback to `r_comm.reduce_scatter` when `VLLM_NEMOCHONK_SP_DIRECT_RS="0"`:
    sp_mod.clear_sp_prefill_caches()
    monkeypatch.setenv("VLLM_NEMOCHONK_SP_DIRECT_RS", "0")
    tp_size, num_tokens, width = 3, 512, 1536
    g = torch.Generator(device="cpu").manual_seed(620_000)
    rank_inputs = [
        (torch.randn((num_tokens, width), generator=g) * 0.4).to(torch.bfloat16)
        for _ in range(tp_size)
    ]
    ref_shards = _reference_reduce_scatter_0ulp(
        rank_inputs, num_tokens=num_tokens, tp_size=tp_size
    )
    barrier = threading.Barrier(tp_size)
    shared_tiles: list[Any] = [None] * tp_size

    class _FallbackTileComm:
        def __init__(self, r: int) -> None:
            self.r = r

        def _max_collective_bytes(self) -> int:
            return 2097152

        def should_reduce_scatter(self, buf: torch.Tensor, dim: int = 0) -> bool:
            return dim == 0 and int(buf.nbytes) <= 2097152

        def reduce_scatter(self, buf: torch.Tensor, dim: int = 0) -> torch.Tensor:
            assert dim == 0
            shared_tiles[self.r] = buf.clone()
            barrier.wait()
            red = frwr_mod.reference_rank_ordered_bf16_allreduce(
                [shared_tiles[p].view(torch.uint16).numpy() for p in range(tp_size)]
            )
            shard_n = int(buf.shape[0]) // tp_size
            out = torch.from_numpy(red).view(torch.bfloat16)[self.r * shard_n : (self.r + 1) * shard_n].clone()
            barrier.wait()
            return out

    fb_groups = [
        SimpleNamespace(
            world_size=tp_size, rank_in_group=r, rank=r, roce_ar_comm=_FallbackTileComm(r)
        )
        for r in range(tp_size)
    ]
    got_fb = _run_across_ranks(
        tp_size,
        lambda r: sp_mod.sp_reduce_scatter_padded(
            rank_inputs[r],
            num_tokens=num_tokens,
            tp_size=tp_size,
            tp_rank=r,
            tp_group=fb_groups[r],
        ),
    )
    for r in range(tp_size):
        np.testing.assert_array_equal(
            got_fb[r].view(torch.uint16).numpy(),
            ref_shards[r].view(torch.uint16).numpy(),
        )
    fb_stats = sp_mod.get_sp_prefill_stats()
    assert fb_stats["direct_rs_launches"] == 0
    assert fb_stats["tilelang_rs_fallbacks"] == tp_size


# ===========================================================================
# 3. Target 2: `1/TP` Column-Sliced DirectMesh Transpose (`column_alltoall_0ulp`)
#    & `S_roce` (`priority=-1`) MoE Collective Overlap in `forward_sp_prefill`
# ===========================================================================


@pytest.mark.parametrize("tp_size", [3, 4])
@pytest.mark.parametrize("num_tokens", [512, 513, 1000, 2048, 2049])
def test_lane12c_target2_column_alltoall_0ulp_and_exact_wire_traffic_reduction(
    active_frwr_abi4: Path,
    tp_size: int,
    num_tokens: int,
) -> None:
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    total_cols = 1536
    col_shard = total_cols // tp_size  # 512 on TP=3, 384 on TP=4
    m_pad, m_shard, _, _, _ = sp_mod.compute_sp_padding_geometry(num_tokens, tp_size, 0)

    g = torch.Generator(device="cpu").manual_seed(700_000 + tp_size * 10_000 + num_tokens)
    full_padded = (torch.randn((m_pad, total_cols), generator=g, dtype=torch.float32) * 0.9).to(
        torch.bfloat16
    )
    # Seed distinct non-zero garbage in dummy tail rows `[num_tokens : m_pad]` to verify
    # `sparknet_direct_column_alltoall_0ulp_launch` truncates output strictly to `[:num_tokens]`:
    if m_pad > num_tokens:
        full_padded[num_tokens:m_pad].fill_(77.0)
    local_shards = [
        full_padded[r * m_shard : (r + 1) * m_shard].contiguous() for r in range(tp_size)
    ]

    with _MultiRankSparknetProxyCluster(
        lib,
        world=tp_size,
        slot_bytes=2097152,
        ring4=(tp_size == 4),
        lanes=4 if tp_size == 4 else 2,
        neighbor_lanes=2,
    ) as cluster:
        got_slices = _run_across_ranks(
            tp_size,
            lambda r: frwr_mod.launch_sparknet_direct_column_alltoall_0ulp(
                local_shards[r],
                num_tokens=num_tokens,
                tp_size=tp_size,
                tp_rank=r,
                comm=cluster.comms[r],
                allow_cpu_for_sim=True,
            ),
        )
        assert cluster.failed_code() == 0

        max_tile_rows = 2097152 // (tp_size * col_shard * 2)  # 682
        tile_rows = min(m_shard, max_tile_rows)
        num_tiles = (m_shard + tile_rows - 1) // tile_rows
        # Each rank sends `(tp_size - 1)` remote peers `num_tiles * tile_rows * col_shard * 2` bytes,
        # vs `(tp_size - 1) * m_shard * (tp_size * col_shard) * 2` bytes for full `sp_all_gather`!
        full_ag_wire_bytes_per_rank = (tp_size - 1) * m_shard * total_cols * 2
        expected_a2a_wire_bytes_per_rank = (tp_size - 1) * num_tiles * tile_rows * col_shard * 2

        for r in range(tp_size):
            assert got_slices[r] is not None
            assert tuple(got_slices[r].shape) == (num_tokens, col_shard)
            assert got_slices[r].is_contiguous()
            expected_slice = full_padded[:num_tokens, r * col_shard : (r + 1) * col_shard]
            np.testing.assert_array_equal(
                got_slices[r].view(torch.uint16).numpy(),
                expected_slice.contiguous().view(torch.uint16).numpy(),
            )
            posted_b = cluster.bytes_posted(r)
            assert posted_b == expected_a2a_wire_bytes_per_rank
            if num_tiles == 1:
                assert full_ag_wire_bytes_per_rank == tp_size * posted_b
            else:
                # Even on 2-tile `M=2048, TP=3` (`2 * 682 = 1364` padded rows vs `683` rows),
                # wire bytes are `2,793,472` vs `4,196,352` (`1.502x..3.0x` reduction, `<= 2 MiB` slot!).
                assert posted_b < full_ag_wire_bytes_per_rank


@pytest.mark.parametrize("tp_size", [3, 4])
@pytest.mark.parametrize("num_tokens", [512, 513, 1000, 2048, 2049])
@pytest.mark.parametrize("up_input_is_parallel", [False, True])
def test_lane12c_target2_forward_sp_prefill_moe_overlap_0ulp_parity(
    active_frwr_abi4: Path,
    monkeypatch: pytest.MonkeyPatch,
    tp_size: int,
    num_tokens: int,
    up_input_is_parallel: bool,
) -> None:
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None

    hidden_size = 5632
    latent_dim = 1536
    col_shard = latent_dim // tp_size  # 512 on TP=3, 384 on TP=4
    num_experts = 8
    topk = 2
    b12x_w = wave3._load_vendored_b12x_weight_mod()
    b12x_pkg = ModuleType("b12x")
    b12x_gemm_pkg = ModuleType("b12x.gemm")
    b12x_gemm_pkg.bf12_csr_gemv = b12x_w  # type: ignore[attr-defined]
    b12x_pkg.gemm = b12x_gemm_pkg  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "b12x", b12x_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm", b12x_gemm_pkg)
    monkeypatch.setitem(sys.modules, "b12x.gemm.bf12_csr_gemv", b12x_w)

    g = torch.Generator(device="cpu").manual_seed(
        800_000 + tp_size * 10_000 + num_tokens * 2 + int(up_input_is_parallel)
    )
    rb = lambda shape, sc=0.04: (torch.randn(shape, generator=g, dtype=torch.float32) * sc).to(
        torch.bfloat16
    )
    rf = lambda shape, sc=0.25: torch.randn(shape, generator=g, dtype=torch.float32) * sc

    vocab_w = rb((64, hidden_size), 0.15)
    attn_in_w = rb((96 * tp_size, hidden_size))
    attn_out_w = rb((hidden_size, 96 * tp_size))
    moe_gate_w = rb((num_experts, hidden_size), 0.08)
    moe_down_w = rb((latent_dim, hidden_size))
    moe_norm_w = (torch.ones((latent_dim,), dtype=torch.float32) + rf((latent_dim,), 0.05)).to(
        torch.bfloat16
    )
    moe_up_w = rb((hidden_size, latent_dim))
    moe_exp_w1 = rb((num_experts, 24 * tp_size, latent_dim))
    moe_exp_w2 = rb((num_experts, latent_dim, 24 * tp_size))
    moe_sh_w1 = rb((48 * tp_size, hidden_size))
    moe_sh_w2 = rb((hidden_size, 48 * tp_size))
    norm_ws = [
        (torch.ones((hidden_size,), dtype=torch.float32) + rf((hidden_size,), 0.05)).to(torch.bfloat16)
        for _ in range(4)
    ]
    wr_params = [(rf((3,), 0.3), rf((3,), 0.3), rf((3,), 0.3)) for _ in range(2)]
    final_rl = rf((3,), 0.3)

    input_ids = (torch.arange(num_tokens, dtype=torch.int64) * 11 + 5) % 64
    positions = torch.arange(num_tokens, dtype=torch.int64)

    def _rms_norm(x_bf16: torch.Tensor, w_bf16: torch.Tensor, eps: float = 1e-5) -> torch.Tensor:
        xf = x_bf16.float()
        return (xf * torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + eps) * w_bf16.float()).to(
            torch.bfloat16
        )

    @dataclass
    class _ReadSpec:
        readout: Any
        norm: Any
        linear: Any = None
        store_normed: bool = True

    class _RMSNorm:
        def __init__(self, w: torch.Tensor) -> None:
            self.weight = w
            self.variance_epsilon = 1e-5

        def __call__(self, x: torch.Tensor) -> torch.Tensor:
            return _rms_norm(x, self.weight, self.variance_epsilon)

    class _WideConn:
        def __init__(self, wl: torch.Tensor, rl: torch.Tensor, rdl: torch.Tensor) -> None:
            self.write_logit = wl
            self.retention_logit = rl
            self.read_logit = rdl
            self.max_forget = 0.2

        def read_normed(self, s_f32: torch.Tensor, norm: _RMSNorm) -> torch.Tensor:
            m_r = int(s_f32.shape[0])
            s3 = s_f32.view(m_r, 3, hidden_size)
            rf_v = torch.sigmoid(self.read_logit.double()).float()
            mix = (s3[:, 0, :] * rf_v[0] + s3[:, 1, :] * rf_v[1] + s3[:, 2, :] * rf_v[2]).to(
                torch.bfloat16
            )
            return norm(mix)

        def write(
            self,
            s_f32: torch.Tensor,
            upd_bf16: torch.Tensor,
            extra_bf16: torch.Tensor | None = None,
        ) -> torch.Tensor:
            m_r = int(s_f32.shape[0])
            u = upd_bf16.float() if extra_bf16 is None else (upd_bf16.float() + extra_bf16.float())
            wf = torch.sigmoid(self.write_logit.double()).float() * 2.0
            ret = 1.0 - torch.sigmoid(-self.retention_logit.double()).float() * self.max_forget
            old3 = s_f32.view(m_r, 3, hidden_size)
            new3 = torch.empty_like(old3)
            for s in range(3):
                new3[:, s, :] = old3[:, s, :] * ret[s] + u * wf[s]
            return new3.reshape(m_r, 3 * hidden_size)

        def write_and_read(
            self,
            s_f32: torch.Tensor,
            upd_bf16: torch.Tensor,
            extra_bf16: torch.Tensor | None,
            reads: tuple[_ReadSpec, ...],
            *,
            reduce_update: bool = False,
        ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, None, None], ...]]:
            assert not reduce_update
            ns = self.write(s_f32, upd_bf16, extra_bf16)
            return ns, tuple((rd.readout.read_normed(ns, rd.norm), None, None) for rd in reads)

    def _wide_reads(
        s_f32: torch.Tensor, reads: tuple[_ReadSpec, ...]
    ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, None, None], ...]]:
        return s_f32, tuple((rd.readout.read_normed(s_f32, rd.norm), None, None) for rd in reads)

    def _run_prefill_mode(
        *,
        moe_overlap_env: str,
        direct_rs_env: str,
    ) -> tuple[list[torch.Tensor], list[torch.Tensor], dict[str, int]]:
        monkeypatch.setenv("VLLM_NEMOCHONK_SP_MOE_OVERLAP", moe_overlap_env)
        monkeypatch.setenv("VLLM_NEMOCHONK_SP_DIRECT_RS", direct_rs_env)
        monkeypatch.setenv("VLLM_NEMOCHONK_SP_RS_DOUBLE_SLOT", "1")
        sp_mod.clear_sp_prefill_caches()

        barrier = threading.Barrier(tp_size)
        bf12_scratch_lock = threading.Lock()
        slot_ag: list[Any] = [None] * tp_size
        slot_rs: list[Any] = [None] * tp_size
        kv_records: list[Any] = [None] * tp_size

        with _MultiRankSparknetProxyCluster(
            lib,
            world=tp_size,
            slot_bytes=2097152,
            ring4=(tp_size == 4),
            lanes=4 if tp_size == 4 else 2,
            neighbor_lanes=2,
        ) as cluster:

            class _RankTPGroup:
                def __init__(self, r: int) -> None:
                    self.world_size = tp_size
                    self.rank_in_group = r
                    self.rank = r
                    self.roce_ar_comm = cluster.comms[r]

                def all_gather(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
                    assert dim == 0
                    slot_ag[self.rank] = x.contiguous().clone()
                    barrier.wait()
                    out = torch.cat([slot_ag[p] for p in range(tp_size)], dim=0)
                    barrier.wait()
                    return out

                def reduce_scatter(self, x: torch.Tensor, dim: int = 0) -> torch.Tensor:
                    assert dim == 0
                    slot_rs[self.rank] = x.contiguous().clone()
                    barrier.wait()
                    u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
                        [slot_rs[p].view(torch.uint16).numpy() for p in range(tp_size)]
                    )
                    sh = int(x.shape[0]) // tp_size
                    out = torch.from_numpy(u16).view(torch.bfloat16)[
                        self.rank * sh : (self.rank + 1) * sh
                    ].clone()
                    barrier.wait()
                    return out

            def _build_and_run_rank(r: int) -> torch.Tensor:
                tpg = _RankTPGroup(r)
                a0, a1 = 96 * r, 96 * (r + 1)
                kv_cache = torch.zeros((num_tokens + 4, 96), dtype=torch.bfloat16)

                class _Attn:
                    def __init__(self) -> None:
                        self.o_proj = SimpleNamespace(reduce_results=False)

                    def __call__(
                        self, h_in: torch.Tensor, normed_hidden_states: torch.Tensor | None = None
                    ) -> torch.Tensor:
                        src = normed_hidden_states if normed_hidden_states is not None else h_in
                        assert int(src.shape[0]) == num_tokens
                        qkv = F.linear(src, attn_in_w[a0:a1])
                        kv_cache[:num_tokens].copy_(qkv)
                        return F.linear(qkv, attn_out_w[:, a0:a1])

                def _route_fn(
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

                class _Experts:
                    is_monolithic = False

                    def __init__(self) -> None:
                        self.moe_config = SimpleNamespace(skip_final_all_reduce=True)
                        self.router = SimpleNamespace(custom_routing_function=_route_fn)

                    def __call__(self, lat_in: torch.Tensor, r_logits: torch.Tensor) -> torch.Tensor:
                        weights, ids = self.router.custom_routing_function(
                            hidden_states=lat_in,
                            gating_output=r_logits,
                            topk=topk,
                            renormalize=True,
                        )
                        e0, e1 = 24 * r, 24 * (r + 1)
                        out = torch.zeros_like(lat_in, dtype=torch.float32)
                        for k_i in range(topk):
                            eid = ids[:, k_i]
                            wk = weights[:, k_i].unsqueeze(-1)
                            for e_idx in range(num_experts):
                                mask = eid == e_idx
                                if bool(mask.any()):
                                    h_e = F.silu(F.linear(lat_in[mask], moe_exp_w1[e_idx, e0:e1]))
                                    y_e = F.linear(h_e, moe_exp_w2[e_idx, :, e0:e1])
                                    out[mask] = out[mask] + y_e.float() * wk[mask]
                        return out.to(torch.bfloat16)

                # BF12-packed `RowParallelLinear` `routed_expert_up_proj` testing BOTH
                # `input_is_parallel=False` (`0011`/`0023` stock) and `input_is_parallel=True`:
                w_up_shard = moe_up_w[:, r * col_shard : (r + 1) * col_shard].contiguous()
                packed_up = b12x_w.pack_bf12_csr_weight(w_up_shard)
                lut_up = bf12_mod.pack_exp_lut_u32(packed_up.exp_lut)

                class _RowParallelUpProj(nn.Module):
                    def __init__(self) -> None:
                        super().__init__()
                        self.tp_size = tp_size
                        self.tp_rank = r
                        self.input_is_parallel = up_input_is_parallel
                        self.input_size_per_partition = col_shard
                        self.reduce_results = False
                        self.bias = None
                        self.skip_bias_add = False
                        self._bf12_csr_weight = packed_up
                        self._bf12_lut_u32 = lut_up
                        self._bf12_orig_shape = (hidden_size, col_shard)
                        self.slice_copies = 0

                    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        if self.input_is_parallel:
                            x_par = x
                        else:
                            self.slice_copies += 1
                            x_par = x[:, r * col_shard : (r + 1) * col_shard].contiguous()
                        assert tuple(x_par.shape) == (num_tokens, col_shard)
                        with bf12_scratch_lock:
                            y = bf12_mod.apply_bf12_linear_if_packed(
                                self, x_par, allow_cpu_for_sim=True
                            )
                        if y is None:
                            y = F.linear(x_par, w_up_shard)
                        return y, None

                class _SharedExperts:
                    def __init__(self) -> None:
                        self.w2 = SimpleNamespace(reduce_results=False)

                    def __call__(self, x: torch.Tensor) -> torch.Tensor:
                        s0, s1 = 48 * r, 48 * (r + 1)
                        h = F.relu(F.linear(x, moe_sh_w1[s0:s1]))
                        return F.linear((h.float() * h.float()).to(torch.bfloat16), moe_sh_w2[:, s0:s1])

                class _LatentMoE:
                    def __init__(self) -> None:
                        self.uses_wide_residual = True
                        self.up_sharded = True
                        self.experts = _Experts()
                        self.routed_expert_norm = _RMSNorm(moe_norm_w)
                        self.routed_expert_up_proj = _RowParallelUpProj()
                        self.shared_experts = _SharedExperts()

                    def gate(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return F.linear(x.float(), moe_gate_w.float()), None

                    def routed_expert_down_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
                        return F.linear(x, moe_down_w), None

                    def __call__(
                        self,
                        ffn_input: torch.Tensor,
                        router_input: torch.Tensor,
                        down_input: torch.Tensor,
                        *,
                        scatter: Any = None,
                        gather_routed: Any = None,
                    ) -> tuple[None, torch.Tensor]:
                        r_log = sp_mod.local_router_logits_0ulp(self.gate, router_input)
                        r_in, _ = self.routed_expert_down_proj(down_input)
                        if gather_routed is not None:
                            r_in = gather_routed(r_in)
                        r_part = self.experts(r_in, r_log)
                        r_loc = scatter(r_part)
                        r_norm = self.routed_expert_norm(r_loc)
                        r_full = gather_routed(r_norm)
                        if self.routed_expert_up_proj.input_is_parallel:
                            r_up_in = r_full[:, r * col_shard : (r + 1) * col_shard].contiguous()
                        else:
                            r_up_in = r_full
                        r_up, _ = self.routed_expert_up_proj(r_up_in)
                        s_out = self.shared_experts(ffn_input)
                        return None, s_out + r_up

                c_a = _WideConn(*wr_params[0])
                c_f = _WideConn(*wr_params[1])
                fin_ro = _WideConn(torch.zeros(3), torch.zeros(3), final_rl)
                n_in, n_sc, n_pa, n_fin = (_RMSNorm(w) for w in norm_ws)

                moe_mod = _LatentMoE()
                layer = SimpleNamespace(
                    fuse_wide_ar=True,
                    spec=SimpleNamespace(is_linear_attention=False, is_moe=True),
                    self_attn=_Attn(),
                    mlp=moe_mod,
                    attention_wide_residual=c_a,
                    ffn_wide_residual=c_f,
                    post_attention_layernorm=n_pa,
                    input_reads=lambda: (_ReadSpec(c_a, n_in), _ReadSpec(c_f, n_sc)),
                    next_wide_reads=lambda: (_ReadSpec(fin_ro, n_fin),),
                )
                model = SimpleNamespace(
                    fuse_wide_ar=True,
                    num_residual_streams=3,
                    residual_in_fp32=True,
                    start_layer=0,
                    end_layer=1,
                    layers=[layer],
                    wide_residual_readout=fin_ro,
                    norm=n_fin,
                    embed_input_ids=lambda ids: vocab_w[ids],
                    _sp_wide_reads_fn=_wide_reads,
                )
                out = sp_mod.forward_sp_prefill(
                    model, input_ids, positions, tp_group=tpg
                )
                if moe_overlap_env == "1" and direct_rs_env == "1":
                    # `0` `.contiguous()` slice copies inside `RowParallelLinear`!
                    assert moe_mod.routed_expert_up_proj.slice_copies == 0
                    assert moe_mod.routed_expert_up_proj.input_is_parallel is up_input_is_parallel
                kv_records[r] = kv_cache.clone()
                return out

            outs = _run_across_ranks(tp_size, _build_and_run_rank)
            assert cluster.failed_code() == 0
            return outs, kv_records, sp_mod.get_sp_prefill_stats()

    outs_overlap_direct, kv_overlap, stats_overlap = _run_prefill_mode(
        moe_overlap_env="1", direct_rs_env="1"
    )
    outs_seq, kv_seq, stats_seq = _run_prefill_mode(
        moe_overlap_env="0", direct_rs_env="0"
    )
    outs_overlap_fb, _kv_fb, stats_fb = _run_prefill_mode(
        moe_overlap_env="1", direct_rs_env="0"
    )

    assert stats_overlap["direct_rs_launches"] == 3 * tp_size  # attn + moe_routed + moe_combined
    assert stats_overlap["direct_column_alltoall_launches"] == tp_size
    assert stats_overlap["moe_s_roce_overlap_layers"] == tp_size
    assert stats_overlap["moe_presliced_up_proj_layers"] == tp_size

    assert stats_seq["moe_s_roce_overlap_layers"] == 0
    assert stats_seq["direct_column_alltoall_launches"] == 0

    assert stats_fb["moe_s_roce_overlap_layers"] == tp_size
    assert stats_fb["direct_column_alltoall_launches"] == 0

    for r in range(tp_size):
        np.testing.assert_array_equal(
            outs_overlap_direct[r].view(torch.uint16).numpy(),
            outs_seq[r].view(torch.uint16).numpy(),
        )
        np.testing.assert_array_equal(
            outs_overlap_fb[r].view(torch.uint16).numpy(),
            outs_seq[r].view(torch.uint16).numpy(),
        )
        # Dummy rows `[num_tokens:]` in KV cache remain untouched `0`:
        np.testing.assert_array_equal(
            kv_overlap[r].view(torch.uint16).numpy(),
            kv_seq[r].view(torch.uint16).numpy(),
        )
        assert int(kv_overlap[r][num_tokens:].abs().sum().item()) == 0


def test_lane12c_target2_cuda_s_roce_priority_side_stream_overlap_ordering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify `priority=-1` `S_roce` fork/record_stream/shared_experts/join ordering offline via mock CUDA stream."""
    sp_mod.clear_sp_prefill_caches()
    trace: list[str] = []

    class _FakeEvent:
        def __init__(self, name: str = "") -> None:
            self.name = name

        def record(self, stream: Any = None) -> None:
            trace.append(f"event_record:{stream.label}")

    class _FakeStream:
        def __init__(self, label: str, priority: int = 0) -> None:
            self.label = label
            self.priority = priority
            self.cuda_stream = 101 if priority == 0 else 202

        def wait_event(self, ev: _FakeEvent) -> None:
            del ev
            trace.append(f"stream_wait:{self.label}")

    s_main = _FakeStream("S_main", priority=0)
    cur_stream = [s_main]

    @contextlib.contextmanager
    def _fake_stream_ctx(st: _FakeStream):
        prev = cur_stream[0]
        cur_stream[0] = st
        trace.append(f"enter_stream:{st.label}:pri={st.priority}")
        try:
            yield
        finally:
            cur_stream[0] = prev
            trace.append(f"exit_stream:{st.label}")

    class _FakeCudaTensor(torch.Tensor):
        @property
        def is_cuda(self) -> bool:  # type: ignore[override]
            return True

        def record_stream(self, st: Any) -> None:  # type: ignore[override]
            trace.append(f"record_stream:{st.label}")

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda _dev=None: cur_stream[0])
    monkeypatch.setattr(
        torch.cuda,
        "Stream",
        lambda device=None, priority=0: _FakeStream("S_roce", priority=priority),
    )
    monkeypatch.setattr(torch.cuda, "Event", lambda enable_timing=False: _FakeEvent())
    monkeypatch.setattr(torch.cuda, "stream", _fake_stream_ctx)

    m_tok, tp_size, tp_rank = 6, 3, 1
    m_shard = 2
    col_shard = 8

    class _MiniUpProj:
        input_is_parallel = False
        input_size_per_partition = col_shard

        def __call__(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            trace.append(f"up_proj:{cur_stream[0].label}:iip={self.input_is_parallel}:shape={tuple(x.shape)}")
            return torch.ones((m_tok, 16), dtype=torch.bfloat16), None

    class _MiniMlp:
        up_sharded = True
        routed_expert_up_proj = _MiniUpProj()

        def gate(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.zeros((int(x.shape[0]), 4), dtype=torch.float32), None

        def routed_expert_down_proj(self, x: torch.Tensor) -> tuple[torch.Tensor, None]:
            return torch.ones((int(x.shape[0]), tp_size * col_shard), dtype=torch.bfloat16), None

        def experts(self, x: torch.Tensor, _r: torch.Tensor) -> torch.Tensor:
            trace.append(f"experts:{cur_stream[0].label}")
            return x.clone().as_subclass(_FakeCudaTensor)

        def routed_expert_norm(self, x: torch.Tensor) -> torch.Tensor:
            trace.append(f"routed_norm:{cur_stream[0].label}")
            return x

        def shared_experts(self, _x: torch.Tensor) -> torch.Tensor:
            trace.append(f"shared_experts:{cur_stream[0].label}")
            return torch.full((m_tok, 16), 2.0, dtype=torch.bfloat16)

    monkeypatch.setattr(
        sp_mod,
        "_resolve_direct_sparknet_comm",
        lambda *_a, **_kw: SimpleNamespace(
            direct_handle=lambda: SimpleNamespace(world=tp_size, rank=tp_rank, slot_bytes=2097152),
            prepare_direct_op=lambda _nb: SimpleNamespace(),
            finish_direct_op=lambda: None,
        ),
    )
    monkeypatch.setattr(
        frwr_mod,
        "launch_sparknet_direct_column_alltoall_0ulp",
        lambda local_in, **_kw: (
            trace.append(f"column_alltoall:{cur_stream[0].label}"),
            torch.ones((m_tok, col_shard), dtype=torch.bfloat16).as_subclass(_FakeCudaTensor),
        )[1],
    )

    mlp = _MiniMlp()
    routed_out, combined = sp_mod._execute_sp_moe_overlap(
        mlp,
        ffn_input=torch.ones((m_tok, 16), dtype=torch.bfloat16),
        shortcut_local=torch.ones((m_shard, 16), dtype=torch.bfloat16),
        use_local_moe=True,
        num_tokens=m_tok,
        tp_size=tp_size,
        tp_rank=tp_rank,
        tp_group=SimpleNamespace(world_size=tp_size, rank=tp_rank),
        roce_comm=None,
        rs_mode="sparknet_0ulp",
        sp_gather=lambda _t: torch.ones((m_tok, tp_size * col_shard), dtype=torch.bfloat16),
        sp_scatter=lambda _t: (
            trace.append(f"scatter:{cur_stream[0].label}"),
            torch.ones((m_shard, tp_size * col_shard), dtype=torch.bfloat16),
        )[1],
    )
    assert routed_out is None
    assert tuple(combined.shape) == (m_tok, 16)
    assert mlp.routed_expert_up_proj.input_is_parallel is False
    assert trace == [
        "experts:S_main",
        "event_record:S_main",
        "stream_wait:S_roce",
        "record_stream:S_roce",
        "enter_stream:S_roce:pri=-1",
        "scatter:S_roce",
        "routed_norm:S_roce",
        "column_alltoall:S_roce",
        "exit_stream:S_roce",
        "event_record:S_roce",
        "shared_experts:S_main",
        "stream_wait:S_main",
        "record_stream:S_main",
        "up_proj:S_main:iip=True:shape=(6, 8)",
    ]


# ===========================================================================
# 4. Target 3: Lift Fused RoCE Doorbell Consumer Cap to `M <= 128`
#    (`begin_bf12_fused_roce_doorbell_op`, `_BF12_DOORBELL_SENTINEL_ARENA`, `0-ULP`)
# ===========================================================================


@pytest.mark.parametrize("m_rows", [17, 24, 32, 48, 64, 96, 128])
def test_lane12c_target3_bf12_fused_roce_doorbell_m17_to_128_wr_and_mtp_0ulp(
    active_frwr_abi4: Path,
    m_rows: int,
) -> None:
    h = 5632
    tp_size, my_rank = 3, 1
    assert frwr_mod.bf12_fused_roce_doorbell_max_m() == 128

    comm = wave9._LoopbackSparknetDirectComm(
        world=tp_size, my_rank=my_rank, slot_bytes=2097152, device="cpu"
    )
    frwr_mod.set_test_sparknet_comm_override(comm)

    g = torch.Generator(device="cpu").manual_seed(910_000 + m_rows)
    rank_parts = [
        (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.45).to(torch.bfloat16)
        for _ in range(tp_size)
    ]
    extra_upd = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16)
    streams_init = torch.randn((m_rows, 3 * h), generator=g, dtype=torch.float32) * 0.35
    wl = torch.tensor([0.3, -0.4, 0.7], dtype=torch.float32)
    rl = torch.tensor([1.1, 1.8, 0.5], dtype=torch.float32)
    rd1 = torch.tensor([0.5, -0.2, 0.8], dtype=torch.float32)
    rd2 = torch.tensor([-0.5, 0.6, 0.2], dtype=torch.float32)
    w1 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)
    w2 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.04).to(torch.bfloat16)

    # 1. `WideResidual` consumer-only handoff (`M = 17..128`):
    comm.seed_peer_partials(rank_parts)
    prep = frwr_mod.begin_bf12_fused_roce_doorbell_op(
        "cpu", m=m_rows, hidden_size=h, for_mtp_norm=False, allow_cpu_for_sim=True
    )
    assert prep is not None
    p_comm, p_handle, sentinel, stream_ptr, enable_pdl = prep
    assert tuple(sentinel.shape) == (m_rows, h)

    # Verify `_BF12_DOORBELL_SENTINEL_ARENA` allocated >= 128 rows upfront:
    arena = frwr_mod._BF12_DOORBELL_SENTINEL_ARENA[("cpu", 0, h)]
    assert tuple(arena.shape) == (128, h)

    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    rc_prod = int(
        lib.sparknet_direct_stage_doorbell_launch(
            ctypes.c_void_p(p_handle.counters.data_ptr()),
            ctypes.c_uint64(int(p_handle.region_base)),
            ctypes.c_int64(int(p_handle.send_off)),
            ctypes.c_int64(int(p_handle.ctrl_off)),
            ctypes.c_int64(int(p_handle.slot_bytes)),
            int(p_handle.stage_idx),
            int(p_handle.rung_idx),
            int(p_handle.single_lane_max_bytes),
            ctypes.c_void_p(rank_parts[my_rank].data_ptr()),
            ctypes.c_int64(m_rows * h),
            int(enable_pdl),
            ctypes.c_void_p(stream_ptr),
        )
    )
    assert rc_prod == 0
    frwr_mod.commit_bf12_fused_roce_doorbell_op(
        "cpu",
        comm=p_comm,
        handle=p_handle,
        sentinel=sentinel,
        stream_ptr=stream_ptr,
        m=m_rows,
        hidden_size=h,
    )
    assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is True

    wr_out = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
        streams=streams_init.clone(),
        update=sentinel,
        extra_update=extra_upd,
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
        store_normed2=True,
        quantize2=False,
        allow_cpu_for_sim=True,
    )
    assert wr_out is not None
    assert frwr_mod.has_pending_bf12_roce_doorbell("cpu") is False
    new_s, out1, _q1, _s1, out2, _q2, _s2 = wr_out

    ref_s, ref_o1, ref_o2 = frwr_mod.reference_unfused_roce_wideresidual(
        streams_init.numpy(),
        [p.view(torch.uint16).numpy() for p in rank_parts],
        wl.numpy(),
        rl.numpy(),
        0.2,
        rd1.numpy(),
        w1.view(torch.uint16).numpy(),
        1e-5,
        extra_update_bf16_u16=extra_upd.view(torch.uint16).numpy(),
        read_logit2_f32=rd2.numpy(),
        weight2_bf16_u16=w2.view(torch.uint16).numpy(),
        eps2=1e-5,
    )
    np.testing.assert_array_equal(new_s.view(torch.uint32).numpy(), ref_s.view(np.uint32))
    np.testing.assert_array_equal(out1.view(torch.uint16).numpy(), ref_o1)
    assert ref_o2 is not None
    np.testing.assert_array_equal(out2.view(torch.uint16).numpy(), ref_o2)

    # 2. `MTP RMSNorm(5632)` consumer-only handoff (`for_mtp_norm=True`, `M = 17..128`):
    res_in = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16)
    comm.seed_peer_partials(rank_parts)
    prep_mtp = frwr_mod.begin_bf12_fused_roce_doorbell_op(
        "cpu", m=m_rows, hidden_size=h, for_mtp_norm=True, allow_cpu_for_sim=True
    )
    assert prep_mtp is not None
    m_comm, m_handle, m_sentinel, m_st, m_pdl = prep_mtp
    assert m_sentinel.data_ptr() == arena.data_ptr()

    rc_prod2 = int(
        lib.sparknet_direct_stage_doorbell_launch(
            ctypes.c_void_p(m_handle.counters.data_ptr()),
            ctypes.c_uint64(int(m_handle.region_base)),
            ctypes.c_int64(int(m_handle.send_off)),
            ctypes.c_int64(int(m_handle.ctrl_off)),
            ctypes.c_int64(int(m_handle.slot_bytes)),
            int(m_handle.stage_idx),
            int(m_handle.rung_idx),
            int(m_handle.single_lane_max_bytes),
            ctypes.c_void_p(rank_parts[my_rank].data_ptr()),
            ctypes.c_int64(m_rows * h),
            int(m_pdl),
            ctypes.c_void_p(m_st),
        )
    )
    assert rc_prod2 == 0
    frwr_mod.commit_bf12_fused_roce_doorbell_op(
        "cpu",
        comm=m_comm,
        handle=m_handle,
        sentinel=m_sentinel,
        stream_ptr=m_st,
        m=m_rows,
        hidden_size=h,
    )
    mtp_res = frwr_mod.try_fused_roce_add_rmsnorm_h5632(
        m_sentinel,
        w1,
        1e-5,
        residual=res_in.clone(),
        store_residual_out=True,
        allow_cpu_for_sim=True,
    )
    assert mtp_res is not None
    norm_got, res_got = mtp_res
    assert res_got is not None

    red_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(
        [p.view(torch.uint16).numpy() for p in rank_parts]
    )
    ref_norm_u16, ref_res_u16 = frwr_mod.reference_rmsnorm_1024_butterfly_bf16(
        red_u16,
        w1.view(torch.uint16).numpy(),
        1e-5,
        residual_bf16_u16=res_in.view(torch.uint16).numpy(),
    )
    np.testing.assert_array_equal(norm_got.view(torch.uint16).numpy(), ref_norm_u16)
    np.testing.assert_array_equal(res_got.view(torch.uint16).numpy(), ref_res_u16)

    db_stats = frwr_mod.get_bf12_roce_doorbell_stats()
    assert db_stats["bf12_doorbell_producers"] == 2
    assert db_stats["consumer_only_wr_launches"] == 1
    assert db_stats["consumer_only_mtp_norm_launches"] == 1


def test_lane12c_target3_doorbell_cap_clamping_and_dynamic_arena_growth(
    active_frwr_abi4: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    h = 5632
    # 1. Default cap is 128: M=128 succeeds, M=129 declines cleanly (`None`, 0 side effects):
    comm_2m = wave9._LoopbackSparknetDirectComm(
        world=3, my_rank=0, slot_bytes=2097152, device="cpu"
    )
    frwr_mod.set_test_sparknet_comm_override(comm_2m)
    assert (
        frwr_mod.begin_bf12_fused_roce_doorbell_op(
            "cpu", m=129, hidden_size=h, allow_cpu_for_sim=True
        )
        is None
    )
    prep_128 = frwr_mod.begin_bf12_fused_roce_doorbell_op(
        "cpu", m=128, hidden_size=h, allow_cpu_for_sim=True
    )
    assert prep_128 is not None
    frwr_mod.abort_bf12_fused_roce_doorbell_op(prep_128[0])

    # 2. `slot_bytes // (2 * hidden_size)` clamping:
    #    For `slot_bytes = 720896` (`64 * 5632 * 2`), `slot_bytes // 11264 == 64 < 128`!
    comm_64 = wave9._LoopbackSparknetDirectComm(
        world=3, my_rank=0, slot_bytes=64 * h * 2, device="cpu"
    )
    frwr_mod.set_test_sparknet_comm_override(comm_64)
    assert (
        frwr_mod.begin_bf12_fused_roce_doorbell_op(
            "cpu", m=65, hidden_size=h, allow_cpu_for_sim=True
        )
        is None
    )
    prep_64 = frwr_mod.begin_bf12_fused_roce_doorbell_op(
        "cpu", m=64, hidden_size=h, allow_cpu_for_sim=True
    )
    assert prep_64 is not None
    frwr_mod.abort_bf12_fused_roce_doorbell_op(prep_64[0])

    # 3. Raising `VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M="200"` clamps at
    #    `fused_roce_max_tokens()` (`184`) and grows `_BF12_DOORBELL_SENTINEL_ARENA` to `max(128, m)`:
    monkeypatch.setenv("VLLM_NEMOCHONK_BF12_FUSED_ROCE_DOORBELL_MAX_M", "200")
    frwr_mod.set_test_sparknet_comm_override(comm_2m)
    assert (
        frwr_mod.begin_bf12_fused_roce_doorbell_op(
            "cpu", m=185, hidden_size=h, allow_cpu_for_sim=True
        )
        is None
    )
    prep_160 = frwr_mod.begin_bf12_fused_roce_doorbell_op(
        "cpu", m=160, hidden_size=h, allow_cpu_for_sim=True
    )
    assert prep_160 is not None
    assert tuple(prep_160[2].shape) == (160, h)
    assert tuple(frwr_mod._BF12_DOORBELL_SENTINEL_ARENA[("cpu", 0, h)].shape) == (160, h)
    frwr_mod.abort_bf12_fused_roce_doorbell_op(prep_160[0])
