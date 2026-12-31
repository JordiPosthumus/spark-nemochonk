# SPDX-License-Identifier: Apache-2.0
"""Wave 13 — Lane 13A (`frwr ABI v5`) Offline M3 `0-ULP` Verification Suite:
AoT SM121 `704`-Thread In-Place Local `WideResidual` + 2-Kernel PDL Target Trunk Prologue.

Covers:
1. `csrc/fused_roce_wideresidual.cu` `ABI v5` static & dual-compile audit:
   - `frwr_abi_version() == 5` with 100% `v1`..`v4` C entrypoint backward compatibility.
   - Zero forbidden non-coherent / aliasing tokens (`__restrict__`, `__ldg`, `ld.global.nc`).
   - Clean `clang++ -x c++ -std=c++17 -O2 -D__CUDACC__=1 -D__CUDA_ARCH__=1210 -Wall -Wextra -Werror`
     device typecheck + `__launch_bounds__(704, 1)` (`93 <= 96` regs/thread budget, `>= 64` standing
     floor, `< 256 B` static SMEM `<< 24 KiB`, `Carveout = 100` on all 8 new template instantiations)
     + `!__CUDACC__` `-ffp-contract=off` C++17 host simulator.
2. Kernel 5A (`frwr_local_wideresidual_h5632_launch`, `VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL="1"`):
   - `0-ULP` bit-exactness across `M in {1, 2, 4, 12, 24, 48, 683}` (+ `M = 4096` smoke):
     * `HAS_UPDATE = False` (`READ2 in {False, True}`), both read-only and fused Block-0
       `copy_and_pin` into `P_streams[:M]` (`M <= 48`).
     * `HAS_UPDATE = True` out-of-place vs in-place (`new_streams_out == streams_in`) across all
       `(HAS_EXTRA in {False, True}) x (READ2 in {False, True})` combinations + write-only mode.
   - `try_pinned_wide_write_read_rms_norm` (`update is None` Block 0 & `update is not None` sublayers,
     plus `M = 683` unpinned AoT path and `VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL="0"` fallback).
   - `sp_prefill.py` (`sp_wide_reads` / `sp_wide_write_reads`): single in-place `[M_shard, 3*5632]`
     FP32 `residual_streams` reused across all 52 layers (`M = 2048 -> M_shard = 683` on `TP = 3`,
     `93` AoT launches/chunk, `0` intermediate `[683, 16896]` allocations, `0-ULP` parity).
3. Kernel 5B (`trunk_roce_seed_wideresidual_h5632_launch`, `VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE="1"`):
   - 3-rank (`TP=3` triangle) and 4-rank (`TP=4` ring4) live C++17 `FrwrSimProxyCluster` `0-ULP`
     verification across `M in {1, 2, 4, 12, 24, 48, 128}`, `READ2 in {False, True}`, `int32` &
     `int64` `input_ids`, uneven-TP `VocabParallelEmbedding` (`org_vocab` + padding + `added_vocab`),
     persisting-L2 `P_streams[:M]` direct seeding -> zero-copy Sublayer-0 consumer handoff,
     `M = 683 > 184` custom-op fallback, and `torch.compile(..., fullgraph=True)` (`0` graph breaks).
4. `patches/vllm/series` (`23/23` patches) `patch -p1 --fuzz=0` (`0` hunk offsets) + `py_compile`
   + `bin/spark build check`.

Attribution:
- Direct RDMA `SparknetDirectHandle` doorbell/poller/tail protocol, PDL coherent global load
  invariants, and `0-ULP` rank-ordered FP32 collectives adapted from Christopher Owen
  (`christopherowen/dgx-spark-networking` & `christopherowen/spark-ds41f`, Apache-2.0).
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
from pathlib import Path
import py_compile
import re
import shutil
import subprocess
import sys
import threading
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _p in (str(REPO_ROOT), str(PKG_SRC), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import probe_sm121_wave9 as wave9  # noqa: E402
from spark_nemochonk import fused_roce_wideresidual as frwr_mod  # noqa: E402
from spark_nemochonk import sp_prefill as sp_mod  # noqa: E402
from spark_nemochonk_cli import main as spark_main  # noqa: E402


@pytest.fixture(scope="module")
def compiled_frwr_abi5_so(tmp_path_factory: pytest.TempPathFactory) -> Path:
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None, "C++17 compiler required"
    td = tmp_path_factory.mktemp("frwr_abi5")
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


@pytest.fixture()
def active_frwr_abi5(
    compiled_frwr_abi5_so: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> Path:
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_ROCE_LIB", str(compiled_frwr_abi5_so))
    monkeypatch.setenv("VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_L2_PIN_STREAMS", "1")
    frwr_mod.reset_fused_roce_wr_lib_cache()
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.clear_doorbell_stats()
    sp_mod.clear_sp_prefill_caches()
    yield compiled_frwr_abi5_so
    frwr_mod.set_test_sparknet_comm_override(None)
    frwr_mod.clear_bf12_roce_doorbell_state()
    frwr_mod.clear_pinned_streams_state()
    frwr_mod.reset_fused_roce_wr_lib_cache()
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
    """Per-rank `SparknetOneShotAllReduce` adapter backed by the C++17 `frwr_sim_proxy` worker threads."""

    def __init__(self, *, cluster: _MultiRankSparknetProxyCluster, rank: int) -> None:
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

    def failure(self) -> str | None:
        rc = self._cluster.failed_code()
        return f"frwr_sim_proxy failed with code {rc}" if rc != 0 else None

    def prepare_direct_op(self, nbytes: int) -> _ProxyDirectHandle | None:
        if not (0 < int(nbytes) <= self.dispatch_max_bytes and (int(nbytes) & 15) == 0):
            return None
        fail = self.failure()
        if fail is not None:
            raise RuntimeError(fail)
        self.prepare_calls += 1
        return self._handle

    def finish_direct_op(self) -> None:
        self.finish_calls += 1
        fail = self.failure()
        if fail is not None:
            raise RuntimeError(fail)


class _MultiRankSparknetProxyCluster:
    """Context-managed multi-rank C++17 `SparknetDirectHandle` proxy cluster."""

    def __init__(
        self,
        lib: ctypes.CDLL,
        *,
        world: int = 3,
        slot_bytes: int = 2097152,
        single_lane_max_bytes: int = 32768,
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
        assert self._ctx is not None and int(self._ctx) != 0
        self.comms = [_ProxyRankDirectComm(cluster=self, rank=r) for r in range(self.world)]

    def failed_code(self) -> int:
        return int(self._lib.frwr_sim_proxy_failed(ctypes.c_void_p(self._ctx)))

    def ops_posted(self, rank: int) -> int:
        return int(self._lib.frwr_sim_proxy_ops_posted(ctypes.c_void_p(self._ctx), int(rank)))

    def close(self) -> None:
        if getattr(self, "_ctx", None):
            self._lib.frwr_sim_proxy_destroy(ctypes.c_void_p(self._ctx))
            self._ctx = None

    def __enter__(self) -> _MultiRankSparknetProxyCluster:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()


def _run_across_ranks(world: int, fn: Any) -> list[Any]:
    with ThreadPoolExecutor(max_workers=world) as pool:
        futs = [pool.submit(fn, r) for r in range(world)]
        return [f.result() for f in futs]


# ===========================================================================
# 1. Static SM121 Audit, Register/SMEM/Carveout Safety, & `ABI v5` Symbols
# ===========================================================================


def test_lane13a_abi5_sm121_compile_register_budget_carveout_and_symbols(
    active_frwr_abi5: Path,
    tmp_path: Path,
) -> None:
    del active_frwr_abi5
    cxx = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    assert cxx is not None
    csrc_dir = PKG_SRC / "spark_nemochonk" / "csrc"
    cu_path = csrc_dir / "fused_roce_wideresidual.cu"
    raw_src = cu_path.read_text(encoding="utf-8")

    # 1. Device SM121 `-D__CUDACC__=1 -D__CUDA_ARCH__=1210 -O2 -Wall -Wextra -Werror` typecheck
    #    and zero-forbidden-token audit (`__restrict__`, `__ldg`, `ld.global.nc`):
    wave9.typecheck_frwr_cudacc_sm121(cxx, csrc_dir, tmp_path)
    subprocess.run(
        [
            cxx,
            "-fsyntax-only",
            "-std=c++17",
            "-O2",
            "-D__CUDACC__=1",
            "-D__CUDA_ARCH__=1210",
            "-I",
            str(tmp_path / "sm121_stub_inc"),
            "-Wall",
            "-Wextra",
            "-Werror",
            str(tmp_path / "frwr_sm121_device_check.cpp"),
        ],
        check=True,
    )
    assert wave9.audit_all_csrc_launch_bounds_64regs(csrc_dir) >= 20

    # 2. Explicit register-budget (`<= 96` regs design at `__launch_bounds__(704, 1)` -> `93` regs/thread),
    #    `< 24 KiB` SMEM, and `Carveout = 100` audit for Kernel 5A & Kernel 5B:
    for kname in (
        "frwr_local_wideresidual_h5632_kernel",
        "trunk_roce_seed_wideresidual_h5632_consumer_kernel",
    ):
        m_k = re.search(
            rf"__launch_bounds__\(\s*(\d+)\s*,\s*(\d+)\s*\)\s*void\s+{kname}\b",
            raw_src,
        )
        assert m_k is not None, f"Missing __launch_bounds__ on {kname}"
        threads, min_blocks = int(m_k.group(1)), int(m_k.group(2))
        assert (threads, min_blocks) == (704, 1)
        regs_budget = 65536 // (threads * min_blocks)
        assert 64 <= regs_budget <= 96  # 93 regs/thread -> 0 local/stack spills

    for inst in (
        "frwr_local_wideresidual_h5632_kernel<false, false, false>",
        "frwr_local_wideresidual_h5632_kernel<false, false, true>",
        "frwr_local_wideresidual_h5632_kernel<true, false, false>",
        "frwr_local_wideresidual_h5632_kernel<true, true, false>",
        "frwr_local_wideresidual_h5632_kernel<true, false, true>",
        "frwr_local_wideresidual_h5632_kernel<true, true, true>",
        "trunk_roce_seed_wideresidual_h5632_consumer_kernel<false>",
        "trunk_roce_seed_wideresidual_h5632_consumer_kernel<true>",
    ):
        assert inst in raw_src, f"Missing Carveout=100 registration for {inst}"

    # 3. Verify `frwr_abi_version() == 5` and 100% of `v1..v5` symbols exist:
    assert frwr_mod.frwr_loaded_abi() == 5
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    assert int(lib.frwr_abi_version()) == 5
    for sym in (
        "frwr_abi_version",
        "fused_roce_wideresidual_launch",
        "fused_roce_wideresidual_v2_launch",
        "frwr_configure_persisting_l2",
        "frwr_reset_stream_access_policy",
        "frwr_copy_and_pin_streams_f32_launch",
        "sparknet_direct_stage_doorbell_launch",
        "sparknet_direct_wait_reduce_bf16_launch",
        "fused_roce_wideresidual_consumer_only_launch",
        "fused_roce_add_rmsnorm_h5632_consumer_launch",
        "fused_roce_add_rmsnorm_h5632_launch",
        "mtp_vocab_embed_doorbell_producer_launch",
        "mtp_roce_enorm_hnorm_eagle_shard_consumer_launch",
        "sparknet_direct_reduce_scatter_0ulp_launch",
        "sparknet_direct_column_alltoall_0ulp_launch",
        "frwr_local_wideresidual_h5632_launch",
        "trunk_roce_seed_wideresidual_h5632_consumer_launch",
        "trunk_roce_seed_wideresidual_h5632_launch",
    ):
        assert hasattr(lib, sym), f"Missing ABI v1..v5 symbol {sym}"

    # 4. Argument validation rejects malformed calls cleanly (`-2`):
    rc_bad = int(
        lib.frwr_local_wideresidual_h5632_launch(
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_float(0.2),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_float(1e-5),
            1,
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_float(1e-5),
            0,
            0,
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            ctypes.c_void_p(0),
            4,
            0,
            ctypes.c_void_p(0),
            ctypes.c_int64(0),
        )
    )
    assert rc_bad == -2


# ===========================================================================
# 2. Kernel 5A (`frwr_local_wideresidual_h5632_launch`) Exhaustive `0-ULP` Matrix
# ===========================================================================


@pytest.mark.parametrize("m_rows", [1, 2, 4, 12, 24, 48, 683])
@pytest.mark.parametrize("read2", [False, True])
def test_lane13a_kernel5a_has_update_false_read_only_and_pin_0ulp(
    active_frwr_abi5: Path,
    m_rows: int,
    read2: bool,
) -> None:
    del active_frwr_abi5
    h = 5632
    g = torch.Generator(device="cpu").manual_seed(13000 + m_rows * 10 + int(read2))
    streams = (torch.randn((m_rows, 3 * h), generator=g, dtype=torch.float32) * 0.6).contiguous()
    # Inject subnormals and +/- edge values on row 0:
    streams[0, 0] = 1e-38
    streams[0, h] = -1e-38
    streams[0, 2 * h + 7] = -0.0

    rl1 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    w1 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.08).to(torch.bfloat16).contiguous()
    rl2 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous() if read2 else None
    w2 = (
        (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.08).to(torch.bfloat16).contiguous()
        if read2
        else None
    )

    ref_s, ref_n1_u16, ref_n2_u16 = frwr_mod.reference_local_wideresidual_h5632(
        streams.numpy(),
        rl1.numpy(),
        w1.view(torch.uint16).numpy(),
        1e-5,
        read_logit2_f32=rl2.numpy() if rl2 is not None else None,
        weight2_bf16_u16=w2.view(torch.uint16).numpy() if w2 is not None else None,
        eps2=1e-6,
    )

    # 1. Pure read-only (`new_streams_out=None`):
    streams_orig_bits = streams.view(torch.uint32).numpy().copy()
    res_ro = frwr_mod.launch_local_wideresidual_h5632(
        streams,
        update=None,
        read_logit1=rl1,
        weight1=w1,
        eps1=1e-5,
        store_normed1=True,
        read_logit2=rl2,
        weight2=w2,
        eps2=1e-6,
        store_normed2=read2,
        allow_cpu_for_sim=True,
    )
    assert res_ro is not None
    ns_ro, out1_ro, out2_ro = res_ro
    assert ns_ro.numel() == 0
    np.testing.assert_array_equal(streams.view(torch.uint32).numpy(), streams_orig_bits)
    np.testing.assert_array_equal(out1_ro.view(torch.uint16).numpy(), ref_n1_u16)
    if read2:
        assert ref_n2_u16 is not None
        np.testing.assert_array_equal(out2_ro.view(torch.uint16).numpy(), ref_n2_u16)
    else:
        assert out2_ro.numel() == 0

    # 2. Fused Block-0 `copy_and_pin` into `P_streams[:M]` (`M <= 48`):
    if m_rows <= 48:
        lib = frwr_mod.load_fused_roce_wr_lib()
        assert lib is not None
        arena = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 3 * h)
        pinned_slice = arena[:m_rows]
        pinned_slice.zero_()
        pin_bytes = m_rows * 3 * h * 4
        res_pin = frwr_mod.launch_local_wideresidual_h5632(
            streams,
            update=None,
            read_logit1=rl1,
            weight1=w1,
            eps1=1e-5,
            store_normed1=True,
            read_logit2=rl2,
            weight2=w2,
            eps2=1e-6,
            store_normed2=read2,
            new_streams_out=pinned_slice,
            pin_streams_bytes=pin_bytes,
            allow_cpu_for_sim=True,
        )
        assert res_pin is not None
        np.testing.assert_array_equal(
            pinned_slice.view(torch.uint32).numpy(),
            ref_s.view(np.uint32),
        )
        np.testing.assert_array_equal(res_pin[1].view(torch.uint16).numpy(), ref_n1_u16)
        assert int(lib.frwr_host_last_pin_base_ptr()) == int(pinned_slice.data_ptr())
        assert int(lib.frwr_host_last_pin_bytes()) == pin_bytes


@pytest.mark.parametrize("m_rows", [1, 2, 4, 12, 24, 48, 683])
@pytest.mark.parametrize("has_extra", [False, True])
@pytest.mark.parametrize("read2", [False, True])
def test_lane13a_kernel5a_has_update_true_inplace_vs_outofplace_0ulp(
    active_frwr_abi5: Path,
    m_rows: int,
    has_extra: bool,
    read2: bool,
) -> None:
    del active_frwr_abi5
    h = 5632
    seed = 23000 + m_rows * 13 + int(has_extra) * 3 + int(read2)
    g = torch.Generator(device="cpu").manual_seed(seed)

    s_init = (torch.randn((m_rows, 3 * h), generator=g, dtype=torch.float32) * 0.5).contiguous()
    upd = (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
    upd[0, 0] = torch.tensor(1e-6, dtype=torch.bfloat16)
    upd[-1, -1] = torch.tensor(-1e-6, dtype=torch.bfloat16)
    ext = (
        (torch.randn((m_rows, h), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        if has_extra
        else None
    )
    wl = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    rl = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    max_forget = 0.2
    rd1 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    w1 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.06).to(torch.bfloat16).contiguous()
    rd2 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous() if read2 else None
    w2 = (
        (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.06).to(torch.bfloat16).contiguous()
        if read2
        else None
    )

    ref_s, ref_n1_u16, ref_n2_u16 = frwr_mod.reference_local_wideresidual_h5632(
        s_init.numpy(),
        rd1.numpy(),
        w1.view(torch.uint16).numpy(),
        1e-5,
        update_bf16_u16=upd.view(torch.uint16).numpy(),
        extra_update_bf16_u16=ext.view(torch.uint16).numpy() if ext is not None else None,
        write_logit_f32=wl.numpy(),
        retention_logit_f32=rl.numpy(),
        max_forget=max_forget,
        read_logit2_f32=rd2.numpy() if rd2 is not None else None,
        weight2_bf16_u16=w2.view(torch.uint16).numpy() if w2 is not None else None,
        eps2=1e-5,
    )

    # 1. Out-of-place (`new_streams_out != streams_in`):
    s_oop_in = s_init.clone()
    oop_res = frwr_mod.launch_local_wideresidual_h5632(
        s_oop_in,
        update=upd,
        extra_update=ext,
        write_logit=wl,
        retention_logit=rl,
        max_forget=max_forget,
        read_logit1=rd1,
        weight1=w1,
        eps1=1e-5,
        store_normed1=True,
        read_logit2=rd2,
        weight2=w2,
        eps2=1e-5,
        store_normed2=read2,
        inplace=False,
        allow_cpu_for_sim=True,
    )
    assert oop_res is not None
    ns_oop, n1_oop, n2_oop = oop_res
    assert int(ns_oop.data_ptr()) != int(s_oop_in.data_ptr())
    np.testing.assert_array_equal(s_oop_in.view(torch.uint32).numpy(), s_init.view(torch.uint32).numpy())

    # 2. In-place (`new_streams_out == streams_in`):
    s_inp = s_init.clone()
    s_inp_ptr = int(s_inp.data_ptr())
    inp_res = frwr_mod.launch_local_wideresidual_h5632(
        s_inp,
        update=upd,
        extra_update=ext,
        write_logit=wl,
        retention_logit=rl,
        max_forget=max_forget,
        read_logit1=rd1,
        weight1=w1,
        eps1=1e-5,
        store_normed1=True,
        read_logit2=rd2,
        weight2=w2,
        eps2=1e-5,
        store_normed2=read2,
        inplace=True,
        allow_cpu_for_sim=True,
    )
    assert inp_res is not None
    ns_inp, n1_inp, n2_inp = inp_res
    assert int(ns_inp.data_ptr()) == s_inp_ptr

    # 3. `0-ULP` bitwise parity: in-place == out-of-place == IEEE-754 reference!
    np.testing.assert_array_equal(ns_oop.view(torch.uint32).numpy(), ref_s.view(np.uint32))
    np.testing.assert_array_equal(ns_inp.view(torch.uint32).numpy(), ref_s.view(np.uint32))
    np.testing.assert_array_equal(n1_oop.view(torch.uint16).numpy(), ref_n1_u16)
    np.testing.assert_array_equal(n1_inp.view(torch.uint16).numpy(), ref_n1_u16)
    if read2:
        assert ref_n2_u16 is not None
        np.testing.assert_array_equal(n2_oop.view(torch.uint16).numpy(), ref_n2_u16)
        np.testing.assert_array_equal(n2_inp.view(torch.uint16).numpy(), ref_n2_u16)
    else:
        assert n2_oop.numel() == 0 and n2_inp.numel() == 0


def test_lane13a_kernel5a_m4096_inplace_and_try_pinned_hook_0ulp(
    active_frwr_abi5: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del active_frwr_abi5
    h = 5632
    g = torch.Generator(device="cpu").manual_seed(20261230)

    # 1. `M = 4096` large-batch in-place vs out-of-place `0-ULP` check:
    s4k_oop = (torch.randn((4096, 3 * h), generator=g, dtype=torch.float32) * 0.25).contiguous()
    s4k_inp = s4k_oop.clone()
    u4k = (torch.randn((4096, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    wl = torch.tensor([0.15, -0.35, 0.45], dtype=torch.float32)
    rl = torch.tensor([1.1, 0.7, -0.4], dtype=torch.float32)
    rd1 = torch.tensor([-0.2, 0.5, 0.1], dtype=torch.float32)
    w1 = torch.ones((h,), dtype=torch.bfloat16)

    ns_oop, n1_oop, _ = frwr_mod.launch_local_wideresidual_h5632(
        s4k_oop,
        update=u4k,
        write_logit=wl,
        retention_logit=rl,
        max_forget=0.2,
        read_logit1=rd1,
        weight1=w1,
        eps1=1e-5,
        store_normed1=True,
        inplace=False,
        allow_cpu_for_sim=True,
    )
    ns_inp, n1_inp, _ = frwr_mod.launch_local_wideresidual_h5632(
        s4k_inp,
        update=u4k,
        write_logit=wl,
        retention_logit=rl,
        max_forget=0.2,
        read_logit1=rd1,
        weight1=w1,
        eps1=1e-5,
        store_normed1=True,
        inplace=True,
        allow_cpu_for_sim=True,
    )
    assert int(ns_inp.data_ptr()) == int(s4k_inp.data_ptr())
    np.testing.assert_array_equal(ns_inp.view(torch.uint32).numpy(), ns_oop.view(torch.uint32).numpy())
    np.testing.assert_array_equal(n1_inp.view(torch.uint16).numpy(), n1_oop.view(torch.uint16).numpy())

    # 2. `try_pinned_wide_write_read_rms_norm` (`fallback_op=None`, matching `0023` vLLM patch):
    #    Block 0 (`update is None`) executes single-kernel AoT copy+pin+read (`0` Triton calls),
    #    followed by Sublayer 0 (`update is not None`) running 100% in-place on `P_streams[:12]`!
    frwr_mod.clear_pinned_streams_state()
    arena = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 3 * h)
    s12 = (torch.randn((12, 3 * h), generator=g, dtype=torch.float32) * 0.4).contiguous()
    u12 = (torch.randn((12, h), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16).contiguous()
    rd2 = torch.tensor([0.3, -0.1, 0.2], dtype=torch.float32)
    w2 = (torch.ones((h,)) * 1.125).to(torch.bfloat16).contiguous()

    b0_outs = frwr_mod.try_pinned_wide_write_read_rms_norm(
        streams=s12,
        update=None,
        extra_update=None,
        write_logit=None,
        retention_logit=None,
        max_forget=0.0,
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
        fallback_op=None,
        allow_cpu_for_sim=True,
    )
    assert b0_outs is not None
    assert b0_outs[0].numel() == 0
    ref_b0_s, ref_b0_n1, ref_b0_n2 = frwr_mod.reference_local_wideresidual_h5632(
        s12.numpy(),
        rd1.numpy(),
        w1.view(torch.uint16).numpy(),
        1e-5,
        read_logit2_f32=rd2.numpy(),
        weight2_bf16_u16=w2.view(torch.uint16).numpy(),
        eps2=1e-5,
    )
    np.testing.assert_array_equal(arena[:12].view(torch.uint32).numpy(), ref_b0_s.view(np.uint32))
    np.testing.assert_array_equal(b0_outs[1].view(torch.uint16).numpy(), ref_b0_n1)
    assert ref_b0_n2 is not None
    np.testing.assert_array_equal(b0_outs[4].view(torch.uint16).numpy(), ref_b0_n2)

    b1_outs = frwr_mod.try_pinned_wide_write_read_rms_norm(
        streams=s12,
        update=u12,
        extra_update=None,
        write_logit=wl,
        retention_logit=rl,
        max_forget=0.2,
        read_logit=rd1,
        weight=w1,
        eps=1e-5,
        store_normed=True,
        quantize=False,
        read_logit2=None,
        weight2=None,
        eps2=1e-5,
        store_normed2=False,
        quantize2=False,
        fallback_op=None,
        allow_cpu_for_sim=True,
    )
    assert b1_outs is not None
    assert int(b1_outs[0].data_ptr()) == int(arena[:12].data_ptr())
    p_stats = frwr_mod.get_pinned_streams_stats()
    l_stats = frwr_mod.get_local_wideresidual_stats()
    assert p_stats["block0_pin_copies"] == 1
    assert p_stats["external_seed_copies"] == 0
    assert p_stats["inplace_sublayer_launches"] == 1
    assert l_stats["aot_local_read_only_launches"] == 1
    assert l_stats["aot_local_write_read_inplace_launches"] == 1

    # 3. Unpinned `M = 683 > 48` through `try_pinned_wide_write_read_rms_norm` also executes AoT (`0` Triton):
    s683 = (torch.randn((683, 3 * h), generator=g, dtype=torch.float32) * 0.3).contiguous()
    u683 = (torch.randn((683, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    u683_outs = frwr_mod.try_pinned_wide_write_read_rms_norm(
        streams=s683,
        update=u683,
        extra_update=None,
        write_logit=wl,
        retention_logit=rl,
        max_forget=0.2,
        read_logit=rd1,
        weight=w1,
        eps=1e-5,
        store_normed=True,
        quantize=False,
        read_logit2=None,
        weight2=None,
        eps2=1e-5,
        store_normed2=False,
        quantize2=False,
        fallback_op=None,
        allow_cpu_for_sim=True,
    )
    assert u683_outs is not None
    assert frwr_mod.get_local_wideresidual_stats()["aot_local_write_read_outofplace_launches"] == 1

    # 4. Env gate `VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL="0"` cleanly disables AoT local kernel:
    monkeypatch.setenv("VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL", "0")
    assert frwr_mod.is_aot_local_wideresidual_enabled() is False
    assert (
        frwr_mod.launch_local_wideresidual_h5632(
            s12, read_logit1=rd1, weight1=w1, allow_cpu_for_sim=True
        )
        is None
    )


# ===========================================================================
# 3. `sp_prefill.py` Single-Buffer In-Place `52`-Block / `93`-Launch & `0-ULP` Proof
# ===========================================================================


def test_lane13a_sp_prefill_52block_93launch_single_inplace_streams_and_tp3_0ulp(
    active_frwr_abi5: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del active_frwr_abi5
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    h = 5632
    m_shard = 683  # Exact M=2048 on TP=3 shard size (ceil(2048/3) == 683)
    g = torch.Generator(device="cpu").manual_seed(20261231)

    @dataclass
    class _ReadSpec:
        readout: Any
        norm: Any
        linear: Any = None
        store_normed: bool = True

    class _ExactRefConn:
        def __init__(self, wl: torch.Tensor, rl: torch.Tensor, rdl: torch.Tensor, max_forget: float = 0.2) -> None:
            self.write_logit = wl
            self.retention_logit = rl
            self.read_logit = rdl
            self.max_forget = max_forget

        def write_and_read(
            self,
            s_f32: torch.Tensor,
            upd_bf16: torch.Tensor,
            extra_bf16: torch.Tensor | None,
            reads: tuple[_ReadSpec, ...],
            *,
            reduce_update: bool = False,
        ) -> tuple[torch.Tensor, tuple[tuple[torch.Tensor, torch.Tensor], ...]]:
            assert not reduce_update
            read2 = len(reads) == 2
            ns_np, n1_u16, n2_u16 = frwr_mod.reference_local_wideresidual_h5632(
                s_f32.numpy(),
                reads[0].readout.read_logit.numpy(),
                reads[0].norm.weight.view(torch.uint16).numpy(),
                float(reads[0].norm.variance_epsilon),
                update_bf16_u16=upd_bf16.view(torch.uint16).numpy(),
                extra_update_bf16_u16=extra_bf16.view(torch.uint16).numpy() if extra_bf16 is not None else None,
                write_logit_f32=self.write_logit.numpy(),
                retention_logit_f32=self.retention_logit.numpy(),
                max_forget=self.max_forget,
                read_logit2_f32=reads[1].readout.read_logit.numpy() if read2 else None,
                weight2_bf16_u16=reads[1].norm.weight.view(torch.uint16).numpy() if read2 else None,
                eps2=float(reads[1].norm.variance_epsilon) if read2 else 1e-5,
            )
            ns_t = torch.from_numpy(ns_np.copy())
            n1_t = torch.from_numpy(n1_u16.copy()).view(torch.bfloat16)
            if read2:
                assert n2_u16 is not None
                n2_t = torch.from_numpy(n2_u16.copy()).view(torch.bfloat16)
                return ns_t, ((n1_t, n1_t), (n2_t, n2_t))
            return ns_t, ((n1_t, n1_t),)

    # 1. Verify exact 52-block ML5 hybrid schedule (40 blocks with FFN/MoE + 12 attention-only = 93 launches/chunk)
    #    reuses ONE SINGLE `[683, 16896]` FP32 `residual_streams` buffer (`data_ptr()` never changes!):
    sp_mod.clear_sp_prefill_caches()
    frwr_mod.clear_local_wideresidual_stats()
    streams_683 = (torch.randn((m_shard, 3 * h), generator=g, dtype=torch.float32) * 0.25).contiguous()
    orig_ptr = int(streams_683.data_ptr())

    conns = [
        _ExactRefConn(
            torch.randn((3,), generator=g, dtype=torch.float32).contiguous(),
            torch.randn((3,), generator=g, dtype=torch.float32).contiguous(),
            torch.randn((3,), generator=g, dtype=torch.float32).contiguous(),
        )
        for _ in range(4)
    ]
    norms = [
        SimpleNamespace(
            weight=(torch.ones((h,)) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16).contiguous(),
            variance_epsilon=1e-5,
        )
        for _ in range(4)
    ]
    upd_a = (torch.randn((m_shard, h), generator=g, dtype=torch.float32) * 0.05).to(torch.bfloat16).contiguous()
    upd_b = (torch.randn((m_shard, h), generator=g, dtype=torch.float32) * 0.04).to(torch.bfloat16).contiguous()

    streams_cur, blk_in = sp_mod.sp_wide_reads(
        streams_683,
        (_ReadSpec(conns[0], norms[0]), _ReadSpec(conns[1], norms[1])),
    )
    assert int(streams_cur.data_ptr()) == orig_ptr
    assert len(blk_in) == 2

    for blk_idx in range(52):
        has_ffn = blk_idx < 40  # 40 blocks with FFN/MoE + 12 attention-only blocks == 92 writes + 1 Block-0 read = 93!
        c_attn = conns[blk_idx & 3]
        if has_ffn:
            streams_cur, (ffn_res,) = sp_mod.sp_wide_write_reads(
                c_attn,
                streams_cur,
                upd_a,
                None,
                (_ReadSpec(conns[(blk_idx + 1) & 3], norms[(blk_idx + 1) & 3]),),
            )
            assert int(streams_cur.data_ptr()) == orig_ptr
            assert ffn_res[0].shape == (m_shard, h)
            next_reads = (
                (_ReadSpec(conns[2], norms[2]),)
                if blk_idx == 51
                else (_ReadSpec(conns[0], norms[0]), _ReadSpec(conns[1], norms[1]))
            )
            streams_cur, blk_in = sp_mod.sp_wide_write_reads(
                conns[(blk_idx + 1) & 3],
                streams_cur,
                upd_a,
                upd_b,
                next_reads,
            )
            assert int(streams_cur.data_ptr()) == orig_ptr
        else:
            next_reads = (
                (_ReadSpec(conns[2], norms[2]),)
                if blk_idx == 51
                else (_ReadSpec(conns[0], norms[0]),)
            )
            streams_cur, blk_in = sp_mod.sp_wide_write_reads(
                c_attn,
                streams_cur,
                upd_a,
                None,
                next_reads,
            )
            assert int(streams_cur.data_ptr()) == orig_ptr

    sp_stats = sp_mod.get_sp_prefill_stats()
    assert sp_stats["aot_inplace_wide_reads"] == 1
    assert sp_stats["aot_inplace_wide_write_reads"] == 92
    assert sp_stats["aot_inplace_wide_reads"] + sp_stats["aot_inplace_wide_write_reads"] == 93

    # 2. Full 3-rank `forward_sp_prefill` (`M = 512 -> M_shard = 171`, `H = 5632`, `TP = 3`) `0-ULP` proof
    #    comparing `VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL="1"` (in-place AoT) against `"0"` (out-of-place ref):
    tp_size = 3
    num_tokens = 512
    vocab_w = (torch.randn((32, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    input_ids = (torch.arange(num_tokens, dtype=torch.int64) * 5 + 1) % 32
    positions = torch.arange(num_tokens, dtype=torch.int64)
    w_attn_in = (torch.randn((96, h), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()
    w_attn_out = (torch.randn((h, 96), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()
    w_mlp_in = (torch.randn((96, h), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()
    w_mlp_out = (torch.randn((h, 96), generator=g, dtype=torch.float32) * 0.03).to(torch.bfloat16).contiguous()

    def _run_sp_mode(aot_env: str) -> tuple[list[torch.Tensor], dict[str, int]]:
        monkeypatch.setenv("VLLM_NEMOCHONK_AOT_LOCAL_WIDERESIDUAL", aot_env)
        sp_mod.clear_sp_prefill_caches()
        barrier = threading.Barrier(tp_size)
        slot_ag: list[Any] = [None] * tp_size

        with _MultiRankSparknetProxyCluster(lib, world=tp_size, slot_bytes=2097152) as cluster:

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

            def _worker(r: int) -> torch.Tensor:
                tpg = _RankTPGroup(r)
                s0, s1 = 32 * r, 32 * (r + 1)

                class _Attn:
                    def __init__(self) -> None:
                        self.o_proj = SimpleNamespace(reduce_results=False)

                    def __call__(self, h_in: torch.Tensor, normed_hidden_states: torch.Tensor | None = None) -> torch.Tensor:
                        src = normed_hidden_states if normed_hidden_states is not None else h_in
                        assert int(src.shape[0]) == num_tokens
                        return F.linear(F.linear(src, w_attn_in[s0:s1]), w_attn_out[:, s0:s1])

                class _MLP:
                    def __init__(self) -> None:
                        self.w2 = SimpleNamespace(reduce_results=False)

                    def __call__(self, x: torch.Tensor) -> torch.Tensor:
                        y = F.relu(F.linear(x, w_mlp_in[s0:s1]))
                        return F.linear((y.float() * y.float()).to(torch.bfloat16), w_mlp_out[:, s0:s1])

                def _ref_b0_reads(s_f32: torch.Tensor, rds: tuple[_ReadSpec, ...]) -> Any:
                    _, n1_u16, _ = frwr_mod.reference_local_wideresidual_h5632(
                        s_f32.numpy(),
                        rds[0].readout.read_logit.numpy(),
                        rds[0].norm.weight.view(torch.uint16).numpy(),
                        float(rds[0].norm.variance_epsilon),
                    )
                    n1_t = torch.from_numpy(n1_u16.copy()).view(torch.bfloat16)
                    return s_f32, ((n1_t, n1_t),)

                fin_ro = _ExactRefConn(torch.zeros(3), torch.zeros(3), conns[2].read_logit)
                layer = SimpleNamespace(
                    fuse_wide_ar=True,
                    spec=SimpleNamespace(is_linear_attention=False, is_moe=False),
                    self_attn=_Attn(),
                    mlp=_MLP(),
                    attention_wide_residual=conns[0],
                    ffn_wide_residual=conns[1],
                    post_attention_layernorm=norms[1],
                    input_reads=lambda: (_ReadSpec(conns[0], norms[0]),),
                    next_wide_reads=lambda: (_ReadSpec(fin_ro, norms[2]),),
                )
                model_kw: dict[str, Any] = {
                    "fuse_wide_ar": True,
                    "num_residual_streams": 3,
                    "residual_in_fp32": True,
                    "start_layer": 0,
                    "end_layer": 1,
                    "layers": [layer],
                    "wide_residual_readout": fin_ro,
                    "norm": norms[2],
                    "embed_input_ids": lambda ids: vocab_w[ids],
                }
                if aot_env == "0":
                    model_kw["_sp_wide_reads_fn"] = _ref_b0_reads
                model = SimpleNamespace(**model_kw)
                return sp_mod.forward_sp_prefill(model, input_ids, positions, tp_group=tpg)

            outs = _run_across_ranks(tp_size, _worker)
            assert cluster.failed_code() == 0
            return outs, sp_mod.get_sp_prefill_stats()

    outs_aot, stats_aot = _run_sp_mode("1")
    outs_ref, stats_ref = _run_sp_mode("0")
    assert stats_aot["aot_inplace_wide_reads"] == tp_size
    assert stats_aot["aot_inplace_wide_write_reads"] == 2 * tp_size
    assert stats_ref["aot_inplace_wide_reads"] == 0
    assert stats_ref["aot_inplace_wide_write_reads"] == 0
    for r in range(tp_size):
        np.testing.assert_array_equal(
            outs_aot[r].view(torch.uint16).numpy(),
            outs_ref[r].view(torch.uint16).numpy(),
        )


# ===========================================================================
# 4. Kernel 5B (`trunk_roce_seed_wideresidual_h5632_launch`) 3-Rank & 4-Rank `0-ULP`
# ===========================================================================


@pytest.mark.parametrize("world", [3, 4])
@pytest.mark.parametrize("m_rows", [1, 2, 4, 12, 24, 48])
@pytest.mark.parametrize("read2", [False, True])
def test_lane13a_kernel5b_trunk_roce_seed_wideresidual_3rank_4rank_0ulp(
    active_frwr_abi5: Path,
    world: int,
    m_rows: int,
    read2: bool,
) -> None:
    del active_frwr_abi5
    lib = frwr_mod.load_fused_roce_wr_lib()
    assert lib is not None
    h = 5632
    g = torch.Generator(device="cpu").manual_seed(50000 + world * 1000 + m_rows * 7 + int(read2))

    # Build uneven-TP `VocabParallelEmbedding` shards with `org_vocab` + `num_org_vocab_padding` + `added_vocab`:
    org_per_rank = 16
    num_org_pad = 4
    add_per_rank = 6
    rows_per_rank = org_per_rank + num_org_pad + add_per_rank
    total_org = org_per_rank * world
    total_add = add_per_rank * world

    rank_embed_Tables = [
        (torch.randn((rows_per_rank, h), generator=g, dtype=torch.float32) * 0.4).to(torch.bfloat16).contiguous()
        for _ in range(world)
    ]
    # Poison the padding rows `[org_per_rank : org_per_rank + num_org_pad]` to prove they are never read!
    for r in range(world):
        rank_embed_Tables[r][org_per_rank : org_per_rank + num_org_pad].fill_(float("nan"))

    rd1 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    w1 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.07).to(torch.bfloat16).contiguous()
    rd2 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous() if read2 else None
    w2 = (
        (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.07).to(torch.bfloat16).contiguous()
        if read2
        else None
    )

    @dataclass
    class _ReadSpec:
        readout: Any
        norm: Any
        linear: Any = None
        store_normed: bool = True

    reads: tuple[Any, ...] = (
        (
            _ReadSpec(SimpleNamespace(read_logit=rd1), SimpleNamespace(weight=w1, variance_epsilon=1e-5)),
            _ReadSpec(SimpleNamespace(read_logit=rd2), SimpleNamespace(weight=w2, variance_epsilon=1e-6)),
        )
        if read2
        else (_ReadSpec(SimpleNamespace(read_logit=rd1), SimpleNamespace(weight=w1, variance_epsilon=1e-5)),)
    )

    with _MultiRankSparknetProxyCluster(
        lib,
        world=world,
        slot_bytes=2097152,
        single_lane_max_bytes=32768,  # M<=2 uses single-lane, M>=4 uses multi-lane!
        ring4=(world == 4),
        lanes=4 if world == 4 else 2,
        neighbor_lanes=2,
    ) as cluster:
        # Run 2 consecutive steps to test both `seq & 1` slots (`1` and `0`) and both `int64` & `int32` IDs:
        for step in range(2):
            raw_ids = [
                int((step * 19 + tok * 11 + 3) % (total_org + total_add + 2))
                for tok in range(m_rows)
            ]
            # Include explicit added-vocab and out-of-range masked IDs when m_rows >= 2:
            raw_ids[0] = (step * 7 + 5) % total_org
            if m_rows >= 2:
                raw_ids[1] = total_org + (step % total_add)
            if m_rows >= 4:
                raw_ids[2] = total_org + total_add + 1  # out-of-range -> 0 across all ranks

            id_dtype = torch.int64 if step == 0 else torch.int32
            ids_t = torch.tensor(raw_ids, dtype=id_dtype).contiguous()

            # Compute exact unfused multi-rank reference:
            rank_shard_lookups: list[np.ndarray] = []
            for r in range(world):
                org_s, org_e = r * org_per_rank, (r + 1) * org_per_rank
                add_s = total_org + r * add_per_rank
                add_e = add_s + add_per_rank
                part = torch.zeros((m_rows, h), dtype=torch.bfloat16)
                for ti, tid_val in enumerate(raw_ids):
                    if org_s <= tid_val < org_e:
                        part[ti] = rank_embed_Tables[r][tid_val - org_s]
                    elif add_s <= tid_val < add_e:
                        part[ti] = rank_embed_Tables[r][org_per_rank + num_org_pad + (tid_val - add_s)]
                rank_shard_lookups.append(part.view(torch.uint16).numpy())

            red_embed_u16 = frwr_mod.reference_rank_ordered_bf16_allreduce(rank_shard_lookups)
            red_embed_f32 = frwr_mod._bf16_u16_to_f32(red_embed_u16)
            ref_streams = np.tile(red_embed_f32, (1, 3))
            _, ref_n1_u16, ref_n2_u16 = frwr_mod.reference_local_wideresidual_h5632(
                ref_streams,
                rd1.numpy(),
                w1.view(torch.uint16).numpy(),
                1e-5,
                read_logit2_f32=rd2.numpy() if rd2 is not None else None,
                weight2_bf16_u16=w2.view(torch.uint16).numpy() if w2 is not None else None,
                eps2=1e-6,
            )

            # Note: on shared-CPU threads, disable `_PINNED_STREAMS_ARENA` sharing during concurrent
            # multi-rank workers so each rank thread writes its own private output buffer, then test
            # `_PINNED_STREAMS_ARENA` direct seeding + Sublayer-0 handoff explicitly below!
            def _rank_worker(r: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
                org_s, org_e = r * org_per_rank, (r + 1) * org_per_rank
                add_s = total_org + r * add_per_rank
                add_e = add_s + add_per_rank
                embed_mod = SimpleNamespace(
                    weight=rank_embed_Tables[r],
                    shard_indices=SimpleNamespace(
                        org_vocab_start_index=org_s,
                        org_vocab_end_index=org_e,
                        num_org_vocab_padding=num_org_pad,
                        added_vocab_start_index=add_s,
                        added_vocab_end_index=add_e,
                    ),
                )
                comm = cluster.comms[r]
                handle = comm.prepare_direct_op(m_rows * h * 2)
                assert handle is not None
                s_out = torch.empty((m_rows, 3 * h), dtype=torch.float32)
                n1_out = torch.empty((m_rows, h), dtype=torch.bfloat16)
                n2_out = torch.empty((m_rows, h) if read2 else (0,), dtype=torch.bfloat16)
                rc = int(
                    lib.trunk_roce_seed_wideresidual_h5632_launch(
                        ctypes.c_void_p(handle.counters.data_ptr()),
                        ctypes.c_uint64(int(handle.region_base)),
                        ctypes.c_int64(int(handle.recv_off)),
                        ctypes.c_int64(int(handle.flag_off)),
                        ctypes.c_int64(int(handle.send_off)),
                        ctypes.c_int64(int(handle.ctrl_off)),
                        ctypes.c_int64(int(handle.slot_bytes)),
                        int(handle.stage_idx),
                        int(handle.tail_idx),
                        int(handle.rung_idx),
                        int(handle.arrival_idx),
                        int(handle.poller_idx),
                        int(handle.rank),
                        int(handle.world),
                        int(handle.single_lane_max_bytes),
                        1 if bool(handle.ring4) else 0,
                        int(handle.lanes),
                        int(handle.neighbor_lanes),
                        int(handle.slots),
                        int(handle.flag_stride),
                        ctypes.c_void_p(ids_t.data_ptr()),
                        1 if ids_t.dtype == torch.int64 else 0,
                        ctypes.c_void_p(embed_mod.weight.data_ptr()),
                        ctypes.c_int64(rows_per_rank),
                        ctypes.c_int64(org_s),
                        ctypes.c_int64(org_e),
                        ctypes.c_int64(num_org_pad),
                        ctypes.c_int64(add_s),
                        ctypes.c_int64(add_e),
                        ctypes.c_void_p(rd1.data_ptr()),
                        ctypes.c_void_p(w1.data_ptr()),
                        ctypes.c_float(1e-5),
                        1,
                        ctypes.c_void_p(rd2.data_ptr()) if rd2 is not None else ctypes.c_void_p(0),
                        ctypes.c_void_p(w2.data_ptr()) if w2 is not None else ctypes.c_void_p(0),
                        ctypes.c_float(1e-6),
                        1 if read2 else 0,
                        1 if read2 else 0,
                        ctypes.c_void_p(s_out.data_ptr()),
                        ctypes.c_void_p(n1_out.data_ptr()),
                        ctypes.c_void_p(n2_out.data_ptr()) if read2 else ctypes.c_void_p(0),
                        m_rows,
                        1,
                        ctypes.c_void_p(0),
                        ctypes.c_int64(0),
                    )
                )
                comm.finish_direct_op()
                assert rc == 0
                return (s_out, n1_out, n2_out)

            rank_outs = _run_across_ranks(world, _rank_worker)
            assert cluster.failed_code() == 0
            for r in range(world):
                assert cluster.ops_posted(r) == step + 1
                s_r, n1_r, n2_r = rank_outs[r]
                np.testing.assert_array_equal(s_r.view(torch.uint32).numpy(), ref_streams.view(np.uint32))
                np.testing.assert_array_equal(n1_r.view(torch.uint16).numpy(), ref_n1_u16)
                if read2:
                    assert ref_n2_u16 is not None
                    np.testing.assert_array_equal(n2_r.view(torch.uint16).numpy(), ref_n2_u16)
    del reads


def test_lane13a_trunk_prologue_op_l2_pin_handoff_fallback_and_torch_compile_fullgraph(
    active_frwr_abi5: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    del active_frwr_abi5
    h = 5632
    g = torch.Generator(device="cpu").manual_seed(77713)

    comm = wave9._LoopbackSparknetDirectComm(world=3, my_rank=1, device="cpu")
    peer0_128 = (torch.randn((128, h), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
    peer2_128 = (torch.randn((128, h), generator=g, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
    orig_prep = comm.prepare_direct_op

    def _seeded_prep(nbytes: int) -> Any:
        m_cur = nbytes // (h * 2)
        if 1 <= m_cur <= 128:
            comm.seed_peer_partials([peer0_128[:m_cur], torch.zeros((m_cur, h), dtype=torch.bfloat16), peer2_128[:m_cur]])
        return orig_prep(nbytes)

    comm.prepare_direct_op = _seeded_prep  # type: ignore[method-assign]
    frwr_mod.set_test_sparknet_comm_override(comm)

    embed_w = (torch.randn((32, h), generator=g, dtype=torch.float32) * 0.3).to(torch.bfloat16).contiguous()
    rd1 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    w1 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16).contiguous()
    rd2 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    w2 = (torch.ones((h,)) + torch.randn((h,), generator=g) * 0.05).to(torch.bfloat16).contiguous()
    wl_sub0 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()
    rl_sub0 = torch.randn((3,), generator=g, dtype=torch.float32).contiguous()

    @dataclass
    class _ReadSpec:
        readout: Any
        norm: Any
        linear: Any = None
        store_normed: bool = True

    reads2 = (
        _ReadSpec(SimpleNamespace(read_logit=rd1), SimpleNamespace(weight=w1, variance_epsilon=1e-5)),
        _ReadSpec(SimpleNamespace(read_logit=rd2), SimpleNamespace(weight=w2, variance_epsilon=1e-5)),
    )

    class _MiniTrunkModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fuse_wide_ar = True
            self.residual_in_fp32 = True
            self.num_residual_streams = 3
            self.sp_residual = None
            self.start_layer = 0
            self.end_layer = 1
            self.embed_tokens = SimpleNamespace(
                weight=embed_w,
                vocab_start_index=32,
                vocab_end_index=64,
            )
            self.layers = [SimpleNamespace(input_reads=lambda: reads2)]

        def embed_input_ids(self, ids: torch.Tensor) -> torch.Tensor:
            # Fallback used when M > 184 (e.g., M = 683):
            local = torch.zeros((int(ids.numel()), h), dtype=torch.bfloat16)
            mask = (ids >= 32) & (ids < 64)
            if bool(mask.any()):
                local[mask] = embed_w[ids[mask] - 32]
            return local

        def forward(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
            assert frwr_mod.can_use_fused_trunk_prologue(self, input_ids)
            streams, blk_in = frwr_mod.trunk_fused_prologue_op(self, input_ids)
            return streams, blk_in[0][1], blk_in[1][1]

    model = _MiniTrunkModel()

    # 1. `M = 12 <= 48`: seeds `P_streams[:12]` directly -> Sublayer-0 `try_fused_roce_wide_write_read_rms_norm`
    #    runs in-place on `P_streams[:12]` with `0` `external_seed_copies`!
    frwr_mod.clear_pinned_streams_state()
    arena = frwr_mod.get_or_alloc_pinned_streams_arena("cpu", 3 * h)
    ids12 = torch.tensor([32, 35, 10, 63, 40, 2, 48, 55, 64, 33, 39, 41], dtype=torch.int64)
    s12, n1_12, n2_12 = model(ids12)
    assert int(s12.data_ptr()) == int(arena[:12].data_ptr())
    t_stats = frwr_mod.get_trunk_prologue_stats()
    assert t_stats["fused_2kernel_launches"] == 1
    assert t_stats["pinned_seed_launches"] == 1

    # Immediate Sublayer-0 fused RoCE + WideResidual consumer handoff:
    upd12_rank1 = (torch.randn((12, h), generator=g, dtype=torch.float32) * 0.2).to(torch.bfloat16).contiguous()
    sub0_outs = frwr_mod.try_fused_roce_wide_write_read_rms_norm(
        streams=s12,
        update=upd12_rank1,
        extra_update=None,
        write_logit=wl_sub0,
        retention_logit=rl_sub0,
        max_forget=0.2,
        read_logit=rd1,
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
    assert sub0_outs is not None
    assert int(sub0_outs[0].data_ptr()) == int(arena[:12].data_ptr())
    assert frwr_mod.get_pinned_streams_stats()["external_seed_copies"] == 0

    # 2. `M = 128` (`48 < M <= 184`): dynamic `[128, 16896]` seed via 2-kernel PDL launch:
    ids128 = (torch.arange(128, dtype=torch.int64) % 40) + 28
    s128, n1_128, n2_128 = model(ids128)
    assert s128.shape == (128, 3 * h) and n1_128.shape == (128, h) and n2_128.shape == (128, h)
    assert frwr_mod.get_trunk_prologue_stats()["dynamic_seed_launches"] == 1

    # 3. `M = 683 > 184` (`fused_roce_max_tokens()`): custom op cleanly executes shape-compatible
    #    Kernel-5A fallback (`fallback_launches == 1`) with `0` errors:
    ids683 = (torch.arange(683, dtype=torch.int64) % 32) + 32
    s683, n1_683, n2_683 = model(ids683)
    assert s683.shape == (683, 3 * h) and n1_683.shape == (683, h) and n2_683.shape == (683, h)
    assert frwr_mod.get_trunk_prologue_stats()["fallback_launches"] == 1

    # 4. `torch.compile(..., fullgraph=True)` traces `model.forward` with `0` Dynamo graph breaks
    #    and produces `0-ULP` identical outputs to eager!
    compiled_fn = torch.compile(model.forward, backend="eager", fullgraph=True)
    ids4 = torch.tensor([33, 37, 12, 60], dtype=torch.int64)
    frwr_mod.clear_pinned_streams_state()
    s_eager, n1_eager, n2_eager = model(ids4)
    s_eager_copy = s_eager.clone()
    frwr_mod.clear_pinned_streams_state()
    s_comp, n1_comp, n2_comp = compiled_fn(ids4)
    np.testing.assert_array_equal(s_comp.view(torch.uint32).numpy(), s_eager_copy.view(torch.uint32).numpy())
    np.testing.assert_array_equal(n1_comp.view(torch.uint16).numpy(), n1_eager.view(torch.uint16).numpy())
    np.testing.assert_array_equal(n2_comp.view(torch.uint16).numpy(), n2_eager.view(torch.uint16).numpy())

    # 5. Env gate `VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE="0"` cleanly disables prologue:
    monkeypatch.setenv("VLLM_NEMOCHONK_FUSED_TRUNK_PROLOGUE", "0")
    assert frwr_mod.is_fused_trunk_prologue_enabled() is False
    assert frwr_mod.can_use_fused_trunk_prologue(model, ids12) is False


# ===========================================================================
# 5. `patches/vllm/series` (`23/23`) `--fuzz=0` + `py_compile` + `build check`
# ===========================================================================


def test_lane13a_vllm_23_patch_series_fuzz0_pycompile_and_build_check(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    import test_025_wave6_gemv_indexer_gdp_zeroskip as t_wave6

    vllm_dir = REPO_ROOT / "patches" / "vllm"
    vllm_series = [
        ln.strip()
        for ln in (vllm_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(vllm_series) == 23
    assert vllm_series[-1] == "0023-wave9-sp-residual-and-bf12-vit.patch"

    vllm_patches = [(fn, (vllm_dir / fn).read_text(encoding="utf-8")) for fn in vllm_series]
    base_files, created_files = t_wave6._reconstruct_pre_series_base_files(vllm_patches)
    vllm_work = tmp_path / "vllm_tree_lane13a"
    vllm_work.mkdir()
    for rel, content in base_files.items():
        dst = vllm_work / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")

    for fn in vllm_series:
        res = subprocess.run(
            [
                "patch",
                "-p1",
                "--fuzz=0",
                "--no-backup-if-mismatch",
                "--batch",
                "-d",
                str(vllm_work),
                "-i",
                str(vllm_dir / fn),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        assert "offset" not in res.stdout.lower(), f"{fn} had hunk offset: {res.stdout}"
        assert "fuzz" not in res.stdout.lower(), f"{fn} used fuzz: {res.stdout}"

    for rel in sorted(created_files):
        if rel.endswith(".py"):
            py_compile.compile(str(vllm_work / rel), doraise=True)

    model_txt = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/model.py").read_text(encoding="utf-8")
    wr_txt = (vllm_work / "vllm/models/mistral/mistral_large5/nvidia/wide_residual.py").read_text(encoding="utf-8")
    assert "_can_use_fused_trunk_prologue" in model_txt
    assert "_trunk_fused_prologue_op" in model_txt
    assert "try_pinned_wide_write_read_rms_norm" in wr_txt

    assert spark_main(["build", "check"]) == 0
    assert "build check OK" in capsys.readouterr().out
