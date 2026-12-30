# SPDX-License-Identifier: Apache-2.0
"""Wave 11C (`feat/lane-roce-l2-thp`) Offline M3 `0-ULP` Verification Suite.

Verifies all Wave 11C GB10 `2 MiB` THP (`MADV_HUGEPAGE`) + GPU-L2-cached
`LockedHostMemory` transport upgrades across the 4 disjoint lane files without
mutating `patches/sparknet/*` or `upstreams.lock.json`:

1. `roce_guard.py` — `2 MiB`-Aligned `MADV_HUGEPAGE` THP `LockedHostMemory`
   (`SPARKNET_ROCE_THP`, default `"1"`):
   - Rounds physical VMA size up to an exact `2 MiB` (`0x200000`) multiple while
     exposing exact logical `self.nbytes` and sliced `self.tensor` (`.numel() == nbytes`).
   - Over-allocates by `+ 2 MiB` via `libc.mmap` and trims unaligned head/tail
     fragments via `libc.munmap` so `address % 0x200000 == 0`.
   - Enforces strict acquisition syscall order:
     `mmap` -> `munmap` trim -> `madvise(MADV_HUGEPAGE=14)` -> `memset` ->
     `mlock` (+ `/proc/self/smaps` `VmFlags: lo` check) -> `cudaHostRegisterMapped(2)` ->
     `cudaHostGetDevicePointer` (`device_ptr == host_ptr`).
   - Enforces strict reverse teardown order in `close()`:
     `cudaHostUnregister` -> `munlock` -> `munmap`.

2. `roce_guard.py` — Scoped `RoceOneshotAllReduce._region` GPU-L2 `LockedHostMemory`
   (`VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2`, default `"1"`):
   - Intercepts `torch.zeros(self._layout.total_bytes, dtype=torch.uint8, pin_memory=True)`
     inside `RoceOneshotAllReduce.__init__` *before* `ibv_reg_mr`, leaving all
     other `torch.zeros` calls untouched and restoring `torch.zeros` on exit.
   - Guarantees `ibv_reg_mr` receives the exact `2 MiB`-aligned `LockedHostMemory.address`
     and `RoceOneshotAllReduce.close()` executes:
     `ibv_dereg_mr` -> `cudaHostUnregister` -> `munlock` -> `munmap`.
   - Cleanly disables each hook via `VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2=0`
     and `SPARKNET_ROCE_THP=0`.

3. `csrc/direct_pread.c` — `2 MiB`-Aligned `MADV_HUGEPAGE` Bounce-Ring Slab
   (`VLLM_NEMOCHONK_DIRECT_IO_THP`, default `"1"`):
   - Compiles cleanly with `clang -Wall -Wextra -Werror`.
   - Proves `2 MiB` alignment (`0x200000`), `2 MiB`-rounded `buffers_map_bytes`,
     strict `mmap` -> `munmap` trim -> `madvise(14)` -> `memset` -> `mlock` ->
     `cudaHostRegister` acquisition order, and `dp_uring_teardown` ->
     `cudaHostUnregister` -> `munlock` -> `munmap` teardown order.

4. `host/kernel-memory/spark-ds41f-kernel-memory`:
   - Keeps global `transparent_hugepage/enabled = never` and `vm.min_free_kbytes = 45166`
     on `64 KiB` kernels while setting `hugepages-524288kB/enabled = never` and
     `hugepages-2048kB/enabled = madvise`.
"""

from __future__ import annotations

import ctypes
import hashlib
import importlib.util
import json
import mmap
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from types import ModuleType, SimpleNamespace
from typing import Any

import numpy as np
import pytest
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
CSRC_DIR = PKG_SRC / "spark_nemochonk" / "csrc"
for _p in (PKG_SRC, REPO_ROOT):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from spark_nemochonk import roce_guard  # noqa: E402

THP_ALIGN = 2 << 20  # 0x200000 (2 MiB)


def _extract_new_file_from_patch(patch_path: Path, rel_target: str) -> str:
    """Extract a newly added file's body directly from a unified git patch."""
    lines = patch_path.read_text(encoding="utf-8").splitlines()
    marker = f"+++ b/{rel_target}"
    in_file = False
    out: list[str] = []
    for line in lines:
        if not in_file:
            if line.strip() == marker:
                in_file = True
            continue
        if line.startswith("diff --git "):
            break
        if line.startswith("@@ "):
            continue
        if line.startswith("+"):
            out.append(line[1:])
        elif line.startswith(" "):
            out.append(line[1:])
    assert out, f"Failed to extract {rel_target} from {patch_path}"
    return "\n".join(out) + "\n"


def _load_real_0013_host_memory_module(tmp_path: Path, mod_name: str) -> ModuleType:
    """Load the exact `sparknet/oneshot/host_memory.py` defined in `patches/sparknet/0013`."""
    patch_0013 = (
        REPO_ROOT / "patches" / "sparknet" / "0013-Lock-the-host-memory-that-kernels-read.patch"
    )
    src = _extract_new_file_from_patch(patch_0013, "sparknet/oneshot/host_memory.py")
    hm_file = tmp_path / f"{mod_name}.py"
    hm_file.write_text(src, encoding="utf-8")
    spec = importlib.util.spec_from_file_location(mod_name, hm_file)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ===========================================================================
# 1. Zero `patches/sparknet/*` Mutation & Real `0013` `LockedHostMemory` THP Hook
# ===========================================================================


def test_sparknet_patches_untouched_and_locked_host_memory_2mib_thp_order(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Verify `patches/sparknet/*` and `upstreams.lock.json` remain 100% untouched:
    sn_dir = REPO_ROOT / "patches" / "sparknet"
    series = [
        ln.strip()
        for ln in (sn_dir / "series").read_text(encoding="utf-8").splitlines()
        if ln.strip() and not ln.strip().startswith("#")
    ]
    assert len(series) == 13
    for ln in (sn_dir / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        if ln.strip():
            digest, fname = ln.strip().split(None, 1)
            assert hashlib.sha256((sn_dir / fname.strip()).read_bytes()).hexdigest() == digest

    upstreams = json.loads((REPO_ROOT / "upstreams.lock.json").read_text(encoding="utf-8"))
    assert upstreams["sources"]["sparknet"]["expected_tree"] == "b0b7e7af830412b30c07bb52340aed065f59792f"
    assert upstreams["sources"]["sparknet"]["patch_count"] == 13

    # Load exact `0013` `host_memory.py` into `sparknet.oneshot.host_memory`:
    hm_mod = _load_real_0013_host_memory_module(tmp_path, "_test_sn_host_memory_thp")
    for pkg in ("sparknet", "sparknet.oneshot"):
        monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "sparknet.oneshot.host_memory", hm_mod)
    monkeypatch.setattr(roce_guard.sys, "platform", "linux")
    monkeypatch.setenv("SPARKNET_ROCE_THP", "1")

    assert roce_guard.install_roce_locked_thp_hooks() is True
    # Idempotent re-install check:
    hooked_init = hm_mod.LockedHostMemory.__init__
    hooked_close = hm_mod.LockedHostMemory.close
    assert roce_guard.install_roce_locked_thp_hooks() is True
    assert hm_mod.LockedHostMemory.__init__ is hooked_init
    assert hm_mod.LockedHostMemory.close is hooked_close

    # Wrap REAL OS `mmap`/`munmap` + `ctypes.memset` to test real VM trimming & tensor memory
    # while recording exact syscall sequence and arguments:
    real_libc = roce_guard._load_posix_libc()
    real_memset = ctypes.memset
    events: list[tuple[Any, ...]] = []
    registered_ranges: dict[int, int] = {}
    force_raw_offset: int | None = None
    active_extra_raw: list[tuple[int, int]] = []

    def tracked_mmap(addr: Any, length: int, prot: int, flags: int, fd: int, offset: int) -> int:
        if force_raw_offset is not None:
            # Allocate +2 MiB extra so we can return a deterministic misaligned or aligned start:
            big_len = int(length) + THP_ALIGN
            base = int(real_libc.mmap(None, big_len, prot, flags, fd, offset))
            aligned_base = (base + THP_ALIGN - 1) & ~(THP_ALIGN - 1)
            chosen = aligned_base + force_raw_offset
            pre = chosen - base
            post = (base + big_len) - (chosen + int(length))
            if pre > 0:
                assert real_libc.munmap(base, pre) == 0
            if post > 0:
                assert real_libc.munmap(chosen + int(length), post) == 0
            events.append(("mmap", int(length), chosen))
            return chosen
        ptr = int(real_libc.mmap(addr, int(length), prot, flags, fd, offset))
        events.append(("mmap", int(length), ptr))
        return ptr

    def tracked_munmap(addr: int, length: int) -> int:
        events.append(("munmap", int(addr), int(length)))
        return int(real_libc.munmap(int(addr), int(length)))

    def tracked_madvise(addr: int, length: int, advice: int) -> int:
        events.append(("madvise", int(addr), int(length), int(advice)))
        return 0

    def tracked_memset(addr: int, val: int, count: int) -> Any:
        events.append(("memset", int(addr), int(val), int(count)))
        return real_memset(int(addr), int(val), int(count))

    mlock_rc = 0
    is_locked_ok = True
    register_rc = 0
    dev_ptr_delta = 0

    def tracked_mlock(addr: int, length: int) -> int:
        events.append(("mlock", int(addr), int(length)))
        if mlock_rc != 0:
            ctypes.set_errno(12)
            return mlock_rc
        return 0

    def tracked_munlock(addr: int, length: int) -> int:
        events.append(("munlock", int(addr), int(length)))
        return 0

    def tracked_is_locked(addr: int, length: int) -> bool:
        events.append(("is_locked", int(addr), int(length)))
        return is_locked_ok

    class FakeCudart:
        def cudaHostRegister(self, addr: int, length: int, flags: int) -> int:  # noqa: N802
            events.append(("cudaHostRegister", int(addr), int(length), int(flags)))
            if register_rc == 0:
                registered_ranges[int(addr)] = int(length)
            return register_rc

        def cudaHostGetDevicePointer(self, out_ptr: Any, addr: int, flags: int) -> int:  # noqa: N802
            events.append(("cudaHostGetDevicePointer", int(addr), int(flags)))
            out_ptr._obj.value = int(addr) + dev_ptr_delta
            return 0

        def cudaHostUnregister(self, addr: int) -> int:  # noqa: N802
            events.append(("cudaHostUnregister", int(addr)))
            registered_ranges.pop(int(addr), None)
            return 0

    fake_libc = SimpleNamespace(
        mmap=tracked_mmap,
        munmap=tracked_munmap,
        madvise=tracked_madvise,
        mlock=tracked_mlock,
        munlock=tracked_munlock,
    )
    fake_cudart = FakeCudart()
    monkeypatch.setattr(hm_mod, "_load_libc", lambda: fake_libc)
    monkeypatch.setattr(hm_mod, "_load_cudart", lambda: fake_cudart)
    monkeypatch.setattr(hm_mod, "is_locked", tracked_is_locked)
    monkeypatch.setattr(roce_guard.ctypes, "memset", tracked_memset)

    # Case 1: Unaligned raw mmap (`+64 KiB` offset) + non-2MiB logical size (`33 MiB + 8192 B` -> `34 MiB` VMA):
    logical_nbytes = (33 << 20) + 8192
    expected_alloc = 34 << 20
    force_raw_offset = 65536
    events.clear()

    mem = hm_mod.LockedHostMemory(logical_nbytes, "RoceOneshotAllReduce region")
    addr = mem.address
    assert addr % THP_ALIGN == 0, f"Expected 2 MiB base alignment, got {addr:#x}"
    assert mem.device_address == addr
    assert mem.device_ptr == addr
    assert mem.nbytes == logical_nbytes
    assert mem._mapped_bytes == expected_alloc
    assert mem._closed is False
    assert mem.tensor is not None
    assert mem.tensor.dtype == torch.uint8
    assert mem.tensor.numel() == logical_nbytes
    assert mem.tensor.data_ptr() == addr
    assert int(mem.tensor.sum().item()) == 0
    assert registered_ranges == {addr: expected_alloc}

    # Verify zero-copy writable tensor/numpy view over the locked 2 MiB-aligned THP region:
    ctrl_np = mem.tensor[logical_nbytes - 64 : logical_nbytes].view(torch.int32).numpy()
    ctrl_np[7] = 60_000_000
    assert int(mem.tensor[logical_nbytes - 64 : logical_nbytes].view(torch.int32)[7].item()) == 60_000_000

    # Strict acquisition order:
    # mmap(alloc + 2MiB) -> munmap(head) -> munmap(tail) -> madvise(14) -> memset -> mlock -> is_locked -> cudaHostRegister(2) -> cudaHostGetDevicePointer
    acq_names = [e[0] for e in events]
    assert acq_names == [
        "mmap",
        "munmap",
        "munmap",
        "madvise",
        "memset",
        "mlock",
        "is_locked",
        "cudaHostRegister",
        "cudaHostGetDevicePointer",
    ]
    assert events[0][1] == expected_alloc + THP_ALIGN
    # Head + retained + tail == over_bytes:
    raw_start = events[0][2]
    assert events[1] == ("munmap", raw_start, addr - raw_start)
    assert events[2] == ("munmap", addr + expected_alloc, THP_ALIGN - (addr - raw_start))
    assert events[3] == ("madvise", addr, expected_alloc, 14)
    assert events[4] == ("memset", addr, 0, expected_alloc)
    assert events[5] == ("mlock", addr, expected_alloc)
    assert events[6] == ("is_locked", addr, expected_alloc)
    assert events[7] == ("cudaHostRegister", addr, expected_alloc, 2)

    # Strict reverse teardown order: cudaHostUnregister -> munlock -> munmap
    events.clear()
    mem.close()
    assert [e[0] for e in events] == ["cudaHostUnregister", "munlock", "munmap"]
    assert events[0] == ("cudaHostUnregister", addr)
    assert events[1] == ("munlock", addr, expected_alloc)
    assert events[2] == ("munmap", addr, expected_alloc)
    assert mem._closed is True
    assert mem.address == 0 and mem.device_address == 0 and mem.device_ptr == 0
    assert registered_ranges == {}

    # Second close() is a strict no-op:
    events.clear()
    mem.close()
    assert events == []

    # Case 2: Already 2 MiB-aligned raw mmap (`head_trim == 0`, only tail `munmap` runs; never `munmap(..., 0)`):
    force_raw_offset = 0
    events.clear()
    mem_aligned = hm_mod.LockedHostMemory(4 << 20, "exact-4mib")
    assert mem_aligned.address % THP_ALIGN == 0
    assert mem_aligned._mapped_bytes == 4 << 20
    assert [e[0] for e in events] == [
        "mmap",
        "munmap",
        "madvise",
        "memset",
        "mlock",
        "is_locked",
        "cudaHostRegister",
        "cudaHostGetDevicePointer",
    ]
    assert events[1][2] == THP_ALIGN  # tail trim == 2 MiB > 0
    mem_aligned.close()
    force_raw_offset = None

    # Case 3: Fail-closed when `mlock` fails -> `munmap` runs, `cudaHostRegister` NEVER runs:
    events.clear()
    mlock_rc = -1
    with pytest.raises(RuntimeError, match="ulimit=memlock=-1:-1"):
        hm_mod.LockedHostMemory(65536, "mlock-fail-test")
    mlock_rc = 0
    assert "cudaHostRegister" not in [e[0] for e in events]
    assert events[-1][0] == "munmap" and events[-1][2] == THP_ALIGN

    # Case 4: Fail-closed when `/proc/self/smaps` `is_locked` returns False -> `munlock` -> `munmap`:
    events.clear()
    is_locked_ok = False
    with pytest.raises(RuntimeError, match="does not list the range as locked"):
        hm_mod.LockedHostMemory(65536, "smaps-unlocked-test")
    is_locked_ok = True
    assert "cudaHostRegister" not in [e[0] for e in events]
    assert [e[0] for e in events[-2:]] == ["munlock", "munmap"]

    # Case 5: Fail-closed when `device_ptr != host_ptr` (UVA violation) -> `cudaHostUnregister` -> `munlock` -> `munmap`:
    events.clear()
    dev_ptr_delta = 4096
    with pytest.raises(RuntimeError, match="unified virtual addressing"):
        hm_mod.LockedHostMemory(65536, "uva-mismatch-test")
    dev_ptr_delta = 0
    assert [e[0] for e in events[-3:]] == ["cudaHostUnregister", "munlock", "munmap"]
    assert registered_ranges == {}

    # Case 6: File-backed `mapping=...` (trace file in `0013`) preserves caller mapping without THP anonymous mmap:
    events.clear()
    with tempfile.TemporaryFile() as tf:
        tf.truncate(65536)
        fmap = mmap.mmap(tf.fileno(), 65536)
        try:
            fmem = hm_mod.LockedHostMemory(65536, "trace-file", mapping=fmap)
            assert "madvise" not in [e[0] for e in events]
            assert fmem.tensor is not None and fmem.tensor.numel() == 65536
            fmem.close()
            fmap[:4] = b"ROCE"
        finally:
            fmap.close()
    del active_extra_raw


# ===========================================================================
# 2. Scoped `RoceOneshotAllReduce._region` GPU-L2 Interception & Teardown Order
# ===========================================================================


def test_roce_oneshot_allreduce_scoped_region_interception_and_env_ablations(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hm_mod = _load_real_0013_host_memory_module(tmp_path, "_test_sn_host_memory_l2")
    rt_mod = ModuleType("sparknet.oneshot.runtime")

    lifecycle_log: list[tuple[Any, ...]] = []
    real_libc = roce_guard._load_posix_libc()
    real_memset = ctypes.memset

    fake_libc = SimpleNamespace(
        mmap=lambda addr, length, prot, flags, fd, off: (
            lifecycle_log.append(("mmap", int(length)))
            or int(real_libc.mmap(addr, int(length), prot, flags, fd, off))
        ),
        munmap=lambda addr, length: (
            lifecycle_log.append(("munmap", int(addr), int(length)))
            or int(real_libc.munmap(int(addr), int(length)))
        ),
        madvise=lambda addr, length, advice: (
            lifecycle_log.append(("madvise", int(addr), int(length), int(advice))) or 0
        ),
        mlock=lambda addr, length: (
            lifecycle_log.append(("mlock", int(addr), int(length))) or 0
        ),
        munlock=lambda addr, length: (
            lifecycle_log.append(("munlock", int(addr), int(length))) or 0
        ),
    )

    class FakeCudart:
        def cudaHostRegister(self, addr: int, length: int, flags: int) -> int:  # noqa: N802
            lifecycle_log.append(("cudaHostRegister", int(addr), int(length), int(flags)))
            return 0

        def cudaHostGetDevicePointer(self, out_ptr: Any, addr: int, flags: int) -> int:  # noqa: N802
            out_ptr._obj.value = int(addr)
            return 0

        def cudaHostUnregister(self, addr: int) -> int:  # noqa: N802
            lifecycle_log.append(("cudaHostUnregister", int(addr)))
            return 0

    monkeypatch.setattr(hm_mod, "_load_libc", lambda: fake_libc)
    monkeypatch.setattr(hm_mod, "_load_cudart", lambda: FakeCudart())
    monkeypatch.setattr(hm_mod, "is_locked", lambda addr, length: True)
    monkeypatch.setattr(
        roce_guard.ctypes,
        "memset",
        lambda addr, val, cnt: (
            lifecycle_log.append(("memset", int(addr), int(cnt)))
            or real_memset(int(addr), int(val), int(cnt))
        ),
    )

    class FakeProxy:
        def __init__(self, *, region_ptr: int, region_bytes: int) -> None:
            self.region_ptr = int(region_ptr)
            self.region_bytes = int(region_bytes)
            lifecycle_log.append(("ibv_reg_mr", self.region_ptr, self.region_bytes))

        def close(self) -> None:
            lifecycle_log.append(("ibv_dereg_mr", self.region_ptr, self.region_bytes))

    class FakeRoceOneshotAllReduce:
        """Mirrors `sparknet/oneshot/runtime.py` `RoceOneshotAllReduce.__init__` & `close()`."""

        def __init__(
            self,
            total_bytes: int = (33 << 20) + 8192,
            *,
            fail_after_proxy: bool = False,
        ) -> None:
            self._closed = False
            self._lock = threading.Lock()
            self._proxy: FakeProxy | None = None
            self._layout = SimpleNamespace(
                total_bytes=int(total_bytes),
                recv_off=0,
                flag_off=16 << 20,
                send_off=17 << 20,
                ctrl_off=int(total_bytes) - 128,
            )

            # Unrelated `torch.zeros` calls before & after `_region` must NOT be intercepted:
            self._pre_u8_unpinned = torch.zeros(self._layout.total_bytes, dtype=torch.uint8)
            self._wrong_size_pinned = torch.zeros(256, dtype=torch.uint8, pin_memory=True)

            # Target `_region` allocation matching `sparknet/oneshot/runtime.py:540`:
            self._region = torch.zeros(
                self._layout.total_bytes, dtype=torch.uint8, pin_memory=True
            )

            self._counters = torch.zeros(20, dtype=torch.int32)
            host_ptr = int(self._region.data_ptr())
            assert self._device_pointer(host_ptr) == host_ptr
            self._region_ptr = host_ptr
            self._ctrl_words = self._region[
                self._layout.ctrl_off : self._layout.ctrl_off + 36
            ].view(torch.int32)
            self._error_word = self._ctrl_words[2:3]
            self._ctrl_np = self._ctrl_words.numpy()
            self._ctrl_np[7] = 10_000_000

            self._proxy = FakeProxy(
                region_ptr=host_ptr,
                region_bytes=self._layout.total_bytes,
            )
            if fail_after_proxy:
                self.close()
                raise RuntimeError("simulated cross-rank connect failure")

        @staticmethod
        def _device_pointer(host_ptr: int) -> int:
            return int(host_ptr)

        def close(self) -> None:
            with self._lock:
                if self._closed:
                    return
                self._closed = True
                if self._proxy is not None:
                    self._proxy.close()
                    self._proxy = None

    rt_mod.RoceOneshotAllReduce = FakeRoceOneshotAllReduce  # type: ignore[attr-defined]
    for pkg in ("sparknet", "sparknet.oneshot"):
        monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "sparknet.oneshot.host_memory", hm_mod)
    monkeypatch.setitem(sys.modules, "sparknet.oneshot.runtime", rt_mod)
    monkeypatch.setattr(roce_guard.sys, "platform", "linux")
    monkeypatch.setenv("SPARKNET_ROCE_THP", "1")
    monkeypatch.setenv("VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2", "1")

    # On macOS sandbox without Metal IOKit access, native `torch.zeros(..., pin_memory=True)`
    # invokes `at::mps::MPSAllocator`; wrap base `torch.zeros` to record every passthrough call
    # and strip `pin_memory` on macOS CPU fallback:
    raw_torch_zeros = torch.zeros
    passthrough_zeros: list[tuple[tuple[Any, ...], dict[str, Any]]] = []

    def safe_host_torch_zeros(*z_args: Any, **z_kwargs: Any) -> torch.Tensor:
        passthrough_zeros.append((z_args, dict(z_kwargs)))
        clean_kw = dict(z_kwargs)
        clean_kw.pop("pin_memory", None)
        return raw_torch_zeros(*z_args, **clean_kw)

    monkeypatch.setattr(torch, "zeros", safe_host_torch_zeros)
    orig_builtin_zeros = torch.zeros
    assert roce_guard.install_roce_busy_lease_hooks() in (True, False)
    assert getattr(hm_mod.LockedHostMemory, "_spark_nemochonk_thp_hook", False) is True
    assert getattr(FakeRoceOneshotAllReduce, "_spark_nemochonk_locked_l2_hook", False) is True

    # 1. Default enabled (`SPARKNET_ROCE_THP=1`, `VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2=1`):
    total_bytes = (33 << 20) + 8192
    expected_mapped = 34 << 20
    lifecycle_log.clear()
    passthrough_zeros.clear()
    comm = FakeRoceOneshotAllReduce(total_bytes=total_bytes)

    # `torch.zeros` is restored immediately after `__init__`:
    assert torch.zeros is orig_builtin_zeros

    # Exactly the 3 non-matching `torch.zeros` calls passed through untouched, while
    # `(total_bytes, dtype=torch.uint8, pin_memory=True)` was intercepted by `LockedHostMemory`:
    assert passthrough_zeros == [
        ((total_bytes,), {"dtype": torch.uint8}),
        ((256,), {"dtype": torch.uint8, "pin_memory": True}),
        ((20,), {"dtype": torch.int32}),
    ]

    locked = comm._nemochonk_region_locked
    assert locked is not None
    assert isinstance(locked, hm_mod.LockedHostMemory)
    assert locked.address % THP_ALIGN == 0
    assert locked.device_ptr == locked.address
    assert locked.nbytes == total_bytes
    assert locked._mapped_bytes == expected_mapped
    assert comm._region_ptr == locked.address
    assert comm._region.numel() == total_bytes
    assert comm._region.data_ptr() == locked.address
    assert comm._proxy is not None and comm._proxy.region_ptr == locked.address

    # Unrelated `torch.zeros` allocations were NOT backed by `LockedHostMemory`:
    assert comm._pre_u8_unpinned.data_ptr() != locked.address
    assert comm._counters.dtype == torch.int32 and comm._counters.numel() == 20

    # Verify `ibv_reg_mr` ran AFTER `cudaHostRegister` and received the exact `LockedHostMemory.address`:
    op_names = [entry[0] for entry in lifecycle_log]
    assert op_names.index("madvise") < op_names.index("memset") < op_names.index("mlock")
    assert op_names.index("mlock") < op_names.index("cudaHostRegister") < op_names.index("ibv_reg_mr")
    ibv_reg_entries = [e for e in lifecycle_log if e[0] == "ibv_reg_mr"]
    assert ibv_reg_entries == [("ibv_reg_mr", locked.address, total_bytes)]

    # Verify strict 4-step reverse teardown: `ibv_dereg_mr` -> `cudaHostUnregister` -> `munlock` -> `munmap`:
    saved_addr = locked.address
    lifecycle_log.clear()
    comm.close()
    assert lifecycle_log == [
        ("ibv_dereg_mr", saved_addr, total_bytes),
        ("cudaHostUnregister", saved_addr),
        ("munlock", saved_addr, expected_mapped),
        ("munmap", saved_addr, expected_mapped),
    ]
    assert comm._nemochonk_region_locked is None

    # Idempotent double-close:
    lifecycle_log.clear()
    comm.close()
    assert lifecycle_log == []

    # 2. Mid-`__init__` failure tears down in exact `ibv_dereg_mr` -> `cudaHostUnregister` -> `munlock` -> `munmap` order:
    lifecycle_log.clear()
    with pytest.raises(RuntimeError, match="simulated cross-rank connect failure"):
        FakeRoceOneshotAllReduce(total_bytes=total_bytes, fail_after_proxy=True)
    assert torch.zeros is orig_builtin_zeros
    assert [e[0] for e in lifecycle_log[-4:]] == [
        "ibv_dereg_mr",
        "cudaHostUnregister",
        "munlock",
        "munmap",
    ]

    # 3. `SPARKNET_ROCE_THP=0` disables 2 MiB THP over-mmap/madvise while keeping `LockedHostMemory` L2 `_region`:
    monkeypatch.setenv("SPARKNET_ROCE_THP", "0")
    lifecycle_log.clear()
    comm_no_thp = FakeRoceOneshotAllReduce(total_bytes=1 << 20)
    assert comm_no_thp._nemochonk_region_locked is not None
    assert "madvise" not in [e[0] for e in lifecycle_log]
    assert comm_no_thp._proxy is not None
    assert comm_no_thp._proxy.region_ptr == comm_no_thp._nemochonk_region_locked.address
    comm_no_thp.close()

    # 4. `VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2=0` cleanly disables `_region` interception:
    monkeypatch.setenv("VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2", "0")
    monkeypatch.setenv("SPARKNET_ROCE_THP", "1")
    lifecycle_log.clear()
    passthrough_zeros.clear()
    comm_stock = FakeRoceOneshotAllReduce(total_bytes=512 << 10)
    assert ((512 << 10,), {"dtype": torch.uint8, "pin_memory": True}) in passthrough_zeros
    assert comm_stock._nemochonk_region_locked is None
    assert "cudaHostRegister" not in [e[0] for e in lifecycle_log]
    comm_stock.close()


# ===========================================================================
# 3. `csrc/direct_pread.c` `2 MiB` `MADV_HUGEPAGE` Bounce-Ring Slab & Syscall Order
# ===========================================================================


def test_direct_pread_c_2mib_thp_alignment_syscall_order_and_0ulp_dma(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    cc = shutil.which("clang") or shutil.which("cc")
    assert cc is not None

    c_path = CSRC_DIR / "direct_pread.c"
    raw_c = c_path.read_text(encoding="utf-8")
    # Static check: `dp_uring_teardown` runs strictly before `fn_unregister` -> `munlock` -> `munmap` in `dp_bounce_destroy`:
    destroy_pos = raw_c.index("void dp_bounce_destroy(")
    create_pos = raw_c.index("void* dp_bounce_create(")
    destroy_body = raw_c[destroy_pos:create_pos]
    assert (
        destroy_body.index("dp_uring_teardown")
        < destroy_body.index("fn_unregister")
        < destroy_body.index("munlock(")
        < destroy_body.index("munmap(ring->buffers")
    )

    # 1. Compile unmodified `csrc/direct_pread.c` with `-Wall -Wextra -Werror` on M3:
    dp_so = tmp_path / "libdirect_pread_11c.so"
    subprocess.run(
        [
            cc,
            "-O3",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-pthread",
            "-D_GNU_SOURCE",
            str(c_path),
            "-ldl",
            "-o",
            str(dp_so),
        ],
        check=True,
    )
    dp = ctypes.CDLL(str(dp_so))
    vp, ci, csz, u64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_size_t, ctypes.c_uint64
    dp.dp_bounce_create.argtypes = [ci, ci, ci]
    dp.dp_bounce_create.restype = vp
    dp.dp_bounce_destroy.argtypes = [vp]
    dp.dp_bounce_destroy.restype = None
    dp.dp_bounce_buffers_ptr.argtypes = [vp]
    dp.dp_bounce_buffers_ptr.restype = vp
    dp.dp_bounce_buffers_map_bytes.argtypes = [vp]
    dp.dp_bounce_buffers_map_bytes.restype = csz
    dp.dp_bounce_thp_enabled.argtypes = [vp]
    dp.dp_bounce_thp_enabled.restype = ci
    dp.dp_bounce_execute.argtypes = [vp, ctypes.POINTER(u64), csz, u64]
    dp.dp_bounce_execute.restype = ci
    dp.dp_test_alloc_anon_slab_thp.argtypes = [csz, ctypes.POINTER(csz), ci]
    dp.dp_test_alloc_anon_slab_thp.restype = vp

    libc = roce_guard._load_posix_libc()

    # Direct `alloc_anon_slab_thp` rounding & alignment checks:
    out_mapped = csz(0)
    # 3 MiB + 4096 B -> rounded up to 4 MiB, 2 MiB-aligned:
    p_thp = dp.dp_test_alloc_anon_slab_thp((3 << 20) + 4096, ctypes.byref(out_mapped), 1)
    assert p_thp and int(p_thp) % THP_ALIGN == 0
    assert int(out_mapped.value) == (4 << 20)
    assert libc.munmap(int(p_thp), int(out_mapped.value)) == 0

    # < 2 MiB (`256 KiB` scratch) -> unrounded fallback:
    p_small = dp.dp_test_alloc_anon_slab_thp(256 << 10, ctypes.byref(out_mapped), 1)
    assert p_small and int(out_mapped.value) == (256 << 10)
    assert libc.munmap(int(p_small), int(out_mapped.value)) == 0

    # `enable_thp == 0` -> unrounded fallback even for >= 2 MiB:
    p_off = dp.dp_test_alloc_anon_slab_thp((2 << 20) + 4096, ctypes.byref(out_mapped), 0)
    assert p_off and int(out_mapped.value) == (2 << 20) + 4096
    assert libc.munmap(int(p_off), int(out_mapped.value)) == 0

    # Default `VLLM_NEMOCHONK_DIRECT_IO_THP=1`: `ring->buffers` is 2 MiB-aligned (`16 MiB`) and 0-ULP exact:
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_IO_THP", "1")
    ring = dp.dp_bounce_create(-1, 4, 0)
    assert ring
    try:
        buf_ptr = int(dp.dp_bounce_buffers_ptr(ring))
        map_sz = int(dp.dp_bounce_buffers_map_bytes(ring))
        assert dp.dp_bounce_thp_enabled(ring) == 1
        assert buf_ptr % THP_ALIGN == 0, f"Expected 2 MiB-aligned bounce ring, got {buf_ptr:#x}"
        assert map_sz == 16 << 20

        # Execute a 2D strided BF16 -> FP32 shard read across the 2 MiB-aligned bounce ring:
        shard_bin = tmp_path / "thp_ring_shard.bin"
        src_mat = ((np.arange(32 * 4096, dtype=np.uint32) * 257 + 17) & 0xFFFF).astype(
            np.uint16
        ).reshape(32, 4096)
        shard_bin.write_bytes(src_mat.tobytes())
        dst_f32 = np.zeros((32, 2048), dtype=np.uint32)
        fd = os.open(str(shard_bin), os.O_RDONLY)
        try:
            rec = (u64 * 8)(
                int(fd) | (1 << 40),  # BF16 -> FP32 on CPU
                32 * 4096 * 2,
                2048 * 2,
                2048 * 2,
                dst_f32.ctypes.data,
                32,
                4096 * 2,
                2048 * 4,
            )
            assert dp.dp_bounce_execute(ring, rec, 1, 0) == 0
        finally:
            os.close(fd)
        assert np.array_equal(dst_f32, src_mat[:, 2048:].astype(np.uint32) << np.uint32(16))
    finally:
        dp.dp_bounce_destroy(ring)

    # `VLLM_NEMOCHONK_DIRECT_IO_THP=0` cleanly disables THP mode:
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_IO_THP", "0")
    ring_no_thp = dp.dp_bounce_create(-1, 2, 0)
    assert ring_no_thp
    try:
        assert dp.dp_bounce_thp_enabled(ring_no_thp) == 0
        assert int(dp.dp_bounce_buffers_map_bytes(ring_no_thp)) == 16 << 20
    finally:
        dp.dp_bounce_destroy(ring_no_thp)

    # 2. Compile instrumented C11 wrapper (`-DDP_FORCE_MADV_HUGEPAGE=1 -Wall -Wextra -Werror`)
    #    proving runtime syscall order:
    #    `mmap(18 MiB)` -> `munmap` trim -> `madvise(14)` -> `memset(16 MiB)` ->
    #    `mlock(16 MiB)` -> `cudaHostRegister(16 MiB)` ->
    #    `cudaHostUnregister` -> `munlock(16 MiB)` -> `munmap(16 MiB)`:
    mock_cudart_c = r"""
#include <stddef.h>
extern void thp_record(int kind, const void* ptr, size_t len, int aux);
int cudaSetDevice(int dev) { (void)dev; return 0; }
int cudaGetDevice(int* dev) { if (dev) *dev = 0; return 0; }
int cudaHostRegister(void* ptr, size_t sz, unsigned int flags) {
    thp_record(6, ptr, sz, (int)flags);
    return 0;
}
int cudaHostUnregister(void* ptr) {
    thp_record(7, ptr, 0, 0);
    return 0;
}
"""
    wrapper_c = (
        r"""
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <sys/mman.h>

/* Event kinds:
 * 1 = mmap, 2 = munmap, 3 = madvise, 4 = memset (>= 2 MiB),
 * 5 = mlock, 6 = cudaHostRegister, 7 = cudaHostUnregister, 8 = munlock */
static int g_kinds[128];
static uintptr_t g_addrs[128];
static size_t g_lens[128];
static int g_aux[128];
static int g_cnt = 0;

void thp_reset(void) { g_cnt = 0; }
int thp_count(void) { return g_cnt; }
int thp_kind(int i) { return (i >= 0 && i < g_cnt) ? g_kinds[i] : -1; }
uintptr_t thp_addr(int i) { return (i >= 0 && i < g_cnt) ? g_addrs[i] : 0; }
size_t thp_len(int i) { return (i >= 0 && i < g_cnt) ? g_lens[i] : 0; }
int thp_aux(int i) { return (i >= 0 && i < g_cnt) ? g_aux[i] : 0; }

void thp_record(int kind, const void* ptr, size_t len, int aux) {
    if (g_cnt < 128) {
        g_kinds[g_cnt] = kind;
        g_addrs[g_cnt] = (uintptr_t)ptr;
        g_lens[g_cnt] = len;
        g_aux[g_cnt] = aux;
        g_cnt++;
    }
}

static void* tracked_mmap(void* addr, size_t len, int prot, int flags, int fd, off_t off) {
    void* p = mmap(addr, len, prot, flags, fd, off);
    if (len >= (2ULL << 20)) {
        thp_record(1, p, len, 0);
    }
    return p;
}

static int tracked_munmap(void* addr, size_t len) {
    thp_record(2, addr, len, 0);
    return munmap(addr, len);
}

static int tracked_madvise(void* addr, size_t len, int advice) {
    thp_record(3, addr, len, advice);
    return 0;
}

static void* tracked_memset(void* dst, int c, size_t len) {
    if (len >= (2ULL << 20)) {
        thp_record(4, dst, len, c);
    }
    return memset(dst, c, len);
}

static int tracked_mlock(const void* addr, size_t len) {
    thp_record(5, addr, len, 0);
    (void)mlock(addr, len);
    return 0;
}

static int tracked_munlock(const void* addr, size_t len) {
    thp_record(8, addr, len, 0);
    (void)munlock(addr, len);
    return 0;
}

#define mmap tracked_mmap
#define munmap tracked_munmap
#undef memset
#define memset tracked_memset
#define madvise tracked_madvise
#define mlock tracked_mlock
#define munlock tracked_munlock
"""
        + "\n"
        + raw_c
    )

    wrap_c_path = tmp_path / "wrapped_thp_direct_pread.c"
    wrap_so_path = tmp_path / "libwrapped_thp_direct_pread.so"
    mock_c_path = tmp_path / "mock_thp_cudart.c"
    mock_so_path = tmp_path / "libmock_thp_cudart.so"
    wrap_c_path.write_text(wrapper_c, encoding="utf-8")
    mock_c_path.write_text(mock_cudart_c, encoding="utf-8")

    subprocess.run(
        [
            cc,
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-pthread",
            "-DDP_FORCE_MADV_HUGEPAGE=1",
            str(wrap_c_path),
            "-ldl",
            "-o",
            str(wrap_so_path),
        ],
        check=True,
    )
    link_flags = ["-Wl,-undefined,dynamic_lookup"] if sys.platform == "darwin" else []
    subprocess.run(
        [
            cc,
            "-O2",
            "-std=c11",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            *link_flags,
            str(mock_c_path),
            "-o",
            str(mock_so_path),
        ],
        check=True,
    )

    wlib = ctypes.CDLL(str(wrap_so_path), mode=ctypes.RTLD_GLOBAL)
    _mlib = ctypes.CDLL(str(mock_so_path), mode=ctypes.RTLD_GLOBAL)
    wlib.dp_bounce_create.argtypes = [ci, ci, ci]
    wlib.dp_bounce_create.restype = vp
    wlib.dp_bounce_destroy.argtypes = [vp]
    wlib.dp_bounce_destroy.restype = None
    wlib.dp_bounce_buffers_ptr.argtypes = [vp]
    wlib.dp_bounce_buffers_ptr.restype = vp
    wlib.thp_reset.restype = None
    wlib.thp_count.restype = ci
    wlib.thp_kind.argtypes = [ci]
    wlib.thp_kind.restype = ci
    wlib.thp_addr.argtypes = [ci]
    wlib.thp_addr.restype = ctypes.c_size_t
    wlib.thp_len.argtypes = [ci]
    wlib.thp_len.restype = csz
    wlib.thp_aux.argtypes = [ci]
    wlib.thp_aux.restype = ci

    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_IO_THP", "1")
    monkeypatch.setenv("SPARK_NEMOCHONK_CUDART_LIB", str(mock_so_path))
    wlib.thp_reset()

    wring = wlib.dp_bounce_create(0, 2, 0)
    assert wring
    ring_addr = int(wlib.dp_bounce_buffers_ptr(wring))
    assert ring_addr % THP_ALIGN == 0
    wlib.dp_bounce_destroy(wring)

    n_ev = int(wlib.thp_count())
    recorded = [
        (int(wlib.thp_kind(i)), int(wlib.thp_addr(i)), int(wlib.thp_len(i)), int(wlib.thp_aux(i)))
        for i in range(n_ev)
    ]
    # Filter events operating on the 16 MiB `ring->buffers` slab (excluding 256 KiB `hdr_scratch` munmap):
    kinds = [k for k, _a, sz, _aux in recorded if k != 2 or sz != (256 << 10)]
    # 1=mmap(18MiB), one or two 2=munmap(trim), 3=madvise(14), 4=memset(16MiB),
    # 5=mlock(16MiB), 6=cudaHostRegister(16MiB), 7=cudaHostUnregister, 8=munlock(16MiB), 2=munmap(16MiB)
    assert kinds[0] == 1
    madv_idx = kinds.index(3)
    assert all(k == 2 for k in kinds[1:madv_idx]) and len(kinds[1:madv_idx]) in (1, 2)
    assert kinds[madv_idx:] == [3, 4, 5, 6, 7, 8, 2]

    madv_ev = next(e for e in recorded if e[0] == 3)
    memset_ev = next(e for e in recorded if e[0] == 4)
    mlock_ev = next(e for e in recorded if e[0] == 5)
    reg_ev = next(e for e in recorded if e[0] == 6)
    unreg_ev = next(e for e in recorded if e[0] == 7)
    munlock_ev = next(e for e in recorded if e[0] == 8)
    final_munmap_ev = [e for e in recorded if e[0] == 2 and e[2] == (16 << 20)]
    assert madv_ev == (3, ring_addr, 16 << 20, 14)
    assert memset_ev == (4, ring_addr, 16 << 20, 0)
    assert mlock_ev == (5, ring_addr, 16 << 20, 0)
    assert reg_ev == (6, ring_addr, 16 << 20, 0)
    assert unreg_ev == (7, ring_addr, 0, 0)
    assert munlock_ev == (8, ring_addr, 16 << 20, 0)
    assert final_munmap_ev == [(2, ring_addr, 16 << 20, 0)]
    del _mlib


# ===========================================================================
# 4. `host/kernel-memory/spark-ds41f-kernel-memory` Selective `2 MiB` mTHP Check
# ===========================================================================


def test_kernel_memory_script_64k_mthp_2mib_madvise_and_512mib_never(
    tmp_path: Path,
) -> None:
    script = REPO_ROOT / "host" / "kernel-memory" / "spark-ds41f-kernel-memory"
    txt = script.read_text(encoding="utf-8")
    assert "echo never > /sys/kernel/mm/transparent_hugepage/enabled" in txt
    assert "echo never > /sys/kernel/mm/transparent_hugepage/hugepages-524288kB/enabled" in txt
    assert "echo madvise > /sys/kernel/mm/transparent_hugepage/hugepages-2048kB/enabled" in txt
    assert "echo 45166 > /proc/sys/vm/min_free_kbytes" in txt

    # Syntax check with POSIX `/bin/sh -n`:
    subprocess.run(["/bin/sh", "-n", str(script)], check=True)

    # Execute the 65536-page-size branch against a fake sysfs/procfs root to prove runtime behavior:
    fake_root = tmp_path / "fake_root"
    thp_dir = fake_root / "sys" / "kernel" / "mm" / "transparent_hugepage"
    (thp_dir / "hugepages-524288kB").mkdir(parents=True)
    (thp_dir / "hugepages-2048kB").mkdir(parents=True)
    vm_dir = fake_root / "proc" / "sys" / "vm"
    vm_dir.mkdir(parents=True)
    (fake_root / "swap-64k.img").write_bytes(b"swap")

    (thp_dir / "enabled").write_text("always\n", encoding="utf-8")
    (thp_dir / "hugepages-524288kB" / "enabled").write_text("inherit\n", encoding="utf-8")
    (thp_dir / "hugepages-2048kB" / "enabled").write_text("inherit\n", encoding="utf-8")
    (vm_dir / "min_free_kbytes").write_text("90332\n", encoding="utf-8")

    # Sandbox-redirect absolute `/sys/...`, `/proc/...`, `/swap*`, `getconf`, and `swapon`:
    sandboxed = (
        txt.replace(" /sys/", f" {fake_root}/sys/")
        .replace(" /proc/", f" {fake_root}/proc/")
        .replace("=/swap", f"={fake_root}/swap")
    )
    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    (fake_bin / "getconf").write_text("#!/bin/sh\necho 65536\n", encoding="utf-8")
    (fake_bin / "swapon").write_text(
        f"#!/bin/sh\nif [ \"$1\" = \"--show\" ]; then echo \"{fake_root}/swap-64k.img\"; fi\n",
        encoding="utf-8",
    )
    (fake_bin / "getconf").chmod(0o755)
    (fake_bin / "swapon").chmod(0o755)

    sandboxed_script = tmp_path / "run_kernel_memory.sh"
    sandboxed_script.write_text(sandboxed, encoding="utf-8")
    env = dict(os.environ)
    env["PATH"] = f"{fake_bin}:{env.get('PATH', '/usr/bin:/bin')}"
    subprocess.run(["/bin/sh", str(sandboxed_script)], env=env, check=True)

    assert (thp_dir / "enabled").read_text(encoding="utf-8").strip() == "never"
    assert (thp_dir / "hugepages-524288kB" / "enabled").read_text(encoding="utf-8").strip() == "never"
    assert (thp_dir / "hugepages-2048kB" / "enabled").read_text(encoding="utf-8").strip() == "madvise"
    assert (vm_dir / "min_free_kbytes").read_text(encoding="utf-8").strip() == "45166"


def test_non_linux_platform_guard_and_tuple_kwarg_zeros_shapes_and_unclosed_init_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    hm_mod = _load_real_0013_host_memory_module(tmp_path, "_test_sn_host_memory_edge")
    rt_mod = ModuleType("sparknet.oneshot.runtime")

    events: list[str] = []
    real_libc = roce_guard._load_posix_libc()

    fake_libc = SimpleNamespace(
        mmap=lambda a, n, p, f, fd, o: (
            events.append("mmap") or int(real_libc.mmap(a, int(n), p, f, fd, o))
        ),
        munmap=lambda a, n: (events.append("munmap") or int(real_libc.munmap(int(a), int(n)))),
        madvise=lambda a, n, adv: (events.append(f"madvise({int(adv)})") or 0),
        mlock=lambda a, n: (events.append("mlock") or 0),
        munlock=lambda a, n: (events.append("munlock") or 0),
    )

    class FakeCudart:
        def cudaHostRegister(self, addr: int, length: int, flags: int) -> int:  # noqa: N802
            events.append("cudaHostRegister")
            return 0

        def cudaHostGetDevicePointer(self, out_ptr: Any, addr: int, flags: int) -> int:  # noqa: N802
            out_ptr._obj.value = int(addr)
            return 0

        def cudaHostUnregister(self, addr: int) -> int:  # noqa: N802
            events.append("cudaHostUnregister")
            return 0

    monkeypatch.setattr(hm_mod, "_load_libc", lambda: fake_libc)
    monkeypatch.setattr(hm_mod, "_load_cudart", lambda: FakeCudart())
    monkeypatch.setattr(hm_mod, "is_locked", lambda *_a: True)

    for pkg in ("sparknet", "sparknet.oneshot"):
        monkeypatch.setitem(sys.modules, pkg, ModuleType(pkg))
    monkeypatch.setitem(sys.modules, "sparknet.oneshot.host_memory", hm_mod)
    monkeypatch.setitem(sys.modules, "sparknet.oneshot.runtime", rt_mod)

    # 1. On non-Linux (`darwin`), `sparknet_roce_thp_enabled()` is False even with `SPARKNET_ROCE_THP=1`:
    monkeypatch.setattr(roce_guard.sys, "platform", "darwin")
    monkeypatch.setenv("SPARKNET_ROCE_THP", "1")
    assert roce_guard.sparknet_roce_thp_enabled() is False

    # 2. Tuple & keyword `size=` forms in `torch.zeros` + mid-`__init__` exception BEFORE `self.close()`:
    class TupleAndCrashRoce:
        def __init__(self, mode: str) -> None:
            self._closed = False
            self._lock = threading.Lock()
            self._layout = SimpleNamespace(total_bytes=65536)
            if mode == "tuple":
                self._region = torch.zeros((65536,), dtype=torch.uint8, pin_memory=True)
            elif mode == "kwarg":
                self._region = torch.zeros(size=(65536,), dtype=torch.uint8, pin_memory=True)
            else:
                self._region = torch.zeros(65536, dtype=torch.uint8, pin_memory=True)
                raise RuntimeError("crash before self._proxy or self.close()")

        def close(self) -> None:
            self._closed = True

    rt_mod.RoceOneshotAllReduce = TupleAndCrashRoce  # type: ignore[attr-defined]
    monkeypatch.setattr(roce_guard.sys, "platform", "linux")
    monkeypatch.setenv("VLLM_NEMOCHONK_ROCE_ONESHOT_LOCKED_L2", "1")
    assert roce_guard.install_roce_locked_thp_hooks() is True

    for mode in ("tuple", "kwarg"):
        obj = TupleAndCrashRoce(mode)
        assert obj._nemochonk_region_locked is not None
        assert obj._region.data_ptr() == obj._nemochonk_region_locked.address
        assert obj._region.data_ptr() % THP_ALIGN == 0
        obj.close()

    events.clear()
    with pytest.raises(RuntimeError, match="crash before self._proxy"):
        TupleAndCrashRoce("crash")
    # Even when `__init__` raised before calling `self.close()`, `LockedHostMemory` was torn down in reverse order:
    assert events[-3:] == ["cudaHostUnregister", "munlock", "munmap"]

