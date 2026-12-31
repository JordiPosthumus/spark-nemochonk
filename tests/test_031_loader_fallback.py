"""Regression tests for terminal legacy fallbacks in the direct safetensors loader."""

from __future__ import annotations

import ctypes
import json
import struct
from pathlib import Path
from typing import Any, Iterator

import pytest
import torch

import spark_nemochonk.direct_io as dio


def _write_shard(path: Path, *, dtype: str = "F32") -> None:
    header = json.dumps(
        {"w": {"dtype": dtype, "shape": [2], "data_offsets": [0, 8]}},
        separators=(",", ":"),
    ).encode()
    pad = (8 - len(header) % 8) % 8
    header += b" " * pad
    path.write_bytes(struct.pack("<Q", len(header)) + header + b"\x00" * 8)


class _FakeLib:
    def __init__(self, *, pool_ok: bool = True) -> None:
        self.pool_ok = pool_ok
        self.slots = [ctypes.create_string_buffer(64) for _ in range(2)]
        self.opened: list[str] = []
        self.closed: list[int] = []

    def dp_pool_create(self, threads: int, slot_bytes: int, try_pin: int) -> int:
        del threads, slot_bytes, try_pin
        return 123 if self.pool_ok else 0

    def dp_pool_destroy(self, pool: int) -> None:
        del pool

    def dp_slot_capacity(self, pool: int) -> int:
        del pool
        return 64

    def dp_slot_ptr(self, pool: int, index: int) -> int:
        del pool
        return ctypes.addressof(self.slots[index])

    def dp_open_shard(
        self,
        path: bytes,
        prefer_direct: int,
        is_direct: Any,
        fsize: Any,
    ) -> int:
        del prefer_direct
        path_s = path.decode()
        self.opened.append(path_s)
        is_direct._obj.value = 0
        fsize._obj.value = Path(path_s).stat().st_size
        return 7

    def dp_read_exact_range(
        self,
        pool: int,
        fd: int,
        is_direct: int,
        fsize: int,
        offset: int,
        length: int,
        out: Any,
    ) -> int:
        del pool, fd, is_direct, fsize
        data = Path(self.opened[-1]).read_bytes()[offset : offset + length]
        if len(data) != length:
            return -5
        ctypes.memmove(out, data, length)
        return 0

    def dp_close_shard(self, fd: int, is_direct: int) -> None:
        del is_direct
        self.closed.append(fd)


def test_direct_loader_pool_failure_uses_terminal_legacy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lib = _FakeLib(pool_ok=False)
    monkeypatch.setattr(dio, "load_direct_pread_lib", lambda: lib)
    calls: list[list[str]] = []

    def legacy(files: list[str]) -> Iterator[tuple[str, torch.Tensor]]:
        calls.append(list(files))
        yield "skip_me", torch.tensor([0.0], dtype=torch.float32)
        yield "w", torch.tensor([1.0, 2.0], dtype=torch.float32)

    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_LOADER", "1")
    out = list(
        dio.direct_safetensors_weights_iterator(
            ["not-read-in-pool-failure"],
            fallback_iterator_factory=legacy,
            tensor_filter=lambda name: name == "w",
        )
    )
    assert [name for name, _ in out] == ["w"]
    assert calls == [["not-read-in-pool-failure"]]


def test_direct_loader_pool_failure_without_fallback_is_explicit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(dio, "load_direct_pread_lib", lambda: _FakeLib(pool_ok=False))
    with pytest.raises(RuntimeError, match="no fallback iterator"):
        list(dio.direct_safetensors_weights_iterator(["dummy"]))


def test_direct_loader_unsupported_dtype_uses_terminal_legacy_fallback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard = tmp_path / "unsupported.safetensors"
    _write_shard(shard, dtype="WEIRD_DTYPE")
    lib = _FakeLib()
    monkeypatch.setattr(dio, "load_direct_pread_lib", lambda: lib)
    calls: list[list[str]] = []

    def legacy(files: list[str]) -> Iterator[tuple[str, torch.Tensor]]:
        calls.append(list(files))
        yield "skip_me", torch.tensor([0.0], dtype=torch.float32)
        yield "w", torch.tensor([3.0, 4.0], dtype=torch.float32)

    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_LOADER", "1")
    out = list(
        dio.direct_safetensors_weights_iterator(
            [str(shard)],
            fallback_iterator_factory=legacy,
            tensor_filter=lambda name: name == "w",
        )
    )
    assert [name for name, _ in out] == ["w"]
    assert calls == [[str(shard)]]
    assert lib.closed == [7]


def test_direct_loader_rejects_oversized_header_before_allocation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shard = tmp_path / "malformed.safetensors"
    shard.write_bytes(struct.pack("<Q", 1 << 30) + b"\x00" * 8)
    lib = _FakeLib()
    monkeypatch.setattr(dio, "load_direct_pread_lib", lambda: lib)
    calls: list[list[str]] = []

    def legacy(files: list[str]) -> Iterator[tuple[str, torch.Tensor]]:
        calls.append(list(files))
        yield "unexpected", torch.zeros(1)

    with pytest.raises(ValueError, match="Invalid safetensors header length"):
        list(
            dio.direct_safetensors_weights_iterator(
                [str(shard)],
                fallback_iterator_factory=legacy,
            )
        )
    assert calls == []
    assert lib.closed == [7]


def test_legacy_iterator_never_reenters_direct_dispatcher(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def direct_boom(*args: Any, **kwargs: Any) -> Iterator[tuple[str, torch.Tensor]]:
        del args, kwargs
        raise AssertionError("legacy fallback must not re-enter direct loader")

    monkeypatch.setattr(dio, "direct_safetensors_weights_iterator", direct_boom)
    monkeypatch.setenv("VLLM_NEMOCHONK_DIRECT_LOADER", "1")
    out = list(
        dio._legacy_safetensors_weights_iterator(
            ["shard"],
            lambda files: iter([(files[0], torch.tensor([5.0]))]),
        )
    )
    assert out[0][0] == "shard"
