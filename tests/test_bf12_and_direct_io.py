# SPDX-License-Identifier: Apache-2.0
"""Offline tests for `BF12+CSR` trunk eligibility hooks and `POSIX_FADV_DONTNEED` streaming I/O."""

from __future__ import annotations

import math
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from spark_nemochonk.bf12_lossless import (  # noqa: E402
    install_bf12_trunk_hooks,
    is_eligible_bf12_shape,
)
from spark_nemochonk.direct_io import (  # noqa: E402
    drop_file_page_cache,
    install_fadvise_safetensors_hook,
    install_kv_profile_empty_cache_hook,
)


class _DummyUnquantizedLinearMethod:
    pass


_DummyUnquantizedLinearMethod.__name__ = "UnquantizedLinearMethod"


class _FakeModule:
    def __init__(self) -> None:
        self._children: dict[str, _FakeModule] = {}

    def add_module(self, name: str, child: "_FakeModule") -> None:
        self._children[name] = child
        setattr(self, name, child)

    def named_modules(self, prefix: str = ""):
        yield prefix, self
        for name, child in self._children.items():
            sub = f"{prefix}.{name}" if prefix else name
            yield from child.named_modules(sub)


class _FakeLinear(_FakeModule):
    def __init__(self, out_features: int, in_features: int) -> None:
        super().__init__()
        self.weight = SimpleNamespace(ndim=2, shape=(out_features, in_features))
        self.quant_method = _DummyUnquantizedLinearMethod()


def test_tp3_nemochonk_trunk_and_lm_head_shapes_are_bf12_eligible() -> None:
    tp3_dense_shapes = {
        "gdp_wqkvz": (14 * (128 + 384 + 192 + 64), 5632),  # (10752, 5632)
        "gdp_o_proj": (5632, 14 * 64),  # (5632, 896)
        "dsa_wq": (11 * 256, 5632),  # (2816, 5632)
        "dsa_wk": (256, 5632),
        "dsa_wv": (256, 5632),
        "dsa_o_proj": (5632, 11 * 256),  # (5632, 2816)
        "moe_latent_down": (1536, 5632),
        "moe_latent_up_tp3": (5632, 1536 // 3),  # (5632, 512)
        "moe_shared_w1": (2560, 5632),
        "moe_shared_w2": (5632, 2560),
        "mlp_w1": (7552, 5632),
        "mlp_w2": (5632, 7552),
        "mtp_eagle_linear": (5632, 3840),
    }
    for name, (n, k) in tp3_dense_shapes.items():
        assert is_eligible_bf12_shape(n, k), f"expected {name} ({n} x {k}) to be BF12-eligible"

    vocab_pad_mult = math.lcm(64, 3)  # 192
    padded_vocab = ((262144 + vocab_pad_mult - 1) // vocab_pad_mult) * vocab_pad_mult  # 262272
    lm_head_n_tp3 = padded_vocab // 3  # 87424
    assert lm_head_n_tp3 == 87424 and lm_head_n_tp3 % 16 == 0
    assert is_eligible_bf12_shape(lm_head_n_tp3, 5632)

    assert not is_eligible_bf12_shape(14 * 4, 5632)  # GDP w_decay_beta (56 < 256)
    assert is_eligible_bf12_shape(5632, 1536 // 4)   # TP=4 latent_up (K=384 >= 128)
    assert is_eligible_bf12_shape(5632, 1536 // 6)   # TP=6 latent_up (K=256 >= 128)
    assert not is_eligible_bf12_shape(5632, 64)      # K=64 < min_k=128


def test_install_bf12_trunk_hooks_skips_vision_and_gates() -> None:
    model = _FakeModule()
    model.add_module("trunk_proj", _FakeLinear(2816, 5632))
    model.add_module("vision_encoder_qkv", _FakeLinear(2048, 2048))
    sub = _FakeModule()
    sub.add_module("gate", _FakeLinear(512, 5632))
    sub.add_module("o_proj", _FakeLinear(5632, 896))
    model.add_module("layer0", sub)

    hooked = install_bf12_trunk_hooks(model)
    assert hooked == 2
    assert model.trunk_proj.quant_method.__class__.__name__ == "_BF12QuantMethodProxy"
    assert model.layer0.o_proj.quant_method.__class__.__name__ == "_BF12QuantMethodProxy"
    assert model.vision_encoder_qkv.quant_method.__class__.__name__ == "UnquantizedLinearMethod"
    assert model.layer0.gate.quant_method.__class__.__name__ == "UnquantizedLinearMethod"


def test_direct_io_fadvise_safe_and_idempotent() -> None:
    with tempfile.NamedTemporaryFile(suffix=".safetensors") as tmp:
        tmp.write(np.zeros(8192, dtype=np.uint8).tobytes())
        tmp.flush()
        drop_file_page_cache(tmp.name)

    first = install_fadvise_safetensors_hook()
    second = install_fadvise_safetensors_hook()
    assert first == second


def test_kv_profile_empty_cache_hook_wraps_worker_determine_available_memory(
    monkeypatch,
) -> None:
    from contextlib import contextmanager
    import types
    import spark_nemochonk.direct_io as dio

    events: list[str] = []

    class FakeWorker:
        def __init__(self, kv_bytes: int | None) -> None:
            self.cache_config = SimpleNamespace(kv_cache_memory_bytes=kv_bytes)

        @contextmanager
        def _scoped_allocator_max_split(self, max_split_size_mb: int):
            events.append(f"enter:{max_split_size_mb}")
            try:
                yield
            finally:
                events.append("exit")

        def determine_available_memory(self) -> int:
            events.append("orig")
            return 9663676416

    fake_torch = types.ModuleType("torch")
    fake_torch.cuda = SimpleNamespace(  # type: ignore[attr-defined]
        is_available=lambda: True,
        synchronize=lambda: events.append("sync"),
        empty_cache=lambda: events.append("empty_cache"),
    )
    fake_gw = types.ModuleType("vllm.v1.worker.gpu_worker")
    fake_gw._MAX_SPLIT_SIZE_MB = 21  # type: ignore[attr-defined]
    fake_gw.Worker = FakeWorker  # type: ignore[attr-defined]
    fake_worker_pkg = types.ModuleType("vllm.v1.worker")
    fake_worker_pkg.gpu_worker = fake_gw  # type: ignore[attr-defined]
    fake_v1 = types.ModuleType("vllm.v1")
    fake_v1.worker = fake_worker_pkg  # type: ignore[attr-defined]
    fake_vllm = types.ModuleType("vllm")
    fake_vllm.v1 = fake_v1  # type: ignore[attr-defined]

    monkeypatch.setattr(dio, "_KV_PROFILE_HOOK_INSTALLED", False)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.v1", fake_v1)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker", fake_worker_pkg)
    monkeypatch.setitem(sys.modules, "vllm.v1.worker.gpu_worker", fake_gw)

    assert install_kv_profile_empty_cache_hook() is True
    assert FakeWorker(9663676416).determine_available_memory() == 9663676416
    assert events == ["orig", "sync", "empty_cache"]

