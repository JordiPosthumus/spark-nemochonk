# SPDX-License-Identifier: Apache-2.0
"""The live vLLM model stores decoder layers in `torch.nn.ModuleDict`, not a dict."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from torch import nn

REPO_ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = REPO_ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))

from spark_nemochonk.tp_padding import _inspect_root_moe_dest


def test_inspect_root_moe_dest_handles_moduledict_without_attribute_error() -> None:
    root = nn.Module()
    root.model = nn.Module()
    root.model.layers = nn.ModuleDict({"0": nn.Module()})
    assert _inspect_root_moe_dest(root, 0, False) == (None, None)
    assert _inspect_root_moe_dest(root, 1, False) == (None, None)
    assert _inspect_root_moe_dest(None, 0, False) == (None, None)
