#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Hybrid Sparse-MQA + Gated-DeltaProduct KV/state capacity estimator for NemoChonk-Flash.

Mistral 5 Flash (`mistralai/NemoChonk-Flash-422B-A24B-Preview`) has 52 decoder blocks:
- 40 Gated DeltaProduct (`GDP`) blocks: fixed `O(1)` recurrent state + conv1d state per
  active sequence/checkpoint slot (`~19.76 MiB/slot/rank` on `TP=3`, zero per-token growth);
- 12 Sparse MQA (`fp8_ds_mla`, `n_kv_heads=1`, `head_dim=256`) + Lightning Indexer
  (`fp8_indexer`, `head_dim=128`) blocks, plus 1 MTP Sparse MQA drafter block:
  - Target `fp8_ds_mla` Sparse MQA row: `528` bytes/token/layer (`256` FP8 K + `256` FP8 V + `16` B scales)
  - FP8 Lightning Indexer key row: `132` bytes/token/indexer (`128` FP8 + `4` B scale)
  - MTP Sparse MQA row (`mtp.dsa.fp8_kv_cache=false`, `fp8_indexer=true`):
    `528` bytes/token under global `fp8_ds_mla` (or `1024` bytes/token in BF16) + `132` B indexer.

Because MQA `n_kv_heads = 1` is replicated across TP ranks while GDP recurrent states shard
across `TP` (`14` padded heads/rank on `TP=3`), a `14.0 GiB` hybrid pool on `tp3-triangle`
holds `~1.6M–1.8M` tokens alongside active recurrent states (`>1.5x` full `1,048,576` contexts).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

TARGET_SPARSE_MQA_LAYERS = 12
TARGET_FP8_ROW_BYTES = 528
INDEXER_FP8_ROW_BYTES = 132
# Conservatively count all 12 Sparse MQA layers + 1 MTP layer with fp8_ds_mla + indexer.
TOKEN_ROW_BYTES_WITH_MTP = (
    TARGET_SPARSE_MQA_LAYERS * (TARGET_FP8_ROW_BYTES + INDEXER_FP8_ROW_BYTES)
    + (TARGET_FP8_ROW_BYTES + INDEXER_FP8_ROW_BYTES)
)  # 8,580 bytes/token

GDP_LAYERS = 40
GDP_K_DIM = 128
GDP_V_DIM = 64


def gdp_padded_heads(tp_size: int, orig_heads: int = 40) -> int:
    if tp_size <= 1 or orig_heads % tp_size == 0:
        return orig_heads
    mult = tp_size * 2
    return ((orig_heads + mult - 1) // mult) * mult


def gdp_state_bytes_per_slot_per_rank(tp_size: int) -> int:
    """Recurrent [H_local, 128, 64] FP32 + conv1d state across 40 GDP layers on one rank."""
    heads_per_rank = gdp_padded_heads(tp_size) // max(1, tp_size)
    recurrent = heads_per_rank * GDP_K_DIM * GDP_V_DIM * 4  # FP32 recurrent matrix
    conv = heads_per_rank * (128 + 3 * 128 + 3 * 64) * 3 * 2  # BF16 conv1d history (kernel-1=3)
    return GDP_LAYERS * (recurrent + conv)


def estimate_capacity(
    kv_cache_memory_bytes: int,
    tp_size: int,
    max_num_seqs: int = 16,
    max_model_len: int = 1048576,
) -> dict[str, float | int]:
    state_per_slot = gdp_state_bytes_per_slot_per_rank(tp_size)
    # Reserve active sequence slots + prefix-cache checkpoint slack (2x max_num_seqs).
    reserved_state_slots = max(16, 2 * max_num_seqs)
    reserved_state_bytes = reserved_state_slots * state_per_slot
    usable_token_bytes = max(0, kv_cache_memory_bytes - reserved_state_bytes)
    approx_tokens = usable_token_bytes // TOKEN_ROW_BYTES_WITH_MTP
    full_contexts = approx_tokens / float(max_model_len) if max_model_len > 0 else 0.0
    return {
        "tp_size": tp_size,
        "kv_cache_memory_bytes": kv_cache_memory_bytes,
        "kv_cache_gib": round(kv_cache_memory_bytes / (1024**3), 2),
        "gdp_state_mib_per_slot_per_rank": round(state_per_slot / (1024**2), 2),
        "reserved_state_slots": reserved_state_slots,
        "token_row_bytes": TOKEN_ROW_BYTES_WITH_MTP,
        "approx_token_capacity": int(approx_tokens),
        "full_max_len_contexts": round(full_contexts, 2),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--tp", type=int, default=3, help="tensor-parallel size (default: 3)")
    ap.add_argument("--kv-gib", type=float, default=14.0, help="KV cache pool GiB per rank")
    ap.add_argument("--max-num-seqs", type=int, default=16)
    ap.add_argument("--max-model-len", type=int, default=1048576)
    args = ap.parse_args()
    report = estimate_capacity(
        int(math.floor(args.kv_gib * (1024**3))),
        tp_size=args.tp,
        max_num_seqs=args.max_num_seqs,
        max_model_len=args.max_model_len,
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
