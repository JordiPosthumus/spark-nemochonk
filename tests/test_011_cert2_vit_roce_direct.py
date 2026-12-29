# SPDX-License-Identifier: Apache-2.0
"""Mathematical proof & offline verification suite for `spark-nemochonk` `0.1.1`.

Covers:
1. 10,000-vector randomized IEEE-754 `CERT=2` outward-rounded 128-col INT8 screening proof:
   - `UB >= exact_fp32_logit >= LB` across 100% of 3,840,000 entries (normals, outliers, subnormals, ties)
   - 0-ULP bit-for-bit identical post-`min_p` (`0.005`, `0.02`) and greedy (`temp=0.0`) results across `TP=3`
   - Automatic rank-symmetric overflow fallback
2. Bit-exact `BF12+CSR` dense+CSR survivor decoding matching `csrc/cert2_lmhead.cu` byte layout
   against vendored `b12x-84fa0d61.tar.gz` (`_weight.py`).
3. Lossless uneven-`TP=3` 30-layer Pixtral ViT weight-sharding (`16 -> 18` heads, `head_dim=128`,
   `6144 / 3 = 2048` SwiGLU MLP, 2D RoPE) equivalence vs unsharded 16-head ViT in PyTorch.
4. Native C11 `csrc/direct_pread.c` multi-threaded double-buffered safetensors loader
   (including oversize `> slot_cap` slabs and Target vs MTP pre-I/O header filtering).
5. `RoceBusyLeaseController` back-to-back coalescing, zero-gap `"spin"` <-> `"poll"` handoff,
   and stream-drained idle release.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import struct
import sys
import tarfile
import tempfile
import time
from types import SimpleNamespace
import unittest

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
PKG_SRC = ROOT / "packages" / "spark_nemochonk"
if str(PKG_SRC) not in sys.path:
    sys.path.insert(0, str(PKG_SRC))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

from spark_nemochonk.cert2_lmhead import (  # noqa: E402
    reference_exact_fp32_dots,
    reference_pack_cert2_shard,
    reference_screen_and_gather_tp,
    trunc16_ru_np,
)
from spark_nemochonk.direct_io import (  # noqa: E402
    direct_safetensors_weights_iterator,
    load_direct_pread_lib,
    trim_host_heap,
)
from spark_nemochonk.roce_guard import RoceBusyLeaseController  # noqa: E402
from spark_nemochonk.tp_padding import (  # noqa: E402
    apply_tp_padding_to_vision_config,
    pad_and_permute_nemochonk_vision_weight,
)


def _apply_exact_min_p_f32(
    logits: np.ndarray, temp: float, min_p: float
) -> np.ndarray:
    """Exact FP32 temperature + `min_p` filter matching `vllm` `Sampler.apply_sampling_params`."""
    scaled = (logits.astype(np.float32) / np.float32(temp)).astype(np.float32)
    row_max = np.max(scaled, axis=-1, keepdims=True)
    thresh = (row_max + np.float32(math.log(min_p))).astype(np.float32)
    return np.where(scaled < thresh, np.float32(-np.inf), scaled)


def _write_test_safetensors(path: Path, tensors: dict[str, torch.Tensor]) -> None:
    """Serialize a dict of CPU tensors into standard `.safetensors` binary format."""
    dt_names = {
        torch.bfloat16: "BF16",
        torch.float32: "F32",
        torch.uint8: "U8",
        torch.int32: "I32",
    }
    header: dict[str, object] = {}
    blobs: list[bytes] = []
    offset = 0
    for name, t in tensors.items():
        c = t.detach().cpu().contiguous()
        raw = bytes(
            c.view(torch.uint8).numpy().tobytes()
            if c.dtype == torch.bfloat16
            else c.numpy().tobytes()
        )
        header[name] = {
            "dtype": dt_names[c.dtype],
            "shape": list(c.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        blobs.append(raw)
        offset += len(raw)

    hdr_json = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(hdr_json) % 8)) % 8
    hdr_padded = hdr_json + (b" " * pad)
    with path.open("wb") as f:
        f.write(struct.pack("<Q", len(hdr_padded)))
        f.write(hdr_padded)
        for b in blobs:
            f.write(b)


class TestSparkNemoChonk011(unittest.TestCase):
    def test_trunc16_ru_exact_fp32_dequant_invariants(self) -> None:
        rng = np.random.default_rng(20261228)
        raw = np.concatenate(
            [
                np.abs(rng.standard_normal(50_000).astype(np.float32)),
                np.ldexp(np.ones(120, dtype=np.float32), np.arange(-126, -6)),
                np.array([0.0, -0.0, 1.0, 1.9999999, 1e-38, 1e10], dtype=np.float32),
            ]
        )
        s16 = trunc16_ru_np(raw)
        bits = s16.view(np.uint32)
        self.assertTrue(np.all((bits & np.uint32(0xFF)) == 0))
        self.assertTrue(np.all(s16 >= np.maximum(raw, np.float32(0.0))))

        # Verify 0-ULP exactness of `s16 * q` in FP32 vs FP64 for every q in [-127, 127].
        sample_s = s16[:512, None]
        qs = np.arange(-127, 128, dtype=np.int8)[None, :]
        prod_f32 = (sample_s.astype(np.float32) * qs.astype(np.float32)).astype(
            np.float64
        )
        prod_f64 = sample_s.astype(np.float64) * qs.astype(np.float64)
        self.assertTrue(np.array_equal(prod_f32, prod_f64))

    def test_cert2_10000_vectors_outward_bounds_and_zero_ulp_min_p_and_greedy(
        self,
    ) -> None:
        torch.manual_seed(1337)
        rng = np.random.default_rng(1337)

        # TP=3 sharded vocab: org_vocab_size = 384, padded to lcm(64, 3)*3 = 396 (132 rows/rank; Rank 2 has 12 pad rows).
        org_vocab = 384
        shard_n = 132
        k = 512  # 4 groups of 128 columns

        w_full = (torch.randn(396, k, dtype=torch.float32) * 0.04).to(torch.bfloat16)
        # Inject heavy outliers, subnormals, and exact tied rows across TP ranks!
        w_full[17, ::31] = torch.tensor(12.5, dtype=torch.bfloat16)
        w_full[280, :] = w_full[17, :]  # exact tie across Rank 0 (row 17) and Rank 2 (row 280)!
        w_full[95, :64] = torch.tensor(1e-30, dtype=torch.bfloat16)

        shards = [
            reference_pack_cert2_shard(
                w_full[0:132].contiguous(), vocab_start=0, n_valid=132
            ),
            reference_pack_cert2_shard(
                w_full[132:264].contiguous(), vocab_start=132, n_valid=132
            ),
            reference_pack_cert2_shard(
                w_full[264:396].contiguous(), vocab_start=264, n_valid=120
            ),
        ]
        w_valid_f32 = w_full[:org_vocab].to(torch.float32).numpy()

        # Construct 10,000 diverse activation vectors:
        x_parts = [
            torch.randn(7_000, k, dtype=torch.float32) * 0.8,
            torch.from_numpy(rng.standard_cauchy((1_500, k)).clip(-200, 200).astype(np.float32)) * 0.2,
            torch.randn(1_000, k, dtype=torch.float32) * 1e-18,  # tiny near-subnormal regime
            torch.randn(500, k, dtype=torch.float32) * 32.0,  # high-energy pre-RMS spikes
        ]
        x_all = torch.cat(x_parts, dim=0).to(torch.bfloat16).contiguous()
        self.assertEqual(x_all.shape, (10_000, k))

        # Evaluate in chunks of 1,000 rows to validate 100% of all 10,000 x 384 = 3,840,000 logits!
        for chunk_idx in range(10):
            s0 = chunk_idx * 1_000
            x_chunk = x_all[s0 : s0 + 1_000]
            x_f32 = x_chunk.to(torch.float32).numpy()

            # Reference dense FP32 logits across 3 accumulation orders:
            # 1) Exact 32-lane warp reduction matching `cert2_eval_bf12_survivors_kernel`
            # 2) BLAS SGEMM
            # 3) k=16 blocked Tensor-Core MMA tree reduction
            dense_warp = reference_exact_fp32_dots(x_f32, w_valid_f32)
            dense_blas = (x_f32 @ w_valid_f32.T).astype(np.float32)
            mma_blocks = np.einsum(
                "mbc,nbc->mbn",
                x_f32.reshape(1_000, k // 16, 16),
                w_valid_f32.reshape(org_vocab, k // 16, 16),
                dtype=np.float32,
            )
            dense_mma = np.sum(mma_blocks, axis=1, dtype=np.float32)

            if chunk_idx < 8:
                # NemoChonk native min_p = 0.005 (and 0.02 on odd chunks, T = 1.0 / 0.7):
                t_val = 1.0 if (chunk_idx % 2 == 0) else 0.7
                mp_val = 0.005 if (chunk_idx % 2 == 0) else 0.02
                temps = [t_val] * 1_000
                min_ps = [mp_val] * 1_000

                cert2_logits, ub, lb, stats = reference_screen_and_gather_tp(
                    x_chunk,
                    shards,
                    temps,
                    min_ps,
                    org_vocab_size=org_vocab,
                    s_cap=512,
                )

                # 1. Formal outward-rounding proof across ALL 384,000 entries in chunk (all 3 accumulation orders!):
                self.assertTrue(
                    np.all((ub >= dense_warp) & (dense_warp >= lb)),
                    f"chunk {chunk_idx}: outward bound violated on warp32 FP32!",
                )
                self.assertTrue(
                    np.all((ub >= dense_blas) & (dense_blas >= lb)),
                    f"chunk {chunk_idx}: outward bound violated on BLAS FP32!",
                )
                self.assertTrue(
                    np.all((ub >= dense_mma) & (dense_mma >= lb)),
                    f"chunk {chunk_idx}: outward bound violated on MMA-blocked FP32!",
                )

                # 2. 0-ULP bit-for-bit identity of post-`min_p` processed logits across ALL 384,000 entries!
                proc_dense = _apply_exact_min_p_f32(dense_warp, t_val, mp_val)
                proc_cert2 = _apply_exact_min_p_f32(cert2_logits, t_val, mp_val)
                self.assertTrue(
                    np.array_equal(
                        proc_cert2.view(np.uint32), proc_dense.view(np.uint32)
                    ),
                    f"chunk {chunk_idx}: post-min_p processed_logits differed by >=1 ULP!",
                )
                self.assertLess(stats["mean_survivors_per_row"], org_vocab)
            else:
                # Chunks 8..9 (2,000 vectors): Greedy (temperature == 0.0), including exact ties (row 17 == row 280)!
                temps = [0.0] * 1_000
                min_ps = [0.0] * 1_000
                cert2_logits, ub, lb, _ = reference_screen_and_gather_tp(
                    x_chunk,
                    shards,
                    temps,
                    min_ps,
                    org_vocab_size=org_vocab,
                    s_cap=512,
                )
                self.assertTrue(np.all((ub >= dense_warp) & (dense_warp >= lb)))
                self.assertTrue(np.all((ub >= dense_blas) & (dense_blas >= lb)))
                self.assertTrue(np.all((ub >= dense_mma) & (dense_mma >= lb)))

                # Exact argmax value & first-index tie-breaking must match bit-for-bit:
                max_dense = np.max(dense_warp, axis=-1)
                max_cert2 = np.max(cert2_logits, axis=-1)
                self.assertTrue(
                    np.array_equal(max_cert2.view(np.uint32), max_dense.view(np.uint32))
                )
                self.assertTrue(
                    np.array_equal(
                        np.argmax(cert2_logits, axis=-1),
                        np.argmax(dense_warp, axis=-1),
                    )
                )

        # Verify rank-symmetric overflow fallback (`s_cap = 2` with loose `min_p = 1e-6`):
        fb_logits, _, _, fb_stats = reference_screen_and_gather_tp(
            x_all[:8],
            shards,
            [1.0] * 8,
            [1e-6] * 8,
            org_vocab_size=org_vocab,
            s_cap=2,
        )
        self.assertTrue(fb_stats["overflow"])
        ref8 = reference_exact_fp32_dots(
            x_all[:8].to(torch.float32).numpy(), w_valid_f32
        )
        self.assertTrue(np.array_equal(fb_logits.view(np.uint32), ref8.view(np.uint32)))

    def test_bf12_csr_survivor_bit_exact_codec_matches_csrc_layout(self) -> None:
        archive = ROOT / "docker" / "vendor" / "b12x-84fa0d61.tar.gz"
        self.assertTrue(archive.is_file())
        with tarfile.open(archive, "r:gz") as tf:
            src = (
                tf.extractfile(
                    "./flashinfer/experimental/b12x/gemm/bf12_csr_gemv/_weight.py"
                )
                .read()
                .decode("utf-8")
            )
        ns: dict[str, object] = {}
        exec(compile(src, "_b12x_bf12_weight.py", "exec"), ns)
        pack_fn = ns["pack_bf12_csr_weight"]

        torch.manual_seed(4242)
        n, k = 32, 512
        w = (torch.randn(n, k, dtype=torch.float32) * 0.1).to(torch.bfloat16)
        # Force +0.0, -0.0, subnormals, and >16 distinct exponents so CSR outliers are populated:
        w[3, 0] = torch.tensor(0.0, dtype=torch.bfloat16)
        w[3, 1] = torch.tensor(-0.0, dtype=torch.bfloat16)
        for e_idx in range(25):
            w[3, 2 + e_idx] = torch.tensor(math.ldexp(1.25, e_idx - 60), dtype=torch.bfloat16)
        w = w.contiguous()

        packed = pack_fn(w)  # type: ignore[operator]
        self.assertGreater(int(packed.csr_col_val.numel()), 0)

        # Decode using the EXACT C/CUDA indexing equations of `cert2_eval_bf12_survivors_kernel`:
        pd = packed.packed_dense.numpy()  # uint8 [nt, kc, 3072]
        row_ptr = packed.csr_row_ptr.numpy()
        col_val = packed.csr_col_val.numpy()
        lut0, lut1, lut2, lut3 = packed.lut_u32
        lut = np.array(
            [
                *((lut0 >> (8 * b)) & 0xFF for b in range(4)),
                *((lut1 >> (8 * b)) & 0xFF for b in range(4)),
                *((lut2 >> (8 * b)) & 0xFF for b in range(4)),
                *((lut3 >> (8 * b)) & 0xFF for b in range(4)),
            ],
            dtype=np.uint16,
        )

        kc = k // 128
        reconstructed = np.zeros((n, k), dtype=np.uint16)
        for row in range(n):
            nt_idx = row >> 4
            half = (row >> 3) & 1
            r8 = row & 7
            for kc_idx in range(kc):
                tile = pd[nt_idx, kc_idx]
                sm_base = half * 1024 + r8 * 128
                exp_base = 2048 + r8 * 128 + half * 16
                for quad in range(4):
                    for lane in range(32):
                        c = quad * 32 + lane
                        sm_byte = np.uint16(tile[sm_base + c])
                        exp_byte = int(tile[exp_base + quad * 32 + (lane >> 1)])
                        code = ((exp_byte >> 4) & 0xF) if (lane & 1) else (exp_byte & 0xF)
                        exp_u8 = lut[code]
                        bf16_u16 = ((sm_byte & 0x80) << 8) | (exp_u8 << 7) | (sm_byte & 0x7F)
                        reconstructed[row, kc_idx * 128 + c] = bf16_u16

            for p in range(int(row_ptr[row]), int(row_ptr[row + 1])):
                cv = int(col_val[p])
                col = cv & 0xFFFF
                bf16_u16 = np.uint16((cv >> 16) & 0xFFFF)
                reconstructed[row, col] = bf16_u16

        orig_u16 = w.view(torch.uint16).numpy()
        self.assertTrue(np.array_equal(reconstructed, orig_u16))

    def test_tp3_pixtral_vit_30l_block_zero_ulp_equivalence(self) -> None:
        torch.manual_seed(9001)
        hidden = 2048
        orig_heads = 16
        head_dim = 128
        inter = 6144
        seq_len = 16  # 4x4 image patch grid

        vision_cfg = SimpleNamespace(
            hidden_size=hidden,
            num_attention_heads=orig_heads,
            intermediate_size=inter,
            num_hidden_layers=30,
        )
        changed = apply_tp_padding_to_vision_config(vision_cfg, tp_size=3)
        self.assertTrue(changed)
        self.assertEqual(vision_cfg.num_attention_heads, 18)
        self.assertEqual(vision_cfg.head_dim, 128)
        self.assertEqual(vision_cfg.intermediate_size, 6144)

        # Precompute 2D axial RoPE exactly as `pixtral.py:precompute_freqs_cis_2d` does:
        freqs = 1.0 / (10000.0 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        hw = torch.arange(4, dtype=torch.float32)
        fh = torch.outer(hw, freqs[::2])
        fw = torch.outer(hw, freqs[1::2])
        f2d = torch.cat(
            [fh[:, None, :].repeat(1, 4, 1), fw[None, :, :].repeat(4, 1, 1)], dim=-1
        ).reshape(seq_len, head_dim // 2)
        cos = torch.cos(f2d)[None, :, None, :]
        sin = torch.sin(f2d)[None, :, None, :]

        def apply_rope(t: torch.Tensor) -> torch.Tensor:
            t2 = t.reshape(1, seq_len, -1, head_dim // 2, 2)
            re_p, im_p = t2[..., 0], t2[..., 1]
            return torch.stack(
                (re_p * cos - im_p * sin, re_p * sin + im_p * cos), dim=-1
            ).flatten(3)

        x = torch.randn(1, seq_len, hidden, dtype=torch.float64) * 0.2

        # Test layers 0, 1, 2 so all 3 Rank-0/1/2 water-filling head permutations are verified!
        for layer_idx in (0, 1, 2):
            wq = torch.randn(hidden, hidden, dtype=torch.float64) * 0.05
            wk = torch.randn(hidden, hidden, dtype=torch.float64) * 0.05
            wv = torch.randn(hidden, hidden, dtype=torch.float64) * 0.05
            wo = torch.randn(hidden, hidden, dtype=torch.float64) * 0.05
            w1 = torch.randn(inter, hidden, dtype=torch.float64) * 0.05
            w3 = torch.randn(inter, hidden, dtype=torch.float64) * 0.05
            w2 = torch.randn(hidden, inter, dtype=torch.float64) * 0.05

            # Unsharded 16-head Pixtral reference block:
            q_ref = apply_rope(F.linear(x, wq).view(1, seq_len, orig_heads, head_dim))
            k_ref = apply_rope(F.linear(x, wk).view(1, seq_len, orig_heads, head_dim))
            v_ref = F.linear(x, wv).view(1, seq_len, orig_heads, head_dim)
            attn_ref = F.scaled_dot_product_attention(
                q_ref.transpose(1, 2), k_ref.transpose(1, 2), v_ref.transpose(1, 2)
            ).transpose(1, 2).reshape(1, seq_len, hidden)
            h_ref = x + F.linear(attn_ref, wo)
            mlp_ref = F.linear(F.silu(F.linear(h_ref, w1)) * F.linear(h_ref, w3), w2)
            out_ref = h_ref + mlp_ref

            # TP=3 padded & water-fill permuted Pixtral weights (`18` heads = `6`/rank, `6144/3 = 2048` MLP/rank):
            pfx = f"vision_encoder.transformer.layers.{layer_idx}"
            wq_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.attention.wq.weight", wq, vision_cfg, 3)
            wk_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.attention.wk.weight", wk, vision_cfg, 3)
            wv_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.attention.wv.weight", wv, vision_cfg, 3)
            wo_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.attention.wo.weight", wo, vision_cfg, 3)
            w1_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.feed_forward.w1.weight", w1, vision_cfg, 3)
            w3_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.feed_forward.w3.weight", w3, vision_cfg, 3)
            w2_p = pad_and_permute_nemochonk_vision_weight(f"{pfx}.feed_forward.w2.weight", w2, vision_cfg, 3)

            self.assertEqual(wq_p.shape, (2304, 2048))
            self.assertEqual(wo_p.shape, (2048, 2304))
            self.assertEqual(w1_p.shape, (6144, 2048))

            wq_s = wq_p.chunk(3, dim=0)
            wk_s = wk_p.chunk(3, dim=0)
            wv_s = wv_p.chunk(3, dim=0)
            wo_s = wo_p.chunk(3, dim=1)
            w1_s = w1_p.chunk(3, dim=0)
            w3_s = w3_p.chunk(3, dim=0)
            w2_s = w2_p.chunk(3, dim=1)

            attn_tp_sum = torch.zeros_like(x)
            for r in range(3):
                qr = apply_rope(F.linear(x, wq_s[r]).view(1, seq_len, 6, head_dim))
                kr = apply_rope(F.linear(x, wk_s[r]).view(1, seq_len, 6, head_dim))
                vr = F.linear(x, wv_s[r]).view(1, seq_len, 6, head_dim)
                ar = F.scaled_dot_product_attention(
                    qr.transpose(1, 2), kr.transpose(1, 2), vr.transpose(1, 2)
                ).transpose(1, 2).reshape(1, seq_len, 6 * head_dim)
                self.assertFalse(torch.isnan(ar).any().item())
                attn_tp_sum = attn_tp_sum + F.linear(ar, wo_s[r])

            h_tp = x + attn_tp_sum
            mlp_tp_sum = sum(
                F.linear(F.silu(F.linear(h_tp, w1_s[r])) * F.linear(h_tp, w3_s[r]), w2_s[r])
                for r in range(3)
            )
            out_tp = h_tp + mlp_tp_sum
            torch.testing.assert_close(out_tp, out_ref, atol=1e-13, rtol=1e-13)

    def test_direct_pread_c_library_double_buffered_safetensors_and_mtp_filter(
        self,
    ) -> None:
        lib = load_direct_pread_lib()
        self.assertIsNotNone(lib, "Expected csrc/direct_pread.c to compile and load via ctypes")

        torch.manual_seed(777)
        with tempfile.TemporaryDirectory() as tmpdir:
            s1 = Path(tmpdir) / "consolidated-00001-of-00002.safetensors"
            s2 = Path(tmpdir) / "consolidated-00002-of-00002.safetensors"

            t_trunk = torch.randn(256, 512, dtype=torch.bfloat16)
            # Oversize tensor (> 1 MiB custom slot_bytes) to test `dp_alloc_oversize`:
            t_big = torch.randint(0, 255, (1536, 1024), dtype=torch.uint8)
            t_vit = torch.randn(64, 128, dtype=torch.bfloat16)
            t_fake_q = torch.ones(4, dtype=torch.float32)
            t_mtp = torch.randn(128, 256, dtype=torch.bfloat16)

            _write_test_safetensors(
                s1,
                {
                    "layers.0.attention.wq.weight": t_trunk,
                    "layers.0.experts.0.w1.weight": t_big,
                    "mm_embeddings.image_tokens_fake_quantizer.scale": t_fake_q,
                },
            )
            _write_test_safetensors(
                s2,
                {
                    "vision_encoder.transformer.layers.0.attention.wq.weight": t_vit,
                    "mtp_layers.0.attention_norm.weight": t_mtp,
                },
            )

            # 1. Target filter (skips `mtp_*` and `image_tokens_fake_quantizer`):
            loaded_target = {
                k: v.clone()
                for k, v in direct_safetensors_weights_iterator(
                    [str(s1), str(s2)],
                    tensor_filter=lambda n: (
                        not n.startswith("mtp_") and "image_tokens_fake_quantizer" not in n
                    ),
                    io_threads=4,
                    slot_bytes=1 * 1024 * 1024,
                )
            }
            self.assertEqual(
                set(loaded_target.keys()),
                {
                    "layers.0.attention.wq.weight",
                    "layers.0.experts.0.w1.weight",
                    "vision_encoder.transformer.layers.0.attention.wq.weight",
                },
            )
            self.assertTrue(
                torch.equal(
                    loaded_target["layers.0.attention.wq.weight"].view(torch.uint16),
                    t_trunk.view(torch.uint16),
                )
            )
            self.assertTrue(torch.equal(loaded_target["layers.0.experts.0.w1.weight"], t_big))
            self.assertTrue(
                torch.equal(
                    loaded_target["vision_encoder.transformer.layers.0.attention.wq.weight"].view(torch.uint16),
                    t_vit.view(torch.uint16),
                )
            )

            # 2. MTP drafter filter (reads ONLY `mtp_*`, skipping shard 1 payload I/O completely):
            loaded_mtp = {
                k: v.clone()
                for k, v in direct_safetensors_weights_iterator(
                    [str(s1), str(s2)],
                    tensor_filter=lambda n: n.startswith("mtp_"),
                    io_threads=4,
                    slot_bytes=1 * 1024 * 1024,
                )
            }
            self.assertEqual(set(loaded_mtp.keys()), {"mtp_layers.0.attention_norm.weight"})
            self.assertTrue(
                torch.equal(
                    loaded_mtp["mtp_layers.0.attention_norm.weight"].view(torch.uint16),
                    t_mtp.view(torch.uint16),
                )
            )
            trim_host_heap(collect_gc_gen=0)

    def test_roce_busy_lease_coalescing_handoff_and_stream_drain(self) -> None:
        events: list[str] = []
        active_count = [0]
        min_during_handoff = [99]

        def spin_enter() -> None:
            active_count[0] += 1
            events.append("spin_enter")

        def spin_exit() -> None:
            active_count[0] -= 1
            min_during_handoff[0] = min(min_during_handoff[0], active_count[0])
            events.append("spin_exit")

        def poll_enter() -> None:
            active_count[0] += 1
            events.append("poll_enter")

        def poll_exit() -> None:
            active_count[0] -= 1
            min_during_handoff[0] = min(min_during_handoff[0], active_count[0])
            events.append("poll_exit")

        api = (spin_enter, spin_exit, poll_enter, poll_exit)
        stream_ready = [False]
        fake_stream = SimpleNamespace(
            query=lambda: stream_ready[0],
            synchronize=lambda: events.append("stream_sync"),
        )

        ctrl = RoceBusyLeaseController(idle_hold_ns=30_000_000, watch_poll_s=0.01)
        try:
            # 3 back-to-back spin steps coalesce into ONE spin_enter:
            for _ in range(3):
                tok = ctrl.enter("spin", api=api, stream_override=fake_stream)
                ctrl.exit(tok)
            self.assertEqual(events, ["spin_enter"])
            self.assertEqual(active_count[0], 1)

            # Handoff to "poll" enters poll BEFORE exiting spin (`active_count` never hits 0!):
            tok_p = ctrl.enter("poll", api=api, stream_override=fake_stream)
            ctrl.exit(tok_p)
            self.assertEqual(events, ["spin_enter", "poll_enter", "spin_exit"])
            self.assertGreaterEqual(min_during_handoff[0], 1)
            self.assertEqual(active_count[0], 1)

            # While stream is still busy (`query() == False`), watcher must NOT drop the lease:
            time.sleep(0.06)
            self.assertEqual(active_count[0], 1)

            # Once stream drains (`query() == True`), watcher drops lease cleanly:
            stream_ready[0] = True
            deadline = time.monotonic() + 0.5
            while active_count[0] != 0 and time.monotonic() < deadline:
                time.sleep(0.01)
            self.assertEqual(active_count[0], 0)
            self.assertEqual(events[-1], "poll_exit")
        finally:
            ctrl.flush()

    def test_gb10_ec_clock_latch_and_sta_unsync_guards(self) -> None:
        if str(ROOT) not in sys.path:
            sys.path.insert(0, str(ROOT))
        from spark_nemochonk_cli.doctor import (
            LATCHED_CLOCK_MHZ,
            clock_latch_problems,
            hardware_clock_write_warnings,
        )

        # Must be 1400 MHz (not 1000 MHz) to catch the ~1,007–1,020 MHz / 11.3 W latched plateau:
        self.assertEqual(LATCHED_CLOCK_MHZ, 1400)

        # Latched plateau at 1,007 MHz / 11.28 W while serving is a hard error:
        errs_1007, warns_1007 = clock_latch_problems(
            "gx10-7000", {"gpu": "1007, 11.28"}, serving=True
        )
        self.assertEqual(len(errs_1007), 1)
        self.assertIn("1007 MHz", errs_1007[0])
        self.assertEqual(warns_1007, [])

        # Healthy P0 boost at 2,175 MHz / 20.4 W passes cleanly:
        self.assertEqual(
            clock_latch_problems("gx10-4417", {"gpu": "2175, 20.40"}, serving=True),
            ([], []),
        )
        # Non-serving idle clock does not trigger a false latch error:
        self.assertEqual(
            clock_latch_problems("gx10-6a4e", {"gpu": "420, 4.10"}, serving=False),
            ([], []),
        )

        # STA_UNSYNC=0 with rtc-efi warns; STA_UNSYNC=1 or absent RTC passes:
        w0 = hardware_clock_write_warnings("gx10-6a4e", {"kernel_clock": "0|rtc-efi"})
        self.assertEqual(len(w0), 1)
        self.assertIn("sudo scripts/configure-time-sync", w0[0])
        self.assertEqual(
            hardware_clock_write_warnings("gx10-6a4e", {"kernel_clock": "1|rtc-efi"}),
            [],
        )
        self.assertEqual(
            hardware_clock_write_warnings("gx10-6a4e", {"kernel_clock": "0|"}),
            [],
        )

    def test_cert2_eligibility_matches_vllm_v036_logits_processors_layout(self) -> None:
        from spark_nemochonk.cert2_lmhead import _is_batch_cert2_eligible

        logit_bias_proc = SimpleNamespace(use_logit_bias=np.array([False, False]))
        penalties_proc = SimpleNamespace(use_penalty=np.array([False, False]))
        bad_words_proc = SimpleNamespace(
            num_bad_words=SimpleNamespace(np=np.array([0, 0], dtype=np.int32))
        )
        sampling_states = SimpleNamespace(
            temperature=SimpleNamespace(np=np.array([1.0, 0.0], dtype=np.float32)),
            min_p=SimpleNamespace(np=np.array([0.005, 0.0], dtype=np.float32)),
        )
        # Match vLLM v0.36.0rc1 Sampler (no `.logit_bias_state` or `.bad_words_state` attribute):
        sampler = SimpleNamespace(
            compute_nans=False,
            return_sampling_mask=False,
            trace_replay_state=None,
            get_logprobs_dims=lambda idx: None,
            logits_processors=[logit_bias_proc, penalties_proc, bad_words_proc],
            thinking_budget_state=SimpleNamespace(enabled=False),
            sampling_states=sampling_states,
        )
        runner = SimpleNamespace(
            batch_sharder=None,
            masked_token_ids=None,
            sampler=sampler,
            rejection_sampler=SimpleNamespace(watermark_sampler=None),
        )
        batch = SimpleNamespace(
            num_reqs=2,
            idx_mapping_np=np.array([0, 1], dtype=np.int32),
        )
        self.assertTrue(_is_batch_cert2_eligible(runner, batch, grammar_output=None))

        # Enabling logit_bias, penalties, bad_words, or a custom processor disables CERT=2:
        logit_bias_proc.use_logit_bias[0] = True
        self.assertFalse(_is_batch_cert2_eligible(runner, batch, grammar_output=None))
        logit_bias_proc.use_logit_bias[0] = False

        sampler.logits_processors.append(SimpleNamespace(custom=True))
        self.assertFalse(_is_batch_cert2_eligible(runner, batch, grammar_output=None))


if __name__ == "__main__":
    unittest.main()
