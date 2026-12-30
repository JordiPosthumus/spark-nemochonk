#!/usr/bin/env python3
"""Standalone GPU reproducer for the SM121 DSA indexer warmup geometry."""
import ctypes, os, sys, time
import numpy as np
import torch

LIB = os.environ.get("IDX_LIB", "/opt/spark-nemochonk/libsm121_dsa_indexer.so")


def make_pages(rng, num_pages, page_size, use_mx_scale):
    pages = np.zeros((num_pages, page_size * 132), dtype=np.uint8)
    kb = rng.integers(0, 256, size=(num_pages, page_size * 128), dtype=np.uint8)
    kb[(kb & 0x7F) == 0x7F] = 0x38
    pages[:, : page_size * 128] = kb
    if use_mx_scale:
        exps = rng.integers(123, 130, size=(num_pages, page_size), dtype=np.uint32)
        sc = (exps * np.uint32(0x01010101)).astype(np.uint32)
    else:
        sc = rng.uniform(0.02, 0.35, size=(num_pages, page_size)).astype(np.float32).view(np.uint32)
    pages[:, page_size * 128 :] = sc.view(np.uint8).reshape(num_pages, page_size * 4)
    return pages


def launch(lib, *, m, h_q=32, topk=2048, tma=1, mx=1, shard=0, page_size=704,
           num_reqs=24, prompt_len=5, row_group=4, seed=1234):
    rng = np.random.default_rng(seed)
    dev = torch.device("cuda")
    q_np = rng.integers(0, 256, size=(m, h_q, 128), dtype=np.uint8)
    w_np = rng.normal(0.05, 0.25, size=(m, h_q)).astype(np.float32)
    pages_np = make_pages(rng, num_reqs + 1, page_size, bool(mx))
    # one block per request: pages 1..24
    bt_np = np.arange(1, num_reqs + 1, dtype=np.int32).reshape(num_reqs, 1)
    # each request contributes prompt_len tokens; per-token ext = 1..prompt_len
    seq_lens = np.arange(0, (num_reqs + 1) * prompt_len, prompt_len, dtype=np.int32)
    ks_full = np.repeat(seq_lens[:-1], prompt_len).astype(np.int32)
    ke_full = ks_full + np.tile(np.arange(1, prompt_len + 1, dtype=np.int32), num_reqs)
    if shard:
        rows_per_rank = (num_reqs * prompt_len + 2) // 3
        start = shard * rows_per_rank
        m = min(m, rows_per_rank)
        ks_full = ks_full[start:start + m]
        ke_full = ke_full[start:start + m]
        q_np = q_np[:m]
        w_np = w_np[:m]
    max_width = num_reqs * prompt_len  # 120
    num_sb = (max_width + 31) // 32
    score_stride = num_sb * 32

    q = torch.from_numpy(q_np).to(dev)
    w = torch.from_numpy(w_np).to(dev)
    k_cache = torch.from_numpy(pages_np).to(dev).view(num_reqs + 1, page_size, 132)
    bt = torch.from_numpy(bt_np).to(dev)
    cu_sl = torch.from_numpy(seq_lens).to(dev)
    ks = torch.from_numpy(ks_full).to(dev)
    ke = torch.from_numpy(ke_full).to(dev)
    topk_out = torch.full((m, topk), -77, dtype=torch.int32, device=dev)
    scratch_bytes = int(lib.sm121_indexer_scratch_bytes(max(1, m), max_width)) + 512
    scratch = torch.zeros((scratch_bytes,), dtype=torch.uint8, device=dev)

    print(f"RUN m={m} h_q={h_q} topk={topk} tma={tma} mx={mx} pages={num_reqs + 1} page_size={page_size} "
          f"max_width={max_width} row_group={row_group}", flush=True)
    t0 = time.time()
    rc = int(lib.sm121_indexer_v4_launch(
        ctypes.c_void_p(q.data_ptr()), int(q.stride(0)), int(q.stride(1)),
        ctypes.c_void_p(w.data_ptr()), int(w.stride(0)),
        ctypes.c_void_p(k_cache.data_ptr()), num_reqs + 1, page_size, int(k_cache.stride(0)),
        int(mx),
        ctypes.c_void_p(bt.data_ptr()), int(bt.shape[0]), int(bt.stride(0)), int(bt.shape[1]),
        ctypes.c_void_p(0), ctypes.c_void_p(0), 1,
        ctypes.c_void_p(cu_sl.data_ptr()), num_reqs,
        ctypes.c_void_p(ks.data_ptr()), ctypes.c_void_p(ke.data_ptr()),
        ctypes.c_void_p(topk_out.data_ptr()), int(topk_out.stride(0)),
        ctypes.c_void_p(scratch.data_ptr()), scratch_bytes,
        m, h_q, topk, max_width, row_group, 32768, tma, ctypes.c_void_p(0),
    ))
    print(f"LAUNCHED rc={rc} elapsed={time.time()-t0:.3f}s", flush=True)
    torch.cuda.synchronize()
    print(f"DONE rc={rc} wall={time.time()-t0:.2f}s topk_head={topk_out[0,:8].tolist()} ext0={int(ke_full[0]-ks_full[0])}", flush=True)


if __name__ == "__main__":
    lib = ctypes.CDLL(LIB)
    kwargs = {}
    for a in sys.argv[1:]:
        k, v = a.split("=", 1)
        kwargs[k] = int(v)
    launch(lib, **kwargs)
