#!/usr/bin/env python3
"""Hermes-Net v0.2.0 Python Demo: 3-agent mesh, task Pub/Sub, 128KB fragmentation,
LZ4 compression, and FP16 / INT8 online quantization."""

from __future__ import annotations

import time
import numpy as np
from hermes_net import PyHermesPort


def main() -> None:
    worker_a = PyHermesPort(node_name="worker_a", task_id=101, listen_addr="127.0.0.1:0")
    worker_b = PyHermesPort(node_name="worker_b", task_id=101, listen_addr="127.0.0.1:0")

    coordinator = PyHermesPort(
        node_name="coordinator",
        task_id=101,
        listen_addr="127.0.0.1:0",
        peer_addrs=[worker_a.local_addr, worker_b.local_addr],
    )

    coordinator.wait_peers(2, timeout_ms=3000)
    worker_a.wait_ready(timeout_ms=3000)
    worker_b.wait_ready(timeout_ms=3000)
    print(f"[mesh] coordinator established {len(coordinator.peers())} authenticated peers")

    # 1. Broadcast (1, 128) FP32 latent vector to both workers
    rng = np.random.default_rng(2026)
    emb = rng.standard_normal((1, 128)).astype(np.float32)
    coordinator.send_tensor(emb)
    rx_a = worker_a.recv_tensor(timeout_ms=2000)
    rx_b = worker_b.recv_tensor(timeout_ms=2000)
    assert np.array_equal(rx_a, emb) and np.array_equal(rx_b, emb)
    print("[mesh] broadcast (1, 128) FP32 verified bit-exact on both workers")

    # 2. Online FP16 (2x smaller) and INT8 (4x smaller) quantization roundtrip
    coordinator.send_tensor(emb, quantize="fp16", peer_node_id=worker_a.node_id)
    rx_fp16 = worker_a.recv_tensor(timeout_ms=2000)
    max_err_fp16 = float(np.max(np.abs(rx_fp16 - emb)))
    assert max_err_fp16 < 5e-3, f"FP16 error too large: {max_err_fp16}"

    coordinator.send_tensor(emb, quantize="int8", peer_node_id=worker_b.node_id)
    rx_int8 = worker_b.recv_tensor(timeout_ms=2000)
    max_err_int8 = float(np.max(np.abs(rx_int8 - emb)))
    assert max_err_int8 < 0.05, f"INT8 error too large: {max_err_int8}"
    print(f"[quant] unicast FP16 max_err={max_err_fp16:.5f}, INT8 max_err={max_err_int8:.5f}")

    # 3. Large 128KB tensor (1, 128, 256) automatically fragmented over MTU-safe encrypted UDP
    large = rng.standard_normal((1, 128, 256)).astype(np.float32)
    t0 = time.perf_counter()
    coordinator.send_tensor(large, peer_node_id=worker_a.node_id)
    rx_large = worker_a.recv_tensor(timeout_ms=3000)
    dt_ms = (time.perf_counter() - t0) * 1000.0
    assert np.array_equal(rx_large, large)
    print(f"[frag] 128KB (1, 128, 256) FP32 tensor delivered bit-exact in {dt_ms:.2f} ms")

    # 4. Sparse 16KB tensor with LZ4 compression
    sparse = np.zeros((1, 4096), dtype=np.float32)
    sparse[0, :16] = np.arange(16, dtype=np.float32)
    coordinator.send_tensor(sparse, compress=True, peer_node_id=worker_b.node_id)
    rx_sparse = worker_b.recv_tensor(timeout_ms=2000)
    assert np.array_equal(rx_sparse, sparse)
    print("[lz4] sparse 16KB tensor compressed & delivered bit-exact")

    print(f"[stats] coordinator={coordinator.stats()}")


if __name__ == "__main__":
    main()
