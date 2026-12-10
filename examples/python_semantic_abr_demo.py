"""
Hermes-Net v0.3.0 Python Demo:
  1. AoIS SemanticGate (cosine-drift suppression + Lyapunov virtual-queue budgeting)
  2. Prefix UEP-FEC + ISFR Prefix-Partial + Freshness-First scheduling
  3. Encrypted cross-layer link_metrics() & link_advice() + auto_adapt=True
  4. Model-agnostic prefix truncation (prefix_ratio=0.5) with automatic zero-tail expansion
"""

import time
import numpy as np
from hermes_net import PyHermesPort, PySemanticGate


def main() -> None:
    print("[v0.3.0 Demo] Starting 2-agent semantic control test...")
    receiver = PyHermesPort(
        node_name="receiver",
        task_id=303,
        listen_addr="127.0.0.1:0",
        partial_delivery_ratio=0.5,
        assembly_timeout_ms=80,
        freshness_queue=True,
        fec_prefix_ratio=0.5,
        fec_parity_ratio=0.5,
        telemetry_interval_ms=50,
    )
    sender = PyHermesPort(
        node_name="sender",
        task_id=303,
        listen_addr="127.0.0.1:0",
        peer_addr=receiver.local_addr,
        partial_delivery_ratio=0.5,
        assembly_timeout_ms=80,
        freshness_queue=True,
        fec_prefix_ratio=0.5,
        fec_parity_ratio=0.5,
        telemetry_interval_ms=50,
    )

    sender.wait_ready(timeout_ms=3000)
    receiver.wait_ready(timeout_ms=3000)
    print(f"  Connected: {sender.local_addr} <-> {receiver.local_addr}")

    # 1. AoIS SemanticGate suppressing redundant embeddings
    gate = PySemanticGate(
        budget_bytes_per_sec=32_000.0,
        aging_rate=1.0,
        min_aois_threshold=0.05,
        max_silence_ms=2000,
    )
    rng = np.random.default_rng(303)
    base_vec = rng.standard_normal((1, 128)).astype(np.float32)

    sent = 0
    for step in range(20):
        # Sharp regime shift on step 10; tiny noise elsewhere
        if step == 10:
            vec = rng.standard_normal((1, 128)).astype(np.float32)
        else:
            vec = base_vec + (0.005 * rng.standard_normal((1, 128))).astype(np.float32)
        decision = gate.evaluate(vec)
        if decision["should_send"]:
            sender.send_tensor(vec, auto_adapt=True)
            rx_vec = receiver.recv_tensor(timeout_ms=2000)
            assert rx_vec.shape == (1, 128)
            sent += 1

    print(f"  [1/3] AoIS SemanticGate: sent {sent}/20 embeddings (suppressed {20 - sent} redundant updates)")
    assert 2 <= sent <= 6, f"expected initial + regime shift with strong suppression, sent {sent}"

    # 2. Prefix truncation (FP16 + 50% prefix -> 4x smaller on wire, auto-expanded to float32)
    full_feat = np.arange(1, 257, dtype=np.float32).reshape(1, 256)
    sender.send_tensor(full_feat, quantize="fp16", prefix_ratio=0.5)
    recovered = receiver.recv_tensor(timeout_ms=2000)
    assert recovered.shape == (1, 256)
    prefix_err = float(np.max(np.abs(recovered[0, :128] - full_feat[0, :128])))
    tail_norm = float(np.linalg.norm(recovered[0, 128:]))
    assert prefix_err < 0.25 and tail_norm == 0.0
    print(f"  [2/3] Prefix Truncation (FP16 50%): prefix_max_err={prefix_err:.5f}, tail_norm={tail_norm:.1f}")

    # 3. Encrypted cross-layer link telemetry & Semantic ABR advice
    time.sleep(0.18)
    metrics = sender.link_metrics()
    advice = sender.link_advice()
    assert len(metrics) == 1 and metrics[0]["samples"] >= 1
    assert len(advice) == 1
    print(
        f"  [3/3] Link Telemetry & ABR: srtt={metrics[0]['srtt_ms']:.2f}ms, "
        f"loss={metrics[0]['loss_rate']*100:.1f}%, samples={metrics[0]['samples']} -> "
        f"advice(quantize={advice[0]['quantize']}, prefix_ratio={advice[0]['prefix_ratio']}, "
        f"fec_parity={advice[0]['fec_parity_ratio']})"
    )
    print("  [PASS] All v0.3.0 Python semantic control checks succeeded!")


if __name__ == "__main__":
    main()
