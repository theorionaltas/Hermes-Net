#!/usr/bin/env python3
"""Two-process Python MARL semantic latent tensor communication demo & latency verification.

Usage:
  1. Run two independent console processes manually:
     Terminal 1 (Responder / Beta):
       python examples/python_marl_demo.py --role beta --listen 127.0.0.1:8002
     Terminal 2 (Initiator / Alpha):
       python examples/python_marl_demo.py --role alpha --listen 127.0.0.1:8001 --peer 127.0.0.1:8002 --rounds 200

  2. Or launch both independent OS processes automatically from one command:
     python examples/python_marl_demo.py --role both --rounds 200
"""

from __future__ import annotations

import argparse
import statistics
import subprocess
import sys
import time
import numpy as np
from hermes_net import PyHermesPort


def run_beta(listen_addr: str, task_id: int, rounds: int, timeout_ms: int) -> None:
    port = PyHermesPort(
        node_name="agent_beta",
        task_id=task_id,
        listen_addr=listen_addr,
    )
    print(f"[agent_beta] listening on {port.local_addr} (task_id={task_id})", flush=True)
    port.wait_ready(timeout_ms=timeout_ms)
    print("[agent_beta] authenticated forward-secret session established", flush=True)

    for i in range(rounds):
        received = port.recv_tensor(timeout_ms=timeout_ms)
        if not isinstance(received, np.ndarray) or received.shape != (1, 128) or received.dtype != np.float32:
            raise RuntimeError(
                f"[agent_beta] unexpected tensor at round {i}: type={type(received)}, "
                f"shape={getattr(received, 'shape', None)}, dtype={getattr(received, 'dtype', None)}"
            )
        # Simulate lightweight policy response: negate embedding and echo back
        response = np.ascontiguousarray(-received, dtype=np.float32)
        port.send_tensor(response)

    print(f"[agent_beta] completed {rounds} rounds. stats={port.stats()}", flush=True)


def run_alpha(listen_addr: str, peer_addr: str, task_id: int, rounds: int, timeout_ms: int) -> None:
    port = PyHermesPort(
        node_name="agent_alpha",
        task_id=task_id,
        listen_addr=listen_addr,
        peer_addr=peer_addr,
    )
    print(
        f"[agent_alpha] listening on {port.local_addr}, connecting to {peer_addr} (task_id={task_id})",
        flush=True,
    )
    port.wait_ready(timeout_ms=timeout_ms)
    print("[agent_alpha] authenticated forward-secret session established", flush=True)

    rng = np.random.default_rng(42)
    rtts_ms: list[float] = []

    # Warm-up rounds to prime OS sockets & CPU caches
    warmup = 10
    for _ in range(warmup):
        latent = rng.standard_normal((1, 128)).astype(np.float32)
        port.send_tensor(latent)
        reply = port.recv_tensor(timeout_ms=timeout_ms)
        if not np.allclose(reply, -latent, atol=0.0):
            raise RuntimeError("[agent_alpha] bit-exact mismatch during warmup")

    for i in range(rounds - warmup):
        latent = rng.standard_normal((1, 128)).astype(np.float32)
        t0 = time.perf_counter_ns()
        port.send_tensor(latent)
        reply = port.recv_tensor(timeout_ms=timeout_ms)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        rtts_ms.append(elapsed_ms)

        if not np.array_equal(reply, -latent):
            raise RuntimeError(f"[agent_alpha] bit-exact tensor mismatch at round {i}")

    median_rtt = statistics.median(rtts_ms)
    median_one_way = median_rtt / 2.0
    p99_rtt = sorted(rtts_ms)[int(len(rtts_ms) * 0.99)]
    print(
        f"[agent_alpha] verified {len(rtts_ms)} measured rounds of (1, 128) FP32 AEAD tensors: "
        f"median RTT = {median_rtt:.3f} ms (one-way ~ {median_one_way:.3f} ms), "
        f"p99 RTT = {p99_rtt:.3f} ms",
        flush=True,
    )
    print(f"[agent_alpha] stats={port.stats()}", flush=True)

    if median_rtt >= 1.5:
        raise RuntimeError(f"Median loopback RTT {median_rtt:.3f} ms exceeded 1.5 ms threshold")


def run_both(task_id: int, rounds: int, timeout_ms: int) -> None:
    beta_addr = "127.0.0.1:18002"
    alpha_addr = "127.0.0.1:18001"

    beta_proc = subprocess.Popen(
        [
            sys.executable,
            __file__,
            "--role",
            "beta",
            "--listen",
            beta_addr,
            "--task-id",
            str(task_id),
            "--rounds",
            str(rounds),
            "--timeout-ms",
            str(timeout_ms),
        ]
    )
    try:
        # Small pause to let beta process start up (handshake retry handles any race too)
        time.sleep(0.15)
        alpha_proc = subprocess.run(
            [
                sys.executable,
                __file__,
                "--role",
                "alpha",
                "--listen",
                alpha_addr,
                "--peer",
                beta_addr,
                "--task-id",
                str(task_id),
                "--rounds",
                str(rounds),
                "--timeout-ms",
                str(timeout_ms),
            ],
            check=False,
        )
        beta_rc = beta_proc.wait(timeout=10)
        if alpha_proc.returncode != 0 or beta_rc != 0:
            sys.exit(alpha_proc.returncode or beta_rc)
    finally:
        if beta_proc.poll() is None:
            beta_proc.terminate()
            beta_proc.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description="Hermes-Net Python MARL P2P Demo")
    parser.add_argument(
        "--role",
        choices=["alpha", "beta", "both"],
        default="both",
        help="Process role: 'alpha' (initiator), 'beta' (responder), or 'both' (spawn 2 OS processes)",
    )
    parser.add_argument("--listen", default="127.0.0.1:8001", help="Local UDP bind address")
    parser.add_argument("--peer", default="127.0.0.1:8002", help="Remote peer UDP address (alpha)")
    parser.add_argument("--task-id", type=int, default=101, help="Semantic task domain ID")
    parser.add_argument("--rounds", type=int, default=200, help="Number of echo rounds (>= 20)")
    parser.add_argument("--timeout-ms", type=int, default=5000, help="Handshake/recv timeout in ms")
    args = parser.parse_args()

    if args.rounds < 20:
        raise ValueError("--rounds must be at least 20")

    if args.role == "beta":
        run_beta(args.listen, args.task_id, args.rounds, args.timeout_ms)
    elif args.role == "alpha":
        run_alpha(args.listen, args.peer, args.task_id, args.rounds, args.timeout_ms)
    else:
        run_both(args.task_id, args.rounds, args.timeout_ms)


if __name__ == "__main__":
    main()
