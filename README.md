# Hermes-Net (`v0.2.0`)

> **A lightweight, hot-pluggable semantic networking stack in Rust for distributed multi-agent systems (MAS) and edge intelligence.**

Hermes-Net provides a high-performance, cryptographically authenticated, replay-resistant communication runtime for exchanging high-dimensional latent tensors and discrete semantic tokens across untrusted public networks, with zero-friction Python bindings for MARL and AI research workflows.

---

## Core Design Principles

1. **Dynamic Envelope over Deep Generics** — All payloads travel inside a uniform binary `SemanticPacket` (`LatentTensor`, `DiscreteTokens`, `RawBytes`) with compact big-endian headers, optional LZ4 compression, online `FP16`/`INT8` quantization, and zero-copy `Bytes::slice` decoding—avoiding deep task-specific generic hierarchies.
2. **High-Cohesion Black-Box Encapsulation** — Multi-peer session handshakes, AEAD encryption, 64-bit sliding-window replay defense, MTU-safe fragmentation, ISFR-inspired prefix-ordered partial delivery, hot peer reconnection, and async I/O are encapsulated inside `HermesPort`.
3. **Serious Cryptography + Typestate Enforcement** — Zero plaintext data bypasses:
   - **Ed25519** mutual node identity authentication (`NodeIdentity`)
   - **X25519 ECDH + HKDF-SHA256** ephemeral key exchange for Perfect Forward Secrecy (`HandshakeSession`)
   - **ChaCha20-Poly1305 AEAD** with compile-time Typestate (`GuardedPacket<Plain>` → `GuardedPacket<Encrypted>`) ensuring unencrypted data frames cannot enter the transport layer
   - **Per-Peer 64-bit Sliding-Window Bitmap + Clock-Drift Filter** (`ReplayFilter`) silently dropping tampered and replayed frames
4. **Zero-Friction Python Bindings** — Compiled via **PyO3 + Maturin (`abi3-py39`)** with direct C-contiguous memory slicing for NumPy `ndarray` (and PyTorch `Tensor` via `.detach().cpu().numpy()`), releasing the Python GIL on network I/O.

---

## Research Ideas Incorporated

Hermes-Net bridges frontier semantic communication research into clean, low-overhead systems primitives while staying strictly faithful to a lightweight digital overlay architecture:

| Research Paper | Adopted Idea | Hermes-Net Implementation |
| :--- | :--- | :--- |
| **ISFR + SI-UEP** — Zhan et al., *Toward Robust Semantic Communications: Proactive Importance-Ordered Restructuring for Enhanced Unequal Error Protection* ([arXiv:2604.00595](https://arxiv.org/abs/2604.00595), [note](docs/papers/03-isfr-uep-2604.00595.md)) | Prefix-ordered neural representations (e.g., trained with Nested Dropout) concentrate >80% of semantic utility into leading channels, enabling resilient transmission without per-packet task feedback. | `DeliveryPolicy::PrefixPartial` in [fragment.rs](crates/hermes-core/src/fragment.rs): delivers fragmented `LatentTensor`s when leading contiguous fragments meet `min_prefix_ratio` upon deadline expiry, zero-filling lost trailing channels instead of blocking on HOL retransmission (`FLAG_CRITICAL_CONTROL` frames still enforce complete delivery). |
| **GoAgentNet** — Chen et al., *Goal-Oriented Multi-Agent Semantic Networking: Unifying Intents, Semantics, and Intelligence* ([arXiv:2512.01035](https://arxiv.org/abs/2512.01035), [note](docs/papers/01-goagentnet-2512.01035.md)) | Decoupling task-domain semantic routing from opaque point-to-point pipes so heterogeneous agents collaborate around shared task goals. | Multi-peer session mesh (`HashMap<NodeId, PeerSession>`) + multi-task Pub/Sub filtering (`subscribe_task` / `unsubscribe_task` + per-message `task_id` routing) in [port/mod.rs](crates/hermes-core/src/port/mod.rs). |
| **Secure SemCom Survey** — Meng, Zhang et al., *A Survey of Secure Semantic Communications* (*JNCA*, 2025; [arXiv:2501.00842](https://arxiv.org/abs/2501.00842), [note](docs/papers/05-secure-semcom-survey-2501.00842.md)) | Placing semantic extraction/compression *above* authenticated encryption and digital transport *below* it avoids the cryptographic avalanche conflict on analog channels while defeating semantic eavesdropping, channel injection, and forgery. | Strict AEAD-first security boundary in [hermes-guard](crates/hermes-guard/src/cipher.rs) & [packet.rs](crates/hermes-core/src/packet.rs): quantization and LZ4 compression execute before ChaCha20-Poly1305 sealing; AEAD authentication and a `16 MiB` decompression cap execute before replay-window mutation or decompression. |

---

## Workspace Architecture

```text
hermes-net/
├── Cargo.toml                  # Workspace manifest & facade crate (`hermes-net` v0.2.0)
├── crates/
│   ├── hermes-guard/           # Ed25519 identity, X25519+HKDF handshake, typestate AEAD, ReplayFilter
│   ├── hermes-transport/       # Async `Transport` trait, Tokio `UdpTransport`, `LossyTransport`
│   ├── hermes-core/            # `SemanticPacket` + LZ4, `quantize` (FP16/QINT8), `fragment` (ISFR), `HermesPort` mesh
│   └── hermes-py/              # PyO3 + NumPy bindings (`PyHermesPort`) & Maturin `pyproject.toml`
├── examples/
│   ├── rust_p2p.rs             # Pure-Rust two-node encrypted P2P tensor echo
│   ├── python_marl_demo.py     # Two-process Python MARL latent tensor exchange & latency check
│   └── python_mesh_v020_demo.py# 3-agent mesh, 128KB fragmentation, LZ4 & FP16/INT8 Python demo
├── tests/
│   ├── crypto_pipeline_test.rs       # End-to-end AEAD, tamper, and 1,000-packet replay stress tests
│   ├── integration_loopback_test.rs  # Live UDP loopback, MITM injection, hot-reconnect & lossy WAN tests
│   └── v020_mesh_and_semantic_test.rs# Multi-peer mesh, task Pub/Sub, 128KB frag, LZ4, quantization & ISFR partial delivery
├── benches/
│   └── latency_throughput.rs   # Criterion benchmarks for 1x128 FP32 crypto & UDP loopback RTT
├── docs/
│   ├── v0.1.0-plan.md          # `v0.1.0` MVR plan & acceptance baseline
│   ├── v0.2.0-plan.md          # `v0.2.0` multi-agent mesh & semantic transport baseline
│   └── papers/                 # Frontier semantic communication paper reading notes
├── LICENSE-MIT
└── LICENSE-APACHE
```

Dependency DAG is strictly acyclic:

```text
hermes-guard ──┐
               ├──▶ hermes-core ──▶ hermes-py
hermes-transport ─┘
```

---

## Wire Protocol Layout (Big-Endian)

Every encrypted data frame follows a compact byte-aligned layout where the entire 56-byte plaintext header is bound as AEAD Additional Authenticated Data (AAD):

| Byte Offset | Field | Type | Size | Description |
| :--- | :--- | :--- | :--- | :--- |
| `0..2` | `magic` | `u16` | 2 B | Fixed `0x484E` (ASCII `"HN"`) |
| `2..3` | `version` | `u8` | 1 B | Protocol version (`1`) |
| `3..4` | `flags` | `u8` | 1 B | Bit 0: LZ4 compressed, Bit 1: critical control, Bit 2: handshake, Bit 3: fragmented |
| `4..8` | `task_id` | `u32` | 4 B | Semantic task domain identifier |
| `8..16` | `sequence_id` | `u64` | 8 B | Per-peer monotonic sequence number (AEAD nonce source + replay defense) |
| `16..24` | `timestamp_ms` | `u64` | 8 B | Sender UNIX timestamp in ms (clock-drift filtering) |
| `24..56` | `source_node` | `[u8; 32]` | 32 B | Sender Ed25519 public key (Node ID) |
| `56..68` | `nonce` | `[u8; 12]` | 12 B | ChaCha20-Poly1305 nonce derived from `sequence_id` |
| `68..84` | `tag` | `[u8; 16]` | 16 B | Poly1305 authentication tag over Header (AAD) + Ciphertext |
| `84..N` | `ciphertext` | `[u8]` | Var | Encrypted `SemanticPayload` (or 16B `FragmentHeader` + chunk when `FLAG_FRAGMENTED` is set) |

---

## Quick Start

### 1. Rust Core: Build, Test & Run Examples

Requirements: Rust 2021 Edition toolchain (`rustc` / `cargo`).

```bash
# Static check & strict Clippy lint gate
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings

# Run all 45 unit, integration, mesh, concurrency, fragmentation, replay/tamper, and doctest suites
cargo test --workspace

# Run the pure-Rust two-node encrypted UDP echo example
cargo run --release --example rust_p2p
```

#### Rust Multi-Peer & Quantization Example

```rust
use std::time::Duration;
use bytes::Bytes;
use hermes_net::core::{
    quantize_fp32_to_fp16, DeliveryPolicy, HermesPort, HermesPortConfig, SendOptions, DTYPE_FP16,
};
use hermes_net::transport::UdpTransport;

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut worker_a = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
    let mut worker_b = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;

    let coordinator = HermesPort::spawn(
        UdpTransport::bind("127.0.0.1:0").await?,
        HermesPortConfig::new(101)
            .with_peer_addrs([worker_a.local_addr(), worker_b.local_addr()])
            .with_delivery_policy(DeliveryPolicy::PrefixPartial {
                min_prefix_ratio: 0.5,
                assembly_timeout: Duration::from_millis(50),
            }),
    )?;

    coordinator.wait_peers(2, Duration::from_secs(2)).await?;

    // Broadcast FP16-quantized latent vector (2x bandwidth reduction, AEAD encrypted per peer)
    let fp16_bytes = quantize_fp32_to_fp16(&vec![0u8; 128 * 4])?;
    coordinator
        .send_latent_with_options(
            [1, 128, 0, 0],
            DTYPE_FP16,
            fp16_bytes,
            SendOptions { compress: true, ..Default::default() },
        )
        .await?;

    let _pkt_a = worker_a.recv().await;
    let _pkt_b = worker_b.recv().await;
    Ok(())
}
```

### 2. Python Bindings (`hermes_net`): Build & Run MARL / Mesh Demos

Requirements: Python 3.9+, `maturin`, `numpy`.

```bash
# Create virtual environment and install build/runtime dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy

# Build and install the optimized abi3-py39 native extension
maturin develop --release --manifest-path crates/hermes-py/Cargo.toml

# Run 2-process MARL latency verification (200 rounds of 1x128 FP32)
python examples/python_marl_demo.py --role both --rounds 200

# Run v0.2.0 3-agent mesh + 128KB fragmentation + LZ4 + FP16/INT8 demo
python examples/python_mesh_v020_demo.py
```

#### Python API Example (`v0.2.0`)

```python
import numpy as np
from hermes_net import PyHermesPort

# Multi-peer coordinator with optional ISFR prefix-partial delivery
port = PyHermesPort(
    node_name="coordinator",
    task_id=101,
    listen_addr="127.0.0.1:8001",
    peer_addrs=["127.0.0.1:8002", "127.0.0.1:8003"],
    partial_delivery_ratio=0.5,  # ISFR prefix partial delivery on lossy links
)
port.wait_peers(2, timeout_ms=5000)

# Broadcast FP32, or quantize on-the-fly ('fp16' / 'int8') with optional LZ4 compression
latent = np.random.randn(1, 128).astype(np.float32)
port.send_tensor(latent, quantize="fp16", compress=True)

# Unicast large 128KB feature map (auto-fragmented over encrypted UDP)
large_map = np.random.randn(1, 128, 256).astype(np.float32)
peer_id = port.peers()[0]["node_id"]
port.send_tensor(large_map, peer_node_id=peer_id)

# Receive automatically reassembled & dequantized float32 NumPy array (releases GIL)
received = port.recv_tensor(timeout_ms=5000)
```

---

## Performance Benchmarks

Measured on Apple Silicon (`arm64` macOS, `rustc 1.98.1`, `--release`):

```bash
cargo bench --bench latency_throughput
```

| Benchmark | Metric | Notes |
| :--- | :--- | :--- |
| `semantic_crypto_1x128_fp32/seal_to_wire` (`512 B`) | **`1.50 µs`** (`325.4 MiB/s`) | Single-allocation in-place ChaCha20-Poly1305 AEAD (`+13.9%` vs v0.1.0) |
| `semantic_crypto_1x128_fp32/seal_and_open_from_wire` (`512 B`) | **`3.06 µs`** (`159.4 MiB/s`) | Detached in-place AEAD encrypt/decrypt + 64-bit replay check (`+12.8%` vs v0.1.0) |
| `udp_loopback_e2e_1x128_fp32/encrypted_udp_echo_rtt` (`512 B`) | **`~70–73 µs`** (`0.07 ms`, `13.4–14.4 MiB/s`) | Rust Criterion live encrypted UDP echo RTT (full-duplex decoupled driver, zero regression) |
| `examples/python_marl_demo.py` (2 independent Python processes, 200 rounds) | **Median RTT `0.101 ms`** (`p99 = 0.151 ms`, ~`0.050 ms` one-way) | Shared process-wide Tokio runtime; bit-exact verified (`< 1.5 ms` target by ~15×) |
| `examples/python_mesh_v020_demo.py` (`128 KB` `1×128×256 FP32` over encrypted UDP) | **`~1.5–1.7 ms`** end-to-end | ~110 MTU-safe AEAD fragments, bit-exact |
| Online `FP16` / `INT8` quantization (`(1, 128)` FP32) | **`FP16 max_err = 0.00094`** (2× smaller)<br>**`INT8 max_err = 0.01233`** (~4× smaller) | Auto-dequantized back to `float32` on receive |

---

## Security & Verification Summary

- **Compile-time Typestate**: Verified via `compile_fail` doctest in `hermes-guard` that `GuardedPacket<Plain>` cannot be passed to encrypted transmit boundaries.
- **Full-Duplex Concurrency**: `PortDriver` decouples inbound UDP polling from outbound transmission via a dedicated `wire_writer` task (preserving `GuardedPacket<Encrypted>` across the channel), while `hermes-py` shares a single process-wide multi-threaded Tokio runtime (`OnceLock`) across all `PyHermesPort` instances.
- **Key Hygiene & Nonce Safety**: Raw 256-bit `SessionKeys` are wiped via `zeroize` on `Drop`; per-peer `send_seq` enforces checked monotonic increment (never wrapping nonces).
- **Tamper Interception**: 100% of random single-byte bit-flips across AAD header, nonce, Poly1305 tag, and ciphertext are rejected without poisoning `ReplayFilter`.
- **Replay, Drift & Zip-Bomb Defense**: Per-peer 64-bit sliding windows verified across 1,000+ randomized out-of-order/duplicate injections and live UDP MITM tests; LZ4 decompression enforces a `16 MiB` size ceiling strictly after AEAD authentication.
- **Test & Doc Coverage**: **45 / 45** workspace tests & doctests passing (including slow-outbound full-duplex and multi-task concurrency stress tests), zero Clippy warnings, and zero missing rustdocs (`RUSTDOCFLAGS="-D warnings -D missing-docs"`).

---

## Documentation & Research Notes

- **Current Release Plans & Baselines**: [docs/v0.1.0-plan.md](docs/v0.1.0-plan.md) | [docs/v0.2.0-plan.md](docs/v0.2.0-plan.md)
- **Semantic Communication Literature Notes**: [docs/papers/README.md](docs/papers/README.md) — paper-by-paper engineering reading notes covering goal-oriented multi-agent networking (*GoAgentNet*), multi-agent knowledge alignment (*DeKAP*), proactive importance-ordered UEP (*ISFR*), Age of Incorrect Semantics (*AoIS*), and SemCom security (*JNCA 2025 Survey*).

---

## License

Dual-licensed under either of the following, at your option:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

This dual-licensing model follows the standard Rust ecosystem convention, combining Apache-2.0's explicit patent grant with MIT's permissive compatibility.
