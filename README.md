# Hermes-Net (`v0.1.0`)

> **A lightweight, hot-pluggable semantic networking stack in Rust for distributed multi-agent systems (MAS) and edge intelligence.**

Hermes-Net provides a high-performance, cryptographically authenticated, replay-resistant communication runtime for exchanging high-dimensional latent tensors and discrete semantic tokens across untrusted public networks, with zero-friction Python bindings for MARL and AI research workflows.

---

## Core Design Principles

1. **Dynamic Envelope over Deep Generics** — All payloads travel inside a uniform binary `SemanticPacket` (`LatentTensor`, `DiscreteTokens`, `RawBytes`) with compact big-endian headers and zero-copy `Bytes::slice` decoding, avoiding deep task-specific generic hierarchies.
2. **High-Cohesion Black-Box Encapsulation** — Handshake negotiation, AEAD encryption, 64-bit sliding-window replay defense, automatic peer reconnection, and async I/O are encapsulated inside `HermesPort`.
3. **Serious Cryptography + Typestate Enforcement** — Zero plaintext data bypasses:
   - **Ed25519** mutual node identity authentication (`NodeIdentity`)
   - **X25519 ECDH + HKDF-SHA256** ephemeral key exchange for Perfect Forward Secrecy (`HandshakeSession`)
   - **ChaCha20-Poly1305 AEAD** with compile-time Typestate (`GuardedPacket<Plain>` → `GuardedPacket<Encrypted>`) ensuring unencrypted data frames cannot enter the transport layer
   - **64-bit Sliding-Window Bitmap + Clock-Drift Filter** (`ReplayFilter`) silently dropping tampered and replayed frames
4. **Zero-Friction Python Bindings** — Compiled via **PyO3 + Maturin (`abi3-py39`)** with direct C-contiguous memory slicing for NumPy `ndarray` (and PyTorch `Tensor` via `.detach().cpu().numpy()`), releasing the Python GIL on network I/O.

---

## Workspace Architecture

```text
hermes-net/
├── Cargo.toml                  # Workspace manifest & facade crate (`hermes-net`)
├── crates/
│   ├── hermes-guard/           # Ed25519 identity, X25519+HKDF handshake, typestate AEAD, ReplayFilter
│   ├── hermes-transport/       # Async `Transport` trait, Tokio `UdpTransport`, `LossyTransport`
│   ├── hermes-core/            # `SemanticPacket` binary codec, `HermesError`, `HermesPort` runtime
│   └── hermes-py/              # PyO3 + NumPy bindings (`PyHermesPort`) & Maturin `pyproject.toml`
├── examples/
│   ├── rust_p2p.rs             # Pure-Rust two-node encrypted P2P tensor echo
│   └── python_marl_demo.py     # Two-process Python MARL latent tensor exchange & latency check
├── tests/
│   ├── crypto_pipeline_test.rs       # End-to-end AEAD, tamper, and 1,000-packet replay stress tests
│   └── integration_loopback_test.rs  # Live UDP loopback, MITM injection, hot-reconnect & lossy WAN tests
├── benches/
│   └── latency_throughput.rs   # Criterion benchmarks for 1x128 FP32 crypto & UDP loopback RTT
├── docs/
│   ├── v0.1.0-plan.md          # Current release (`v0.1.0`) architecture plan & acceptance baseline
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
| `3..4` | `flags` | `u8` | 1 B | Bit 0: compressed, Bit 1: critical control, Bit 2: handshake frame |
| `4..8` | `task_id` | `u32` | 4 B | Semantic task domain identifier |
| `8..16` | `sequence_id` | `u64` | 8 B | Monotonic sequence number (AEAD nonce source + replay defense) |
| `16..24` | `timestamp_ms` | `u64` | 8 B | Sender UNIX timestamp in ms (clock-drift filtering) |
| `24..56` | `source_node` | `[u8; 32]` | 32 B | Sender Ed25519 public key (Node ID) |
| `56..68` | `nonce` | `[u8; 12]` | 12 B | ChaCha20-Poly1305 nonce derived from `sequence_id` |
| `68..84` | `tag` | `[u8; 16]` | 16 B | Poly1305 authentication tag over Header (AAD) + Ciphertext |
| `84..N` | `ciphertext` | `[u8]` | Var | Encrypted `SemanticPayload` (`LatentTensor`, `DiscreteTokens`, or `RawBytes`) |

---

## Quick Start

### 1. Rust Core: Build, Test & Run P2P Example

Requirements: Rust 2021 Edition toolchain (`rustc` / `cargo`).

```bash
# Static check & strict Clippy lint gate
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings

# Run all unit, integration, adversarial replay/tamper, and typestate compile_fail tests
cargo test --workspace

# Run the pure-Rust two-node encrypted UDP echo example
cargo run --release --example rust_p2p
```

#### Rust API Example

```rust
use std::time::Duration;
use bytes::Bytes;
use hermes_net::core::{HermesPort, SemanticPayload, DTYPE_FP32};

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Responder node
    let mut beta = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
    let beta_addr = beta.local_addr().to_string();

    // Initiator node (automatically runs Ed25519 + X25519/HKDF handshake)
    let alpha = HermesPort::bind_udp("127.0.0.1:0", 101, Some(beta_addr)).await?;
    alpha.wait_ready(Duration::from_secs(2)).await?;
    beta.wait_ready(Duration::from_secs(2)).await?;

    // Send a 1x128 FP32 latent vector (AEAD encrypted automatically)
    let tensor_bytes = Bytes::from(vec![0u8; 128 * 4]);
    alpha.send_latent([1, 128, 1, 1], DTYPE_FP32, tensor_bytes).await?;

    if let Some(pkt) = beta.recv().await {
        if let SemanticPayload::LatentTensor { dims, dtype, raw_bytes } = pkt.payload {
            println!("Received tensor dims={dims:?} dtype={dtype} bytes={}", raw_bytes.len());
        }
    }
    Ok(())
}
```

### 2. Python Bindings (`hermes_net`): Build & Run Two-Process MARL Demo

Requirements: Python 3.9+, `maturin`, `numpy`.

```bash
# Create virtual environment and install build/runtime dependencies
python3 -m venv .venv
source .venv/bin/activate
pip install maturin numpy

# Build and install the optimized abi3-py39 native extension
maturin develop --release --manifest-path crates/hermes-py/Cargo.toml

# Option A: Run two independent OS processes automatically
python examples/python_marl_demo.py --role both --rounds 200

# Option B: Run in two separate terminals
# Terminal 1:
python examples/python_marl_demo.py --role beta --listen 127.0.0.1:8002
# Terminal 2:
python examples/python_marl_demo.py --role alpha --listen 127.0.0.1:8001 --peer 127.0.0.1:8002 --rounds 200
```

#### Python API Example

```python
import numpy as np
from hermes_net import PyHermesPort

# Instantiate port (starts background Tokio runtime & authenticated handshake)
port = PyHermesPort(
    node_name="agent_alpha",
    task_id=101,
    listen_addr="127.0.0.1:8001",
    peer_addr="127.0.0.1:8002",  # optional; can also call port.connect("127.0.0.1:8002") later
)
port.wait_ready(timeout_ms=5000)

# Send a 1x128 FP32 policy latent embedding (NumPy ndarray or PyTorch Tensor)
latent_embedding = np.random.randn(1, 128).astype(np.float32)
port.send_tensor(latent_embedding)

# Receive authenticated & decrypted tensor from peer (releases GIL while waiting)
received_latent = port.recv_tensor(timeout_ms=5000)
print(received_latent.shape, received_latent.dtype, port.stats())
```

---

## Performance Benchmarks

Measured on Apple Silicon (`arm64` macOS, `rustc 1.98.1`, `--release`, payload = `1x128 FP32` / `512 B`):

```bash
cargo bench --bench latency_throughput
```

| Benchmark | Metric | Throughput |
| :--- | :--- | :--- |
| `semantic_crypto_1x128_fp32/seal_to_wire` (encode + AEAD seal) | **`1.73 µs`** | **`282.8 MiB/s`** |
| `semantic_crypto_1x128_fp32/seal_and_open_from_wire` (full AEAD + replay roundtrip) | **`3.45 µs`** | **`141.6 MiB/s`** |
| `udp_loopback_e2e_1x128_fp32/encrypted_udp_echo_rtt` (Rust Criterion UDP echo RTT) | **`67.6 µs`** (`0.068 ms`) | **`14.4 MiB/s`** |
| `examples/python_marl_demo.py` (2 independent Python processes, 200 rounds) | **Median RTT `0.180 ms`** (`p99 = 0.278 ms`, ~`0.090 ms` one-way) | Bit-exact verified |

---

## Security & Verification Summary

- **Compile-time Typestate**: Verified via `compile_fail` doctest in `hermes-guard` that `GuardedPacket<Plain>` cannot be passed to encrypted transmit boundaries.
- **Tamper Interception**: 100% of random single-byte bit-flips across AAD header, nonce, Poly1305 tag, and ciphertext are rejected without poisoning `ReplayFilter`.
- **Replay & Clock-Drift Defense**: Verified across 1,000+ randomized out-of-order/duplicate injections and live UDP MITM replay tests (`tests/integration_loopback_test.rs`); all adversarial packets are silently dropped.

---

## Documentation & Research Notes

- **Current Release Plan & Baseline**: [docs/v0.1.0-plan.md](docs/v0.1.0-plan.md)
- **Semantic Communication Literature Notes**: [docs/papers/README.md](docs/papers/README.md) — paper-by-paper engineering reading notes covering goal-oriented multi-agent networking (*GoAgentNet*), multi-agent knowledge alignment (*DeKAP*), proactive importance-ordered UEP (*ISFR*), Age of Incorrect Semantics (*AoIS*), and SemCom security (*JNCA 2025 Survey*).

---

## License

Dual-licensed under either of the following, at your option:

- **MIT License** ([LICENSE-MIT](LICENSE-MIT))
- **Apache License, Version 2.0** ([LICENSE-APACHE](LICENSE-APACHE))

This dual-licensing model follows the standard Rust ecosystem convention, combining Apache-2.0's explicit patent grant with MIT's permissive compatibility.
