//! **Hermes-Net**: A lightweight, hot-pluggable semantic networking stack in Rust for
//! distributed multi-agent systems (MAS) and edge intelligence.
//!
//! This facade crate re-exports the three layered workspace crates in a strictly acyclic DAG:
//!
//! - [`guard`] (`hermes-guard`): Ed25519 node identities, X25519+HKDF forward-secret handshakes,
//!   compile-time typestate ChaCha20-Poly1305 AEAD (`GuardedPacket<Plain>` -> `GuardedPacket<Encrypted>`),
//!   and 64-bit sliding-window replay defense.
//! - [`transport`] (`hermes-transport`): Async [`transport::Transport`] trait, Tokio
//!   [`transport::UdpTransport`], and configurable [`transport::LossyTransport`].
//! - [`core`] (`hermes-core`): Dynamic [`core::SemanticPacket`] binary envelope, LZ4 compression,
//!   `FP16`/`QINT8`/prefix-truncation codecs, pure-Rust GF(2⁸) Prefix UEP-FEC, AoIS freshness
//!   scheduling & semantic gating, encrypted cross-layer link telemetry, and the black-box
//!   multi-peer [`core::HermesPort`] runtime.
//!
//! # Quick Start
//!
//! ```rust,no_run
//! use std::time::Duration;
//! use bytes::Bytes;
//! use hermes_net::core::{HermesPort, DTYPE_FP32};
//!
//! # async fn demo() -> Result<(), Box<dyn std::error::Error>> {
//! let mut beta = HermesPort::bind_udp("127.0.0.1:0", 101, None).await?;
//! let alpha = HermesPort::bind_udp("127.0.0.1:0", 101, Some(beta.local_addr().to_string())).await?;
//!
//! alpha.wait_ready(Duration::from_secs(2)).await?;
//! beta.wait_ready(Duration::from_secs(2)).await?;
//!
//! // Send an AEAD-encrypted 1x128 FP32 latent vector
//! alpha.send_latent([1, 128, 0, 0], DTYPE_FP32, Bytes::from(vec![0u8; 512])).await?;
//! let received = beta.recv_timeout(Duration::from_secs(2)).await?;
//! assert_eq!(received.header.task_id, 101);
//! # Ok(())
//! # }
//! ```

#![warn(missing_docs)]

pub use hermes_core as core;
pub use hermes_guard as guard;
pub use hermes_transport as transport;
