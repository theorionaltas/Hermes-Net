//! Hardware-agnostic asynchronous transport abstraction and UDP drivers for **Hermes-Net**.
//!
//! `hermes-transport` decouples the semantic networking runtime from concrete physical links:
//!
//! - [`traits::Transport`]: Minimal async datagram trait (`send_packet`, `recv_packet`, `local_addr`).
//! - [`udp::UdpTransport`]: High-performance Tokio async UDP driver reusing a single 64 KiB
//!   receive buffer to eliminate per-datagram heap allocation overhead.
//! - [`udp::LossyTransport`]: Configurable packet-loss and propagation-delay wrapper for
//!   reproducible public-WAN and wireless channel fault-injection testing.

#![warn(missing_docs)]

pub mod error;
pub mod traits;
pub mod udp;

pub use error::{TransportError, TransportResult};
pub use traits::Transport;
pub use udp::{LossyConfig, LossyTransport, UdpTransport, MAX_UDP_DATAGRAM_LEN};
