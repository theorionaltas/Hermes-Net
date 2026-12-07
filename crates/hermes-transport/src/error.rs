//! Error types for the `hermes-transport` network I/O abstraction layer.

use thiserror::Error;

/// Errors returned by [`crate::Transport`] implementations.
#[derive(Debug, Error)]
pub enum TransportError {
    /// Failed to bind a local network socket.
    #[error("failed to bind transport address '{addr}': {source}")]
    BindFailed {
        addr: String,
        #[source]
        source: std::io::Error,
    },

    /// Failed to resolve or parse a peer network address.
    #[error("invalid peer address '{addr}': {reason}")]
    InvalidAddress { addr: String, reason: String },

    /// Failed to transmit a datagram/packet to a peer.
    #[error("failed to send packet to '{peer_addr}': {source}")]
    SendFailed {
        peer_addr: String,
        #[source]
        source: std::io::Error,
    },

    /// Failed to receive a datagram/packet from the underlying socket.
    #[error("failed to receive packet: {0}")]
    RecvFailed(#[source] std::io::Error),

    /// Datagram payload exceeded the UDP transport maximum size.
    #[error("packet too large for UDP datagram: {len} bytes (max {max})")]
    PacketTooLarge { len: usize, max: usize },

    /// Underlying I/O error.
    #[error("transport io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `hermes-transport`.
pub type TransportResult<T> = Result<T, TransportError>;
