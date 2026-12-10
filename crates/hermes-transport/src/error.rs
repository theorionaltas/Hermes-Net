//! Error types for the `hermes-transport` network I/O abstraction layer.

use thiserror::Error;

/// Errors returned by [`crate::Transport`] implementations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum TransportError {
    /// Failed to bind a local network socket.
    #[error("failed to bind transport address '{addr}': {source}")]
    BindFailed {
        /// Local socket address string that could not be bound.
        addr: String,
        /// Underlying OS bind error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to resolve or parse a peer network address.
    #[error("invalid peer address '{addr}': {reason}")]
    InvalidAddress {
        /// Peer socket address string that failed validation.
        addr: String,
        /// Human-readable parse or resolution error description.
        reason: String,
    },

    /// Failed to transmit a datagram/packet to a peer.
    #[error("failed to send packet to '{peer_addr}': {source}")]
    SendFailed {
        /// Target peer address string.
        peer_addr: String,
        /// Underlying OS socket send error.
        #[source]
        source: std::io::Error,
    },

    /// Failed to receive a datagram/packet from the underlying socket.
    #[error("failed to receive packet: {0}")]
    RecvFailed(#[source] std::io::Error),

    /// Datagram payload exceeded the UDP transport maximum size.
    #[error("packet too large for UDP datagram: {len} bytes (max {max})")]
    PacketTooLarge {
        /// Attempted datagram payload length in bytes.
        len: usize,
        /// Maximum supported payload length in bytes.
        max: usize,
    },

    /// Underlying I/O error.
    #[error("transport io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `hermes-transport`.
pub type TransportResult<T> = Result<T, TransportError>;
