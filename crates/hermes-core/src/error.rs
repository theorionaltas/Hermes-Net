//! Unified error体系 (`HermesError`) and result alias for `hermes-core`.

use hermes_guard::GuardError;
use hermes_transport::TransportError;
use thiserror::Error;

/// Unified error type across the Hermes-Net core runtime.
#[derive(Debug, Error)]
pub enum HermesError {
    /// Magic header mismatch (expected `0x484E` / `"HN"`).
    #[error("invalid packet magic: expected 0x{expected:04X}, got 0x{actual:04X}")]
    InvalidMagic { expected: u16, actual: u16 },

    /// Unsupported protocol version.
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),

    /// Input buffer shorter than required to parse a packet or field.
    #[error("buffer too short: expected at least {expected} bytes, got {actual}")]
    BufferTooShort { expected: usize, actual: usize },

    /// Unknown payload discriminant byte.
    #[error("invalid payload tag: {0}")]
    InvalidPayloadTag(u8),

    /// Unknown tensor dtype code (must be 0=FP32, 1=FP16, 2=INT8).
    #[error("invalid tensor dtype: {0}")]
    InvalidDtype(u8),

    /// Malformed packet structure or trailing/truncated payload bytes.
    #[error("malformed packet: {0}")]
    MalformedPacket(String),

    /// Cryptographic, handshake, or replay-defense error from `hermes-guard`.
    #[error("guard error: {0}")]
    Guard(#[from] GuardError),

    /// Cryptographic failure surfaced directly.
    #[error("crypto error: {0}")]
    CryptoError(String),

    /// Transport I/O or driver error from `hermes-transport`.
    #[error("transport error: {0}")]
    Transport(#[from] TransportError),

    /// Handshake negotiation failed or timed out.
    #[error("handshake failed: {0}")]
    HandshakeFailed(String),

    /// Operation timed out waiting for handshake or inbound packet.
    #[error("operation timed out")]
    Timeout,

    /// Internal runtime channel closed unexpectedly.
    #[error("internal channel closed")]
    ChannelClosed,

    /// Standard I/O error.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `hermes-core`.
pub type HermesResult<T> = Result<T, HermesError>;
