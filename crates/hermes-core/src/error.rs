//! Unified error hierarchy (`HermesError`) and result alias for `hermes-core`.

use hermes_guard::GuardError;
use hermes_transport::TransportError;
use thiserror::Error;

/// Unified error type across the Hermes-Net core runtime.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum HermesError {
    /// Magic header mismatch (expected `0x484E` / ASCII `"HN"`).
    #[error("invalid packet magic: expected 0x{expected:04X}, got 0x{actual:04X}")]
    InvalidMagic {
        /// Expected protocol magic constant (`0x484E`).
        expected: u16,
        /// Observed magic bytes decoded from the wire.
        actual: u16,
    },

    /// Unsupported protocol version.
    #[error("unsupported protocol version: {0}")]
    UnsupportedVersion(u8),

    /// Input buffer shorter than required to parse a packet or field.
    #[error("buffer too short: expected at least {expected} bytes, got {actual}")]
    BufferTooShort {
        /// Minimum required length in bytes.
        expected: usize,
        /// Actual length of the provided slice in bytes.
        actual: usize,
    },

    /// Unknown payload discriminant byte.
    #[error("invalid payload tag: {0}")]
    InvalidPayloadTag(u8),

    /// Unknown tensor dtype code (`0`=FP32, `1`=FP16, `2`=INT8, `3`=QINT8_SYM, `4`=FP32_PREFIX, `5`=FP16_PREFIX).
    #[error("invalid tensor dtype: {0}")]
    InvalidDtype(u8),

    /// Forward Error Correction (FEC) encoding or erasure-recovery failure.
    #[error("fec error: {0}")]
    FecError(String),

    /// Malformed packet structure, length mismatch, or safety-cap violation.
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

    /// Operation timed out waiting for handshake completion or an inbound packet.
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
