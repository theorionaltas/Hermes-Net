//! Error types for the `hermes-guard` cryptographic defense layer.

use thiserror::Error;

/// Unified error type returned by cryptographic, handshake, and replay-defense operations.
#[derive(Debug, Error)]
#[non_exhaustive]
pub enum GuardError {
    /// Failed to parse or validate a cryptographic key.
    #[error("invalid cryptographic key: {0}")]
    InvalidKey(String),

    /// Digital signature verification failed.
    #[error("ed25519 signature verification failed")]
    InvalidSignature,

    /// AEAD encryption or decryption/authentication failed.
    #[error("crypto error: {0}")]
    CryptoError(String),

    /// HKDF key derivation or non-contributory DH exchange failed.
    #[error("key derivation error: {0}")]
    KeyDerivationError(String),

    /// Malformed wire frame or handshake message.
    #[error("invalid frame: {0}")]
    InvalidFrame(String),

    /// Packet sequence number was detected as a replay or outside the sliding window.
    #[error("replay detected for sequence {seq}")]
    ReplayDetected {
        /// Monotonic packet sequence number that failed replay validation.
        seq: u64,
    },

    /// Packet timestamp exceeded the allowed clock drift bound.
    #[error("time drift exceeded: packet={timestamp_ms}ms, now={current_time_ms}ms, max_drift={max_drift_ms}ms")]
    TimeDriftExceeded {
        /// Sender timestamp carried in the packet header (UNIX milliseconds).
        timestamp_ms: u64,
        /// Receiver local clock timestamp at validation time (UNIX milliseconds).
        current_time_ms: u64,
        /// Maximum allowed absolute clock skew in milliseconds.
        max_drift_ms: u64,
    },

    /// Underlying filesystem I/O error during key persistence.
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
}

/// Convenience result alias for `hermes-guard`.
pub type GuardResult<T> = Result<T, GuardError>;
