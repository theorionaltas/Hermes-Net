//! `hermes-guard`: Cryptographic security layer for Hermes-Net.
//!
//! Provides Ed25519 node identities, X25519 + HKDF forward-secret session negotiation,
//! typestate ChaCha20-Poly1305 AEAD encryption, and 64-bit sliding-window replay protection.

pub mod cipher;
pub mod error;
pub mod handshake;
pub mod identity;
pub mod replay;

pub use cipher::{
    cipher_from_key, make_nonce, Encrypted, GuardedPacket, Plain, MIN_ENCRYPTED_WIRE_LEN,
    NONCE_LEN, TAG_LEN, WIRE_HEADER_LEN,
};
pub use error::{GuardError, GuardResult};
pub use handshake::{HandshakeSession, SessionKeys, SignedHandshakeMessage, HANDSHAKE_MSG_LEN};
pub use identity::{NodeIdentity, PUBLIC_KEY_LEN, SECRET_KEY_LEN, SIGNATURE_LEN};
pub use replay::ReplayFilter;
