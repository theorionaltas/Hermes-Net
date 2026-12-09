//! Cryptographic security layer for **Hermes-Net**.
//!
//! `hermes-guard` enforces end-to-end authentication, confidentiality, forward secrecy, and
//! replay resistance over untrusted public networks without any plaintext bypass:
//!
//! - [`identity::NodeIdentity`]: Persistent Ed25519 keypairs where the 32-byte verifying key
//!   serves as a node's globally unique ID.
//! - [`handshake::HandshakeSession`] & [`handshake::SignedHandshakeMessage`]: Ephemeral X25519
//!   ECDH + HKDF-SHA256 forward-secret session key derivation authenticated by Ed25519 signatures.
//! - [`cipher::GuardedPacket`]: Compile-time typestate container (`Plain` -> `Encrypted`) backed
//!   by ChaCha20-Poly1305 AEAD with exact wire offsets (`0..56` AAD header, `56..68` nonce,
//!   `68..84` Poly1305 tag, `84..N` ciphertext).
//! - [`replay::ReplayFilter`]: 64-bit sliding-window sequence tracker with clock-drift rejection.
//!
//! # Example
//!
//! ```rust
//! use bytes::Bytes;
//! use hermes_guard::{cipher_from_key, GuardedPacket, HandshakeSession, ReplayFilter};
//!
//! let alice = HandshakeSession::new();
//! let bob = HandshakeSession::new();
//! let (alice_pub, bob_pub) = (alice.public_key, bob.public_key);
//!
//! let (alice_send, _alice_recv) = alice.derive_keys(&bob_pub, true);
//! let (_bob_send, bob_recv) = bob.derive_keys(&alice_pub, false);
//!
//! let tx_cipher = cipher_from_key(&alice_send);
//! let rx_cipher = cipher_from_key(&bob_recv);
//!
//! let header = vec![0u8; 56];
//! let encrypted = GuardedPacket::new(header, Bytes::from_static(b"latent-vector"))
//!     .encrypt(&tx_cipher, 1)
//!     .expect("encrypt");
//! let wire = encrypted.to_wire_bytes().expect("wire");
//!
//! let mut replay = ReplayFilter::new(5_000);
//! assert!(replay.check_and_update(1, 1_000, 1_000));
//! let plain = GuardedPacket::from_wire_bytes(wire)
//!     .expect("parse")
//!     .decrypt(&rx_cipher, 1)
//!     .expect("decrypt");
//! assert_eq!(plain.body, Bytes::from_static(b"latent-vector"));
//! ```

#![warn(missing_docs)]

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
