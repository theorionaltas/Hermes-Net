//! Typestate ChaCha20-Poly1305 AEAD encryption pipeline preventing plaintext leakage.
//!
//! Wire layout strictly follows Section 3.1 of the Hermes-Net v0.1.0 specification:
//! - `0..56`   : Plaintext header (56 bytes, authenticated as AEAD AAD)
//! - `56..68`  : ChaCha20-Poly1305 nonce (12 bytes)
//! - `68..84`  : Poly1305 authentication tag (16 bytes)
//! - `84..N`   : Ciphertext (variable length)

use std::marker::PhantomData;

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::aead::AeadInPlace;
use chacha20poly1305::{ChaCha20Poly1305, KeyInit, Nonce, Tag};

use crate::error::{GuardError, GuardResult};

/// Fixed size of the plaintext AAD header on the wire (`0..56`).
pub const WIRE_HEADER_LEN: usize = 56;
/// Fixed size of the ChaCha20-Poly1305 nonce (`56..68`).
pub const NONCE_LEN: usize = 12;
/// Fixed size of the Poly1305 authentication tag (`68..84`).
pub const TAG_LEN: usize = 16;
/// Minimum wire size for an encrypted packet (`header + nonce + tag = 84` bytes).
pub const MIN_ENCRYPTED_WIRE_LEN: usize = WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN;

/// Marker type representing an unencrypted (plaintext) packet state.
#[derive(Debug)]
pub struct Plain;

/// Marker type representing an AEAD-encrypted and authenticated packet state.
#[derive(Debug)]
pub struct Encrypted;

/// Builds a deterministic 12-byte ChaCha20-Poly1305 nonce from a monotonic `u64` sequence number.
#[inline]
pub fn make_nonce(nonce_u64: u64) -> [u8; NONCE_LEN] {
    let mut nonce_bytes = [0u8; NONCE_LEN];
    nonce_bytes[4..12].copy_from_slice(&nonce_u64.to_be_bytes());
    nonce_bytes
}

/// Constructs a [`ChaCha20Poly1305`] cipher instance from a 32-byte symmetric key.
#[inline]
pub fn cipher_from_key(key: &[u8; 32]) -> ChaCha20Poly1305 {
    ChaCha20Poly1305::new(key.into())
}

/// Typestate-guarded packet container.
///
/// Only [`GuardedPacket<Encrypted>`] exposes wire serialization, preventing plaintext packets
/// from entering the transport layer at compile time:
///
/// ```compile_fail
/// use bytes::Bytes;
/// use hermes_guard::cipher::{Encrypted, GuardedPacket};
///
/// fn transmit(_pkt: GuardedPacket<Encrypted>) {}
///
/// let plain = GuardedPacket::new(vec![0u8; 56], Bytes::from_static(b"secret"));
/// transmit(plain); // Compile error: expected GuardedPacket<Encrypted>, found GuardedPacket<Plain>
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GuardedPacket<State> {
    /// Fixed 56-byte plaintext wire header authenticated as AEAD Additional Authenticated Data (AAD).
    pub header_bytes: Vec<u8>,
    /// 12-byte ChaCha20-Poly1305 nonce derived from `sequence_id` (populated in [`Encrypted`] state).
    pub nonce: [u8; NONCE_LEN],
    /// 16-byte Poly1305 authentication tag (populated in [`Encrypted`] state).
    pub tag: [u8; TAG_LEN],
    /// Plaintext payload in [`Plain`] state, or raw ciphertext bytes in [`Encrypted`] state.
    pub body: Bytes,
    _marker: PhantomData<State>,
}

impl GuardedPacket<Plain> {
    /// Wraps a plaintext header (AAD) and serialized payload into a `Plain` guarded packet.
    pub fn new(header_bytes: Vec<u8>, plaintext_payload: Bytes) -> Self {
        Self {
            header_bytes,
            nonce: [0u8; NONCE_LEN],
            tag: [0u8; TAG_LEN],
            body: plaintext_payload,
            _marker: PhantomData,
        }
    }

    /// Encrypts the plaintext payload in-place with ChaCha20-Poly1305 using `header_bytes` as AAD,
    /// transitioning the typestate from [`Plain`] to [`Encrypted`] with detached Poly1305 tag
    /// generation (avoiding append-and-truncate buffer copies).
    pub fn encrypt(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<GuardedPacket<Encrypted>> {
        let nonce_bytes = make_nonce(nonce_u64);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let mut ct = self.body.to_vec();
        let tag_raw = cipher
            .encrypt_in_place_detached(nonce, &self.header_bytes, &mut ct)
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;

        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(&tag_raw);

        Ok(GuardedPacket {
            header_bytes: self.header_bytes,
            nonce: nonce_bytes,
            tag,
            body: Bytes::from(ct),
            _marker: PhantomData,
        })
    }

    /// Fast-path single-allocation seal: encrypts in-place directly into the exact Section 3.1
    /// wire layout (`header (56B) || nonce (12B) || tag (16B) || ciphertext`), eliminating the
    /// intermediate ciphertext allocation otherwise required before [`GuardedPacket::to_wire_bytes`].
    pub fn encrypt_to_wire(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<Bytes> {
        if self.header_bytes.len() != WIRE_HEADER_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {WIRE_HEADER_LEN}-byte header, got {}",
                self.header_bytes.len()
            )));
        }

        let nonce_bytes = make_nonce(nonce_u64);
        let nonce = Nonce::from_slice(&nonce_bytes);

        let total = MIN_ENCRYPTED_WIRE_LEN + self.body.len();
        let mut wire = BytesMut::with_capacity(total);
        wire.put_slice(&self.header_bytes);
        wire.put_slice(&nonce_bytes);
        wire.put_slice(&[0u8; TAG_LEN]); // placeholder for detached Poly1305 tag
        wire.put_slice(&self.body);

        let tag_raw = cipher
            .encrypt_in_place_detached(
                nonce,
                &self.header_bytes,
                &mut wire[MIN_ENCRYPTED_WIRE_LEN..],
            )
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;
        wire[WIRE_HEADER_LEN + NONCE_LEN..MIN_ENCRYPTED_WIRE_LEN].copy_from_slice(&tag_raw);

        Ok(wire.freeze())
    }
}

impl GuardedPacket<Encrypted> {
    /// Authenticates and decrypts the ciphertext + detached Poly1305 tag in-place using
    /// `header_bytes` as AAD, transitioning the typestate from [`Encrypted`] to [`Plain`].
    pub fn decrypt(
        self,
        cipher: &ChaCha20Poly1305,
        nonce_u64: u64,
    ) -> GuardResult<GuardedPacket<Plain>> {
        let expected_nonce = make_nonce(nonce_u64);
        if self.nonce != expected_nonce {
            return Err(GuardError::CryptoError(
                "nonce mismatch against header sequence_id".to_string(),
            ));
        }
        let nonce = Nonce::from_slice(&self.nonce);
        let tag = Tag::from_slice(&self.tag);

        let mut plaintext = self.body.to_vec();
        cipher
            .decrypt_in_place_detached(nonce, &self.header_bytes, &mut plaintext, tag)
            .map_err(|e| GuardError::CryptoError(e.to_string()))?;

        Ok(GuardedPacket {
            header_bytes: self.header_bytes,
            nonce: [0u8; NONCE_LEN],
            tag: [0u8; TAG_LEN],
            body: Bytes::from(plaintext),
            _marker: PhantomData,
        })
    }

    /// Serializes this encrypted packet into the exact Section 3.1 wire format:
    /// `header (56B) || nonce (12B) || tag (16B) || ciphertext (N-84B)`.
    pub fn to_wire_bytes(&self) -> GuardResult<Bytes> {
        if self.header_bytes.len() != WIRE_HEADER_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {WIRE_HEADER_LEN}-byte header, got {}",
                self.header_bytes.len()
            )));
        }

        let total = MIN_ENCRYPTED_WIRE_LEN + self.body.len();
        let mut buf = BytesMut::with_capacity(total);
        buf.put_slice(&self.header_bytes);
        buf.put_slice(&self.nonce);
        buf.put_slice(&self.tag);
        buf.put_slice(&self.body);
        Ok(buf.freeze())
    }

    /// Parses an encrypted packet from raw wire bytes following the Section 3.1 layout.
    ///
    /// Note: authenticity is not verified until [`Self::decrypt`] succeeds.
    pub fn from_wire_bytes(raw: Bytes) -> GuardResult<Self> {
        if raw.len() < MIN_ENCRYPTED_WIRE_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "wire packet too short: expected >= {MIN_ENCRYPTED_WIRE_LEN} bytes, got {}",
                raw.len()
            )));
        }

        let header_bytes = raw[0..WIRE_HEADER_LEN].to_vec();

        let mut nonce = [0u8; NONCE_LEN];
        nonce.copy_from_slice(&raw[WIRE_HEADER_LEN..WIRE_HEADER_LEN + NONCE_LEN]);

        let mut tag = [0u8; TAG_LEN];
        tag.copy_from_slice(
            &raw[WIRE_HEADER_LEN + NONCE_LEN..WIRE_HEADER_LEN + NONCE_LEN + TAG_LEN],
        );

        let body = raw.slice(MIN_ENCRYPTED_WIRE_LEN..);

        Ok(Self {
            header_bytes,
            nonce,
            tag,
            body,
            _marker: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use rand::Rng;

    use super::*;

    fn sample_cipher() -> ChaCha20Poly1305 {
        cipher_from_key(&[0x42u8; 32])
    }

    #[test]
    fn encrypt_decrypt_roundtrip_and_wire_offsets() {
        let cipher = sample_cipher();
        let header = vec![0xAAu8; WIRE_HEADER_LEN];
        let payload = Bytes::from_static(b"semantic-latent-vector-payload");
        let seq = 7u64;

        let plain = GuardedPacket::new(header.clone(), payload.clone());
        let encrypted = plain.encrypt(&cipher, seq).expect("encrypt");

        assert_eq!(encrypted.nonce, make_nonce(seq));
        assert_eq!(encrypted.body.len(), payload.len());
        assert_ne!(encrypted.body, payload);

        let wire = encrypted.to_wire_bytes().expect("wire encode");
        assert_eq!(wire.len(), MIN_ENCRYPTED_WIRE_LEN + payload.len());
        assert_eq!(&wire[0..56], header.as_slice());
        assert_eq!(&wire[56..68], &make_nonce(seq));
        assert_eq!(&wire[68..84], &encrypted.tag);
        assert_eq!(&wire[84..], encrypted.body.as_ref());

        let parsed = GuardedPacket::<Encrypted>::from_wire_bytes(wire).expect("wire decode");
        let decrypted = parsed.decrypt(&cipher, seq).expect("decrypt");
        assert_eq!(decrypted.header_bytes, header);
        assert_eq!(decrypted.body, payload);
    }

    #[test]
    fn random_single_byte_tampering_is_intercepted_by_poly1305() {
        let cipher = sample_cipher();
        let header = vec![0x11u8; WIRE_HEADER_LEN];
        let payload = Bytes::from(vec![0x55u8; 512]);
        let seq = 12345u64;

        let encrypted = GuardedPacket::new(header, payload)
            .encrypt(&cipher, seq)
            .expect("encrypt");
        let wire = encrypted.to_wire_bytes().expect("wire");

        let mut rng = rand::thread_rng();
        // Test 100 random single-byte bit-flips across header (AAD), nonce, tag, and ciphertext
        for _ in 0..100 {
            let mut corrupted = wire.to_vec();
            let pos = rng.gen_range(0..corrupted.len());
            let mask = 1u8 << rng.gen_range(0..8);
            corrupted[pos] ^= mask;

            let parsed =
                GuardedPacket::<Encrypted>::from_wire_bytes(Bytes::from(corrupted)).expect("parse");
            assert!(
                parsed.decrypt(&cipher, seq).is_err(),
                "tampering at byte {pos} was NOT rejected"
            );
        }
    }
}
