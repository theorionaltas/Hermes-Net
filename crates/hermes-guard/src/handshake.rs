//! Forward-secret X25519 ECDH + HKDF-SHA256 session negotiation and Ed25519-authenticated handshake messages.

use hkdf::Hkdf;
use rand::rngs::OsRng;
use sha2::Sha256;
use x25519_dalek::{EphemeralSecret, PublicKey};
use zeroize::Zeroize;

use crate::error::{GuardError, GuardResult};
use crate::identity::{NodeIdentity, PUBLIC_KEY_LEN, SIGNATURE_LEN};

/// Domain separation label for Ed25519 signatures over handshake key shares.
const HANDSHAKE_SIG_DOMAIN: &[u8] = b"hermes-net-handshake-v1";
/// HKDF info label for the initiator-to-responder symmetric key.
const HKDF_SEND_INFO: &[u8] = b"hermes-send-key";
/// HKDF info label for the responder-to-initiator symmetric key.
const HKDF_RECV_INFO: &[u8] = b"hermes-recv-key";

/// Compact serialized size of [`SignedHandshakeMessage`]:
/// `ephemeral_pubkey (32) + timestamp_ms (8) + is_initiator (1) + signature (64) = 105 bytes`.
pub const HANDSHAKE_MSG_LEN: usize = 32 + 8 + 1 + SIGNATURE_LEN;

/// Directional ChaCha20-Poly1305 session keys derived from an X25519 handshake.
///
/// Raw symmetric key bytes are automatically zeroized from memory on [`Drop`].
#[derive(Clone, PartialEq, Eq)]
pub struct SessionKeys {
    /// 256-bit symmetric AEAD key used for encrypting outbound packets to this peer.
    pub send_key: [u8; 32],
    /// 256-bit symmetric AEAD key used for decrypting inbound packets from this peer.
    pub recv_key: [u8; 32],
}

impl Drop for SessionKeys {
    fn drop(&mut self) {
        self.send_key.zeroize();
        self.recv_key.zeroize();
    }
}

impl std::fmt::Debug for SessionKeys {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SessionKeys").finish_non_exhaustive()
    }
}

/// Ephemeral X25519 key exchange state providing Perfect Forward Secrecy (PFS).
pub struct HandshakeSession {
    secret: EphemeralSecret,
    /// Ephemeral 32-byte X25519 public key advertised to the peer during handshake.
    pub public_key: PublicKey,
}

impl Default for HandshakeSession {
    fn default() -> Self {
        Self::new()
    }
}

impl HandshakeSession {
    /// Creates a new ephemeral X25519 handshake session using OS randomness.
    pub fn new() -> Self {
        let secret = EphemeralSecret::random_from_rng(OsRng);
        let public_key = PublicKey::from(&secret);
        Self { secret, public_key }
    }

    /// Returns the 32-byte raw X25519 ephemeral public key.
    pub fn public_key_bytes(&self) -> [u8; 32] {
        *self.public_key.as_bytes()
    }

    /// Produces an Ed25519-authenticated handshake payload binding this ephemeral X25519
    /// public key to the node's long-term identity.
    pub fn create_signed_message(
        &self,
        identity: &NodeIdentity,
        timestamp_ms: u64,
        is_initiator: bool,
    ) -> SignedHandshakeMessage {
        SignedHandshakeMessage::sign(
            identity,
            self.public_key_bytes(),
            timestamp_ms,
            is_initiator,
        )
    }

    /// Derives directional `(send_key, recv_key)` using X25519 ECDH and HKDF-SHA256.
    pub fn derive_keys(self, peer_public: &PublicKey, is_initiator: bool) -> ([u8; 32], [u8; 32]) {
        let keys = self
            .try_derive_keys(peer_public, is_initiator)
            .expect("valid contributory X25519 peer public key and 32-byte HKDF expansion");
        (keys.send_key, keys.recv_key)
    }

    /// Fallible variant of [`Self::derive_keys`] that rejects non-contributory / low-order points.
    pub fn try_derive_keys(
        self,
        peer_public: &PublicKey,
        is_initiator: bool,
    ) -> GuardResult<SessionKeys> {
        let shared_secret = self.secret.diffie_hellman(peer_public);
        if !shared_secret.was_contributory() {
            return Err(GuardError::KeyDerivationError(
                "non-contributory X25519 shared secret".to_string(),
            ));
        }

        let hk = Hkdf::<Sha256>::new(None, shared_secret.as_bytes());

        let mut send_key = [0u8; 32];
        let mut recv_key = [0u8; 32];

        if is_initiator {
            hk.expand(HKDF_SEND_INFO, &mut send_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
            hk.expand(HKDF_RECV_INFO, &mut recv_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
        } else {
            hk.expand(HKDF_RECV_INFO, &mut send_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
            hk.expand(HKDF_SEND_INFO, &mut recv_key)
                .map_err(|e| GuardError::KeyDerivationError(e.to_string()))?;
        }

        Ok(SessionKeys { send_key, recv_key })
    }
}

/// Authenticated handshake key-share message signed by the sender's Ed25519 identity.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SignedHandshakeMessage {
    /// Sender's ephemeral 32-byte X25519 public key for this session.
    pub ephemeral_pubkey: [u8; 32],
    /// Handshake creation timestamp in UNIX milliseconds (bound under the signature).
    pub timestamp_ms: u64,
    /// Advisory role hint indicating whether the sender initiated the dial.
    pub is_initiator: bool,
    /// 64-byte Ed25519 signature covering the domain-separated handshake transcript.
    pub signature: [u8; SIGNATURE_LEN],
}

impl SignedHandshakeMessage {
    fn build_transcript(
        node_id: &[u8; PUBLIC_KEY_LEN],
        ephemeral_pubkey: &[u8; 32],
        timestamp_ms: u64,
        is_initiator: bool,
    ) -> Vec<u8> {
        let mut buf = Vec::with_capacity(HANDSHAKE_SIG_DOMAIN.len() + 32 + 32 + 8 + 1);
        buf.extend_from_slice(HANDSHAKE_SIG_DOMAIN);
        buf.extend_from_slice(node_id);
        buf.extend_from_slice(ephemeral_pubkey);
        buf.extend_from_slice(&timestamp_ms.to_be_bytes());
        buf.push(u8::from(is_initiator));
        buf
    }

    /// Creates and signs a handshake message with `identity`.
    pub fn sign(
        identity: &NodeIdentity,
        ephemeral_pubkey: [u8; 32],
        timestamp_ms: u64,
        is_initiator: bool,
    ) -> Self {
        let transcript = Self::build_transcript(
            &identity.node_id(),
            &ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
        );
        let sig = identity.sign(&transcript);
        Self {
            ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
            signature: sig.to_bytes(),
        }
    }

    /// Verifies the Ed25519 signature against `peer_node_id` and returns the peer's X25519 key.
    pub fn verify(&self, peer_node_id: &[u8; PUBLIC_KEY_LEN]) -> GuardResult<PublicKey> {
        let transcript = Self::build_transcript(
            peer_node_id,
            &self.ephemeral_pubkey,
            self.timestamp_ms,
            self.is_initiator,
        );
        if !NodeIdentity::verify_bytes(peer_node_id, &transcript, &self.signature) {
            return Err(GuardError::InvalidSignature);
        }
        Ok(PublicKey::from(self.ephemeral_pubkey))
    }

    /// Encodes the handshake message into a compact 105-byte big-endian buffer.
    pub fn encode(&self) -> [u8; HANDSHAKE_MSG_LEN] {
        let mut out = [0u8; HANDSHAKE_MSG_LEN];
        out[0..32].copy_from_slice(&self.ephemeral_pubkey);
        out[32..40].copy_from_slice(&self.timestamp_ms.to_be_bytes());
        out[40] = u8::from(self.is_initiator);
        out[41..105].copy_from_slice(&self.signature);
        out
    }

    /// Decodes a 105-byte big-endian handshake message.
    pub fn decode(bytes: &[u8]) -> GuardResult<Self> {
        if bytes.len() != HANDSHAKE_MSG_LEN {
            return Err(GuardError::InvalidFrame(format!(
                "expected {HANDSHAKE_MSG_LEN} handshake bytes, got {}",
                bytes.len()
            )));
        }
        let mut ephemeral_pubkey = [0u8; 32];
        ephemeral_pubkey.copy_from_slice(&bytes[0..32]);

        let timestamp_ms = u64::from_be_bytes(bytes[32..40].try_into().expect("8 bytes"));
        let is_initiator = match bytes[40] {
            0 => false,
            1 => true,
            other => {
                return Err(GuardError::InvalidFrame(format!(
                    "invalid initiator role byte: {other}"
                )))
            }
        };

        let mut signature = [0u8; SIGNATURE_LEN];
        signature.copy_from_slice(&bytes[41..105]);

        Ok(Self {
            ephemeral_pubkey,
            timestamp_ms,
            is_initiator,
            signature,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initiator_and_responder_derive_matching_directional_keys() {
        let alice = HandshakeSession::new();
        let bob = HandshakeSession::new();

        let alice_pub = alice.public_key;
        let bob_pub = bob.public_key;

        let (alice_send, alice_recv) = alice.derive_keys(&bob_pub, true);
        let (bob_send, bob_recv) = bob.derive_keys(&alice_pub, false);

        assert_eq!(alice_send, bob_recv);
        assert_eq!(alice_recv, bob_send);
        assert_ne!(alice_send, alice_recv);
    }

    #[test]
    fn forward_secrecy_produces_distinct_session_keys() {
        let s1_a = HandshakeSession::new();
        let s1_b = HandshakeSession::new();
        let p1_b = s1_b.public_key;
        let (k1_send, _) = s1_a.derive_keys(&p1_b, true);

        let s2_a = HandshakeSession::new();
        let s2_b = HandshakeSession::new();
        let p2_b = s2_b.public_key;
        let (k2_send, _) = s2_a.derive_keys(&p2_b, true);

        assert_ne!(k1_send, k2_send);
    }

    #[test]
    fn rejects_low_order_point() {
        let session = HandshakeSession::new();
        let zero_pub = PublicKey::from([0u8; 32]);
        let err = session.try_derive_keys(&zero_pub, true).unwrap_err();
        assert!(matches!(err, GuardError::KeyDerivationError(_)));
    }

    #[test]
    fn signed_handshake_message_roundtrip_and_mitm_rejection() {
        let alice_id = NodeIdentity::generate();
        let alice_hs = HandshakeSession::new();

        let msg = alice_hs.create_signed_message(&alice_id, 1_700_000_000_000, true);
        let encoded = msg.encode();
        let decoded = SignedHandshakeMessage::decode(&encoded).expect("decode");

        let verified_pub = decoded.verify(&alice_id.node_id()).expect("valid sig");
        assert_eq!(verified_pub.as_bytes(), alice_hs.public_key.as_bytes());

        // MITM substitutes the ephemeral public key without Alice's private Ed25519 key
        let mut tampered = decoded.clone();
        tampered.ephemeral_pubkey[0] ^= 0xFF;
        assert!(matches!(
            tampered.verify(&alice_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));

        // Wrong peer identity fails verification
        let mallory_id = NodeIdentity::generate();
        assert!(matches!(
            decoded.verify(&mallory_id.node_id()),
            Err(GuardError::InvalidSignature)
        ));
    }
}
