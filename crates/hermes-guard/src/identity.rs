//! Ed25519 long-term node identity, signing, verification, and lossless key persistence.

use std::fs;
use std::path::Path;

use ed25519_dalek::{Signature, Signer, SigningKey, Verifier, VerifyingKey};
use rand::rngs::OsRng;

use crate::error::{GuardError, GuardResult};

/// Ed25519 secret key length in bytes.
pub const SECRET_KEY_LEN: usize = 32;
/// Ed25519 public key / Node ID length in bytes.
pub const PUBLIC_KEY_LEN: usize = 32;
/// Ed25519 signature length in bytes.
pub const SIGNATURE_LEN: usize = 64;

/// Persistent Ed25519 asymmetric identity for a Hermes-Net node.
///
/// The 32-byte verifying key serves directly as the node's globally unique `node_id`.
#[derive(Clone)]
pub struct NodeIdentity {
    /// Long-term Ed25519 signing (private) key used to authenticate handshake key shares.
    pub signing_key: SigningKey,
    /// Corresponding Ed25519 verifying (public) key serving as the 32-byte global Node ID.
    pub verifying_key: VerifyingKey,
}

impl std::fmt::Debug for NodeIdentity {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("NodeIdentity")
            .field("node_id", &self.node_id())
            .finish_non_exhaustive()
    }
}

impl NodeIdentity {
    /// Generates a fresh Ed25519 keypair from OS cryptographic randomness.
    pub fn generate() -> Self {
        let signing_key = SigningKey::generate(&mut OsRng);
        let verifying_key = signing_key.verifying_key();
        Self {
            signing_key,
            verifying_key,
        }
    }

    /// Reconstructs a `NodeIdentity` losslessly from its 32-byte Ed25519 seed.
    pub fn from_secret_bytes(secret: &[u8; SECRET_KEY_LEN]) -> Self {
        let signing_key = SigningKey::from_bytes(secret);
        let verifying_key = signing_key.verifying_key();
        Self {
            signing_key,
            verifying_key,
        }
    }

    /// Exports the 32-byte Ed25519 secret seed for lossless persistence.
    pub fn to_secret_bytes(&self) -> [u8; SECRET_KEY_LEN] {
        self.signing_key.to_bytes()
    }

    /// Saves the 32-byte Ed25519 secret seed to `path` with restricted permissions on Unix.
    pub fn save_to_file(&self, path: impl AsRef<Path>) -> GuardResult<()> {
        let path = path.as_ref();
        fs::write(path, self.to_secret_bytes())?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let perms = fs::Permissions::from_mode(0o600);
            fs::set_permissions(path, perms)?;
        }
        Ok(())
    }

    /// Loads a `NodeIdentity` from a 32-byte secret key file created by [`Self::save_to_file`].
    pub fn load_from_file(path: impl AsRef<Path>) -> GuardResult<Self> {
        let bytes = fs::read(path)?;
        let secret: [u8; SECRET_KEY_LEN] = bytes.try_into().map_err(|v: Vec<u8>| {
            GuardError::InvalidKey(format!(
                "expected {SECRET_KEY_LEN} secret key bytes, got {}",
                v.len()
            ))
        })?;
        Ok(Self::from_secret_bytes(&secret))
    }

    /// Returns the 32-byte Ed25519 public key used as the global Node ID.
    pub fn node_id(&self) -> [u8; PUBLIC_KEY_LEN] {
        *self.verifying_key.as_bytes()
    }

    /// Signs `message` with this node's Ed25519 private key.
    pub fn sign(&self, message: &[u8]) -> Signature {
        self.signing_key.sign(message)
    }

    /// Verifies `signature` over `message` against the peer's 32-byte Ed25519 public key.
    pub fn verify(peer_pubkey: &[u8; PUBLIC_KEY_LEN], message: &[u8], signature: &Signature) -> bool {
        if let Ok(vk) = VerifyingKey::from_bytes(peer_pubkey) {
            vk.verify(message, signature).is_ok()
        } else {
            false
        }
    }

    /// Verifies a raw 64-byte signature over `message` against `peer_pubkey`.
    pub fn verify_bytes(
        peer_pubkey: &[u8; PUBLIC_KEY_LEN],
        message: &[u8],
        sig_bytes: &[u8; SIGNATURE_LEN],
    ) -> bool {
        let sig = Signature::from_bytes(sig_bytes);
        Self::verify(peer_pubkey, message, &sig)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sign_and_verify_roundtrip() {
        let id = NodeIdentity::generate();
        let msg = b"hermes-net-identity-check";
        let sig = id.sign(msg);

        assert!(NodeIdentity::verify(&id.node_id(), msg, &sig));
        assert!(!NodeIdentity::verify(&id.node_id(), b"tampered", &sig));

        let other = NodeIdentity::generate();
        assert!(!NodeIdentity::verify(&other.node_id(), msg, &sig));

        let mut bad_sig_bytes = sig.to_bytes();
        bad_sig_bytes[0] ^= 0x01;
        assert!(!NodeIdentity::verify_bytes(
            &id.node_id(),
            msg,
            &bad_sig_bytes
        ));
    }

    #[test]
    fn lossless_key_persistence_bytes_and_file() {
        let original = NodeIdentity::generate();
        let restored_from_bytes = NodeIdentity::from_secret_bytes(&original.to_secret_bytes());
        assert_eq!(original.node_id(), restored_from_bytes.node_id());

        let tmp_path = std::env::temp_dir().join(format!(
            "hermes_identity_test_{}.key",
            std::process::id()
        ));
        original.save_to_file(&tmp_path).expect("save key");
        let restored_from_file = NodeIdentity::load_from_file(&tmp_path).expect("load key");
        let _ = fs::remove_file(&tmp_path);

        assert_eq!(original.node_id(), restored_from_file.node_id());

        let msg = b"persistent-identity-message";
        let sig = restored_from_file.sign(msg);
        assert!(NodeIdentity::verify(&original.node_id(), msg, &sig));
    }
}
