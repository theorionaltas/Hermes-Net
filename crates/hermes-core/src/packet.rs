//! Dynamic binary semantic envelope (`SemanticPacket`) and compact big-endian codecs.

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::ChaCha20Poly1305;
use hermes_guard::{Encrypted, GuardError, GuardedPacket, ReplayFilter, WIRE_HEADER_LEN};

use crate::error::{HermesError, HermesResult};

/// Protocol magic bytes (`"HN"` in ASCII).
pub const HERMES_MAGIC: u16 = 0x484E;
/// Current wire protocol version.
pub const CURRENT_VERSION: u8 = 1;
/// Compact big-endian wire size of [`PacketHeader`] in bytes.
pub const PACKET_HEADER_SIZE: usize = WIRE_HEADER_LEN;

/// Control flag bit 0: payload LZ4 compression enabled.
pub const FLAG_COMPRESSED: u8 = 1 << 0;
/// Control flag bit 1: critical control frame (enforces complete delivery).
pub const FLAG_CRITICAL_CONTROL: u8 = 1 << 1;
/// Control flag bit 2: cryptographic handshake frame.
pub const FLAG_HANDSHAKE: u8 = 1 << 2;
/// Control flag bit 3: fragmented semantic message carrying a 16-byte `FragmentHeader`.
pub const FLAG_FRAGMENTED: u8 = 1 << 3;
/// Control flag bit 4: AEAD-encrypted systematic Reed-Solomon FEC parity shard.
pub const FLAG_FEC_PARITY: u8 = 1 << 4;
/// Control flag bit 5: AEAD-encrypted cross-layer link telemetry probe/echo frame.
pub const FLAG_TELEMETRY: u8 = 1 << 5;

/// Tensor data type: 32-bit IEEE 754 floating point (`FP32`).
pub const DTYPE_FP32: u8 = 0;
/// Tensor data type: 16-bit IEEE 754 floating point (`FP16`).
pub const DTYPE_FP16: u8 = 1;
/// Tensor data type: 8-bit signed integer (`INT8`).
pub const DTYPE_INT8: u8 = 2;
/// Tensor data type: symmetric per-tensor quantized INT8 (`4B LE f32 scale || N i8`).
pub const DTYPE_QINT8_SYM: u8 = 3;
/// Tensor data type: ISFR prefix-truncated FP32 (receiver zero-fills missing tail up to `dims`).
pub const DTYPE_FP32_PREFIX: u8 = 4;
/// Tensor data type: ISFR prefix-truncated FP16 (receiver dequantizes & zero-fills tail up to `dims`).
pub const DTYPE_FP16_PREFIX: u8 = 5;

/// Upper bound on decompressed payload size (16 MiB) to prevent decompression-bomb DoS.
pub const MAX_DECOMPRESSED_PAYLOAD_LEN: usize = 16 * 1024 * 1024;

const PAYLOAD_TAG_LATENT_TENSOR: u8 = 0;
const PAYLOAD_TAG_DISCRETE_TOKENS: u8 = 1;
const PAYLOAD_TAG_RAW_BYTES: u8 = 2;

/// Fixed-layout plaintext header (`56` bytes on wire) authenticated as AEAD AAD.
#[repr(C)]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PacketHeader {
    /// Protocol magic identifier (`0x484E` / ASCII `"HN"`).
    pub magic: u16,
    /// Wire protocol version (`1`).
    pub version: u8,
    /// Control bitmask (`FLAG_COMPRESSED`, `FLAG_CRITICAL_CONTROL`, `FLAG_HANDSHAKE`,
    /// `FLAG_FRAGMENTED`, `FLAG_FEC_PARITY`, `FLAG_TELEMETRY`).
    pub flags: u8,
    /// Semantic task domain identifier used for routing and Pub/Sub filtering.
    pub task_id: u32,
    /// Per-peer monotonic sequence number serving as AEAD nonce input and replay counter.
    pub sequence_id: u64,
    /// Sender UNIX timestamp in milliseconds used for clock-drift validation.
    pub timestamp_ms: u64,
    /// Sender's 32-byte Ed25519 public key (globally unique Node ID).
    pub source_node: [u8; 32],
}

impl PacketHeader {
    /// Constructs a new header populated with [`HERMES_MAGIC`] and [`CURRENT_VERSION`].
    pub fn new(
        flags: u8,
        task_id: u32,
        sequence_id: u64,
        timestamp_ms: u64,
        source_node: [u8; 32],
    ) -> Self {
        Self {
            magic: HERMES_MAGIC,
            version: CURRENT_VERSION,
            flags,
            task_id,
            sequence_id,
            timestamp_ms,
            source_node,
        }
    }

    /// Encodes the header into its exact 56-byte big-endian wire representation.
    pub fn to_bytes(&self) -> [u8; PACKET_HEADER_SIZE] {
        let mut out = [0u8; PACKET_HEADER_SIZE];
        out[0..2].copy_from_slice(&self.magic.to_be_bytes());
        out[2] = self.version;
        out[3] = self.flags;
        out[4..8].copy_from_slice(&self.task_id.to_be_bytes());
        out[8..16].copy_from_slice(&self.sequence_id.to_be_bytes());
        out[16..24].copy_from_slice(&self.timestamp_ms.to_be_bytes());
        out[24..56].copy_from_slice(&self.source_node);
        out
    }

    /// Decodes a 56-byte big-endian header and validates magic & protocol version.
    pub fn from_bytes(bytes: &[u8]) -> HermesResult<Self> {
        if bytes.len() < PACKET_HEADER_SIZE {
            return Err(HermesError::BufferTooShort {
                expected: PACKET_HEADER_SIZE,
                actual: bytes.len(),
            });
        }

        let magic = u16::from_be_bytes([bytes[0], bytes[1]]);
        if magic != HERMES_MAGIC {
            return Err(HermesError::InvalidMagic {
                expected: HERMES_MAGIC,
                actual: magic,
            });
        }

        let version = bytes[2];
        if version != CURRENT_VERSION {
            return Err(HermesError::UnsupportedVersion(version));
        }

        let flags = bytes[3];
        let task_id = u32::from_be_bytes(bytes[4..8].try_into().expect("4 bytes"));
        let sequence_id = u64::from_be_bytes(bytes[8..16].try_into().expect("8 bytes"));
        let timestamp_ms = u64::from_be_bytes(bytes[16..24].try_into().expect("8 bytes"));
        let mut source_node = [0u8; 32];
        source_node.copy_from_slice(&bytes[24..56]);

        Ok(Self {
            magic,
            version,
            flags,
            task_id,
            sequence_id,
            timestamp_ms,
            source_node,
        })
    }

    /// Returns `true` if the handshake control flag (bit 2) is set.
    #[inline]
    pub fn is_handshake(&self) -> bool {
        (self.flags & FLAG_HANDSHAKE) != 0
    }

    /// Returns `true` if the payload LZ4 compression flag (bit 0) is set.
    #[inline]
    pub fn is_compressed(&self) -> bool {
        (self.flags & FLAG_COMPRESSED) != 0
    }

    /// Returns `true` if the fragmentation flag (bit 3) is set.
    #[inline]
    pub fn is_fragmented(&self) -> bool {
        (self.flags & FLAG_FRAGMENTED) != 0
    }

    /// Returns `true` if the FEC parity flag (bit 4) is set.
    #[inline]
    pub fn is_fec_parity(&self) -> bool {
        (self.flags & FLAG_FEC_PARITY) != 0
    }

    /// Returns `true` if the cross-layer telemetry flag (bit 5) is set.
    #[inline]
    pub fn is_telemetry(&self) -> bool {
        (self.flags & FLAG_TELEMETRY) != 0
    }
}

/// Dynamic semantic payload carried inside a [`SemanticPacket`].
#[derive(Debug, Clone, PartialEq)]
pub enum SemanticPayload {
    /// Continuous latent feature tensor: up to 4 dimensions, contiguous raw bytes.
    LatentTensor {
        /// Packed tensor shape (1–4 axes; unused trailing axes are `0`).
        dims: [u16; 4],
        /// Element representation code (`DTYPE_FP32`, `DTYPE_FP16`, `DTYPE_INT8`, `DTYPE_QINT8_SYM`,
        /// `DTYPE_FP32_PREFIX`, or `DTYPE_FP16_PREFIX`).
        dtype: u8,
        /// Contiguous little-endian tensor bytes (sliced zero-copy on decode).
        raw_bytes: Bytes,
    },
    /// Discrete semantic token sequence.
    DiscreteTokens(Vec<u32>),
    /// Opaque raw binary fallback.
    RawBytes(Bytes),
}

impl SemanticPayload {
    /// Returns the element width in bytes for a valid dtype code.
    pub fn dtype_width(dtype: u8) -> HermesResult<usize> {
        match dtype {
            DTYPE_FP32 | DTYPE_FP32_PREFIX => Ok(4),
            DTYPE_FP16 | DTYPE_FP16_PREFIX => Ok(2),
            DTYPE_INT8 | DTYPE_QINT8_SYM => Ok(1),
            other => Err(HermesError::InvalidDtype(other)),
        }
    }

    /// Serializes the payload into a compact big-endian byte buffer.
    pub fn encode(&self) -> HermesResult<Bytes> {
        match self {
            Self::LatentTensor {
                dims,
                dtype,
                raw_bytes,
            } => {
                Self::dtype_width(*dtype)?;
                let byte_len = u32::try_from(raw_bytes.len()).map_err(|_| {
                    HermesError::MalformedPacket("latent tensor exceeds u32::MAX bytes".to_string())
                })?;

                let mut buf = BytesMut::with_capacity(1 + 8 + 1 + 4 + raw_bytes.len());
                buf.put_u8(PAYLOAD_TAG_LATENT_TENSOR);
                for &d in dims {
                    buf.put_u16(d);
                }
                buf.put_u8(*dtype);
                buf.put_u32(byte_len);
                buf.put_slice(raw_bytes);
                Ok(buf.freeze())
            }
            Self::DiscreteTokens(tokens) => {
                let count = u32::try_from(tokens.len()).map_err(|_| {
                    HermesError::MalformedPacket(
                        "discrete token count exceeds u32::MAX".to_string(),
                    )
                })?;
                let mut buf = BytesMut::with_capacity(1 + 4 + tokens.len() * 4);
                buf.put_u8(PAYLOAD_TAG_DISCRETE_TOKENS);
                buf.put_u32(count);
                for &tok in tokens {
                    buf.put_u32(tok);
                }
                Ok(buf.freeze())
            }
            Self::RawBytes(raw) => {
                let byte_len = u32::try_from(raw.len()).map_err(|_| {
                    HermesError::MalformedPacket("raw payload exceeds u32::MAX bytes".to_string())
                })?;
                let mut buf = BytesMut::with_capacity(1 + 4 + raw.len());
                buf.put_u8(PAYLOAD_TAG_RAW_BYTES);
                buf.put_u32(byte_len);
                buf.put_slice(raw);
                Ok(buf.freeze())
            }
        }
    }

    /// Decodes a compact big-endian payload, using zero-copy [`Bytes::slice`] for binary fields.
    pub fn decode(bytes: Bytes) -> HermesResult<Self> {
        if bytes.is_empty() {
            return Err(HermesError::BufferTooShort {
                expected: 1,
                actual: 0,
            });
        }

        match bytes[0] {
            PAYLOAD_TAG_LATENT_TENSOR => {
                const PREFIX_LEN: usize = 1 + 8 + 1 + 4;
                if bytes.len() < PREFIX_LEN {
                    return Err(HermesError::BufferTooShort {
                        expected: PREFIX_LEN,
                        actual: bytes.len(),
                    });
                }

                let dims = [
                    u16::from_be_bytes([bytes[1], bytes[2]]),
                    u16::from_be_bytes([bytes[3], bytes[4]]),
                    u16::from_be_bytes([bytes[5], bytes[6]]),
                    u16::from_be_bytes([bytes[7], bytes[8]]),
                ];
                let dtype = bytes[9];
                Self::dtype_width(dtype)?;

                let byte_len = u32::from_be_bytes([bytes[10], bytes[11], bytes[12], bytes[13]])
                    as usize;
                let expected_total = PREFIX_LEN.checked_add(byte_len).ok_or_else(|| {
                    HermesError::MalformedPacket("latent tensor length overflow".to_string())
                })?;
                if bytes.len() != expected_total {
                    return Err(HermesError::MalformedPacket(format!(
                        "latent tensor byte length mismatch: expected {expected_total}, got {}",
                        bytes.len()
                    )));
                }

                let raw_bytes = bytes.slice(PREFIX_LEN..expected_total);
                Ok(Self::LatentTensor {
                    dims,
                    dtype,
                    raw_bytes,
                })
            }
            PAYLOAD_TAG_DISCRETE_TOKENS => {
                const PREFIX_LEN: usize = 1 + 4;
                if bytes.len() < PREFIX_LEN {
                    return Err(HermesError::BufferTooShort {
                        expected: PREFIX_LEN,
                        actual: bytes.len(),
                    });
                }

                let count =
                    u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
                let token_bytes = count.checked_mul(4).ok_or_else(|| {
                    HermesError::MalformedPacket("discrete token count overflow".to_string())
                })?;
                let expected_total = PREFIX_LEN.checked_add(token_bytes).ok_or_else(|| {
                    HermesError::MalformedPacket("discrete token length overflow".to_string())
                })?;
                if bytes.len() != expected_total {
                    return Err(HermesError::MalformedPacket(format!(
                        "discrete token byte length mismatch: expected {expected_total}, got {}",
                        bytes.len()
                    )));
                }

                let mut tokens = Vec::with_capacity(count);
                for chunk in bytes[PREFIX_LEN..expected_total].as_chunks::<4>().0 {
                    tokens.push(u32::from_be_bytes(*chunk));
                }
                Ok(Self::DiscreteTokens(tokens))
            }
            PAYLOAD_TAG_RAW_BYTES => {
                const PREFIX_LEN: usize = 1 + 4;
                if bytes.len() < PREFIX_LEN {
                    return Err(HermesError::BufferTooShort {
                        expected: PREFIX_LEN,
                        actual: bytes.len(),
                    });
                }

                let byte_len =
                    u32::from_be_bytes([bytes[1], bytes[2], bytes[3], bytes[4]]) as usize;
                let expected_total = PREFIX_LEN.checked_add(byte_len).ok_or_else(|| {
                    HermesError::MalformedPacket("raw payload length overflow".to_string())
                })?;
                if bytes.len() != expected_total {
                    return Err(HermesError::MalformedPacket(format!(
                        "raw payload byte length mismatch: expected {expected_total}, got {}",
                        bytes.len()
                    )));
                }

                let raw_bytes = bytes.slice(PREFIX_LEN..expected_total);
                Ok(Self::RawBytes(raw_bytes))
            }
            other => Err(HermesError::InvalidPayloadTag(other)),
        }
    }
}

/// Complete dynamic semantic envelope pairing a 56-byte AAD header with a semantic payload.
#[derive(Debug, Clone, PartialEq)]
pub struct SemanticPacket {
    /// 56-byte plaintext header bound into ChaCha20-Poly1305 AEAD as Additional Authenticated Data.
    pub header: PacketHeader,
    /// Dynamic semantic payload (latent tensor, discrete tokens, or raw binary bytes).
    pub payload: SemanticPayload,
}

impl SemanticPacket {
    /// Seals an arbitrary encoded body (e.g., payload or fragment chunk) with `header` as AAD.
    ///
    /// If `header.flags & FLAG_COMPRESSED != 0`, applies LZ4 block compression and automatically
    /// falls back to uncompressed (clearing `FLAG_COMPRESSED` in AAD) if compression does not
    /// strictly shrink the payload.
    pub fn seal_body(
        header: &PacketHeader,
        body: Bytes,
        cipher: &ChaCha20Poly1305,
    ) -> HermesResult<GuardedPacket<Encrypted>> {
        let (effective_header, body_to_encrypt) = prepare_compressed_body(header, body);
        let header_bytes = effective_header.to_bytes().to_vec();
        let plain = GuardedPacket::new(header_bytes, body_to_encrypt);
        Ok(plain.encrypt(cipher, effective_header.sequence_id)?)
    }

    /// Single-allocation fast path sealing `body` directly into Section 3.1 wire bytes.
    pub fn seal_body_to_wire(
        header: &PacketHeader,
        body: Bytes,
        cipher: &ChaCha20Poly1305,
    ) -> HermesResult<Bytes> {
        let (effective_header, body_to_encrypt) = prepare_compressed_body(header, body);
        let header_bytes = effective_header.to_bytes().to_vec();
        let plain = GuardedPacket::new(header_bytes, body_to_encrypt);
        Ok(plain.encrypt_to_wire(cipher, effective_header.sequence_id)?)
    }

    /// Parses raw wire bytes, authenticates AEAD BEFORE updating `replay_filter`, decompresses
    /// if `FLAG_COMPRESSED` is set (enforcing [`MAX_DECOMPRESSED_PAYLOAD_LEN`]), and returns the
    /// validated header alongside raw decrypted body bytes.
    pub fn open_body_from_wire(
        wire: Bytes,
        cipher: &ChaCha20Poly1305,
        replay_filter: &mut ReplayFilter,
        current_time_ms: u64,
    ) -> HermesResult<(PacketHeader, Bytes)> {
        let encrypted = GuardedPacket::<Encrypted>::from_wire_bytes(wire)?;
        let header = PacketHeader::from_bytes(&encrypted.header_bytes)?;

        // Fast non-mutating timestamp & replay pre-checks before AEAD work.
        if current_time_ms.abs_diff(header.timestamp_ms) > replay_filter.max_time_drift_ms() {
            return Err(GuardError::TimeDriftExceeded {
                timestamp_ms: header.timestamp_ms,
                current_time_ms,
                max_drift_ms: replay_filter.max_time_drift_ms(),
            }
            .into());
        }
        if !replay_filter.would_accept(header.sequence_id, header.timestamp_ms, current_time_ms) {
            return Err(GuardError::ReplayDetected {
                seq: header.sequence_id,
            }
            .into());
        }

        // Authenticate and decrypt BEFORE mutating the sliding window.
        let plain = encrypted.decrypt(cipher, header.sequence_id)?;

        // Commit accepted sequence to the sliding replay window.
        if !replay_filter.check_and_update(
            header.sequence_id,
            header.timestamp_ms,
            current_time_ms,
        ) {
            return Err(GuardError::ReplayDetected {
                seq: header.sequence_id,
            }
            .into());
        }

        let body = maybe_decompress_body(&header, plain.body)?;
        Ok((header, body))
    }

    /// Serializes and encrypts this packet into a typestate [`GuardedPacket<Encrypted>`].
    pub fn seal(&self, cipher: &ChaCha20Poly1305) -> HermesResult<GuardedPacket<Encrypted>> {
        let payload_bytes = self.payload.encode()?;
        Self::seal_body(&self.header, payload_bytes, cipher)
    }

    /// Serializes, encrypts, and formats this packet directly into Section 3.1 wire bytes
    /// using the single-allocation in-place AEAD fast path.
    pub fn seal_to_wire(&self, cipher: &ChaCha20Poly1305) -> HermesResult<Bytes> {
        let payload_bytes = self.payload.encode()?;
        Self::seal_body_to_wire(&self.header, payload_bytes, cipher)
    }

    /// Decrypts and decodes a [`GuardedPacket<Encrypted>`] back into a [`SemanticPacket`].
    pub fn open(
        encrypted: GuardedPacket<Encrypted>,
        cipher: &ChaCha20Poly1305,
    ) -> HermesResult<Self> {
        let header = PacketHeader::from_bytes(&encrypted.header_bytes)?;
        let plain = encrypted.decrypt(cipher, header.sequence_id)?;
        let body = maybe_decompress_body(&header, plain.body)?;
        let payload = SemanticPayload::decode(body)?;
        Ok(Self { header, payload })
    }

    /// Parses raw wire bytes, authenticates AEAD first (preventing unauthenticated window
    /// poisoning), enforces replay & clock-drift checks, and decodes the [`SemanticPacket`].
    pub fn open_from_wire(
        wire: Bytes,
        cipher: &ChaCha20Poly1305,
        replay_filter: &mut ReplayFilter,
        current_time_ms: u64,
    ) -> HermesResult<Self> {
        let (header, body) =
            Self::open_body_from_wire(wire, cipher, replay_filter, current_time_ms)?;
        let payload = SemanticPayload::decode(body)?;
        Ok(Self { header, payload })
    }
}

fn prepare_compressed_body(header: &PacketHeader, body: Bytes) -> (PacketHeader, Bytes) {
    let mut effective_header = header.clone();
    if effective_header.is_compressed() {
        let compressed = lz4_flex::block::compress_prepend_size(&body);
        if compressed.len() < body.len() {
            return (effective_header, Bytes::from(compressed));
        }
        effective_header.flags &= !FLAG_COMPRESSED;
    }
    (effective_header, body)
}

fn maybe_decompress_body(header: &PacketHeader, body: Bytes) -> HermesResult<Bytes> {
    if !header.is_compressed() {
        return Ok(body);
    }
    if body.len() < 4 {
        return Err(HermesError::BufferTooShort {
            expected: 4,
            actual: body.len(),
        });
    }
    let expected_uncompressed =
        u32::from_le_bytes(body[0..4].try_into().expect("4 bytes")) as usize;
    if expected_uncompressed > MAX_DECOMPRESSED_PAYLOAD_LEN {
        return Err(HermesError::MalformedPacket(format!(
            "decompressed size {expected_uncompressed} exceeds safety cap {MAX_DECOMPRESSED_PAYLOAD_LEN}"
        )));
    }
    let decompressed = lz4_flex::block::decompress_size_prepended(&body)
        .map_err(|e| HermesError::MalformedPacket(format!("LZ4 decompression failed: {e}")))?;
    Ok(Bytes::from(decompressed))
}

#[cfg(test)]
mod tests {
    use hermes_guard::cipher_from_key;

    use super::*;

    #[test]
    fn header_big_endian_roundtrip_and_validation() {
        let hdr = PacketHeader::new(
            FLAG_CRITICAL_CONTROL,
            101,
            0x0102_0304_0506_0708,
            1_700_000_123_456,
            [0xAB; 32],
        );
        let raw = hdr.to_bytes();
        assert_eq!(raw.len(), PACKET_HEADER_SIZE);
        assert_eq!(&raw[0..2], &[0x48, 0x4E]);
        assert_eq!(raw[2], CURRENT_VERSION);
        assert_eq!(raw[3], FLAG_CRITICAL_CONTROL);

        let decoded = PacketHeader::from_bytes(&raw).expect("decode header");
        assert_eq!(decoded, hdr);

        // Invalid magic rejected
        let mut bad_magic = raw;
        bad_magic[0] = 0x00;
        assert!(matches!(
            PacketHeader::from_bytes(&bad_magic),
            Err(HermesError::InvalidMagic { .. })
        ));

        // Invalid version rejected
        let mut bad_ver = raw;
        bad_ver[2] = 99;
        assert!(matches!(
            PacketHeader::from_bytes(&bad_ver),
            Err(HermesError::UnsupportedVersion(99))
        ));

        // Short buffer rejected
        assert!(matches!(
            PacketHeader::from_bytes(&raw[..20]),
            Err(HermesError::BufferTooShort { .. })
        ));
    }

    #[test]
    fn payload_variants_roundtrip_and_malformed_rejection() {
        let tensor = SemanticPayload::LatentTensor {
            dims: [1, 128, 1, 1],
            dtype: DTYPE_FP32,
            raw_bytes: Bytes::from(vec![0x3Fu8; 512]),
        };
        let encoded_tensor = tensor.encode().expect("encode tensor");
        assert_eq!(SemanticPayload::decode(encoded_tensor).expect("decode"), tensor);

        let tokens = SemanticPayload::DiscreteTokens(vec![10, 20, 30, 65535, 1_000_000]);
        let encoded_tokens = tokens.encode().expect("encode tokens");
        assert_eq!(SemanticPayload::decode(encoded_tokens).expect("decode"), tokens);

        let raw = SemanticPayload::RawBytes(Bytes::from_static(b"opaque-binary-blob"));
        let encoded_raw = raw.encode().expect("encode raw");
        assert_eq!(SemanticPayload::decode(encoded_raw).expect("decode"), raw);

        // Unknown payload tag
        assert!(matches!(
            SemanticPayload::decode(Bytes::from_static(&[99, 0, 0, 0, 0])),
            Err(HermesError::InvalidPayloadTag(99))
        ));

        // Invalid dtype
        let bad_dtype = SemanticPayload::LatentTensor {
            dims: [1, 4, 0, 0],
            dtype: 7,
            raw_bytes: Bytes::from_static(&[0u8; 4]),
        };
        assert!(matches!(
            bad_dtype.encode(),
            Err(HermesError::InvalidDtype(7))
        ));

        // Truncated payload
        let mut trunc = raw.encode().unwrap().to_vec();
        trunc.pop();
        assert!(matches!(
            SemanticPayload::decode(Bytes::from(trunc)),
            Err(HermesError::MalformedPacket(_))
        ));
    }

    #[test]
    fn semantic_packet_seal_and_open_from_wire() {
        let cipher = cipher_from_key(&[0x77; 32]);
        let mut replay = ReplayFilter::new(5_000);
        let now = 1_700_000_000_000u64;

        let pkt = SemanticPacket {
            header: PacketHeader::new(0, 42, 1, now, [0xCD; 32]),
            payload: SemanticPayload::LatentTensor {
                dims: [1, 128, 0, 0],
                dtype: DTYPE_FP32,
                raw_bytes: Bytes::from(vec![0x12; 128 * 4]),
            },
        };

        let wire = pkt.seal_to_wire(&cipher).expect("seal");
        let opened = SemanticPacket::open_from_wire(wire.clone(), &cipher, &mut replay, now)
            .expect("open");
        assert_eq!(opened, pkt);

        // Exact replay must be rejected
        assert!(matches!(
            SemanticPacket::open_from_wire(wire, &cipher, &mut replay, now),
            Err(HermesError::Guard(GuardError::ReplayDetected { seq: 1 }))
        ));
    }

    #[test]
    fn lz4_compression_shrinks_sparse_tensors_and_skips_incompressible_noise() {
        let cipher = cipher_from_key(&[0x33; 32]);
        let mut replay = ReplayFilter::new(5_000);
        let now = 1_700_000_000_000u64;

        // 1. Sparse/repetitive tensor compresses strongly with FLAG_COMPRESSED kept set
        let sparse = vec![0u8; 4096];
        let sparse_pkt = SemanticPacket {
            header: PacketHeader::new(FLAG_COMPRESSED, 101, 1, now, [0x11; 32]),
            payload: SemanticPayload::LatentTensor {
                dims: [1, 1024, 0, 0],
                dtype: DTYPE_FP32,
                raw_bytes: Bytes::from(sparse),
            },
        };
        let wire_sparse = sparse_pkt.seal_to_wire(&cipher).expect("seal sparse");
        assert!(
            wire_sparse.len() < 300,
            "expected strong LZ4 compression, got {} bytes",
            wire_sparse.len()
        );
        assert_ne!(wire_sparse[3] & FLAG_COMPRESSED, 0);

        let opened_sparse =
            SemanticPacket::open_from_wire(wire_sparse, &cipher, &mut replay, now)
                .expect("open sparse");
        assert_eq!(opened_sparse.payload, sparse_pkt.payload);

        // 2. Tiny/incompressible payload auto-clears FLAG_COMPRESSED to avoid expansion
        let tiny_pkt = SemanticPacket {
            header: PacketHeader::new(FLAG_COMPRESSED, 101, 2, now, [0x11; 32]),
            payload: SemanticPayload::RawBytes(Bytes::from_static(b"a1b2c3d4")),
        };
        let wire_tiny = tiny_pkt.seal_to_wire(&cipher).expect("seal tiny");
        assert_eq!(wire_tiny[3] & FLAG_COMPRESSED, 0);
        let opened_tiny =
            SemanticPacket::open_from_wire(wire_tiny, &cipher, &mut replay, now).expect("open tiny");
        assert_eq!(opened_tiny.payload, tiny_pkt.payload);
    }
}
