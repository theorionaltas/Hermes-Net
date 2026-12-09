//! Core dynamic semantic envelope, quantization, fragmentation, and multi-peer runtime for
//! **Hermes-Net**.
//!
//! `hermes-core` brings together the protocol data structures and high-cohesion runtime:
//!
//! - [`packet`]: Compact big-endian [`PacketHeader`] (56-byte AAD), dynamic [`SemanticPayload`]
//!   (`LatentTensor`, `DiscreteTokens`, `RawBytes`), and LZ4-capable [`SemanticPacket`] seal/open
//!   routines with a `16 MiB` post-AEAD decompression cap.
//! - [`quantize`]: Pure-Rust `FP32 <-> FP16` (2× bandwidth reduction) and symmetric per-tensor
//!   `FP32 <-> QINT8` (~4× bandwidth reduction) tensor codecs.
//! - [`fragment`]: MTU-safe semantic fragmentation and ISFR-inspired prefix-ordered partial
//!   delivery ([`DeliveryPolicy::PrefixPartial`]) for resilient latent tensor streaming over lossy
//!   UDP links.
//! - [`port`]: Black-box multi-peer [`HermesPort`] and cloneable [`HermesSender`] encapsulating
//!   Ed25519+X25519 handshakes, per-peer AEAD keys & replay windows, and task-domain Pub/Sub.
//!
//! # Example
//!
//! ```rust
//! use bytes::Bytes;
//! use hermes_core::{
//!     quantize_fp32_to_fp16, dequantize_fp16_to_fp32, PacketHeader, SemanticPacket,
//!     SemanticPayload, DTYPE_FP16, FLAG_COMPRESSED,
//! };
//! use hermes_guard::{cipher_from_key, ReplayFilter};
//!
//! let cipher = cipher_from_key(&[0x42; 32]);
//! let mut replay = ReplayFilter::new(5_000);
//! let now = 1_700_000_000_000;
//!
//! // Quantize a 1x4 FP32 embedding into FP16 (2x smaller) and seal with LZ4 + ChaCha20-Poly1305
//! let fp32: Vec<u8> = [0.5f32, -1.25, 2.0, 0.0]
//!     .into_iter()
//!     .flat_map(f32::to_le_bytes)
//!     .collect();
//! let fp16 = quantize_fp32_to_fp16(&fp32).expect("quantize");
//!
//! let pkt = SemanticPacket {
//!     header: PacketHeader::new(FLAG_COMPRESSED, 101, 1, now, [0xAA; 32]),
//!     payload: SemanticPayload::LatentTensor {
//!         dims: [1, 4, 0, 0],
//!         dtype: DTYPE_FP16,
//!         raw_bytes: fp16,
//!     },
//! };
//!
//! let wire = pkt.seal_to_wire(&cipher).expect("seal");
//! let opened = SemanticPacket::open_from_wire(wire, &cipher, &mut replay, now).expect("open");
//! if let SemanticPayload::LatentTensor { raw_bytes, .. } = opened.payload {
//!     let restored = dequantize_fp16_to_fp32(&raw_bytes).expect("dequantize");
//!     assert_eq!(restored.len(), fp32.len());
//! }
//! ```

#![warn(missing_docs)]

pub mod error;
pub mod fragment;
pub mod packet;
pub mod port;
pub mod quantize;

pub use error::{HermesError, HermesResult};
pub use fragment::{
    split_payload_into_fragments, DeliveryPolicy, FragmentHeader, ReassembledPacket,
    ReassemblyBuffer, DEFAULT_MAX_FRAGMENT_PAYLOAD, FRAGMENT_HEADER_LEN,
    MAX_FRAGMENTS_PER_MESSAGE,
};
pub use packet::{
    PacketHeader, SemanticPacket, SemanticPayload, CURRENT_VERSION, DTYPE_FP16, DTYPE_FP32,
    DTYPE_INT8, DTYPE_QINT8_SYM, FLAG_COMPRESSED, FLAG_CRITICAL_CONTROL, FLAG_FRAGMENTED,
    FLAG_HANDSHAKE, HERMES_MAGIC, MAX_DECOMPRESSED_PAYLOAD_LEN, PACKET_HEADER_SIZE,
};
pub use port::{
    HermesPort, HermesPortConfig, HermesPortStatsSnapshot, HermesSender, PeerInfo, SendOptions,
};
pub use quantize::{
    dequantize_fp16_to_fp32, dequantize_qint8_to_fp32, quantize_fp32_to_fp16,
    quantize_fp32_to_qint8, QINT8_SCALE_HEADER_LEN,
};
