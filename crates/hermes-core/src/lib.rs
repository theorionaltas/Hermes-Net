//! `hermes-core`: Core dynamic semantic envelope, unified errors, and `HermesPort` runtime.

pub mod error;
pub mod packet;
pub mod port;

pub use error::{HermesError, HermesResult};
pub use packet::{
    PacketHeader, SemanticPacket, SemanticPayload, CURRENT_VERSION, DTYPE_FP16, DTYPE_FP32,
    DTYPE_INT8, FLAG_COMPRESSED, FLAG_CRITICAL_CONTROL, FLAG_HANDSHAKE, HERMES_MAGIC,
    PACKET_HEADER_SIZE,
};
pub use port::{HermesPort, HermesPortConfig, HermesPortStatsSnapshot, HermesSender};
