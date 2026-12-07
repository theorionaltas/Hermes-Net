//! `HermesPort` high-cohesion runtime component (full transport/handshake assembly in Phase 2).

use std::sync::atomic::{AtomicU64, Ordering};

use bytes::Bytes;
use tokio::sync::mpsc;

use crate::error::{HermesError, HermesResult};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, CURRENT_VERSION, HERMES_MAGIC,
};

/// Black-box semantic communication port encapsulating handshake, AEAD pipeline,
/// replay defense, and transport I/O.
pub struct HermesPort {
    node_id: [u8; 32],
    task_id: u32,
    seq_counter: AtomicU64,
    outbound_tx: mpsc::Sender<SemanticPacket>,
    inbound_rx: mpsc::Receiver<SemanticPacket>,
}

impl HermesPort {
    /// Constructs a `HermesPort` backed by the provided internal packet channels.
    pub fn from_channels(
        node_id: [u8; 32],
        task_id: u32,
        outbound_tx: mpsc::Sender<SemanticPacket>,
        inbound_rx: mpsc::Receiver<SemanticPacket>,
    ) -> Self {
        Self {
            node_id,
            task_id,
            seq_counter: AtomicU64::new(1),
            outbound_tx,
            inbound_rx,
        }
    }

    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.node_id
    }

    /// Returns the semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.task_id
    }

    /// Enqueues a continuous latent tensor for encrypted transmission.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        let seq = self.seq_counter.fetch_add(1, Ordering::SeqCst);
        let now = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default()
            .as_millis() as u64;

        let packet = SemanticPacket {
            header: PacketHeader {
                magic: HERMES_MAGIC,
                version: CURRENT_VERSION,
                flags: 0,
                task_id: self.task_id,
                sequence_id: seq,
                timestamp_ms: now,
                source_node: self.node_id,
            },
            payload: SemanticPayload::LatentTensor {
                dims: shape,
                dtype,
                raw_bytes: tensor_data,
            },
        };

        self.outbound_tx
            .send(packet)
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Receives the next authenticated and decrypted [`SemanticPacket`].
    pub async fn recv(&mut self) -> Option<SemanticPacket> {
        self.inbound_rx.recv().await
    }
}
