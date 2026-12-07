//! Hardware-agnostic asynchronous transport trait for Hermes-Net.

use async_trait::async_trait;
use bytes::Bytes;

use crate::error::TransportResult;

/// Unified asynchronous datagram transport abstraction.
///
/// Implementations decouple the semantic protocol runtime from specific physical media
/// (UDP/IP, simulated lossy WAN channels, radio links, or in-memory test buses).
#[async_trait]
pub trait Transport: Send + Sync + 'static {
    /// Sends a serialized encrypted frame to `peer_addr`.
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()>;

    /// Waits for and receives the next inbound datagram along with its source address.
    async fn recv_packet(&self) -> TransportResult<(String, Bytes)>;

    /// Returns the local bound address string of this transport endpoint.
    fn local_addr(&self) -> TransportResult<String>;
}
