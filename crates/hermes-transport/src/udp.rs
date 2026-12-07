//! High-performance asynchronous Tokio UDP transport and simulated lossy-channel wrapper.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Duration;

use async_trait::async_trait;
use bytes::Bytes;
use tokio::net::UdpSocket;

use crate::error::{TransportError, TransportResult};
use crate::traits::Transport;

/// Maximum UDP payload size (65,507 bytes for IPv4 UDP).
pub const MAX_UDP_DATAGRAM_LEN: usize = 65_507;

/// High-performance asynchronous UDP transport backed by [`tokio::net::UdpSocket`].
#[derive(Debug, Clone)]
pub struct UdpTransport {
    socket: Arc<UdpSocket>,
    local_addr: String,
    recv_buf: Arc<tokio::sync::Mutex<Vec<u8>>>,
}

impl UdpTransport {
    /// Binds an asynchronous UDP socket to `listen_addr` (e.g. `"127.0.0.1:8001"` or `"127.0.0.1:0"`).
    pub async fn bind(listen_addr: &str) -> TransportResult<Self> {
        let socket = UdpSocket::bind(listen_addr)
            .await
            .map_err(|source| TransportError::BindFailed {
                addr: listen_addr.to_string(),
                source,
            })?;
        let local_addr = socket.local_addr()?.to_string();
        Ok(Self {
            socket: Arc::new(socket),
            local_addr,
            recv_buf: Arc::new(tokio::sync::Mutex::new(vec![0u8; MAX_UDP_DATAGRAM_LEN])),
        })
    }

    /// Returns a shared reference to the underlying Tokio [`UdpSocket`].
    pub fn socket(&self) -> &Arc<UdpSocket> {
        &self.socket
    }
}

#[async_trait]
impl Transport for UdpTransport {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if data.len() > MAX_UDP_DATAGRAM_LEN {
            return Err(TransportError::PacketTooLarge {
                len: data.len(),
                max: MAX_UDP_DATAGRAM_LEN,
            });
        }
        self.socket
            .send_to(&data, peer_addr)
            .await
            .map_err(|source| TransportError::SendFailed {
                peer_addr: peer_addr.to_string(),
                source,
            })?;
        Ok(())
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        let mut buf = self.recv_buf.lock().await;
        let (n, src) = self
            .socket
            .recv_from(&mut buf)
            .await
            .map_err(TransportError::RecvFailed)?;
        Ok((src.to_string(), Bytes::copy_from_slice(&buf[..n])))
    }

    fn local_addr(&self) -> TransportResult<String> {
        Ok(self.local_addr.clone())
    }
}

/// Configuration for [`LossyTransport`] fault injection.
#[derive(Debug, Clone)]
pub struct LossyConfig {
    /// Probability in `[0.0, 1.0]` of dropping an outbound packet.
    pub drop_rate: f64,
    /// Optional artificial one-way latency added before transmitting a packet.
    pub delay: Duration,
}

impl Default for LossyConfig {
    fn default() -> Self {
        Self {
            drop_rate: 0.0,
            delay: Duration::ZERO,
        }
    }
}

/// Wrapper around any [`Transport`] simulating public-WAN packet loss and propagation delay.
pub struct LossyTransport<T: Transport> {
    inner: T,
    config: LossyConfig,
    sent_count: AtomicU64,
    dropped_count: AtomicU64,
}

impl<T: Transport> LossyTransport<T> {
    /// Wraps `inner` with the specified [`LossyConfig`].
    pub fn new(inner: T, config: LossyConfig) -> Self {
        Self {
            inner,
            config: LossyConfig {
                drop_rate: config.drop_rate.clamp(0.0, 1.0),
                delay: config.delay,
            },
            sent_count: AtomicU64::new(0),
            dropped_count: AtomicU64::new(0),
        }
    }

    /// Number of packets forwarded to the inner transport.
    pub fn sent_count(&self) -> u64 {
        self.sent_count.load(Ordering::Relaxed)
    }

    /// Number of outbound packets intentionally dropped by fault injection.
    pub fn dropped_count(&self) -> u64 {
        self.dropped_count.load(Ordering::Relaxed)
    }
}

#[async_trait]
impl<T: Transport> Transport for LossyTransport<T> {
    async fn send_packet(&self, peer_addr: &str, data: Bytes) -> TransportResult<()> {
        if self.config.drop_rate > 0.0 {
            let sample: f64 = rand::random();
            if sample < self.config.drop_rate {
                self.dropped_count.fetch_add(1, Ordering::Relaxed);
                tracing::debug!(peer_addr, "LossyTransport dropped outbound packet");
                return Ok(());
            }
        }
        if !self.config.delay.is_zero() {
            tokio::time::sleep(self.config.delay).await;
        }
        self.sent_count.fetch_add(1, Ordering::Relaxed);
        self.inner.send_packet(peer_addr, data).await
    }

    async fn recv_packet(&self) -> TransportResult<(String, Bytes)> {
        self.inner.recv_packet().await
    }

    fn local_addr(&self) -> TransportResult<String> {
        self.inner.local_addr()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn udp_transport_loopback_roundtrip() {
        let tx = UdpTransport::bind("127.0.0.1:0").await.expect("bind tx");
        let rx = UdpTransport::bind("127.0.0.1:0").await.expect("bind rx");
        let rx_addr = rx.local_addr().expect("rx local addr");

        let payload = Bytes::from_static(b"hermes-udp-loopback-test");
        tx.send_packet(&rx_addr, payload.clone())
            .await
            .expect("send");

        let (src, received) = rx.recv_packet().await.expect("recv");
        assert_eq!(src, tx.local_addr().expect("tx addr"));
        assert_eq!(received, payload);
    }

    #[tokio::test]
    async fn lossy_transport_drops_configured_ratio() {
        let inner = UdpTransport::bind("127.0.0.1:0").await.expect("bind inner");
        let sink = UdpTransport::bind("127.0.0.1:0").await.expect("bind sink");
        let sink_addr = sink.local_addr().expect("sink addr");

        let lossy = LossyTransport::new(
            inner,
            LossyConfig {
                drop_rate: 1.0,
                delay: Duration::ZERO,
            },
        );

        for _ in 0..20 {
            lossy
                .send_packet(&sink_addr, Bytes::from_static(b"dropped"))
                .await
                .expect("send");
        }
        assert_eq!(lossy.sent_count(), 0);
        assert_eq!(lossy.dropped_count(), 20);
    }
}
