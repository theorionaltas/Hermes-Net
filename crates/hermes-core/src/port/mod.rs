//! `HermesPort`: High-cohesion black-box multi-peer semantic communication runtime.
//!
//! Encapsulates:
//! - Multi-peer Ed25519-authenticated X25519/HKDF forward-secret session table (`HashMap<NodeId, PeerSession>`)
//! - Task-domain semantic Pub/Sub filtering (`subscribe_task` / `unsubscribe_task`)
//! - Compile-time Typestate ChaCha20-Poly1305 AEAD encryption (`GuardedPacket<Encrypted>`) across
//!   data, fragments, FEC parity shards, and link telemetry probes
//! - Per-peer 64-bit sliding-window replay defense & silent drop of adversarial frames
//! - Optional LZ4 compression (`FLAG_COMPRESSED`), MTU-safe fragmentation (`FLAG_FRAGMENTED`),
//!   pure-Rust GF(2⁸) Prefix UEP-FEC (`FLAG_FEC_PARITY`), and ISFR prefix-partial delivery
//! - AoIS freshness-first outbound scheduling (`OutboundQueuePolicy::FreshnessLatestPerTask`) and
//!   encrypted cross-layer link telemetry (`FLAG_TELEMETRY` -> `link_metrics()` / `link_advice()`)

mod driver;
mod scheduler;

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, RwLock};
use std::time::Duration;

use bytes::Bytes;
use hermes_guard::NodeIdentity;
use hermes_transport::{Transport, UdpTransport};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;

use crate::aois::OutboundQueuePolicy;
use crate::error::{HermesError, HermesResult};
use crate::fec::FecConfig;
use crate::fragment::{DeliveryPolicy, DEFAULT_MAX_FRAGMENT_PAYLOAD};
use crate::packet::{
    SemanticPacket, SemanticPayload, FLAG_COMPRESSED, FLAG_CRITICAL_CONTROL,
};
use crate::port::driver::PortDriver;
use crate::telemetry::{compute_link_advice, LinkAdvice, LinkMetrics};

/// Public descriptor of an authenticated peer currently connected to a [`HermesPort`].
#[derive(Debug, Clone, PartialEq, Eq)]
#[non_exhaustive]
pub struct PeerInfo {
    /// Peer's authenticated 32-byte Ed25519 public key (Node ID).
    pub node_id: [u8; 32],
    /// Remote socket address string where the peer is reachable.
    pub peer_addr: String,
    /// UNIX timestamp in milliseconds when the current forward-secret session was established.
    pub established_at_ms: u64,
}

/// Per-message transmission options controlling compression, criticality, and task routing.
#[derive(Debug, Clone, Copy, Default)]
pub struct SendOptions {
    /// Override target semantic task domain (defaults to the port's primary `task_id`).
    pub task_id: Option<u32>,
    /// Enable LZ4 payload compression (`FLAG_COMPRESSED`, auto-skipped if incompressible).
    pub compress: bool,
    /// Mark as critical control frame (`FLAG_CRITICAL_CONTROL`, disables partial delivery & staleness eviction).
    pub critical: bool,
}

impl SendOptions {
    /// Creates default [`SendOptions`].
    pub fn new() -> Self {
        Self::default()
    }

    /// Sets an explicit target semantic `task_id` override.
    pub fn with_task_id(mut self, task_id: u32) -> Self {
        self.task_id = Some(task_id);
        self
    }

    /// Enables or disables LZ4 payload compression for this message.
    pub fn with_compress(mut self, compress: bool) -> Self {
        self.compress = compress;
        self
    }

    /// Marks this message as a critical control frame.
    pub fn with_critical(mut self, critical: bool) -> Self {
        self.critical = critical;
        self
    }
}

/// Configuration for spawning a [`HermesPort`].
#[derive(Debug, Clone)]
pub struct HermesPortConfig {
    /// Primary semantic task domain identifier (automatically subscribed).
    pub task_id: u32,
    /// Additional subscribed semantic task domains for multi-task Pub/Sub.
    pub extra_task_ids: Vec<u32>,
    /// Persistent Ed25519 identity for this node.
    pub identity: NodeIdentity,
    /// Initial remote peer socket addresses to dial automatically.
    pub peer_addrs: Vec<String>,
    /// Maximum allowed timestamp drift in milliseconds for replay/freshness checks.
    pub max_time_drift_ms: u64,
    /// Internal bounded ring/channel capacity for outbound and inbound packets.
    pub channel_capacity: usize,
    /// Interval between UDP handshake retries while establishing pending peer sessions.
    pub handshake_retry_interval: Duration,
    /// Maximum encoded payload size in bytes before automatic fragmentation (`1200` default).
    pub max_fragment_payload: usize,
    /// Fragment delivery policy (complete-only vs. ISFR-inspired prefix-partial delivery).
    pub delivery_policy: DeliveryPolicy,
    /// Whether to attempt LZ4 compression on outbound payloads by default.
    pub compress_by_default: bool,
    /// Outbound queue scheduling policy (FIFO vs. AoIS freshness-first latest-wins).
    pub queue_policy: OutboundQueuePolicy,
    /// Optional ISFR Prefix UEP-FEC configuration protecting leading fragments of large tensors.
    pub fec_config: Option<FecConfig>,
    /// Optional interval for encrypted in-band link telemetry probes (default `Some(250ms)`).
    pub telemetry_interval: Option<Duration>,
}

impl HermesPortConfig {
    /// Creates a configuration with sensible production defaults and a fresh Ed25519 identity.
    pub fn new(task_id: u32) -> Self {
        Self {
            task_id,
            extra_task_ids: Vec::new(),
            identity: NodeIdentity::generate(),
            peer_addrs: Vec::new(),
            max_time_drift_ms: 5_000,
            channel_capacity: 256,
            handshake_retry_interval: Duration::from_millis(25),
            max_fragment_payload: DEFAULT_MAX_FRAGMENT_PAYLOAD,
            delivery_policy: DeliveryPolicy::default(),
            compress_by_default: false,
            queue_policy: OutboundQueuePolicy::default(),
            fec_config: None,
            telemetry_interval: Some(Duration::from_millis(250)),
        }
    }

    /// Adds an initial remote peer address to dial automatically.
    pub fn with_peer_addr(mut self, peer_addr: impl Into<String>) -> Self {
        self.peer_addrs.push(peer_addr.into());
        self
    }

    /// Adds multiple initial remote peer addresses for multi-agent mesh startup.
    pub fn with_peer_addrs<I, S>(mut self, addrs: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.peer_addrs.extend(addrs.into_iter().map(Into::into));
        self
    }

    /// Subscribes to additional semantic task domains at startup.
    pub fn with_extra_tasks<I: IntoIterator<Item = u32>>(mut self, tasks: I) -> Self {
        self.extra_task_ids.extend(tasks);
        self
    }

    /// Sets a custom Ed25519 [`NodeIdentity`].
    pub fn with_identity(mut self, identity: NodeIdentity) -> Self {
        self.identity = identity;
        self
    }

    /// Sets the maximum allowed clock drift in milliseconds.
    pub fn with_max_time_drift_ms(mut self, max_time_drift_ms: u64) -> Self {
        self.max_time_drift_ms = max_time_drift_ms;
        self
    }

    /// Configures the fragment reassembly / partial delivery policy.
    pub fn with_delivery_policy(mut self, policy: DeliveryPolicy) -> Self {
        self.delivery_policy = policy;
        self
    }

    /// Configures the maximum single-packet payload threshold before fragmentation.
    pub fn with_max_fragment_payload(mut self, max_bytes: usize) -> Self {
        self.max_fragment_payload = max_bytes.max(128);
        self
    }

    /// Enables or disables default LZ4 payload compression.
    pub fn with_compression(mut self, enabled: bool) -> Self {
        self.compress_by_default = enabled;
        self
    }

    /// Configures the outbound scheduling policy (`Fifo` vs. `FreshnessLatestPerTask`).
    pub fn with_queue_policy(mut self, policy: OutboundQueuePolicy) -> Self {
        self.queue_policy = policy;
        self
    }

    /// Enables or disables ISFR Prefix UEP-FEC for fragmented messages.
    pub fn with_fec(mut self, fec: Option<FecConfig>) -> Self {
        self.fec_config = fec;
        self
    }

    /// Sets the encrypted link telemetry probe interval (`None` disables periodic probes).
    pub fn with_telemetry_interval(mut self, interval: Option<Duration>) -> Self {
        self.telemetry_interval = interval;
        self
    }
}

/// Atomic telemetry counters maintained internally by [`HermesPort`].
#[derive(Debug, Default)]
pub(super) struct HermesPortStats {
    pub(super) packets_sent: AtomicU64,
    pub(super) packets_received: AtomicU64,
    pub(super) packets_dropped_crypto: AtomicU64,
    pub(super) packets_dropped_replay: AtomicU64,
    pub(super) packets_dropped_malformed: AtomicU64,
    pub(super) handshakes_completed: AtomicU64,
    pub(super) partial_packets_delivered: AtomicU64,
    pub(super) packets_superseded_stale: AtomicU64,
    pub(super) fec_fragments_recovered: AtomicU64,
    pub(super) active_peers: AtomicU64,
}

/// Immutable snapshot of [`HermesPort`] runtime and security telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub struct HermesPortStatsSnapshot {
    /// Total semantic messages encrypted and transmitted across all peers.
    pub packets_sent: u64,
    /// Total authenticated semantic messages delivered to the upper agent layer.
    pub packets_received: u64,
    /// Inbound datagrams silently dropped due to AEAD authentication, signature, or unknown-peer failures.
    pub packets_dropped_crypto: u64,
    /// Inbound datagrams silently dropped due to sliding-window replay or clock-drift violations.
    pub packets_dropped_replay: u64,
    /// Inbound datagrams silently dropped due to bad magic, version, task filter, or malformed structure.
    pub packets_dropped_malformed: u64,
    /// Total forward-secret peer handshakes completed since startup (including reconnects).
    pub handshakes_completed: u64,
    /// Fragmented `LatentTensor` messages delivered via ISFR prefix-partial delivery.
    pub partial_packets_delivered: u64,
    /// Queued non-critical outbound messages superseded by fresher updates under AoIS scheduling.
    pub packets_superseded_stale: u64,
    /// Missing leading prefix fragments reconstructed zero-RTT via Prefix UEP-FEC.
    pub fec_fragments_recovered: u64,
    /// Number of currently established authenticated peer sessions.
    pub active_peers: u64,
}

impl HermesPortStats {
    pub(super) fn snapshot(&self) -> HermesPortStatsSnapshot {
        HermesPortStatsSnapshot {
            packets_sent: self.packets_sent.load(Ordering::Relaxed),
            packets_received: self.packets_received.load(Ordering::Relaxed),
            packets_dropped_crypto: self.packets_dropped_crypto.load(Ordering::Relaxed),
            packets_dropped_replay: self.packets_dropped_replay.load(Ordering::Relaxed),
            packets_dropped_malformed: self.packets_dropped_malformed.load(Ordering::Relaxed),
            handshakes_completed: self.handshakes_completed.load(Ordering::Relaxed),
            partial_packets_delivered: self.partial_packets_delivered.load(Ordering::Relaxed),
            packets_superseded_stale: self.packets_superseded_stale.load(Ordering::Relaxed),
            fec_fragments_recovered: self.fec_fragments_recovered.load(Ordering::Relaxed),
            active_peers: self.active_peers.load(Ordering::Relaxed),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(super) enum SendTarget {
    Broadcast,
    Peer([u8; 32]),
}

pub(super) struct OutboundRequest {
    pub(super) target: SendTarget,
    pub(super) task_id: u32,
    pub(super) flags: u8,
    pub(super) payload: SemanticPayload,
}

pub(super) enum RuntimeCommand {
    Send(OutboundRequest),
    AddPeer(String),
    RemovePeer([u8; 32]),
    SubscribeTask(u32),
    UnsubscribeTask(u32),
}

/// Black-box semantic communication port encapsulating multi-peer handshake, AEAD pipeline,
/// replay defense, compression, fragmentation, and transport I/O.
pub struct HermesPort {
    sender: HermesSender,
    inbound_rx: mpsc::Receiver<SemanticPacket>,
    driver_handle: JoinHandle<()>,
}

/// Cloneable, lock-free outbound and control handle for a [`HermesPort`].
///
/// Allows concurrent sending, peer management, and readiness/telemetry checks without locking
/// the receiver side.
#[derive(Clone)]
pub struct HermesSender {
    node_id: [u8; 32],
    task_id: u32,
    local_addr: String,
    compress_by_default: bool,
    cmd_tx: mpsc::Sender<RuntimeCommand>,
    ready_count_rx: watch::Receiver<usize>,
    peer_list: Arc<RwLock<Vec<PeerInfo>>>,
    link_metrics: Arc<RwLock<Vec<LinkMetrics>>>,
    stats: Arc<HermesPortStats>,
}

impl HermesSender {
    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.node_id
    }

    /// Returns the primary semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.task_id
    }

    /// Returns the local bound transport address string.
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Connects/adds a remote peer address and initiates a forward-secret authenticated handshake.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.add_peer(peer_addr).await
    }

    /// Adds a remote peer address to this port's mesh and initiates a forward-secret handshake.
    pub async fn add_peer(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::AddPeer(peer_addr.into()))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Removes an authenticated peer session by its 32-byte Ed25519 `node_id`.
    pub async fn remove_peer(&self, peer_node_id: [u8; 32]) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::RemovePeer(peer_node_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Subscribes this port to accept packets on an additional semantic `task_id`.
    pub async fn subscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::SubscribeTask(task_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Unsubscribes this port from `task_id`.
    pub async fn unsubscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::UnsubscribeTask(task_id))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Returns a snapshot of currently established authenticated peers.
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.peer_list
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Returns `true` if at least one forward-secret authenticated peer session is established.
    pub fn is_ready(&self) -> bool {
        *self.ready_count_rx.borrow() > 0
    }

    /// Waits up to `timeout` until at least one peer session reaches `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        self.wait_peers(1, timeout).await
    }

    /// Waits up to `timeout` until at least `min_peers` authenticated sessions are established.
    pub async fn wait_peers(&self, min_peers: usize, timeout: Duration) -> HermesResult<()> {
        let mut rx = self.ready_count_rx.clone();
        if *rx.borrow() >= min_peers {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while *rx.borrow() < min_peers {
                if rx.changed().await.is_err() {
                    return Err(HermesError::ChannelClosed);
                }
            }
            Ok(())
        })
        .await
        .map_err(|_| HermesError::Timeout)?
    }

    /// Returns a snapshot of runtime packet and security interception counters.
    pub fn stats(&self) -> HermesPortStatsSnapshot {
        self.stats.snapshot()
    }

    /// Returns real-time per-peer network telemetry snapshots (EWMA RTT, jitter, loss rate, backlog).
    pub fn link_metrics(&self) -> Vec<LinkMetrics> {
        self.link_metrics
            .read()
            .map(|guard| guard.clone())
            .unwrap_or_default()
    }

    /// Computes actionable Semantic Adaptive Bitrate (ABR) advice for each connected peer.
    pub fn link_advice(&self) -> Vec<LinkAdvice> {
        self.link_metrics()
            .into_iter()
            .map(compute_link_advice)
            .collect()
    }

    /// Broadcasts a continuous latent tensor to all connected peers using default send options.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        self.send_latent_with_options(
            shape,
            dtype,
            tensor_data,
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    /// Broadcasts a continuous latent tensor to all connected peers with explicit [`SendOptions`].
    pub async fn send_latent_with_options(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::LatentTensor {
                dims: shape,
                dtype,
                raw_bytes: tensor_data,
            },
            options,
        )
        .await
    }

    /// Unicasts a continuous latent tensor to a specific authenticated peer (`peer_node_id`).
    pub async fn send_latent_to(
        &self,
        peer_node_id: [u8; 32],
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.enqueue(
            SendTarget::Peer(peer_node_id),
            SemanticPayload::LatentTensor {
                dims: shape,
                dtype,
                raw_bytes: tensor_data,
            },
            options,
        )
        .await
    }

    /// Broadcasts a discrete semantic token sequence to all connected peers.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.send_tokens_with_options(
            tokens,
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    /// Broadcasts a discrete token sequence with explicit [`SendOptions`].
    pub async fn send_tokens_with_options(
        &self,
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::DiscreteTokens(tokens),
            options,
        )
        .await
    }

    /// Unicasts a discrete token sequence to a specific authenticated peer (`peer_node_id`).
    pub async fn send_tokens_to(
        &self,
        peer_node_id: [u8; 32],
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Peer(peer_node_id),
            SemanticPayload::DiscreteTokens(tokens),
            options,
        )
        .await
    }

    /// Broadcasts raw binary payload bytes to all connected peers.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.enqueue(
            SendTarget::Broadcast,
            SemanticPayload::RawBytes(raw),
            SendOptions {
                compress: self.compress_by_default,
                ..Default::default()
            },
        )
        .await
    }

    async fn enqueue(
        &self,
        target: SendTarget,
        payload: SemanticPayload,
        options: SendOptions,
    ) -> HermesResult<()> {
        let mut flags = 0u8;
        if options.compress {
            flags |= FLAG_COMPRESSED;
        }
        if options.critical {
            flags |= FLAG_CRITICAL_CONTROL;
        }
        let req = OutboundRequest {
            target,
            task_id: options.task_id.unwrap_or(self.task_id),
            flags,
            payload,
        };
        self.cmd_tx
            .send(RuntimeCommand::Send(req))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }
}

impl Drop for HermesPort {
    fn drop(&mut self) {
        self.driver_handle.abort();
    }
}

impl HermesPort {
    /// Convenience constructor binding an asynchronous [`UdpTransport`] on `listen_addr`
    /// and starting the background security & I/O runtime immediately.
    pub async fn bind_udp(
        listen_addr: &str,
        task_id: u32,
        peer_addr: Option<String>,
    ) -> HermesResult<Self> {
        let transport = UdpTransport::bind(listen_addr).await?;
        let mut config = HermesPortConfig::new(task_id);
        if let Some(peer) = peer_addr {
            config = config.with_peer_addr(peer);
        }
        Self::spawn(transport, config)
    }

    /// Spawns a [`HermesPort`] over any hot-pluggable [`Transport`] driver.
    pub fn spawn<T: Transport>(transport: T, config: HermesPortConfig) -> HermesResult<Self> {
        let local_addr = transport.local_addr()?;
        let node_id = config.identity.node_id();
        let task_id = config.task_id;
        let compress_by_default = config.compress_by_default;
        let capacity = config.channel_capacity.max(16);

        let (cmd_tx, cmd_rx) = mpsc::channel(capacity);
        let (inbound_tx, inbound_rx) = mpsc::channel(capacity);
        let (ready_count_tx, ready_count_rx) = watch::channel(0usize);
        let peer_list = Arc::new(RwLock::new(Vec::new()));
        let link_metrics = Arc::new(RwLock::new(Vec::new()));
        let stats = Arc::new(HermesPortStats::default());

        let driver = PortDriver::new(
            transport,
            local_addr.clone(),
            config,
            cmd_rx,
            inbound_tx,
            ready_count_tx,
            Arc::clone(&peer_list),
            Arc::clone(&link_metrics),
            Arc::clone(&stats),
        );
        let driver_handle = tokio::spawn(driver.run());

        let sender = HermesSender {
            node_id,
            task_id,
            local_addr,
            compress_by_default,
            cmd_tx,
            ready_count_rx,
            peer_list,
            link_metrics,
            stats,
        };

        Ok(Self {
            sender,
            inbound_rx,
            driver_handle,
        })
    }

    /// Creates a cloneable [`HermesSender`] handle sharing this port's outbound channel and state.
    pub fn sender(&self) -> HermesSender {
        self.sender.clone()
    }

    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.sender.node_id()
    }

    /// Returns the primary semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.sender.task_id()
    }

    /// Returns the local bound transport address string (e.g. `"127.0.0.1:8001"`).
    pub fn local_addr(&self) -> &str {
        self.sender.local_addr()
    }

    /// Connects or adds a peer address, initiating a forward-secret authenticated handshake.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.sender.connect(peer_addr).await
    }

    /// Adds a peer address to this port's multi-peer session mesh.
    pub async fn add_peer(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.sender.add_peer(peer_addr).await
    }

    /// Removes an authenticated peer session by its `node_id`.
    pub async fn remove_peer(&self, peer_node_id: [u8; 32]) -> HermesResult<()> {
        self.sender.remove_peer(peer_node_id).await
    }

    /// Subscribes to an additional semantic `task_id`.
    pub async fn subscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.sender.subscribe_task(task_id).await
    }

    /// Unsubscribes from `task_id`.
    pub async fn unsubscribe_task(&self, task_id: u32) -> HermesResult<()> {
        self.sender.unsubscribe_task(task_id).await
    }

    /// Returns currently established authenticated peers.
    pub fn peers(&self) -> Vec<PeerInfo> {
        self.sender.peers()
    }

    /// Returns `true` if at least one authenticated session is established.
    pub fn is_ready(&self) -> bool {
        self.sender.is_ready()
    }

    /// Waits up to `timeout` until at least one peer session reaches `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        self.sender.wait_ready(timeout).await
    }

    /// Waits up to `timeout` until at least `min_peers` authenticated sessions are established.
    pub async fn wait_peers(&self, min_peers: usize, timeout: Duration) -> HermesResult<()> {
        self.sender.wait_peers(min_peers, timeout).await
    }

    /// Returns a snapshot of runtime packet and security interception counters.
    pub fn stats(&self) -> HermesPortStatsSnapshot {
        self.sender.stats()
    }

    /// Returns real-time per-peer network telemetry snapshots (EWMA RTT, jitter, loss rate, backlog).
    pub fn link_metrics(&self) -> Vec<LinkMetrics> {
        self.sender.link_metrics()
    }

    /// Computes actionable Semantic Adaptive Bitrate (ABR) advice for each connected peer.
    pub fn link_advice(&self) -> Vec<LinkAdvice> {
        self.sender.link_advice()
    }

    /// Enqueues a continuous latent tensor for AEAD-encrypted transmission to connected peers.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        self.sender.send_latent(shape, dtype, tensor_data).await
    }

    /// Enqueues a continuous latent tensor with explicit [`SendOptions`].
    pub async fn send_latent_with_options(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_latent_with_options(shape, dtype, tensor_data, options)
            .await
    }

    /// Unicasts a continuous latent tensor to a specific authenticated peer (`peer_node_id`).
    pub async fn send_latent_to(
        &self,
        peer_node_id: [u8; 32],
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_latent_to(peer_node_id, shape, dtype, tensor_data, options)
            .await
    }

    /// Enqueues a discrete semantic token sequence for AEAD-encrypted transmission.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.sender.send_tokens(tokens).await
    }

    /// Enqueues a discrete semantic token sequence with explicit [`SendOptions`].
    pub async fn send_tokens_with_options(
        &self,
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender.send_tokens_with_options(tokens, options).await
    }

    /// Unicasts a discrete semantic token sequence to a specific authenticated peer.
    pub async fn send_tokens_to(
        &self,
        peer_node_id: [u8; 32],
        tokens: Vec<u32>,
        options: SendOptions,
    ) -> HermesResult<()> {
        self.sender
            .send_tokens_to(peer_node_id, tokens, options)
            .await
    }

    /// Enqueues raw binary payload bytes for AEAD-encrypted transmission.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.sender.send_raw(raw).await
    }

    /// Receives the next authenticated and decrypted [`SemanticPacket`].
    pub async fn recv(&mut self) -> Option<SemanticPacket> {
        self.inbound_rx.recv().await
    }

    /// Receives the next authenticated and decrypted [`SemanticPacket`] within `timeout`.
    pub async fn recv_timeout(&mut self, timeout: Duration) -> HermesResult<SemanticPacket> {
        match tokio::time::timeout(timeout, self.inbound_rx.recv()).await {
            Ok(Some(pkt)) => Ok(pkt),
            Ok(None) => Err(HermesError::ChannelClosed),
            Err(_) => Err(HermesError::Timeout),
        }
    }
}
