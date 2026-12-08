//! `HermesPort`: High-cohesion black-box semantic communication runtime.
//!
//! Encapsulates Ed25519-authenticated X25519/HKDF handshake, ChaCha20-Poly1305 typestate AEAD
//! encryption, 64-bit sliding-window replay defense, automatic peer re-handshake/reconnect,
//! and asynchronous transport I/O behind a minimal agent-facing API.

use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::{BufMut, Bytes, BytesMut};
use chacha20poly1305::ChaCha20Poly1305;
use hermes_guard::{
    cipher_from_key, Encrypted, GuardError, GuardedPacket, HandshakeSession, NodeIdentity,
    ReplayFilter, SignedHandshakeMessage, HANDSHAKE_MSG_LEN,
};
use hermes_transport::{Transport, UdpTransport};
use tokio::sync::{mpsc, watch};
use tokio::task::JoinHandle;
use tracing::{debug, trace, warn};

use crate::error::{HermesError, HermesResult};
use crate::packet::{
    PacketHeader, SemanticPacket, SemanticPayload, CURRENT_VERSION, FLAG_HANDSHAKE, HERMES_MAGIC,
    PACKET_HEADER_SIZE,
};

/// Exact wire size of an authenticated handshake frame (`56B header + 105B signed key share`).
const HANDSHAKE_WIRE_LEN: usize = PACKET_HEADER_SIZE + HANDSHAKE_MSG_LEN;

/// Configuration for spawning a [`HermesPort`].
#[derive(Debug, Clone)]
pub struct HermesPortConfig {
    /// Semantic task domain identifier; mismatched task IDs are silently dropped.
    pub task_id: u32,
    /// Persistent Ed25519 identity for this node.
    pub identity: NodeIdentity,
    /// Optional initial remote peer socket address (can also be updated dynamically via [`HermesPort::connect`]).
    pub peer_addr: Option<String>,
    /// Maximum allowed timestamp drift in milliseconds for replay/freshness checks.
    pub max_time_drift_ms: u64,
    /// Internal bounded ring/channel capacity for outbound and inbound packets.
    pub channel_capacity: usize,
    /// Interval between UDP handshake retries while establishing a session.
    pub handshake_retry_interval: Duration,
}

impl HermesPortConfig {
    /// Creates a configuration with sensible production defaults and a fresh Ed25519 identity.
    pub fn new(task_id: u32) -> Self {
        Self {
            task_id,
            identity: NodeIdentity::generate(),
            peer_addr: None,
            max_time_drift_ms: 5_000,
            channel_capacity: 256,
            handshake_retry_interval: Duration::from_millis(25),
        }
    }

    /// Sets the initial peer address.
    pub fn with_peer_addr(mut self, peer_addr: impl Into<String>) -> Self {
        self.peer_addr = Some(peer_addr.into());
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
}

/// Atomic telemetry counters maintained internally by [`HermesPort`].
#[derive(Debug, Default)]
struct HermesPortStats {
    packets_sent: AtomicU64,
    packets_received: AtomicU64,
    packets_dropped_crypto: AtomicU64,
    packets_dropped_replay: AtomicU64,
    packets_dropped_malformed: AtomicU64,
    handshakes_completed: AtomicU64,
}

/// Immutable snapshot of [`HermesPort`] runtime and security telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HermesPortStatsSnapshot {
    pub packets_sent: u64,
    pub packets_received: u64,
    pub packets_dropped_crypto: u64,
    pub packets_dropped_replay: u64,
    pub packets_dropped_malformed: u64,
    pub handshakes_completed: u64,
}

impl HermesPortStats {
    fn snapshot(&self) -> HermesPortStatsSnapshot {
        HermesPortStatsSnapshot {
            packets_sent: self.packets_sent.load(Ordering::Relaxed),
            packets_received: self.packets_received.load(Ordering::Relaxed),
            packets_dropped_crypto: self.packets_dropped_crypto.load(Ordering::Relaxed),
            packets_dropped_replay: self.packets_dropped_replay.load(Ordering::Relaxed),
            packets_dropped_malformed: self.packets_dropped_malformed.load(Ordering::Relaxed),
            handshakes_completed: self.handshakes_completed.load(Ordering::Relaxed),
        }
    }
}

enum RuntimeCommand {
    SendPacket(SemanticPacket),
    ConnectPeer(String),
}

struct EstablishedSession {
    peer_addr: String,
    peer_node_id: [u8; 32],
    peer_ephemeral_pubkey: [u8; 32],
    peer_handshake_timestamp_ms: u64,
    send_cipher: ChaCha20Poly1305,
    recv_cipher: ChaCha20Poly1305,
    replay_filter: ReplayFilter,
}

struct PendingHandshake {
    session: HandshakeSession,
    cached_frame: Bytes,
}

impl PendingHandshake {
    fn create(identity: &NodeIdentity, task_id: u32, is_initiator_hint: bool) -> Self {
        let session = HandshakeSession::new();
        let now = now_ms();
        let signed = session.create_signed_message(identity, now, is_initiator_hint);
        let header = PacketHeader::new(FLAG_HANDSHAKE, task_id, 0, now, identity.node_id());

        let mut buf = BytesMut::with_capacity(HANDSHAKE_WIRE_LEN);
        buf.put_slice(&header.to_bytes());
        buf.put_slice(&signed.encode());

        Self {
            session,
            cached_frame: buf.freeze(),
        }
    }
}

/// Compile-time Typestate boundary: only [`GuardedPacket<Encrypted>`] can be emitted as data
/// frames onto the physical [`Transport`].
async fn transmit_encrypted<T: Transport>(
    transport: &T,
    peer_addr: &str,
    encrypted: GuardedPacket<Encrypted>,
) -> HermesResult<()> {
    let wire = encrypted.to_wire_bytes()?;
    transport.send_packet(peer_addr, wire).await?;
    Ok(())
}

/// Black-box semantic communication port encapsulating handshake, AEAD pipeline,
/// replay defense, and transport I/O.
pub struct HermesPort {
    node_id: [u8; 32],
    task_id: u32,
    local_addr: String,
    seq_counter: Arc<AtomicU64>,
    cmd_tx: mpsc::Sender<RuntimeCommand>,
    inbound_rx: mpsc::Receiver<SemanticPacket>,
    ready_rx: watch::Receiver<bool>,
    stats: Arc<HermesPortStats>,
    driver_handle: JoinHandle<()>,
}

/// Cloneable, lock-free outbound and control handle for a [`HermesPort`].
///
/// Allows concurrent sending and readiness/telemetry checks without locking the receiver side.
#[derive(Clone)]
pub struct HermesSender {
    node_id: [u8; 32],
    task_id: u32,
    local_addr: String,
    seq_counter: Arc<AtomicU64>,
    cmd_tx: mpsc::Sender<RuntimeCommand>,
    ready_rx: watch::Receiver<bool>,
    stats: Arc<HermesPortStats>,
}

impl HermesSender {
    /// Returns this port's 32-byte Ed25519 Node ID.
    pub fn node_id(&self) -> [u8; 32] {
        self.node_id
    }

    /// Returns the semantic task domain identifier for this port.
    pub fn task_id(&self) -> u32 {
        self.task_id
    }

    /// Returns the local bound transport address string.
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Dynamically connects or switches this port to `peer_addr`.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::ConnectPeer(peer_addr.into()))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Returns `true` if a forward-secret authenticated session is currently established.
    pub fn is_ready(&self) -> bool {
        *self.ready_rx.borrow()
    }

    /// Waits up to `timeout` for the background authenticated handshake to reach `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        let mut rx = self.ready_rx.clone();
        if *rx.borrow() {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while !*rx.borrow() {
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

    /// Enqueues a continuous latent tensor for AEAD-encrypted transmission.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.send_payload(SemanticPayload::LatentTensor {
            dims: shape,
            dtype,
            raw_bytes: tensor_data,
        })
        .await
    }

    /// Enqueues a discrete semantic token sequence for AEAD-encrypted transmission.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.send_payload(SemanticPayload::DiscreteTokens(tokens))
            .await
    }

    /// Enqueues raw binary payload bytes for AEAD-encrypted transmission.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.send_payload(SemanticPayload::RawBytes(raw)).await
    }

    async fn send_payload(&self, payload: SemanticPayload) -> HermesResult<()> {
        let seq = self.seq_counter.fetch_add(1, Ordering::SeqCst);
        let packet = SemanticPacket {
            header: PacketHeader {
                magic: HERMES_MAGIC,
                version: CURRENT_VERSION,
                flags: 0,
                task_id: self.task_id,
                sequence_id: seq,
                timestamp_ms: now_ms(),
                source_node: self.node_id,
            },
            payload,
        };

        self.cmd_tx
            .send(RuntimeCommand::SendPacket(packet))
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
        let capacity = config.channel_capacity.max(16);

        let (cmd_tx, cmd_rx) = mpsc::channel(capacity);
        let (inbound_tx, inbound_rx) = mpsc::channel(capacity);
        let (ready_tx, ready_rx) = watch::channel(false);
        let stats = Arc::new(HermesPortStats::default());

        let driver_handle = tokio::spawn(run_port_driver(
            transport,
            local_addr.clone(),
            config,
            cmd_rx,
            inbound_tx,
            ready_tx,
            Arc::clone(&stats),
        ));

        Ok(Self {
            node_id,
            task_id,
            local_addr,
            seq_counter: Arc::new(AtomicU64::new(1)),
            cmd_tx,
            inbound_rx,
            ready_rx,
            stats,
            driver_handle,
        })
    }

    /// Creates a cloneable [`HermesSender`] handle sharing this port's outbound channel and state.
    pub fn sender(&self) -> HermesSender {
        HermesSender {
            node_id: self.node_id,
            task_id: self.task_id,
            local_addr: self.local_addr.clone(),
            seq_counter: Arc::clone(&self.seq_counter),
            cmd_tx: self.cmd_tx.clone(),
            ready_rx: self.ready_rx.clone(),
            stats: Arc::clone(&self.stats),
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

    /// Returns the local bound transport address string (e.g. `"127.0.0.1:8001"`).
    pub fn local_addr(&self) -> &str {
        &self.local_addr
    }

    /// Dynamically connects or switches this port to `peer_addr`, initiating a fresh
    /// forward-secret authenticated handshake.
    pub async fn connect(&self, peer_addr: impl Into<String>) -> HermesResult<()> {
        self.cmd_tx
            .send(RuntimeCommand::ConnectPeer(peer_addr.into()))
            .await
            .map_err(|_| HermesError::ChannelClosed)
    }

    /// Returns `true` if a forward-secret authenticated session is currently established.
    pub fn is_ready(&self) -> bool {
        *self.ready_rx.borrow()
    }

    /// Waits up to `timeout` for the background authenticated handshake to reach `Established`.
    pub async fn wait_ready(&self, timeout: Duration) -> HermesResult<()> {
        let mut rx = self.ready_rx.clone();
        if *rx.borrow() {
            return Ok(());
        }
        tokio::time::timeout(timeout, async {
            while !*rx.borrow() {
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

    /// Enqueues a continuous latent tensor for AEAD-encrypted transmission.
    pub async fn send_latent(
        &self,
        shape: [u16; 4],
        dtype: u8,
        tensor_data: Bytes,
    ) -> HermesResult<()> {
        SemanticPayload::dtype_width(dtype)?;
        self.send_payload(SemanticPayload::LatentTensor {
            dims: shape,
            dtype,
            raw_bytes: tensor_data,
        })
        .await
    }

    /// Enqueues a discrete semantic token sequence for AEAD-encrypted transmission.
    pub async fn send_tokens(&self, tokens: Vec<u32>) -> HermesResult<()> {
        self.send_payload(SemanticPayload::DiscreteTokens(tokens))
            .await
    }

    /// Enqueues raw binary payload bytes for AEAD-encrypted transmission.
    pub async fn send_raw(&self, raw: Bytes) -> HermesResult<()> {
        self.send_payload(SemanticPayload::RawBytes(raw)).await
    }

    async fn send_payload(&self, payload: SemanticPayload) -> HermesResult<()> {
        let seq = self.seq_counter.fetch_add(1, Ordering::SeqCst);
        let packet = SemanticPacket {
            header: PacketHeader {
                magic: HERMES_MAGIC,
                version: CURRENT_VERSION,
                flags: 0,
                task_id: self.task_id,
                sequence_id: seq,
                timestamp_ms: now_ms(),
                source_node: self.node_id,
            },
            payload,
        };

        self.cmd_tx
            .send(RuntimeCommand::SendPacket(packet))
            .await
            .map_err(|_| HermesError::ChannelClosed)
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

async fn run_port_driver<T: Transport>(
    transport: T,
    local_addr: String,
    config: HermesPortConfig,
    mut cmd_rx: mpsc::Receiver<RuntimeCommand>,
    inbound_tx: mpsc::Sender<SemanticPacket>,
    ready_tx: watch::Sender<bool>,
    stats: Arc<HermesPortStats>,
) {
    let my_node_id = config.identity.node_id();
    let max_pending_outbound = config.channel_capacity.max(16);

    let mut target_peer_addr: Option<String> = config.peer_addr.clone();
    let mut pending_handshake = Some(PendingHandshake::create(
        &config.identity,
        config.task_id,
        target_peer_addr.is_some(),
    ));
    let mut last_sent_handshake_frame: Option<Bytes> = pending_handshake
        .as_ref()
        .map(|h| h.cached_frame.clone());
    let mut session: Option<EstablishedSession> = None;
    let mut outbound_queue: VecDeque<SemanticPacket> = VecDeque::new();

    // Immediately initiate handshake if an initial peer address was provided.
    if let (Some(peer), Some(frame)) = (&target_peer_addr, &last_sent_handshake_frame) {
        if let Err(err) = transport.send_packet(peer, frame.clone()).await {
            debug!(peer, %err, "initial handshake send failed; will retry");
        }
    }

    let mut retry_tick = tokio::time::interval(config.handshake_retry_interval);
    retry_tick.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);

    loop {
        tokio::select! {
            biased;

            // 1. Inbound network datagrams
            recv_res = transport.recv_packet() => {
                let (src_addr, raw) = match recv_res {
                    Ok(item) => item,
                    Err(err) => {
                        warn!(%err, "transport recv error");
                        continue;
                    }
                };

                if raw.len() < PACKET_HEADER_SIZE {
                    stats.packets_dropped_malformed.fetch_add(1, Ordering::Relaxed);
                    debug!(src_addr, len = raw.len(), "dropped short datagram");
                    continue;
                }

                let header = match PacketHeader::from_bytes(&raw) {
                    Ok(h) => h,
                    Err(err) => {
                        stats.packets_dropped_malformed.fetch_add(1, Ordering::Relaxed);
                        debug!(src_addr, %err, "dropped malformed header");
                        continue;
                    }
                };

                if header.task_id != config.task_id {
                    stats.packets_dropped_malformed.fetch_add(1, Ordering::Relaxed);
                    debug!(src_addr, got = header.task_id, expected = config.task_id, "dropped mismatched task_id");
                    continue;
                }

                if header.is_handshake() {
                    handle_inbound_handshake(
                        &transport,
                        &local_addr,
                        &config,
                        my_node_id,
                        &src_addr,
                        &header,
                        &raw,
                        &mut target_peer_addr,
                        &mut pending_handshake,
                        &mut last_sent_handshake_frame,
                        &mut session,
                        &mut outbound_queue,
                        &ready_tx,
                        &stats,
                    ).await;
                } else {
                    handle_inbound_data(
                        &src_addr,
                        &header,
                        raw,
                        &mut session,
                        &inbound_tx,
                        &stats,
                    ).await;
                }
            }

            // 2. Commands from upper HermesPort API
            maybe_cmd = cmd_rx.recv() => {
                let Some(cmd) = maybe_cmd else {
                    debug!("HermesPort command channel closed; stopping background driver");
                    break;
                };

                match cmd {
                    RuntimeCommand::ConnectPeer(new_peer) => {
                        target_peer_addr = Some(new_peer.clone());
                        session = None;
                        let _ = ready_tx.send(false);

                        let hs = PendingHandshake::create(&config.identity, config.task_id, true);
                        let frame = hs.cached_frame.clone();
                        pending_handshake = Some(hs);
                        last_sent_handshake_frame = Some(frame.clone());

                        if let Err(err) = transport.send_packet(&new_peer, frame).await {
                            debug!(peer = %new_peer, %err, "connect handshake send failed; will retry");
                        }
                    }
                    RuntimeCommand::SendPacket(pkt) => {
                        if let Some(active) = &session {
                            send_encrypted_packet(&transport, active, &pkt, &stats).await;
                        } else {
                            if outbound_queue.len() >= max_pending_outbound {
                                outbound_queue.pop_front();
                            }
                            outbound_queue.push_back(pkt);
                        }
                    }
                }
            }

            // 3. Periodic handshake retry while not yet established
            _ = retry_tick.tick(), if session.is_none() && target_peer_addr.is_some() => {
                if let (Some(peer), Some(frame)) = (&target_peer_addr, &last_sent_handshake_frame) {
                    if let Err(err) = transport.send_packet(peer, frame.clone()).await {
                        trace!(peer, %err, "handshake retry send failed");
                    }
                }
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
async fn handle_inbound_handshake<T: Transport>(
    transport: &T,
    local_addr: &str,
    config: &HermesPortConfig,
    my_node_id: [u8; 32],
    src_addr: &str,
    header: &PacketHeader,
    raw: &[u8],
    target_peer_addr: &mut Option<String>,
    pending_handshake: &mut Option<PendingHandshake>,
    last_sent_handshake_frame: &mut Option<Bytes>,
    session: &mut Option<EstablishedSession>,
    outbound_queue: &mut VecDeque<SemanticPacket>,
    ready_tx: &watch::Sender<bool>,
    stats: &Arc<HermesPortStats>,
) {
    if raw.len() != HANDSHAKE_WIRE_LEN {
        stats
            .packets_dropped_malformed
            .fetch_add(1, Ordering::Relaxed);
        debug!(src_addr, len = raw.len(), "dropped invalid handshake length");
        return;
    }

    let now = now_ms();
    if now.abs_diff(header.timestamp_ms) > config.max_time_drift_ms {
        stats.packets_dropped_replay.fetch_add(1, Ordering::Relaxed);
        debug!(src_addr, "dropped handshake exceeding clock drift");
        return;
    }

    let signed_msg = match SignedHandshakeMessage::decode(&raw[PACKET_HEADER_SIZE..]) {
        Ok(m) => m,
        Err(err) => {
            stats
                .packets_dropped_malformed
                .fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, %err, "dropped malformed handshake payload");
            return;
        }
    };

    if signed_msg.timestamp_ms != header.timestamp_ms {
        stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
        debug!(src_addr, "dropped handshake with mismatched header/body timestamp");
        return;
    }

    let peer_ephemeral = match signed_msg.verify(&header.source_node) {
        Ok(pk) => pk,
        Err(err) => {
            stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, %err, "dropped unauthenticated handshake");
            return;
        }
    };

    // If we already have an established session with this peer:
    if let Some(active) = session.as_mut() {
        if active.peer_node_id == header.source_node
            && active.peer_ephemeral_pubkey == signed_msg.ephemeral_pubkey
        {
            // Harmless UDP retry from peer: re-send our cached handshake response and keep session.
            active.peer_addr = src_addr.to_string();
            if let Some(frame) = last_sent_handshake_frame.as_ref() {
                let _ = transport.send_packet(src_addr, frame.clone()).await;
            }
            return;
        }

        // Reject older replayed handshake frames attempting to downgrade an active session.
        if active.peer_node_id == header.source_node
            && header.timestamp_ms < active.peer_handshake_timestamp_ms
        {
            stats.packets_dropped_replay.fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, "dropped stale re-handshake attempt");
            return;
        }
    }

    // Consume pending handshake or create a fresh one for hot-pluggable reconnect.
    let hs = pending_handshake.take().unwrap_or_else(|| {
        PendingHandshake::create(&config.identity, config.task_id, false)
    });
    let reply_frame = hs.cached_frame.clone();
    *last_sent_handshake_frame = Some(reply_frame.clone());

    // Deterministic antisymmetric initiator/responder tie-break so concurrent P2P dials never deadlock.
    let is_initiator = (my_node_id, local_addr) > (header.source_node, src_addr);

    let keys = match hs.session.try_derive_keys(&peer_ephemeral, is_initiator) {
        Ok(k) => k,
        Err(err) => {
            stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, %err, "dropped non-contributory handshake key share");
            return;
        }
    };

    // Reply immediately with our signed key share so the peer can finish deriving keys.
    if let Err(err) = transport.send_packet(src_addr, reply_frame).await {
        debug!(src_addr, %err, "failed sending handshake reply");
    }

    let established = EstablishedSession {
        peer_addr: src_addr.to_string(),
        peer_node_id: header.source_node,
        peer_ephemeral_pubkey: signed_msg.ephemeral_pubkey,
        peer_handshake_timestamp_ms: header.timestamp_ms,
        send_cipher: cipher_from_key(&keys.send_key),
        recv_cipher: cipher_from_key(&keys.recv_key),
        replay_filter: ReplayFilter::new(config.max_time_drift_ms),
    };

    *target_peer_addr = Some(src_addr.to_string());
    *session = Some(established);
    stats.handshakes_completed.fetch_add(1, Ordering::Relaxed);
    let _ = ready_tx.send(true);
    debug!(src_addr, is_initiator, "HermesPort forward-secret session established");

    // Flush any queued outbound packets now that AEAD session keys are active.
    if let Some(active) = session.as_ref() {
        while let Some(pkt) = outbound_queue.pop_front() {
            send_encrypted_packet(transport, active, &pkt, stats).await;
        }
    }
}

async fn handle_inbound_data(
    src_addr: &str,
    header: &PacketHeader,
    raw: Bytes,
    session: &mut Option<EstablishedSession>,
    inbound_tx: &mpsc::Sender<SemanticPacket>,
    stats: &Arc<HermesPortStats>,
) {
    let Some(active) = session.as_mut() else {
        stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
        debug!(src_addr, "dropped data packet before handshake completion");
        return;
    };

    if header.source_node != active.peer_node_id {
        stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
        debug!(src_addr, "dropped data packet from unauthenticated node_id");
        return;
    }

    let now = now_ms();
    match SemanticPacket::open_from_wire(raw, &active.recv_cipher, &mut active.replay_filter, now) {
        Ok(packet) => {
            stats.packets_received.fetch_add(1, Ordering::Relaxed);
            if inbound_tx.try_send(packet).is_err() {
                warn!("HermesPort inbound channel full or closed; dropping decrypted packet");
            }
        }
        Err(HermesError::Guard(
            GuardError::ReplayDetected { .. } | GuardError::TimeDriftExceeded { .. },
        )) => {
            stats.packets_dropped_replay.fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, seq = header.sequence_id, "silently dropped replayed/drifted packet");
        }
        Err(err) => {
            stats.packets_dropped_crypto.fetch_add(1, Ordering::Relaxed);
            debug!(src_addr, %err, "silently dropped tampered/unauthenticated packet");
        }
    }
}

async fn send_encrypted_packet<T: Transport>(
    transport: &T,
    session: &EstablishedSession,
    packet: &SemanticPacket,
    stats: &Arc<HermesPortStats>,
) {
    match packet.seal(&session.send_cipher) {
        Ok(encrypted) => {
            if let Err(err) = transmit_encrypted(transport, &session.peer_addr, encrypted).await {
                warn!(peer = %session.peer_addr, %err, "failed sending encrypted packet");
            } else {
                stats.packets_sent.fetch_add(1, Ordering::Relaxed);
            }
        }
        Err(err) => {
            warn!(%err, "failed sealing SemanticPacket");
        }
    }
}

#[inline]
fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap_or_default()
        .as_millis() as u64
}
